"""Run scripts/train_speck.py's own stage-1 path under per-step instrumentation, halting on a threshold explosion.

Nothing in the training code is changed: the model builder is wrapped to attach forward hooks (the fraction of each
IF unit's inputs in the interior 0 < x / theta < 1, and the smallest per-channel batch standard deviation entering
each BatchNorm), and torch.optim.SGD is replaced by a subclass whose step() records, before updating, the loss-free
state that matters for an explosion: the global gradient norm, each threshold and its gradient, the largest
weight-gradient norm. The last RING steps are kept; every epoch a summary (max gradient norm, min sigma, min |theta|)
is appended and the JSON is flushed. When any |theta| exceeds --bound the ring is written and the run stops.

    CIFAR10_ROOT=$PWD/data/cifar10 CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/diag_trace_run.py \
        --trace results/diag/trace_s44.json -- --arch=vgg16_speck --mode=if --L=1 --k=5 --seed=44 --stage=float \
        --act=qcfs --norm=bn --epochs=300 --batch-size=300 --lr=0.05 --wd=0.0005 --workers=0 \
        --out-dir=results/diag/trace-s44 --det
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import train_speck as ts  # noqa: E402  (sets up the QCFS / common / Speck paths)
from Models.layer import IF  # noqa: E402

RING = 400


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--bound", type=float, default=5.0)
    ap.add_argument("--steps-per-epoch", type=int, default=150)
    ap.add_argument("train_args", nargs=argparse.REMAINDER, help="-- then train_speck.py's arguments")
    a = ap.parse_args()
    argv = a.train_args[1:] if a.train_args and a.train_args[0] == "--" else a.train_args

    st = dict(model=None, acts=[], norms=[], interior=[], sigma_min=[], ring=[], epochs=[], step=0,
              ep_max_gnorm=0.0, ep_min_sigma=1e9, ep_min_abs_thr=1e9, ep_max_gthr=0.0, t0=time.time())
    out = Path(a.trace)
    out.parent.mkdir(parents=True, exist_ok=True)

    def flush(halted=None):
        out.write_text(json.dumps(dict(argv=argv, bound=a.bound, halted=halted, elapsed_s=round(time.time() - st["t0"]),
                                       epochs=st["epochs"], ring=st["ring"]), indent=None))

    orig_build = ts.build_qcfs_equiv_model

    def build(*args, **kw):
        m = orig_build(*args, **kw)
        st["model"] = m
        st["acts"] = [x for x in m.body if isinstance(x, IF)]
        st["norms"] = [x for x in m.body if isinstance(x, nn.BatchNorm2d)]
        st["interior"] = [0.0] * len(st["acts"])
        st["sigma_min"] = [0.0] * len(st["norms"])

        def act_hook(i):
            def f(mod, inp, outp):
                if mod.training:
                    with torch.no_grad():
                        r = inp[0] / mod.thresh
                        st["interior"][i] = float(((r > 0) & (r < 1)).float().mean())
            return f

        def bn_hook(i):
            def f(mod, inp, outp):
                if mod.training:
                    with torch.no_grad():
                        st["sigma_min"][i] = float(inp[0].std(dim=(0, 2, 3)).min())
            return f

        for i, x in enumerate(st["acts"]):
            x.register_forward_hook(act_hook(i))
        for i, x in enumerate(st["norms"]):
            x.register_forward_hook(bn_hook(i))
        print(f"[trace] hooks on {len(st['acts'])} IF units and {len(st['norms'])} BatchNorms")
        return m

    ts.build_qcfs_equiv_model = build

    class TracedSGD(torch.optim.SGD):
        def step(self, closure=None):
            m = st["model"]
            with torch.no_grad():
                sq, wmax = 0.0, 0.0
                for g in self.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            n = float(p.grad.norm())
                            sq += n * n
                            if p.dim() > 1:
                                wmax = max(wmax, n)
                gnorm = math.sqrt(sq)
                thr = [float(x.thresh) for x in st["acts"]]
                gthr = [float(x.thresh.grad) if x.thresh.grad is not None else 0.0 for x in st["acts"]]
            rec = dict(step=st["step"], gnorm=round(gnorm, 4), wmax=round(wmax, 4), thr=[round(t, 5) for t in thr],
                       gthr=[round(t, 4) for t in gthr], interior=[round(t, 4) for t in st["interior"]],
                       sigma_min=[round(t, 5) for t in st["sigma_min"]])
            st["ring"].append(rec)
            if len(st["ring"]) > RING:
                st["ring"].pop(0)
            st["ep_max_gnorm"] = max(st["ep_max_gnorm"], gnorm)
            st["ep_max_gthr"] = max(st["ep_max_gthr"], max(abs(t) for t in gthr))
            st["ep_min_sigma"] = min(st["ep_min_sigma"], min(st["sigma_min"]) if st["sigma_min"] else 1e9)
            st["ep_min_abs_thr"] = min(st["ep_min_abs_thr"], min(abs(t) for t in thr))
            r = super().step(closure)
            st["step"] += 1
            with torch.no_grad():
                after = [float(x.thresh) for x in st["acts"]]
            if max(abs(t) for t in after) > a.bound or not math.isfinite(gnorm):
                rec["thr_after"] = after
                print(f"[trace] HALT at step {st['step'] - 1}: gnorm {gnorm:.3f}, thr after {[round(t, 3) for t in after]}")
                flush(halted=dict(step=st["step"] - 1, gnorm=gnorm, thr_after=after))
                raise SystemExit("threshold explosion traced; see " + str(out))
            if st["step"] % a.steps_per_epoch == 0:
                ep = st["step"] // a.steps_per_epoch
                st["epochs"].append(dict(epoch=ep, max_gnorm=round(st["ep_max_gnorm"], 4),
                                         max_gthr=round(st["ep_max_gthr"], 4), min_sigma=round(st["ep_min_sigma"], 5),
                                         min_abs_thr=round(st["ep_min_abs_thr"], 5),
                                         thr=[round(t, 4) for t in after]))
                print(f"[trace] epoch {ep}: max gnorm {st['ep_max_gnorm']:.3f}, max |gthr| {st['ep_max_gthr']:.3f}, "
                      f"min sigma {st['ep_min_sigma']:.4f}, min |thr| {st['ep_min_abs_thr']:.4f}")
                st.update(ep_max_gnorm=0.0, ep_min_sigma=1e9, ep_min_abs_thr=1e9, ep_max_gthr=0.0)
                flush()
            return r

    torch.optim.SGD = TracedSGD
    ts.run(argv)
    flush()


if __name__ == "__main__":
    main()
