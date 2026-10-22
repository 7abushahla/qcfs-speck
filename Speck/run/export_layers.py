"""Export a QAT checkpoint's integer layers and a few k-bit test images to a small torch file.

The runner and the Specksim backend need only the integer layers (kernel, bias, Theta, v0, geometry, pooling) and the
k-bit images. The Speck environment lacks the training stack and torchvision, so the conversion runs where the
training stack is (CPU only) and the file is copied over:
  python Speck/run/export_layers.py <checkpoint.pth> <out.pt> [--n 10] [--offset 0] [--completion-T T]
Load it with load_layers(path) -> (layers, images, labels, k, meta).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(os.environ.get("QCFS_SPECK_ROOT", pathlib.Path(__file__).resolve().parents[2]))
for _p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))

FIELDS = ("name", "w", "theta", "v0", "stride", "pad", "in_hw", "out_hw", "pool_after", "bias")


def export(ckpt, out, n=10, offset=0, completion_T=None, cal_n=250, ref_n=100):
    from torchvision import datasets, transforms
    from deploy.layers import layers_from_checkpoint
    from deploy.reference import predict_logits, reference_logits
    from input_quant import quantize_pixels
    from sweep_cifar10 import default_cifar10_root
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    k = int(ck["record"]["args"]["k"])
    arch = ck["record"]["args"]["arch"]
    if completion_T:
        # one network for both schedules: hidden layers normalized for completion at this horizon
        from sweep_cifar10 import get_cal_images
        layers = layers_from_checkpoint(ckpt, completion=(get_cal_images(k, cal_n), completion_T))
    else:
        layers = layers_from_checkpoint(ckpt)
    ds = datasets.CIFAR10(default_cifar10_root(), train=False, download=False, transform=transforms.ToTensor())
    idx = list(range(offset, offset + n))
    imgs = torch.stack([quantize_pixels(ds[i][0], k) for i in idx]).to(torch.uint8)
    labels = torch.tensor([ds[i][1] for i in idx])
    m = min(n, ref_n)                                   # reference predictions on the first ref_n images (a check of the export, not a result)
    preds = {T: [predict_logits(reference_logits(layers, imgs[j].long(), T, k)) for j in range(m)] for T in (2, 8)}
    blob = dict(arch=arch, k=k, checkpoint=pathlib.Path(ckpt).name, test_indices=idx, images=imgs, labels=labels,
                reference_predictions=preds,
                layers=[{f: (getattr(L, f).to(torch.int8) if f == "w" else getattr(L, f)) for f in FIELDS} for L in layers])
    # the kernel is stored as int8 (Layer casts it back to long); an export of the full test set stays small
    torch.save(blob, out)
    print(f"{arch}: {len(layers)} layers, theta {[L.theta for L in layers]}, "
          f"max|b| {[int(L.bias.abs().max()) for L in layers]}, {n} images -> {out}; reference predictions {preds}")


def load_layers(path):
    """(layers, images [N, 3, H, W] LongTensor, labels, k, meta) from an export file."""
    from deploy.layers import Layer
    blob = torch.load(path, map_location="cpu", weights_only=False)
    layers = [Layer(**d) for d in blob["layers"]]
    meta = {key: blob[key] for key in ("arch", "checkpoint", "test_indices", "reference_predictions")}
    return layers, blob["images"].long(), blob["labels"], int(blob["k"]), meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--completion-T", type=int, default=None,
                    help="normalize the hidden layers for completion at this horizon (needed on VGG-16, where the "
                         "deep layers' whole-window states leave int16); the exported network serves both schedules")
    ap.add_argument("--cal-n", type=int, default=250, help="calibration images from cal1000 for the normalization")
    ap.add_argument("--ref-n", type=int, default=100, help="images with reference predictions stored (a check of the export)")
    a = ap.parse_args()
    export(a.checkpoint, a.out, a.n, a.offset, a.completion_T, a.cal_n, a.ref_n)
