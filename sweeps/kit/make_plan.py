"""The kit campaign's shard list (one line per chip_run invocation), for sweeps/kit/run_plan.sh.

Protocols (VGG-9, the median-validation seed per L, exports test_vgg9fc_L{L}_s{seed}.pt over the full test set):
  A  full test set for per-step, completion and event-triggered at every L
  B  1,000 images for per-step and completion at every L; full set for event-triggered at every L
  C  as B, but the full set for event-triggered at L = 8 and 32 only, plus the full set for per-step at L = 8
Shards of 100 images; per-step and completion pipelined with the configuration reset; event-triggered barrier-free.
  D  the paper's Speck column (decided 27 October): three seeds, the first N test images of each (N = 2,000, the
     footnote convention of tab:exec), L in {1, 2, 4, 8, 16, 32}, the three schedules at T = L; L-major so whole
     rows complete first. Exports test_vgg9fc_L{L}_s{seed}.pt from the export dir (EXPORT_DIR, default
     results/validate/campaign; a rerun of stage 2 exports into a new folder and sets it).
Usage: python sweeps/kit/make_plan.py C > sweeps/kit/plan_C.txt
       EXPORT_DIR=results/validate/campaign-N100 python sweeps/kit/make_plan.py D > sweeps/kit/plan_D.txt
"""
import os
import sys

SEEDS = {2: 42, 4: 44, 8: 43, 16: 44, 32: 43}          # median best_val_acc of the three stage-2 seeds (22 October)
LS = (2, 4, 8, 16, 32)
N_TEST, SHARD = 10000, 100
SEEDS_D, LS_D, N_D = (42, 43, 44), (1, 2, 4, 8, 16, 32), 2000
EXPORT_DIR = os.environ.get("EXPORT_DIR", "results/validate/campaign")


def lines_D(n_images=N_D, seeds=SEEDS_D, Ls=LS_D):
    out = []
    for L in Ls:
        for schedule, extra in (("step", "--pipeline"), ("completion", "--pipeline"), ("native", "--free")):
            for seed in seeds:
                exp = f"{EXPORT_DIR}/test_vgg9fc_L{L}_s{seed}.pt"
                for start in range(0, n_images, SHARD):
                    out.append(f"{exp} {L} {schedule} {start} {min(SHARD, n_images - start)} {extra}")
    return out


def lines(protocol):
    out = []
    def add(L, schedule, n_images, extra):
        exp = f"results/validate/campaign/test_vgg9fc_L{L}_s{SEEDS[L]}.pt"
        for start in range(0, n_images, SHARD):
            out.append(f"{exp} {L} {schedule} {start} {min(SHARD, n_images - start)} {extra}")
    full = {s: {L: N_TEST for L in LS} for s in ("step", "completion", "native")}
    k1000 = {s: {L: 1000 for L in LS} for s in ("step", "completion", "native")}
    if protocol == "A":
        plan = full
    elif protocol == "B":
        plan = {"step": k1000["step"], "completion": k1000["completion"], "native": full["native"]}
    elif protocol == "C":
        plan = {"step": {**k1000["step"], 8: N_TEST}, "completion": k1000["completion"],
                "native": {**k1000["native"], 8: N_TEST, 32: N_TEST}}
    else:
        raise SystemExit("protocol A, B or C")
    # order: per-step first (the headline), then completion, then event-triggered; within a schedule by L
    for schedule, extra in (("step", "--pipeline"), ("completion", "--pipeline"), ("native", "--free")):
        for L in LS:
            add(L, schedule, plan[schedule][L], extra)
    return out


if __name__ == "__main__":
    proto = sys.argv[1] if len(sys.argv) > 1 else "C"
    ls = lines_D() if proto == "D" else lines(proto)
    sys.stdout.write("\n".join(ls) + "\n")
    sys.stderr.write(f"{len(ls)} shards\n")
