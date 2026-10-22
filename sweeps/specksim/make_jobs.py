"""The Specksim campaign on the cluster's CPU nodes: VGG-16 and VGG-9, the median-validation seed per L, the full test
set under the three schedules at T = L, as shards of validate.py vgg (--offset/--n, --skip-existing).

  python sweeps/specksim/make_jobs.py            writes sweeps/specksim/jobs/{exports.sh, j*.sh, shards.txt}
  sbatch sweeps/specksim/jobs/exports.sh         one array task per checkpoint (10): the full-test-set exports
  bash sweeps/specksim/jobs/submit_shards.sh      the shard jobs (each runs 8 shards at a time on one 8-CPU node)

Shard sizes come from the per-image seconds measured on a cpu node (SECONDS below), aiming at about 90 minutes per
shard; a job holds 8 shards side by side (OMP_NUM_THREADS=1, Specksim is one process per shard). The account's QoS allows
100 CPUs at a time, so 12 jobs run concurrently; submit_shards.sh keeps the queue at that depth.
"""
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
JOBS = HERE / "jobs"
SEEDS = {"vgg16": {2: 44, 4: 42, 8: 44, 16: 42, 32: 44}, "vgg9fc": {2: 42, 4: 44, 8: 43, 16: 44, 32: 43}}
LS = (2, 4, 8, 16, 32)
SCHEDULES = ("step", "completion", "native")
N_TEST = 10000
TARGET_S = 90 * 60
# per-image seconds on a cpu node (one process, one thread), measured 22 October; None = to be measured
SECONDS = {("vgg16", 2): {"step": None, "completion": None, "native": None},
           ("vgg16", 32): {"step": None, "completion": None, "native": None},
           ("vgg9fc", 8): {"step": None, "completion": None, "native": None},
           ("vgg9fc", 32): {"step": None, "completion": None, "native": None}}
TP = "/shared/b00090279/conda/envs/qcfs-speck/bin/python"
SP = "/home/b00090279/specksim-venv/bin/python"
ROOT = "/shared/b00090279/qcfs-speck"
HEADER = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=cpu
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output=logs/slurm/%x-%j.out
set -u
cd {root}
export CIFAR10_ROOT={root}/data/cifar10 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/validate/campaign/sim logs/slurm
"""


def seconds(arch, L, schedule):
    """Per-image seconds, interpolated geometrically in L between the measured anchors of the architecture."""
    pts = sorted((l, v[schedule]) for (a, l), v in SECONDS.items() if a == arch and v[schedule] is not None)
    if not pts:
        raise SystemExit(f"no timing for {arch} {schedule}: fill SECONDS")
    if L <= pts[0][0]:
        return pts[0][1]
    if L >= pts[-1][0]:
        return pts[-1][1]
    for (l0, s0), (l1, s1) in zip(pts, pts[1:]):
        if l0 <= L <= l1:
            f = (math.log(L) - math.log(l0)) / (math.log(l1) - math.log(l0))
            return s0 * (s1 / s0) ** f


def write_exports():
    JOBS.mkdir(exist_ok=True)
    exp = HEADER.format(name="specksim-export", cpus=8, mem="14G", time="06:00:00", root=ROOT) + "#SBATCH --array=0-9\n"
    exp = exp.replace("OMP_NUM_THREADS=1 MKL_NUM_THREADS=1", "OMP_NUM_THREADS=8 MKL_NUM_THREADS=8")
    exp += "CK=(" + " ".join(f"{a}:{L}:{SEEDS[a][L]}" for a in ("vgg16", "vgg9fc") for L in LS) + ")\n"
    exp += 'IFS=: read arch L seed <<< "${CK[$SLURM_ARRAY_TASK_ID]}"\n'
    exp += ('out=results/validate/campaign/test_${arch}_L${L}_s${seed}.pt\n[ -f "$out" ] && { echo "exists: $out"; exit 0; }\n'
            f'{TP} Speck/run/export_layers.py results/stage2/${{arch}}_speck_if_L${{L}}_k5_s${{seed}}_qat_bnref.pth "$out" '
            '--n 10000 --completion-T "$L" && echo "[done] $out"\n')
    (JOBS / "exports.sh").write_text(exp)


def main():
    write_exports()
    shards, total_cpu_s = [], 0.0
    for arch in ("vgg16", "vgg9fc"):
        for L in LS:
            exp_file = f"results/validate/campaign/test_{arch}_L{L}_s{SEEDS[arch][L]}.pt"
            for schedule in SCHEDULES:
                s = seconds(arch, L, schedule)
                size = max(10, min(1000, int(TARGET_S / s) // 10 * 10))
                for start in range(0, N_TEST, size):
                    n = min(size, N_TEST - start)
                    shards.append((arch, L, schedule, exp_file, start, n, s * n))
                    total_cpu_s += s * n
    (JOBS / "shards.txt").write_text("\n".join(f"{a} {L} {sc} {e} {st} {n} {int(t)}" for a, L, sc, e, st, n, t in shards) + "\n")
    # jobs of 8 shards, the longest first so that the tail is short
    shards.sort(key=lambda r: -r[6])
    per_job = 8
    jobs = [shards[i:i + per_job] for i in range(0, len(shards), per_job)]
    for j, group in enumerate(jobs):
        longest = max(r[6] for r in group)
        hours = min(48, max(1, math.ceil(1.6 * longest / 3600 + 0.5)))
        body = HEADER.format(name=f"specksim-{j:03d}", cpus=8, mem="14G", time=f"{hours:02d}:00:00", root=ROOT)
        body += "run() { " + SP + ' Speck/run/validate.py vgg "$1" --T "$2" --n "$4" --offset "$3" --schedules "$5" --out-dir results/validate/campaign/sim --skip-existing > "logs/specksim/$6.log" 2>&1; echo "exit $? $6"; }\nexport -f run; mkdir -p logs/specksim\n'
        body += "printf '%s\\n' " + " ".join(f'"{e} {L} {st} {n} {sc} {a}_L{L}_{sc}_{st}-{st+n}"' for a, L, sc, e, st, n, t in group)
        body += ' | xargs -P 8 -L 1 bash -c \'run $0 $1 $2 $3 $4 $5\'\n'
        (JOBS / f"j{j:03d}.sh").write_text(body)
    sub = "#!/bin/bash\n# submits the shard jobs, keeping at most $MAXQ (default 12) of them queued or running\ncd " + ROOT + "\nMAXQ=${MAXQ:-12}\nfor f in sweeps/specksim/jobs/j*.sh; do\n  while [ $(squeue -u $USER -h -n $(basename ${f%.sh}) | wc -l) -gt 0 ] || [ $(squeue -u $USER -h -o %j | grep -c '^specksim-[0-9]') -ge $MAXQ ]; do sleep 60; done\n  sbatch \"$f\" | tee -a logs/specksim_submitted.txt\ndone\n"
    (JOBS / "submit_shards.sh").write_text(sub)
    print(f"{len(shards)} shards in {len(jobs)} jobs of {per_job}; {total_cpu_s/3600:.0f} CPU-hours; at 96 concurrent processes about {total_cpu_s/3600/96:.1f} h wall")


if __name__ == "__main__":
    import sys
    write_exports() if "exports" in sys.argv[1:] else main()
