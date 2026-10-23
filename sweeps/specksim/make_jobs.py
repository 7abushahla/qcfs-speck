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
import re

HERE = pathlib.Path(__file__).resolve().parent
JOBS = HERE / "jobs"
SEEDS = {"vgg16": {2: 44, 4: 42, 8: 44, 16: 42, 32: 44}, "vgg9fc": {2: 42, 4: 44, 8: 43, 16: 44, 32: 43}}   # median validation
# SPECKSIM_SEEDS="all": every stage-2 seed (42, 43, 44), for mean and standard deviation like the other tables
ALL_SEEDS = __import__("os").environ.get("SPECKSIM_SEEDS") == "all"
FAST = bool(__import__("os").environ.get("SPECKSIM_FAST"))   # validate_pool.py --fast (post-hoc check, full re-run on a mismatch)


def _seed(exp_file):
    return int(re.search(r"_s(\d+)\.pt$", exp_file).group(1))


def seeds_of(arch, L):
    return [42, 43, 44] if ALL_SEEDS else [SEEDS[arch][L]]
LS = (2, 4, 8, 16, 32)
SCHEDULES = ("step", "completion", "native")
N_TEST = 10000
TARGET_S = 90 * 60
# per-image seconds on a cpu node (one process, one thread), measured 22 October; None = to be measured
SECONDS = {("vgg16", 2): {"step": 44, "completion": 43, "native": 121},      # hpc node (AMD EPYC 7R13), one process per core
           ("vgg16", 32): {"step": 198, "completion": 165, "native": 298},
           ("vgg9fc", 8): {"step": 4.8, "completion": 5.0, "native": 7.7},
           ("vgg9fc", 32): {"step": 22, "completion": 23, "native": 32}}       # VGG-9 at L = 32 from the small cpu node (upper bound)
# one exclusive hpc node per job (96 cores, 369 GB; Slurm does not account memory here, so exclusivity is the only guard):
# VGG-16 peaks at 15.2 GB per process (completion, L = 32), 22 per node; VGG-9 under 2 GB, 90 per node. The account's
# limit is about 30 jobs in the queue, so the submitter keeps 27 in flight.
PER_JOB = {"vgg16": 45, "vgg9fc": 90}      # 60 VGG-16 processes per node lost about 9 of 60 shards to the memory limit; 45 holds
ONLY_MISSING = bool(__import__("os").environ.get("SPECKSIM_ONLY_MISSING"))   # shards whose result file exists are left out
SMALL = bool(__import__("os").environ.get("SPECKSIM_SMALL"))   # the cpu partition (8 vCPUs, 15.5 GB): 2 VGG-16 or 7 VGG-9 processes
if SMALL:
    PER_JOB = {"vgg16": 2, "vgg9fc": 7}
POOL = bool(__import__("os").environ.get("SPECKSIM_POOL"))   # cpu partition, validate_pool.py: one build, forked workers
WORKERS = {"vgg16": 6, "vgg9fc": 8}       # per 8-vCPU, 15.5 GB node: VGG-16 shares its 3.8 GB build, under 1 GB per worker
ROUNDS = 6 if FAST else 2                 # shards per job = workers * rounds (the fast driver: about 2 h per job)
JOB_PREFIX = ("f" if FAST else "p") if POOL else ("k" if SMALL else "j")
JOB_OFFSET = int(__import__("os").environ.get("SPECKSIM_JOB_OFFSET", 0))   # first job number, to add jobs beside a running set
PARTITION = "cpu" if (SMALL or POOL) else "hpc"
MAXQ = int(__import__("os").environ.get("SPECKSIM_MAXQ", 8))   # the hpc pool gave 8 nodes on 22 October
# cells run elsewhere (the 4090 machine took VGG-9 at L = 2, 4, 8): SPECKSIM_EXCLUDE="vgg9fc:2,vgg9fc:4,vgg9fc:8"
EXCLUDE = {tuple(x.split(":")) for x in __import__("os").environ.get("SPECKSIM_EXCLUDE", "").split(",") if x}
TP = "/shared/b00090279/conda/envs/qcfs-speck/bin/python"
SP = "/home/b00090279/specksim-venv/bin/python"
ROOT = "/shared/b00090279/qcfs-speck"
HEADER = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition={partition}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --no-requeue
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
    exp = HEADER.format(name="specksim-export", partition="cpu", cpus=8, mem="14G", time="06:00:00", root=ROOT)
    exp = exp.replace("#SBATCH --no-requeue\n", "#SBATCH --no-requeue\n#SBATCH --array=0-9\n")   # directives before the first command
    exp = exp.replace("OMP_NUM_THREADS=1 MKL_NUM_THREADS=1", "OMP_NUM_THREADS=8 MKL_NUM_THREADS=8")
    cks = [f"{a}:{L}:{sd}" for a in ("vgg16", "vgg9fc") for L in LS for sd in seeds_of(a, L)]
    exp = exp.replace("#SBATCH --array=0-9", f"#SBATCH --array=0-{len(cks) - 1}")
    exp += "CK=(" + " ".join(cks) + ")\n"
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
            if (arch, str(L)) in EXCLUDE:
                continue
            for seed in seeds_of(arch, L):
                exp_file = f"results/validate/campaign/test_{arch}_L{L}_s{seed}.pt"
                for schedule in SCHEDULES:
                    s = seconds(arch, L, schedule)          # the boundaries of the full driver's shards, so finished files are kept
                    size = max(10, min(1000, int(TARGET_S / s) // 10 * 10))
                    for start in range(0, N_TEST, size):
                        n = min(size, N_TEST - start)
                        done = pathlib.Path(ROOT, "results/validate/campaign/sim", f"sim_test_{arch}_L{L}_s{seed}_{schedule}_T{L}_{start}-{start+n}.json")
                        if ONLY_MISSING and done.exists():
                            continue
                        shards.append((arch, L, schedule, exp_file, start, n, s * n))
                        total_cpu_s += s * n
    (JOBS / "shards.txt").write_text("\n".join(f"{a} {L} {sc} {e} {st} {n} {int(t)}" for a, L, sc, e, st, n, t in shards) + "\n")
    # jobs of PER_JOB shards of one architecture on one hpc node, the longest shards first so that the tail is short
    jobs = []
    if POOL:
        # one export and one schedule per job, so that the workers share one build
        cells = sorted({(r[0], r[1], r[2], r[3]) for r in shards})      # one export (network, L, seed) and schedule per job
        for arch, L, sc, e in cells:
            mine = sorted((r for r in shards if (r[0], r[1], r[2], r[3]) == (arch, L, sc, e)), key=lambda r: r[4])
            per = WORKERS[arch] * ROUNDS
            jobs += [mine[i:i + per] for i in range(0, len(mine), per)]
    else:
        for arch in ("vgg16", "vgg9fc"):
            mine = sorted((r for r in shards if r[0] == arch), key=lambda r: -r[6])
            per = PER_JOB[arch]
            jobs += [mine[i:i + per] for i in range(0, len(mine), per)]
    for j, group in enumerate(jobs):
        if POOL:
            arch, L, sc, e = group[0][0], group[0][1], group[0][2], group[0][3]
            w = WORKERS[arch]
            longest = sum(r[6] for r in group) / w
            hours = min(48, max(2, math.ceil(1.6 * longest / 3600 + 0.5)))
            j += JOB_OFFSET
            body = HEADER.format(name=f"specksim-{j:03d}", partition="cpu", cpus=8, mem="0", time=f"{hours:02d}:00:00", root=ROOT)
            body = body.replace("#SBATCH --no-requeue\n", "#SBATCH --no-requeue\n#SBATCH --exclusive\n")
            body += "# shards: " + " ".join(f'"{e} {L} {st} {n} {sc} sim_test_{a}_L{L}_s{_seed(e)}_{sc}_T{L}_{st}-{st+n}"' for a, L, sc, e, st, n, t in group) + "\n"
            body += "mkdir -p logs/specksim\n"
            body += (SP + f" Speck/run/validate_pool.py {e} --T {L} --schedule {sc} --workers {w} --out-dir results/validate/campaign/sim --shards "
                     + " ".join(f"{st}:{n}" for a, L, sc, e, st, n, t in group) + (" --fast" if FAST else "") + f" > logs/specksim/{JOB_PREFIX}{j:03d}.log 2>&1; echo \"exit $? {JOB_PREFIX}{j:03d}\"\n")
            (JOBS / f"{JOB_PREFIX}{j:03d}.sh").write_text(body)
            continue
        arch = group[0][0]
        per = PER_JOB[arch]
        longest = max(r[6] for r in group)
        hours = min(48, max(1, math.ceil(1.6 * longest / 3600 + 0.5)))
        body = HEADER.format(name=f"specksim-{j:03d}", partition=PARTITION, cpus=(per if not SMALL else (8 if arch == "vgg16" else 7)), mem="0", time=f"{hours:02d}:00:00", root=ROOT)
        body = body.replace("#SBATCH --no-requeue\n", "#SBATCH --no-requeue\n#SBATCH --exclusive\n")
        body += "run() { " + SP + ' Speck/run/validate.py vgg "$1" --T "$2" --n "$4" --offset "$3" --schedules "$5" --out-dir results/validate/campaign/sim --skip-existing > "logs/specksim/$6.log" 2>&1; echo "exit $? $6"; }\nexport -f run; mkdir -p logs/specksim\n'
        body += "printf '%s\\n' " + " ".join(f'"{e} {L} {st} {n} {sc} sim_test_{a}_L{L}_s{_seed(e)}_{sc}_T{L}_{st}-{st+n}"' for a, L, sc, e, st, n, t in group)
        body += f' | xargs -P {per} -L 1 bash -c \'run $0 $1 $2 $3 $4 $5\'\n'
        (JOBS / f"{JOB_PREFIX}{j:03d}.sh").write_text(body)
    sub = """#!/bin/bash
# Keeps the shard jobs flowing until every shard of every job file has its result: a pass submits each job whose shards
# are not all done and whose name is not in the queue (a job the cloud never ran, NODE_FAIL at zero seconds, comes back
# on the next pass); at most $MAXQ jobs queued or running. Run on a login node (the compute nodes have no sbatch).
cd """ + ROOT + """
MAXQ=${MAXQ:-""" + str(MAXQ) + """}
SIM=results/validate/campaign/sim
job_done() { for sh in $(grep -oE '"results/validate/campaign/test_[^ ]+ [0-9]+ [0-9]+ [0-9]+ [a-z]+ [^"]+"' "$1" | tr -d '"' | awk '{print $6}'); do [ -f "$SIM/$sh.json" ] || return 1; done; return 0; }
while :; do
  left=0
  for f in sweeps/specksim/jobs/""" + JOB_PREFIX + """*.sh; do
    name=$(basename ${f%.sh}); job_done "$f" && continue; left=$((left+1))
    [ $(squeue -u $USER -h -n specksim-$name | wc -l) -gt 0 ] && continue
    while [ $(squeue -u $USER -h | wc -l) -ge $MAXQ ]; do sleep 60; done      # every job of the account counts (30-job limit)
    sbatch --job-name=specksim-$name "$f" | tee -a logs/specksim_submitted.txt
  done
  [ $left -eq 0 ] && { echo "all shards done $(date)"; break; }
  sleep 300
done
"""
    (JOBS / ("submit_pool.sh" if POOL else ("submit_small.sh" if SMALL else "submit_shards.sh"))).write_text(sub)
    by = {}
    for a, L, sc, e, st, n, t in shards:
        by[a] = by.get(a, 0) + t
    print(f"{len(shards)} shards in {len(jobs)} {'pool' if POOL else ('cpu-node' if SMALL else 'exclusive-node')} jobs; {total_cpu_s/3600:.0f} CPU-hours "
          f"({', '.join(f'{a} {v/3600:.0f}' for a, v in by.items())}); at {MAXQ} nodes about {total_cpu_s/3600/(MAXQ*(WORKERS['vgg16'] if POOL else PER_JOB['vgg16'])):.0f} h wall")


if __name__ == "__main__":
    import sys
    write_exports() if "exports" in sys.argv[1:] else main()
