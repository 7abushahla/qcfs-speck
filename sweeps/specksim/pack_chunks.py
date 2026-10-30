"""Pack the remaining VGG-16 Specksim shards into N chunks of equal estimated work, one hpc6a node (90 workers) each.
Event-triggered cells at L = 16 and 32 keep only shards with offset < SUBSET (the first SUBSET test images).
Rates are wall seconds per image per worker, measured on hpc6a (timer x 1.3 for the per-image reference work).
Writes sweeps/specksim/jobs/hpcA{i:02d}.sh (pools side by side) and prints the plan; --write also writes the files."""
import os, re, sys, glob, collections
os.chdir("/shared/b00090279/qcfs-speck")
N, SUBSET, WORKERS = 15, 2000, 90
RATE = {("16", "completion"): 97, ("16", "step"): 97, ("16", "native"): 144,
        ("32", "completion"): 195, ("32", "step"): 205, ("32", "native"): 300}
SIM = "results/validate/campaign/sim"
JOBS = [f"f{i}" for i in list(range(120, 138)) + list(range(140, 179)) + list(range(179, 206)) + list(range(211, 361))]
units = []                                   # (cell key, job, export, T, schedule, [(offset, n)], work hours)
skipped = []
for j in JOBS:
    txt = open(f"sweeps/specksim/jobs/{j}.sh").read()
    m = re.search(r"validate_pool.py (\S+) --T (\d+) --schedule (\w+)", txt)
    exp, T, sch = m.groups()
    sh = []
    for e, t, o, n, s, out in re.findall(r'"(results/validate/campaign/test_\S+) (\d+) (\d+) (\d+) (\w+) (\S+)"', txt):
        o, n = int(o), int(n)
        if os.path.exists(f"{SIM}/{out}.json"):
            continue
        if sch == "native" and o >= SUBSET:
            continue
        sh.append((o, n))
    if not sh:
        if sch == "native":
            skipped.append(j)
        continue
    imgs = sum(n for _, n in sh)
    units.append(((exp, T, sch), j, exp, T, sch, sh, imgs * RATE[(T, sch)] / 3600))
total = sum(u[-1] for u in units)
target = total / N
bins, cur, cw, rem = [], [], 0.0, total     # contiguous filling keeps few cells per chunk; each chunk's target is
t = rem / N                                  # the work still unassigned over the chunks still open
for u in units:
    if cur and cw + u[-1] / 2 > t and len(bins) < N - 1:
        bins.append(cur); rem -= cw; cur, cw = [], 0.0
        t = rem / (N - len(bins))
    cur.append(u); cw += u[-1]
bins.append(cur)
print(f"total {total:.0f} worker-hours, {len(units)} job files, target {target:.0f} per chunk ({target / WORKERS:.1f} h on {WORKERS} workers)")
write = "--write" in sys.argv
for i, b in enumerate(bins):
    cells = collections.OrderedDict()
    for u in b:
        cells.setdefault(u[0], []).append(u)
    wh = {k: sum(u[-1] for u in v) for k, v in cells.items()}
    tot = sum(wh.values())
    w = {k: max(1, round(WORKERS * x / tot)) for k, x in wh.items()}
    while sum(w.values()) > WORKERS:
        k = max(w, key=lambda k: w[k]); w[k] -= 1
    while sum(w.values()) < WORKERS:
        k = max(wh, key=lambda k: wh[k] / w[k]); w[k] += 1
    name = f"hpcA{i:02d}"
    hours = max(wh[k] / w[k] for k in wh)
    print(f"{name}: {tot:5.0f} wh, slowest pool {hours:4.1f} h | " + "; ".join(
        f"L{k[1]} {k[0].split('_s')[1][:2]} {k[2]} {cells[k][0][1]}-{cells[k][-1][1]} {w[k]}w" for k in cells))
    if write:
        pools = []
        for k, us in cells.items():
            shards = " ".join(f"{o}:{n}" for u in us for o, n in u[5])
            tag = f"L{k[1]}s{k[0].split('_s')[1][:2]}{k[2][:4]}"
            pools.append(f"# {tag}: jobs {' '.join(u[1] for u in us)}, {sum(len(u[5]) for u in us)} shards, {w[k]} workers\n"
                         f"/home/b00090279/specksim-venv/bin/python Speck/run/validate_pool.py {k[0]} --T {k[1]} --schedule {k[2]} "
                         f"--workers {w[k]} --out-dir results/validate/campaign/sim --shards {shards} --fast > logs/specksim/{name}-{tag}.log 2>&1 &")
        open(f"sweeps/specksim/jobs/{name}.sh", "w").write(
            "#!/bin/bash\n# chunk of the hpcA array (pack_chunks.py); run by hpcA_array.sh\nset -u\ncd /shared/b00090279/qcfs-speck\n"
            "export CIFAR10_ROOT=/shared/b00090279/qcfs-speck/data/cifar10 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
            "mkdir -p results/validate/campaign/sim logs/specksim\n" + "\n".join(pools) + "\nwait\necho done " + name + "\n")
        for u in b:
            open(f"sweeps/specksim/claims/{u[1]}", "w").write(f"{name}\n")
if write:
    for j in skipped:
        open(f"sweeps/specksim/claims/{j}", "w").write("subset-skip (event-triggered beyond the first 2000 images)\n")
    print(f"wrote {len(bins)} chunks; {len(skipped)} event-triggered job files outside the subset marked subset-skip")
