"""Coverage of every Specksim cell: images in finished result files plus images in the shards of the queued hpc jobs.
A cell is covered when the union is 0..9999 (event-triggered VGG-16 at L = 16 and 32: 0..1999)."""
import os, re, glob, collections
os.chdir("/shared/b00090279/qcfs-speck")
SIM = "results/validate/campaign/sim"
done, planned = collections.defaultdict(set), collections.defaultdict(set)
for f in glob.glob(f"{SIM}/sim_test_*.json"):
    m = re.search(r"sim_test_(\w+?)_L(\d+)_s(\d+)_(\w+?)_T\d+(?:_(\d+)-(\d+))?\.json$", f)
    if not m:
        continue
    a, L, s, sch, o, e = m.groups()
    rng = range(int(o), int(e)) if o else range(10000)
    done[(a, int(L), int(s), sch)].update(rng)
for f in ["sweeps/specksim/jobs/hpc1.sh"] + sorted(glob.glob("sweeps/specksim/jobs/hpcA*.sh")):
    for line in open(f):
        m = re.search(r"validate_pool.py \S+test_(\w+?)_L(\d+)_s(\d+)\.pt --T \d+ --schedule (\w+) .*--shards ([0-9: ]+) --fast", line)
        if m:
            a, L, s, sch, sh = m.groups()
            for x in sh.split():
                o, n = map(int, x.split(":"))
                planned[(a, int(L), int(s), sch)].update(range(o, min(o + n, 10000)))
cells = sorted(set(done) | set(planned))
bad = 0
for k in cells:
    a, L, s, sch = k
    need = range(2000) if (a == "vgg16" and sch == "native" and L >= 16) else range(10000)
    d, p = done[k] & set(need), planned[k] & set(need)
    miss = set(need) - d - p
    if a == "vgg16" or miss:
        status = "COMPLETE" if not (set(need) - d) else ("covered" if not miss else f"MISSING {len(miss)}")
        if miss: bad += 1
        print(f"{a:7s} L{L:<3d} s{s} {sch:10s} need {len(need):5d} done {len(d):5d} queued {len(p - d):5d}  {status}")
print("cells with gaps:", bad)
