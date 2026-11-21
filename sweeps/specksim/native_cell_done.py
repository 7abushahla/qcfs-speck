"""Exit 0 if every test image of a native-counts cell is covered by shard files: native_cell_done.py DIR ARCH L SEED N"""
import re, sys, pathlib
d, arch, L, seed, n = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
pat = re.compile(rf"sim_test_{arch}_L{L}_s{seed}_native_T{L}_(\d+)-(\d+)\.json$")
cov = set()
for f in d.iterdir():
    m = pat.search(f.name)
    if m:
        cov.update(range(int(m.group(1)), int(m.group(2))))
sys.exit(0 if set(range(n)) <= cov else 1)
