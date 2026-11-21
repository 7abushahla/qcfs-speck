"""Exit 0 if images START..END-1 of a native-counts cell are covered by shard files: native_chunk_done.py DIR ARCH L SEED START END"""
import re, sys, pathlib
d, arch, L, seed, a, b = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
pat = re.compile(rf"sim_test_{arch}_L{L}_s{seed}_native_T{L}_(\d+)-(\d+)\.json$")
cov = set()
for f in d.iterdir():
    m = pat.search(f.name)
    if m:
        cov.update(range(int(m.group(1)), int(m.group(2))))
sys.exit(0 if set(range(a, b)) <= cov else 1)
