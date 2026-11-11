import json,glob,re
P="repo/results/cost/bench/"; F="fast/results/cost/bench_fast/"
tags={1:"L1_s42",2:"L2_s42",4:"L4_s44",8:"L8_s43",16:"L16_s44",32:"L32_s43"}
def summ(f,p):
    d=json.load(open(f)); return d["passes"][p]["summary"]
def held(tag,s,T):
    fs=sorted(glob.glob(f"{P}bench_test_vgg9fc_{tag}_{s}_T{T}_img0_n*_held*.json"))
    gen=lambda f: (re.search(r"held(\d*)",f).group(1) or "1")
    g=max(gen(f) for f in fs); fs=[f for f in fs if gen(f)==g]
    S=[summ(f,"held") for f in fs]
    n=sum(x["chip_ms"]["n"] for x in S)
    w=lambda k: sum(x[k]["mean"]*x[k]["n"] for x in S)/n
    return w("chip_ms"), n, sum(x["runs_exact"] for x in S), [f.split("_")[-1][:-5] for f in fs], list(S[0].keys())
print("sched  T  barr | chip_ms | OLD e2e   host  /barr  exact | NEW e2e (sd)    host  /barr  exact anom fto | new/old")
for s in ("completion","step","native"):
    for T in (1,2,4,8,16,32):
        tag=tags[T]
        chip,n,ex,fl,keys=held(tag,s,T)
        o=summ(f"{P}bench_test_vgg9fc_{tag}_{s}_T{T}_img0_n100_free.json","free")
        nw=summ(f"{F}bench_test_vgg9fc_{tag}_{s}_T{T}_img0_n100_fast.json","free")
        b={"completion":9*(T+1),"step":18*T,"native":0}[s]
        oe=o["e2e_ms"]["mean"]; ne=nw["e2e_ms"]["mean"]; oh=oe-chip; nh=ne-chip
        pb=lambda h:(f"{h/b:5.1f}" if b else "    -")
        print(f"{s[:5]:5s} {T:2d} {b:4d} | {chip:7.1f} | {oe:7.1f} {oh:7.1f} {pb(oh)} {o.get('runs_exact')}/{o['runs']} | {ne:7.1f} ({nw['e2e_ms']['sd']:4.1f}) {nh:6.1f} {pb(nh)} {nw['runs_exact']}/{nw['runs']} {nw['stamp_anomalies']} {nw.get('fence_timeouts')} | {ne/oe:.3f}  held {fl} exact {ex}/{n}")
print(keys)
