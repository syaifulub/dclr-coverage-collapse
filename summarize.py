import json, sys, numpy as np, collections
rows=[]
for f in sys.argv[1:]:
    for l in open(f):
        try: rows.append(json.loads(l))
        except: pass
D=collections.defaultdict(dict)
for r in rows: D[r["dataset"]].setdefault(r["method"],[]).append(r)
for ds,M in D.items():
    print("==",ds, "splits", max(len(v) for v in M.values()))
    for m,v in M.items():
        f=np.array([x["f1"] for x in v])*100
        extra=""
        if "coverage" in v[0]:
            extra=f" cov={np.mean([x['coverage'] for x in v]):.1f} ov={np.nanmean([x['overlap'] for x in v]):.3f} P={np.mean([x['n_params'] for x in v]):.0f}"
        print(f"  {m:13s} {f.mean():6.2f} ± {f.std(ddof=1) if len(f)>1 else 0:5.2f}  t={np.mean([x['time'] for x in v]):5.1f}{extra}")
