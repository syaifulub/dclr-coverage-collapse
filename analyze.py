import json, numpy as np, collections
from scipy import stats
def load(*fs):
    R=[]
    for f in fs:
        for l in open(f):
            try: R.append(json.loads(l))
            except: pass
    return R
R=load('results_real.jsonl','results_synth.jsonl')
D=collections.defaultdict(lambda: collections.defaultdict(dict))
for r in R: D[r["dataset"]][r["method"]][r["split"]]=r
def vec(ds,m,key="f1"):
    d=D[ds][m]; return np.array([d[s][key] for s in sorted(d)])
def crt(a,b,ratio=0.3/0.7):
    """Nadeau-Bengio corrected resampled t-test, two-sided."""
    d=a-b; J=len(d); v=d.var(ddof=1)
    if v==0: return 0.0,1.0
    t=d.mean()/np.sqrt((1/J+ratio)*v); p=2*stats.t.sf(abs(t),J-1); return t,p
if __name__=="__main__":
    real=["Iris","Wine","Digits","Digits-MV"]
    pairs=[("DCLR","Indep-LR"),("DCLR","Random-CLR"),("DCLR-J","DCLR"),("DCLR-J","Shared-MVK"),("DCLR-J","AvgMKL-SVC"),("Shared-MVK","AvgMKL-SVC"),("DCLR-B","DCLR")]
    for ds in real+["S3-delta1.5","S3-delta2.0","S3-delta3.0","S2-rho1","S2-rho4","S2-rho16"]:
        out=[]
        for a,b in pairs:
            if a in D[ds] and b in D[ds]:
                x,y=vec(ds,a),vec(ds,b); t,p=crt(x,y); w=(x>y+1e-12).sum(); l=(x<y-1e-12).sum()
                out.append(f"{a}-{b}: {100*(x-y).mean():+.2f} p={p:.3g} W/L={w}/{l}")
        print(ds,"|"," ; ".join(out))
    # Friedman over settings
    sets=real+[f"S1-q{q}" for q in (4,8,12,16,20)]+["S3-delta1.5","S3-delta2.0","S3-delta3.0"]
    meths=["Shared-MVK","Indep-LR","Random-CLR","DCLR","DCLR-J"]
    M=np.array([[vec(s,m).mean() for m in meths] for s in sets])
    ranks=np.array([stats.rankdata(-row) for row in M])
    print("avg ranks",dict(zip(meths,ranks.mean(0).round(2))))
    print("friedman",stats.friedmanchisquare(*M.T))
    # relative param ratio
    for s in sets:
        print(s, "P ratio DCLR/Shared", round(vec(s,"DCLR","n_params").mean()/vec(s,"Shared-MVK","n_params").mean(),3))
