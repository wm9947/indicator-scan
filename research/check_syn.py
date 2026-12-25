import pickle, numpy as np, pandas as pd
from scan import *
res = pickle.load(open("out/scan_SYN.pkl","rb"))
P = prepare("SYN", synthetic_panel())
names=res["names"]; nC=len(res["combos"]); S=res["stats"].reshape(nC,6,3,5); D=res["dstats"]; days=res["days"]
rng=np.random.default_rng(3); tri=np.flatnonzero((res["combos"][:,2]>=0)&(S[:,3,:,0].sum(1)>200))
allok=np.ones(P["elig"].shape,bool)
for h in HORIZONS: allok&=np.isfinite(P["fwd"][h])
for c in list(rng.choice(tri,4))+[5, 200]:
    i,j,k=res["combos"][c]
    m=P["elig"]&P["conds"][names[i]]
    if j>=0: m&=P["conds"][names[j]]
    if k>=0: m&=P["conds"][names[k]]
    r=P["fwd"][5]; mm=m&np.isfinite(r)
    mv=m&allok; cnt=mv.sum(1); d=cnt>0
    dm=np.where(mv,np.nan_to_num(P["fwd"][5]),0).sum(1)[d]/cnt[d]; dw=(mv&(P["fwd"][5]>0)).sum(1)[d]/cnt[d]
    print(res["combos"][c], "trade n/win brute", mm.sum(), (mm&(r>0)).sum(), "scan", S[c,3,:,0].sum(), S[c,3,:,1].sum(),
          "| days brute", d.sum(), "scan", days[c].sum(), "| dsum %.4f/%.4f dpos %d/%d dwin %.3f/%.3f"%(dm.sum(), D[c,3,:,0].sum(), (dm>0).sum(), D[c,3,:,2].sum(), dw.sum(), D[c,3,:,3].sum()))
