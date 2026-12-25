import numpy as np, pandas as pd, pickle, warnings
warnings.filterwarnings("ignore")
from analyze import *
pd.set_option("display.width", 280); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 400)
T = {}
for m in ["US","KR"]:
    res, df = table(m)
    BD = res["base_d"].astype(float); Bdays = res["base_days"].astype(float)
    hmap = {h:i for i,h in enumerate(res["horizons"])}
    for s in range(3):
        base = df.h.map(lambda h: BD[hmap[h], s, 3] / Bdays[s])
        df[f"edge_p{s+1}"] = df[f"dwr_p{s+1}"] - base
    df["min_edge"] = df[["edge_p1","edge_p2","edge_p3"]].min(axis=1)
    df["lift"] = df.dmean_all - df.base_dmean_all
    T[m] = (res, df)
    df.to_pickle(f"out/table_{m}.pkl")
if __name__ == "__main__":
    for m in ["US","KR"]:
        res, df = T[m]
        print(f"\n######## {m} single conditions (edge = dWR - base, in %p; all periods) ")
        s = df[df.k==1]
        piv = s.pivot(index="label", columns="h", values="edge_all")*100
        piv["min_edge_h5"] = s[s.h==5].set_index("label").min_edge*100
        piv["days"] = s[s.h==5].set_index("label").days_all
        print(piv.sort_values(5, ascending=False).round(1).to_string())
        mind = 80 if m=="US" else 50
        ok = df[(df.days_p1>=mind)&(df.days_p2>=mind)&(df.days_p3>=mind)&(df.dt_all>3)&(df.lift>0)]
        print(f"\n######## {m} robust: all 3 periods >= {mind} days; rank by worst-period edge. candidates={len(ok)}")
        for h in res["horizons"]:
            oh = ok[ok.h==h]
            print(f"h={h}: n={len(oh)}, share with min_edge>0: {np.mean(oh.min_edge>0):.2f}, >5%p: {np.mean(oh.min_edge>0.05):.3f}, >10%p: {np.mean(oh.min_edge>0.10):.4f}")
        cols = ["h","label","days_all","n_all","dwr_all","base_dwr_all","edge_p1","edge_p2","edge_p3","dmean_all","dt_all","pf_all","wr_all"]
        print(ok.sort_values("min_edge", ascending=False).head(60)[cols].round(3).to_string())
