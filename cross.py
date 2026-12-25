import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
pd.set_option("display.width", 280); pd.set_option("display.max_colwidth", 75); pd.set_option("display.max_rows", 400)
U = pd.read_pickle("out/table_US.pkl"); K = pd.read_pickle("out/table_KR.pkl")
def robust(df, mind): return df[(df.days_p1>=mind)&(df.days_p2>=mind)&(df.days_p3>=mind)]
u = robust(U, 80); k = robust(K, 50)
cols = ["key","h","label","days_all","n_all","dwr_all","base_dwr_all","edge_all","min_edge","dmean_all","lift","dt_all","pf_all","edge_p1","edge_p2","edge_p3"]
j = u[cols].merge(k[cols], on=["key","h","label"], suffixes=("_us","_kr"))
print("joint robust-eligible combo-horizons:", len(j))
for h in sorted(j.h.unique()):
    jh = j[j.h==h]
    print(f"h={h}: n={len(jh)} corr(edge_all US,KR)={jh.edge_all_us.corr(jh.edge_all_kr):.3f}  corr(lift)={jh.lift_us.corr(jh.lift_kr):.3f}")
    # of top decile by US edge, what share has positive KR edge
    top = jh[jh.edge_all_us >= jh.edge_all_us.quantile(0.9)]
    print(f"     top-decile US edge {top.edge_all_us.mean()*100:.1f}%p -> KR edge {top.edge_all_kr.mean()*100:.1f}%p (share>0 {np.mean(top.edge_all_kr>0):.2f}); all-combo KR mean edge {jh.edge_all_kr.mean()*100:.1f}%p")
j["score"] = j[["min_edge_us","min_edge_kr"]].min(axis=1)
j["has_mkt"] = j.key.str.contains("mkt")
show = ["h","label","days_all_us","dwr_all_us","edge_all_us","min_edge_us","dt_all_us","days_all_kr","dwr_all_kr","edge_all_kr","min_edge_kr","dt_all_kr"]
print("\n=== BOTH MARKETS, all 6 sub-periods positive, ranked by worst sub-period edge (any conditions)")
print(j.sort_values("score", ascending=False).head(40)[show].round(3).to_string())
print("\n=== BOTH MARKETS, no market-regime condition (stock-level only)")
print(j[~j.has_mkt].sort_values("score", ascending=False).head(40)[show].round(3).to_string())
j.to_pickle("out/cross.pkl")
for name, df, mind in (("US", U, 80), ("KR", K, 50)):
    r = robust(df, mind); r = r[~r.key.str.contains("mkt") & (r.dt_all>3) & (r.lift>0)]
    print(f"\n=== {name} stock-level only (no market regime), ranked by worst-period edge")
    print(r.sort_values("min_edge", ascending=False).head(30)[["h","label","days_all","n_all","dwr_all","base_dwr_all","edge_p1","edge_p2","edge_p3","dmean_all","dt_all","pf_all"]].round(3).to_string())
