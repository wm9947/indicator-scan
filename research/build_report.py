import json, numpy as np, pandas as pd, pickle, warnings
warnings.filterwarnings("ignore")
R = {"markets": {}}
MIND = {"US": 80, "KR": 50}
tabs = {m: pd.read_pickle(f"out/table_{m}.pkl") for m in ["US", "KR"]}
explorer = []
for m in ["US", "KR"]:
    df = tabs[m]; res = pickle.load(open(f"out/scan_{m}.pkl", "rb")); s2 = json.load(open(f"out/stage2_{m}.json"))
    mind = MIND[m]
    rob = df[(df.days_p1 >= mind) & (df.days_p2 >= mind) & (df.days_p3 >= mind)]
    M = dict(dates=res["dates"], n_tickers=int(res["n_tickers"]), n_cells=int(res["n_cells"]), n_combos=int(len(res["combos"])),
             n_variants=int(len(df)), n_robust_eligible=int(len(rob)), bounds=res["bounds"], cost=res["cost"], mind=mind,
             base_days=[int(x) for x in res["base_days"]])
    # 기준선
    M["baseline"] = [dict(h=int(h), dwr=float(g.base_dwr_all.iloc[0]), wr=float(g.base_wr_all.iloc[0]), dmean=float(g.base_dmean_all.iloc[0]))
                     for h, g in df.groupby("h")]
    # 과최적화: 학습 구간 상위 100 -> 검증 구간
    from analyze import eligible
    el = eligible(m, df); dec = []
    for h, g in el.groupby("h"):
        top = g.sort_values("dwr_tr", ascending=False).head(100)
        # 거래 단위 기준 상위 100 (날짜 묶지 않음)
        g2 = df[(df.h == h) & (df.n_tr >= (500 if m == "US" else 300)) & (df.n_te >= (200 if m == "US" else 150))]
        top2 = g2.sort_values("wr_tr", ascending=False).head(100)
        dec.append(dict(h=int(h), train=float(top.dwr_tr.mean()), test=float(top.dwr_te.mean()), base_tr=float(top.base_dwr_tr.iloc[0]),
                        base_te=float(top.base_dwr_te.iloc[0]), share_pos=float((top.edge_te > 0).mean()),
                        t_train=float(top2.wr_tr.mean()), t_test=float(top2.wr_te.mean()), t_dwr_test=float(top2.dwr_te.mean()),
                        t_days_med=float(top2.days_all.median()), t_n_med=float(top2.n_all.median())))
    M["decay"] = dec
    # 학습 구간만으로 '두 하위기간 모두 우위' 를 골랐을 때의 검증 성과 (깨끗한 표본 외)
    rob2 = rob.copy(); rob2["min_tr"] = rob2[["edge_p1", "edge_p2"]].min(axis=1)
    oos = []
    for h, g in rob2.groupby("h"):
        if len(g) < 200: continue
        top = g.sort_values("min_tr", ascending=False).head(100)
        oos.append(dict(h=int(h), n=int(len(g)), min_tr=float(top.min_tr.mean()), edge_te=float(top.edge_p3.mean()), share_pos=float((top.edge_p3 > 0).mean()),
                        all_edge_te=float(g.edge_p3.mean())))
    M["oos_robust"] = oos
    # 분포: 강건 후보 중 날짜 승률 수준별 개수
    good = rob[(rob.min_edge > 0) & (rob.lift > 0)]
    M["dist"] = dict(n_pos_all_periods=int(len(good)), ge55=int((good.dwr_all >= .55).sum()), ge60=int((good.dwr_all >= .60).sum()),
                     ge65=int((good.dwr_all >= .65).sum()), ge70=int((good.dwr_all >= .70).sum()), max=float(good.dwr_all.max()))
    # 단일 지표
    s = df[df.k == 1]
    M["single"] = [dict(key=r.key, label=r.label, h=int(r.h), edge=float(r.edge_all), dwr=float(r.dwr_all), days=int(r.days_all), n=int(r.n_all))
                   for r in s[s.h.isin([1, 5, 20])].itertuples()]
    # 거래 단위 착시 사례
    ex = df[(df.n_tr >= (500 if m == "US" else 300)) & (df.n_te >= (200 if m == "US" else 150)) & (df.mean_tr > 0)].sort_values("wr_tr", ascending=False).head(8)
    M["illusion"] = [dict(label=r.label, h=int(r.h), n=int(r.n_all), days=int(r.days_all), wr=float(r.wr_all), dwr=float(r.dwr_all), base=float(r.base_dwr_all)) for r in ex.itertuples()]
    M["stage2"] = s2
    R["markets"][m] = M
    g = good.sort_values("min_edge", ascending=False).head(1500)
    for r in g.itertuples():
        explorer.append(dict(m=m, h=int(r.h), l=r.label, mk=int("mkt" in r.key), k=int(r.k), d=int(r.days_all), n=int(r.n_all), w=round(r.dwr_all * 100, 1),
                             b=round(r.base_dwr_all * 100, 1), e1=round(r.edge_p1 * 100, 1), e2=round(r.edge_p2 * 100, 1), e3=round(r.edge_p3 * 100, 1),
                             t=round(r.wr_all * 100, 1), r=round(r.dmean_all * 100, 2), p=round(min(r.pf_all, 99), 2)))
# 교차 시장
j = pd.read_pickle("out/cross.pkl")
cm = {}
for h, g in j.groupby("h"):
    top = g[g.edge_all_us >= g.edge_all_us.quantile(0.9)]
    cm[int(h)] = dict(corr=float(g.edge_all_us.corr(g.edge_all_kr)), top_us=float(top.edge_all_us.mean()), top_kr=float(top.edge_all_kr.mean()),
                      share=float((top.edge_all_kr > 0).mean()), all_kr=float(g.edge_all_kr.mean()), n=int(len(g)))
R["cross_summary"] = cm
jj = j[(j.score > 0)].sort_values("score", ascending=False).head(150)
R["cross"] = [dict(h=int(r.h), l=r.label, mk=int(r.has_mkt), du=int(r.days_all_us), wu=round(r.dwr_all_us * 100, 1), eu=round(r.edge_all_us * 100, 1), mu=round(r.min_edge_us * 100, 1),
                   dk=int(r.days_all_kr), wk=round(r.dwr_all_kr * 100, 1), ek=round(r.edge_all_kr * 100, 1), mk2=round(r.min_edge_kr * 100, 1)) for r in jj.itertuples()]
json.dump(R, open("out/report.json", "w"), ensure_ascii=False)
with open("out/explorer.json", "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(e, ensure_ascii=False) for e in explorer) + "\n]\n")
import os
print("report.json", os.path.getsize("out/report.json"), "explorer.json", os.path.getsize("out/explorer.json"), len(explorer))
for m in ["US", "KR"]:
    M = R["markets"][m]
    print(m, {k: M[k] for k in ["n_combos", "n_variants", "n_robust_eligible", "dist", "base_days"]})
    print(" decay", [(d["h"], round(d["train"], 3), round(d["test"], 3), round(d["base_te"], 3), "| trade-level", round(d["t_train"], 3), round(d["t_test"], 3), "->dWR", round(d["t_dwr_test"], 3), d["t_days_med"], d["t_n_med"]) for d in M["decay"]])
    print(" oos_robust", [(d["h"], d["n"], round(d["min_tr"] * 100, 1), round(d["edge_te"] * 100, 1), round(d["share_pos"], 2), round(d["all_edge_te"] * 100, 1)) for d in M["oos_robust"]])
    print(" illusion", M["illusion"][:4])
print(R["cross_summary"])
