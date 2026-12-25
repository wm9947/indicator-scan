"""상태 지도(시장 상태 × 종목 상태)와 시장 상태의 독립 국면 수."""
import json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
import ml_state as M
out = json.load(open("site/ml.json"))
for m in ("US", "KR"):
    B = M.build(m); X = B["X"]; nm = B["names"]; day = B["ts"]; dates = B["dates"]
    b = pd.to_datetime(B["cfg"]["bounds"]).to_numpy(); seg = np.searchsorted(b, dates.to_numpy()[day], side="right")
    br = X[:, nm.index("breadth50")]; r20 = X[:, nm.index("ret20")]; ok0 = np.isfinite(br) & np.isfinite(r20)
    # 시장 상태는 날짜 기준 5분위, 종목 상태는 표본 기준 5분위
    dbr = pd.Series(br[ok0]).groupby(day[ok0]).first(); eb = np.quantile(dbr, [.2, .4, .6, .8]); er = np.quantile(r20[ok0], [.2, .4, .6, .8])
    ib = np.searchsorted(eb, br, side="right"); ir = np.searchsorted(er, r20, side="right"); G = {}
    for h in M.HS:
        y = B["Y"][h].astype(np.float64); ok = ok0 & np.isfinite(y); cells = []
        for i in range(5):
            row = []
            for j in range(5):
                mk = ok & (ib == i) & (ir == j); s = M.dstat(day[mk], y[mk]); p3 = mk & (seg == 2)
                row.append(dict(mean=s["mean"], wr=s["wr"], n=s["n"], days=s["days"], test=M.dstat(day[p3], y[p3])["mean"] if p3.sum() > 200 else None))
            cells.append(row)
        G[str(h)] = cells
    out["daily"][m]["grid"] = dict(row="50일선 위 종목 비율", col="종목의 20일 수익률", redges=[float(x) for x in eb], cedges=[float(x) for x in er], cells=G)
    # 가장 좋았던 시장 상태들의 독립 국면 수 (20거래일 넘게 떨어져 있으면 다른 국면)
    for h in ("5", "20"):
        for r in out["daily"][m]["h"][h]["best"] + out["daily"][m]["h"][h]["worst"]:
            x = X[:, nm.index(r["k"])]; mk = (x >= r["lo"]) & (x <= r["hi"]); d = np.unique(day[mk]); r["episodes"] = int(1 + (np.diff(d) > 20).sum()); r["years"] = int(len(np.unique(dates.year.to_numpy()[d])))
    g = G["20"]; print(m, "breadth edges", np.round(eb, 3), "ret20 edges", np.round(er, 3))
    for i in range(5): print("   ", [f"{c['mean']*100:+.2f}/{c['wr']*100:.0f}/{c['days']}" for c in g[i]])
    for r in out["daily"][m]["h"]["20"]["best"][:5]: print("   ", r["name"], "days", r["days"], "episodes", r["episodes"], "years", r["years"])
    R = json.load(open(f"out/ml_{m}.json"))
    for h in ("5", "20"):
        s = R["gbm"][h]["sims"]; out["daily"][m]["h"][h]["yearly"] = dict(top=s["top"]["yearly"], random=s["random"]["yearly"]); out["daily"][m]["h"][h]["curves"] = dict(top=s["top"]["curve"], random=s["random"]["curve"], index=s["index"].get("curve"))
        ty = dict(s["top"]["yearly"]); print("   h", h, "yearly top:", [(y, round(v * 100)) for y, v in s["top"]["yearly"]], "| index keys", list(s["index"].keys()))
json.dump(out, open("site/ml.json", "w"), ensure_ascii=False, separators=(",", ":"))
import os; print(os.path.getsize("site/ml.json"))
