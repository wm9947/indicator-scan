"""실제 수익 환산: 슬롯 10개 동일비중 포트폴리오 시뮬레이션 (일별 시가평가)."""
import json, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from stage2 import prepare, signal, FINAL, CFG
SLOTS, SEEDS = 10, 20
MIND = {"US": 80, "KR": 50}

def candidates(P, strategies):
    """{진입일: [(종목, 청산일, 전략id)]}"""
    p = P["panel"]; O = p["O"].to_numpy(); C = p["C"].to_numpy(); V = p["V"].to_numpy(); T = C.shape[0]
    out = {}
    for sid, key, h in strategies:
        ts, ns = np.nonzero(signal(P, key))
        for t, n in zip(ts, ns):
            e, x = t + 1, t + h
            if x >= T or not np.isfinite(O[e, n]) or V[e, n] <= 0 or O[e, n] / C[t, n] - 1 >= 0.25: continue
            out.setdefault(e, []).append((n, x, sid))
    return out

def simulate(cands, O, C, cost, start, end, seed):
    rng = np.random.default_rng(seed); cash = 1.0; pos = {}; eq = np.ones(end - start + 1); trades = []; expo = 0.0
    for d in range(start, end + 1):
        if d in cands and len(pos) < SLOTS:
            lst = cands[d]; equity = cash + sum(sh * px for sh, x, px, ep in pos.values())
            for i in rng.permutation(len(lst)):
                if len(pos) >= SLOTS: break
                n, x, sid = lst[i]
                if n in pos or x > end: continue
                size = min(equity / SLOTS, cash)
                if size <= 1e-9: break
                ep = O[d, n]; cash -= size; pos[n] = [size / ep, x, ep, ep]
        val = cash
        for n in list(pos):
            sh, x, px, ep = pos[n]
            if np.isfinite(C[d, n]): px = C[d, n]; pos[n][2] = px
            if d >= x:
                cash += sh * px * (1 - cost); val += sh * px * (1 - cost); trades.append(px / ep - 1 - cost); del pos[n]
            else: val += sh * px
        eq[d - start] = val; expo += len(pos) / SLOTS
    return eq, np.array(trades), expo / (end - start + 1)

def summarize(eqs, trs, expos, dates, start):
    fin = np.array([e[-1] for e in eqs]); med = int(np.argsort(fin)[len(fin) // 2])
    s = pd.Series(eqs[med], index=dates[start:start + len(eqs[med])]); yrs = (s.index[-1] - s.index[0]).days / 365.25
    yr = s.resample("YE").last(); yret = (yr / yr.shift(1).fillna(1.0) - 1)
    tr = trs[med]
    return dict(final=float(np.median(fin)), final_min=float(fin.min()), final_max=float(fin.max()), cagr=float(np.median(fin) ** (1 / yrs) - 1),
                mdd=float((s / s.cummax() - 1).min()), exposure=float(np.mean(expos)), trades=int(len(tr)), wr=float((tr > 0).mean()) if len(tr) else None,
                avg=float(tr.mean()) if len(tr) else None, years=round(yrs, 2), yearly=[[int(d.year), round(float(v), 4)] for d, v in yret.items()],
                neg_years=int((yret < 0).sum()), curve=[[str(d.date()), round(float(v), 4)] for d, v in s.resample("ME").last().items()])

def bench(series, dates, start, end):
    s = series.iloc[start:end + 1].dropna(); s = s / s.iloc[0]; yrs = (s.index[-1] - s.index[0]).days / 365.25
    yr = s.resample("YE").last(); yret = yr / yr.shift(1).fillna(1.0) - 1
    return dict(final=float(s.iloc[-1]), cagr=float(s.iloc[-1] ** (1 / yrs) - 1), mdd=float((s / s.cummax() - 1).min()), years=round(yrs, 2),
                yearly=[[int(d.year), round(float(v), 4)] for d, v in yret.items()], neg_years=int((yret < 0).sum()),
                curve=[[str(d.date()), round(float(v), 4)] for d, v in s.resample("ME").last().items()])

def pick_train_only(market, n=10):
    df = pd.read_pickle(f"out/table_{market}.pkl"); mind = MIND[market]
    d = df[(df.days_p1 >= mind) & (df.days_p2 >= mind) & (df.dt_tr >= 3) & (df.dmean_tr > df.base_dmean_tr) & (df.h >= 2)].copy()
    d["min_tr"] = d[["edge_p1", "edge_p2"]].min(axis=1)
    chosen = []
    for r in d.sort_values("min_tr", ascending=False).itertuples():
        ks = set(r.key.split("|"))
        if any(len(ks & c[3]) >= 2 for c in chosen): continue
        chosen.append((f"W{len(chosen)+1}", r.key, int(r.h), ks, r.label, float(r.min_tr), float(r.dwr_tr), float(r.dwr_te), float(r.base_dwr_te)))
        if len(chosen) == n: break
    return chosen

def run(market):
    P = prepare(market); p = P["panel"]; C = p["C"]; dates = C.index; O = p["O"].to_numpy(); Cn = C.to_numpy(); cost = P["cfg"]["cost"]
    T = len(dates); end = T - 1
    first = int(np.argmax(P["elig"].any(1)))                     # 첫 신호 가능일
    test0 = int(np.searchsorted(dates.to_numpy(), np.datetime64(P["cfg"]["bounds"][1])))
    E = prepare(market + "ETF")["panel"]["C"]
    idx_name = "SPY" if market == "US" else "069500"
    idx = E[idx_name].reindex(dates)
    r = C.pct_change(fill_method=None).where(P["elig"].astype(bool) | np.roll(P["elig"], 1, 0)); ew = (1 + r.mean(axis=1).fillna(0)).cumprod()
    out = dict(market=market, start=str(dates[first].date()), test_start=str(dates[test0].date()), end=str(dates[end].date()), slots=SLOTS, seeds=SEEDS,
               bench=dict(full=bench(idx, dates, first, end), test=bench(idx, dates, test0, end), ew_full=bench(ew, dates, first, end), ew_test=bench(ew, dates, test0, end)), rows=[])
    def do(name, kind, strategies, start, extra=None):
        cands = candidates(P, strategies)
        res = [simulate(cands, O, Cn, cost, start, end, s) for s in range(SEEDS)]
        d = summarize([x[0] for x in res], [x[1] for x in res], [x[2] for x in res], dates, start)
        d.update(name=name, kind=kind, n_strat=len(strategies), **(extra or {})); out["rows"].append(d)
        print(f"{market} {kind:9s} {name[:44]:44s} x{d['final']:.2f} ({d['final_min']:.2f}~{d['final_max']:.2f}) CAGR {d['cagr']*100:5.1f}% MDD {d['mdd']*100:4.0f}% expo {d['exposure']:.2f} trades {d['trades']} wr {d['wr'] if d['wr'] is None else round(d['wr'],3)} negY {d['neg_years']}", flush=True)
    fin = [(a, b, c) for a, b, c, _ in FINAL[market]]
    for a, b, c, t in FINAL[market]:
        do(t, "single", [(a, b, c)], first, dict(id=a, h=c))
    do("후보 전체 묶음 (전체 기간)", "combo_full", fin, first)
    do("후보 전체 묶음 (검증 기간만)", "combo_test", fin, test0)
    wf = pick_train_only(market)
    out["walk"] = [dict(id=w[0], h=w[2], label=w[4], min_tr=w[5], dwr_tr=w[6], dwr_te=w[7], base_te=w[8]) for w in wf]
    do("학습 구간만 보고 고른 10개 → 검증 기간 매매", "walk", [(w[0], w[1], w[2]) for w in wf], test0)
    for k in ("full", "test", "ew_full", "ew_test"):
        b = out["bench"][k]; print(f"{market} bench {k:8s} x{b['final']:.2f} CAGR {b['cagr']*100:.1f}% MDD {b['mdd']*100:.0f}% negY {b['neg_years']} yrs {b['years']}")
    for w in out["walk"]: print("   ", w["id"], w["h"], w["label"], round(w["dwr_tr"], 3), "->", round(w["dwr_te"], 3), "base", round(w["base_te"], 3))
    json.dump(out, open(f"out/profit_{market}.json", "w"), ensure_ascii=False)

if __name__ == "__main__":
    for m in sys.argv[1:]: run(m)
