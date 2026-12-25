"""스캘핑 회전매매: 신호 -> 다음 봉 시가 매수 -> 목표가 익절 / 손절 / 시간 초과 청산 -> 곧바로 다음 종목.
한 번에 한 종목만 보유(전액). 같은 봉에서 익절·손절이 모두 닿으면 손절로 처리."""
import sys, json, itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import intraday_scan as S
SEEDS = 10
TPS = [0.005, 0.01, 0.015, 0.02, 0.03]; SLS = [0.005, 0.01, 0.02, 0.03, None]

def entries(D):
    bar = D["bar"]; C, V = D["C"], D["V"]; T, N = C.shape
    def ret(nb):
        r = np.full_like(C, np.nan); r[nb:] = C[nb:] / C[:-nb] - 1; r[D["pos"] < nb] = np.nan; return r
    def vr(nb):
        cs = np.cumsum(V, 0); s = cs.copy(); s[nb:] = cs[nb:] - cs[:-nb]; return s / nb / D["vbase"]
    daychg = C / D["prevc"] - 1
    runmax = pd.DataFrame(daychg).groupby(D["dcode"]).cummax().shift(1).to_numpy().copy(); runmax[D["pos"] == 0] = -1
    hi = pd.DataFrame(D["H"]).groupby(D["dcode"]).cummax().shift(1).to_numpy().copy(); hi[D["pos"] == 0] = np.inf
    k1, k3, k5 = max(1, 1 // bar), max(1, 3 // bar), max(1, 5 // bar)
    if bar == 1:
        E = {"추격: 1분 +1% & 거래량 3배": (ret(1) >= .01) & (vr(1) >= 3), "추격: 3분 +2%": ret(3) >= .02, "추격: 전일 대비 +5% 첫 돌파": (daychg >= .05) & ~(runmax >= .05),
             "추격: 당일 고가 돌파 (+3% 이상)": (C > hi) & (daychg >= .03), "급락 매수: 3분 -2%": ret(3) <= -.02, "급락 매수: 5분 -3%": ret(5) <= -.03}
    else:
        E = {"추격: 5분 +2% & 거래량 3배": (ret(1) >= .02) & (vr(1) >= 3), "추격: 10분 +3%": ret(2) >= .03, "추격: 전일 대비 +5% 첫 돌파": (daychg >= .05) & ~(runmax >= .05),
             "추격: 당일 고가 돌파 (+3% 이상)": (C > hi) & (daychg >= .03), "급락 매수: 5분 -2%": ret(1) <= -.02, "급락 매수: 10분 -3%": ret(2) <= -.03}
    t = np.arange(T); e = np.minimum(t + 1, T - 1)
    ok = D["liq"][None, :] & (D["rem"] >= max(6 // bar, 2))[:, None] & (D["pos"] >= 1)[:, None] & np.isfinite(C) & (V[e] > 0) & np.isfinite(D["O"][e])
    if D["market"] == "KR": ok &= ~(D["O"][e] >= D["prevc"] * 1.29)
    out = {k: np.nonzero(v & ok) for k, v in E.items()}
    rng = np.random.default_rng(1); ts, ns = np.nonzero(ok); k = rng.choice(len(ts), min(len(ts), 150000), replace=False); k.sort()
    out["기준선: 아무 때나 매수"] = (ts[k], ns[k])
    return out

def windows(D, ts, ns, M):
    e = ts + 1; last = D["last"][D["dcode"][ts]]
    idx = np.minimum(e[:, None] + np.arange(M)[None, :], last[:, None])
    return dict(ep=D["O"][e, ns], O=D["O"][idx, ns[:, None]], H=D["H"][idx, ns[:, None]], L=D["L"][idx, ns[:, None]], C=D["C"][idx, ns[:, None]], idx=idx)

def outcome(W, tp, sl, M):
    ep = W["ep"]; n = len(ep); ar = np.arange(n)
    ht = W["H"][:, :M] >= (ep * (1 + tp))[:, None]; ft = np.where(ht.any(1), ht.argmax(1), M)
    if sl is None: fs = np.full(n, M)
    else: hs = W["L"][:, :M] <= (ep * (1 - sl))[:, None]; fs = np.where(hs.any(1), hs.argmax(1), M)
    is_sl = (fs <= ft) & (fs < M); is_tp = ~is_sl & (ft < M)
    k = np.where(is_sl, fs, np.where(is_tp, ft, M - 1))
    px = W["C"][ar, k]
    if sl is not None: px = np.where(is_sl, np.minimum(W["O"][ar, k], ep * (1 - sl)), px)
    px = np.where(is_tp, np.maximum(W["O"][ar, k], ep * (1 + tp)), px)
    return (px / ep - 1).astype(np.float64), W["idx"][ar, k], is_tp, is_sl

def account(ts, ns, r, xb, cost, seed, cool, lo=None, hi=None):
    """한 번에 한 종목. 청산 봉 이후 처음 뜨는 신호를 잡는다(같은 봉 신호가 여럿이면 무작위)."""
    rng = np.random.default_rng(seed); o = np.lexsort((rng.random(len(ts)), ts)); t = ts[o]; n = ns[o]; r = r[o]; xb = xb[o]
    i = 0 if lo is None else int(np.searchsorted(t, lo)); end = len(t) if hi is None else int(np.searchsorted(t, hi))
    eq = 1.0; eg = 1.0; tr = []; lastx = {}
    while i < end:
        if t[i] - lastx.get(n[i], -10 ** 9) < cool: i += 1; continue
        eq *= 1 + r[i] - cost; eg *= 1 + r[i]; tr.append((t[i], r[i] - cost)); lastx[n[i]] = xb[i]
        i = int(np.searchsorted(t, xb[i], "left"))      # 청산 봉 이후(같은 봉 포함) 신호 -> 그 다음 봉 진입
    return eq, eg, tr

def run(market, iv):
    D = S.prep(market, iv); bar = D["bar"]; cost = S.COST[market]; nd = D["nd"]
    holds = [5, 10, 30, 60] if bar == 1 else [15, 30, 60]
    tps = TPS if bar == 1 else [t for t in TPS if t >= 0.01]; sls = SLS if bar == 1 else [s for s in SLS if s is None or s >= 0.01]
    Ms = [h // bar for h in holds]; cut_day = int(nd * 2 / 3); cut_t = int(D["first"][cut_day])
    print(f"[{market} {iv}] days={nd} {D['days'][0]}~{D['days'][-1]} tickers={int(D['liq'].sum())} cost={cost}", flush=True)
    rows = []
    for name, (ts, ns) in entries(D).items():
        if len(ts) < 200: continue
        W = windows(D, ts, ns, max(Ms)); dc = D["dcode"][ts]
        for tp, sl, (h, M) in itertools.product(tps, sls, zip(holds, Ms)):
            r, xb, is_tp, is_sl = outcome(W, tp, sl, M); net = r - cost
            dm = pd.Series(net).groupby(dc).mean()
            row = dict(entry=name, tp=tp, sl=sl, hold=h, n=int(len(r)), gross=float(r.mean()), net=float(net.mean()), wr=float((net > 0).mean()), tp_rate=float(is_tp.mean()), sl_rate=float(is_sl.mean()),
                       avg_win=float(net[net > 0].mean()) if (net > 0).any() else 0.0, avg_loss=float(net[net <= 0].mean()) if (net <= 0).any() else 0.0,
                       dpos=float((dm > 0).mean()), t=float(dm.mean() / dm.std() * np.sqrt(len(dm))) if dm.std() > 0 else 0.0, avg_bars=float((xb - ts).mean() * bar))
            A = [account(ts, ns, r, xb, cost, s, 30 // bar) for s in range(SEEDS)]
            fin = np.array([a[0] for a in A]); med = int(np.argsort(fin)[len(fin) // 2]); tr = A[med][2]
            if tr:
                tt = np.array([x[0] for x in tr]); rr = np.array([x[1] for x in tr]); dd = D["dcode"][tt]
                dayret = pd.Series(np.log1p(rr)).groupby(dd).sum().reindex(range(nd)).fillna(0)
                row.update(acc=float(np.median(fin)), acc_min=float(fin.min()), acc_max=float(fin.max()), acc_gross=float(A[med][1]), acc_trades=len(tr), acc_wr=float((rr > 0).mean()),
                           acc_updays=float((dayret > 0).mean()), acc_worstday=float(np.expm1(dayret.min())), acc_bestday=float(np.expm1(dayret.max())),
                           curve=[round(float(x), 4) for x in np.exp(dayret.cumsum())])
                a1 = np.median([account(ts, ns, r, xb, cost, s, 30 // bar, hi=cut_t)[0] for s in range(SEEDS)]); a2 = np.median([account(ts, ns, r, xb, cost, s, 30 // bar, lo=cut_t)[0] for s in range(SEEDS)])
                row.update(acc_a=float(a1), acc_b=float(a2))
            rows.append(row)
        print("  done", name, len(ts), flush=True)
    df = pd.DataFrame(rows); json.dump(dict(market=market, iv=iv, days=D["days"], cut=D["days"][cut_day], tickers=int(D["liq"].sum()), cost=cost, rows=rows), open(f"out/scalp_{market}_{iv}.json", "w"), ensure_ascii=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    slb = lambda s: "없음" if s is None or (isinstance(s, float) and np.isnan(s)) else f"-{s*100:.1f}%"
    df["cfg"] = df.apply(lambda x: f"익절 +{x.tp*100:.1f}% / 손절 {slb(x.sl)} / {int(x.hold)}분", axis=1)
    cols = ["entry", "cfg", "n", "gross", "net", "wr", "t", "acc", "acc_gross", "acc_trades", "acc_wr", "acc_updays", "acc_a", "acc_b"]
    g = df.groupby("entry", sort=False)
    print(g.agg(configs=("net", "size"), n=("n", "first"), gross_pos=("gross", lambda s: (s > 0).mean()), net_pos=("net", lambda s: (s > 0).mean()), acc_gt1=("acc", lambda s: (s > 1).mean()), acc_med=("acc", "median"), acc_best=("acc", "max"), wr_max=("wr", "max")).round(3).to_string())
    print("--- 대표 설정 (익절 +1% / 손절 -1% / 10분 또는 가장 가까운 것)")
    rep = df[(df.tp == 0.01) & (df.sl == 0.01) & (df.hold == (10 if bar == 1 else 15))]; print(rep[cols].round(4).to_string())
    print("--- 승률 최고"); print(df.sort_values("wr", ascending=False).head(6)[cols].round(4).to_string())
    print("--- 계좌 수익 최고"); print(df.sort_values("acc", ascending=False).head(10)[cols].round(4).to_string())
    x = df[(df.acc_trades >= 30) & ~df.entry.str.startswith("기준선")]
    top = x.sort_values("acc_a", ascending=False).head(20)
    print(f"--- 앞 구간(~{D['days'][cut_day]} 전) 상위 20개 계좌: 앞 {top.acc_a.mean():.3f} -> 뒤 {top.acc_b.mean():.3f} (뒤 구간 >1: {(top.acc_b>1).mean():.2f}); 전체 설정 뒤 구간 중앙값 {x.acc_b.median():.3f}, >1 비율 {(x.acc_b>1).mean():.3f}")
    for pre in ("추격", "급락"):
        y = x[x.entry.str.startswith(pre)]; top = y.sort_values("acc_a", ascending=False).head(10)
        print(f"    {pre}: 설정 {len(y)} 전체기간 계좌>1 {(y.acc>1).mean():.3f} | 앞 상위10 {top.acc_a.mean():.3f} -> 뒤 {top.acc_b.mean():.3f}")

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
