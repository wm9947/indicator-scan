"""1단계: 조건 1~3개 조합 전수 스캔 (이벤트 스터디).

진입: 신호 발생 다음 거래일 시가 / 청산: 진입 후 h번째 거래일 종가 (h=1이면 당일 종가)
승리: 비용 차감 후 수익률 > 0
기간을 3구간(P1,P2,P3)으로 나눠 통계를 따로 집계 -> P1+P2 로 고르고 P3 로 검증.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, pickle, itertools
import numpy as np
import pandas as pd
from conditions import build_conditions

HORIZONS = [1, 2, 3, 5, 10, 20]
STATS = ["n", "win", "ret", "ret2", "gain"]  # gain = 이익 거래 수익률 합 (PF 계산용)

CFG = {
    "US": dict(cost=0.0010, min_price=5.0, min_tv=2e7, bounds=["2013-01-01", "2020-01-01"]),
    "KR": dict(cost=0.0030, min_price=1000.0, min_tv=2e9, bounds=["2019-01-01", "2022-07-01"]),
    "SYN": dict(cost=0.0010, min_price=1.0, min_tv=0, bounds=["2013-01-01", "2020-01-01"]),
}


def load_panel(market):
    p = pd.read_pickle(f"data/{market}_panel.pkl")
    if market == "US":
        # 데이터 오류 정리: PARA(합병 후 시세 오염) 제외, DHR 2016-07-05 분할 조정 누락 보정
        for k in "OHLCV":
            p[k] = p[k].drop(columns=["PARA"], errors="ignore")
        if "DHR" in p["C"]:
            d0 = pd.Timestamp("2016-07-05"); c = p["C"]["DHR"]
            f = c.loc[d0] / c.loc[:d0].iloc[-2]
            if f > 1.3:
                for k in "OHLC":
                    p[k].loc[p[k].index < d0, "DHR"] *= f
    return p


def prepare(market, panel=None):
    cfg = CFG[market]
    p = panel or load_panel(market)
    O, H, L, C, V, idx = (p[k] for k in ("O", "H", "L", "C", "V", "idx"))
    conds, meta = build_conditions(O, H, L, C, V, idx)
    tv = (C * V).rolling(20).mean()
    hist_ok = C.notna().rolling(252).sum() >= 252
    elig = ((V > 0) & (C >= cfg["min_price"]) & (tv >= cfg["min_tv"]) & hist_ok).to_numpy()
    entry = O.shift(-1).where(V.shift(-1) > 0)
    # 한국 상한가 등 시가 갭이 +25% 이상이면 체결 불가로 간주
    entry = entry.where(entry / C - 1 < 0.25)
    fwd = {h: (C.shift(-h) / entry - 1 - cfg["cost"]).to_numpy(np.float32) for h in HORIZONS}
    b = pd.to_datetime(cfg["bounds"])
    seg = np.searchsorted(b.to_numpy(), C.index.to_numpy(), side="right")  # 0,1,2
    return dict(C=C, conds=conds, meta=meta, elig=elig, fwd=fwd, seg=seg, cfg=cfg, panel=p)


DSTATS = ["dsum", "dsum2", "dpos", "dwin"]  # 일자별 바스켓 평균수익률 합/제곱합, 바스켓 수익>0 일수, 일자별 승률 합
G = {}


def _day_stats(A, ix):
    """A: rows x k (0/1 float32), ix: 선택된 셀(날짜순 정렬). 날짜 단위로 묶은 통계."""
    nS, nH = 3, len(HORIZONS)
    Aw = A * G["V"][ix]
    dd = G["cell_day"][ix]
    starts = np.flatnonzero(np.r_[True, dd[1:] != dd[:-1]])
    dseg = G["seg"][dd[starts]]
    cnt = np.add.reduceat(Aw, starts, axis=1)
    has = cnt > 0
    inv = 1.0 / np.maximum(cnt, 1)
    sels = [dseg == s for s in range(nS)]
    days = np.stack([has[:, sel].sum(1) for sel in sels], axis=1).astype(np.float32)
    out = np.zeros((A.shape[0], nH, nS, 4), dtype=np.float32)
    for hi in range(nH):
        m = np.add.reduceat(Aw * G["R"][hi][ix], starts, axis=1) * inv
        w = np.add.reduceat(Aw * G["W"][hi][ix], starts, axis=1) * inv
        for s, sel in enumerate(sels):
            ms = m[:, sel]
            out[:, hi, s, 0] = ms.sum(1)
            out[:, hi, s, 1] = (ms * ms).sum(1)
            out[:, hi, s, 2] = (ms > 0).sum(1)
            out[:, hi, s, 3] = w[:, sel].sum(1)
    return out, days


def _work(pairs):
    Cm, Y, cats, K = G["Cm"], G["Y"], G["cats"], G["K"]
    combos, st, dst, dys = [], [], [], []
    for (i, j) in pairs:
        if i == j:
            ix = np.flatnonzero(Cm[i]); ks = []
        else:
            ix = np.flatnonzero(Cm[i] & Cm[j])
            ks = [k for k in range(j + 1, K) if cats[k] != cats[i] and cats[k] != cats[j]]
        if len(ix) < 30:
            continue
        Ys = Y[ix]
        A = np.ones((1 + len(ks), len(ix)), dtype=np.float32)
        if ks:
            A[1:] = Cm[np.ix_(ks, ix)]
        R = np.empty((A.shape[0], Y.shape[1]), dtype=np.float32)
        R[0] = Ys.sum(0, dtype=np.float64)
        if ks:
            R[1:] = A[1:] @ Ys
        d, days = _day_stats(A, ix)
        combos.append((i, j if j != i else -1, -1))
        combos += [(i, j, k) for k in ks]
        st.append(R); dst.append(d); dys.append(days)
    return np.array(combos, dtype=np.int16).reshape(-1, 3), np.concatenate(st), np.concatenate(dst), np.concatenate(dys)


def run_scan(market, prep=None, verbose=True, procs=4):
    import multiprocessing as mp
    P = prep or prepare(market)
    names = list(P["conds"].keys())
    cats = [P["meta"][n][0] for n in names]
    K = len(names)
    T, N = P["elig"].shape
    flat = np.flatnonzero(P["elig"].ravel())
    M = len(flat)
    Cm = np.stack([P["conds"][n].ravel()[flat] for n in names])  # K x M bool
    cell_day = (flat // N).astype(np.int32)
    segf = P["seg"][cell_day]
    nS, nH, nQ = 3, len(HORIZONS), len(STATS)
    Y = np.zeros((M, nH * nS * nQ), dtype=np.float32)
    Rl, Wl = [], []
    allok = np.ones(M, dtype=bool)
    for hi, h in enumerate(HORIZONS):
        r = P["fwd"][h].ravel()[flat]
        ok = np.isfinite(r)
        allok &= ok
        r = np.where(ok, r, 0).astype(np.float32)
        Rl.append(r); Wl.append((r > 0).astype(np.float32))
        for s in range(nS):
            m = ok & (segf == s)
            base = (hi * nS + s) * nQ
            Y[:, base + 0] = m
            Y[:, base + 1] = m & (r > 0)
            Y[:, base + 2] = r * m
            Y[:, base + 3] = r * r * m
            Y[:, base + 4] = np.where(r > 0, r, 0) * m
    G.update(Cm=Cm, Y=Y, cats=cats, K=K, cell_day=cell_day, seg=P["seg"], V=allok.astype(np.float32), R=Rl, W=Wl)
    if verbose:
        print(f"[{market}] T={T} N={N} eligible cells={M:,} conds={K}", flush=True)
    base_stats = Y.sum(0, dtype=np.float64)
    bd, bdays = _day_stats(np.ones((1, M), dtype=np.float32), np.arange(M))
    pairs = [(i, i) for i in range(K)] + [(i, j) for i in range(K) for j in range(i + 1, K) if cats[i] != cats[j]]
    # 큰 조합부터 고르게 분배
    chunks = [pairs[w::procs * 8] for w in range(procs * 8)]
    t0 = time.time()
    with mp.get_context("fork").Pool(procs) as pool:
        parts = []
        for n, part in enumerate(pool.imap(_work, chunks)):
            parts.append(part)
            if verbose:
                print(f"  chunk {n+1}/{len(chunks)}  {time.time()-t0:.0f}s", flush=True)
    res = dict(market=market, names=names, meta=P["meta"],
               combos=np.concatenate([p[0] for p in parts]), stats=np.concatenate([p[1] for p in parts]),
               dstats=np.concatenate([p[2] for p in parts]), days=np.concatenate([p[3] for p in parts]),
               base=base_stats, base_d=bd[0], base_days=bdays[0], horizons=HORIZONS,
               stat_names=STATS, dstat_names=DSTATS, bounds=P["cfg"]["bounds"], cost=P["cfg"]["cost"],
               dates=(str(P["C"].index[0].date()), str(P["C"].index[-1].date())), n_tickers=N, n_cells=M)
    return res


def synthetic_panel(T=2500, N=120, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=T)
    r = rng.normal(0.0003, 0.02, (T, N))
    C = 50 * np.exp(np.cumsum(r, 0))
    O = C * np.exp(rng.normal(0, 0.005, (T, N)))
    O[1:] = C[:-1] * np.exp(rng.normal(0, 0.007, (T - 1, N)))
    H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.006, (T, N))))
    L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.006, (T, N))))
    V = rng.lognormal(13, 0.6, (T, N))
    cols = [f"S{i:03d}" for i in range(N)]
    f = lambda a: pd.DataFrame(a, index=dates, columns=cols)
    return dict(O=f(O), H=f(H), L=f(L), C=f(C), V=f(V), idx=f(C).mean(axis=1))


if __name__ == "__main__":
    market = sys.argv[1]
    t0 = time.time()
    if market == "SYN":
        prep = prepare("SYN", synthetic_panel())
    else:
        prep = prepare(market)
    print(f"prepare {time.time()-t0:.0f}s", flush=True)
    res = run_scan(market, prep)
    with open(f"out/scan_{market}.pkl", "wb") as f:
        pickle.dump(res, f, protocol=4)
    print(f"done {market}: combos={len(res['combos']):,} total {time.time()-t0:.0f}s")
