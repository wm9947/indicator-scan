"""스캘핑 전수 탐색: 분봉 조건 1~3개 조합(서로 다른 범주) x 청산 규칙(익절/손절/최대 보유) 전부.
신호 봉 종가 확인 -> 다음 봉 시가 매수. 날짜를 3등분해 앞 2구간=학습, 마지막=검증."""
import sys, os, json, time, itertools, pickle, warnings, multiprocessing as mp
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import intraday_scan as S
TPS = [0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, None]; SLS = [0.005, 0.01, 0.015, 0.02, 0.03, None]
HOLDS = {1: [2, 3, 5, 10, 20, 30, 60], 5: [5, 10, 15, 30, 60, 120]}
G = {}

def sub(D):
    """유동성 통과 종목만 남긴 패널"""
    c = np.flatnonzero(D["liq"]); E = dict(D)
    for k in ("O", "H", "L", "C", "V", "prevc", "vbase"): E[k] = np.ascontiguousarray(D[k][:, c])
    E["cols"] = D["cols"][c]; E["liq"] = np.ones(len(c), bool); return E

def outcomes(D, tp, sl, Ms):
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]; T, N = C.shape; t = np.arange(T); last = D["last"][D["dcode"]]
    ep = np.full((T, N), np.nan, np.float32); ep[:-1] = O[1:]; ep[last <= t] = np.nan
    Clast = C[last]; done = np.zeros((T, N), bool); px = np.full((T, N), np.nan, np.float32)
    up = ep * (1 + tp) if tp else None; dn = ep * (1 - sl) if sl else None; out = {}
    for k in range(max(Ms)):
        b = t + 1 + k; valid = b <= last; bi = np.minimum(b, T - 1)
        r = np.flatnonzero(~valid)
        if len(r): px[r] = np.where(done[r], px[r], Clast[r]); done[r] = True
        r = np.flatnonzero(valid)
        if len(r) and (up is not None or dn is not None):
            br = bi[r]; nd = ~done[r]; p = px[r]; Ok = O[br]
            if dn is not None:
                hs = nd & (L[br] <= dn[r]); p = np.where(hs, np.minimum(Ok, dn[r]), p); nd &= ~hs
            if up is not None:
                ht = nd & (H[br] >= up[r]); p = np.where(ht, np.maximum(Ok, up[r]), p); nd &= ~ht
            px[r] = p; done[r] = ~nd
        if k + 1 in Ms: out[k + 1] = (np.where(done, px, C[bi]) / ep - 1).astype(np.float32)
    return out

def _out_job(a):
    tp, sl, Ms, mask = a; o = outcomes(G["D"], tp, sl, Ms); return tp, sl, {M: o[M][mask].astype(np.float16) for M in Ms}

def conditions(D):
    bar = D["bar"]; O, H, L, C, V = D["O"], D["H"], D["L"], D["C"], D["V"]; T, N = C.shape; dc = D["dcode"]; pos, rem = D["pos"], D["rem"]
    k = lambda m: max(1, int(round(m / bar)))
    def ret(nb):
        r = np.full_like(C, np.nan); r[nb:] = C[nb:] / C[:-nb] - 1; r[pos < nb] = np.nan; return r
    Cf = pd.DataFrame(C).ffill(); gb = lambda a: pd.DataFrame(a).groupby(dc)
    daychg = C / D["prevc"] - 1
    dopen = gb(O).transform("first").to_numpy(); gap = dopen / D["prevc"] - 1; fromopen = C / dopen - 1
    tpv = (H + L + C) / 3 * V; vwap = gb(tpv).cumsum().to_numpy() / np.maximum(gb(V).cumsum().to_numpy(), 1)
    dhi = gb(H).cummax().to_numpy(); dlo = gb(L).cummin().to_numpy()
    phi = gb(H).cummax().shift(1).to_numpy().copy(); phi[pos == 0] = np.inf; plo = gb(L).cummin().shift(1).to_numpy().copy(); plo[pos == 0] = -np.inf
    rngpos = (C - dlo) / np.where(dhi > dlo, dhi - dlo, np.nan)
    vr = V / D["vbase"]; cumv = gb(V).cumsum().to_numpy(); nbars = (D["last"] - D["first"] + 1)[dc][:, None]; relcum = cumv / (D["vbase"] * nbars)
    d = Cf.diff(); up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean(); rsi = (100 - 100 / (1 + up / dn)).to_numpy()
    ma20 = Cf.rolling(20).mean().to_numpy(); sd20 = Cf.rolling(20).std().to_numpy(); ma5 = Cf.rolling(5).mean().to_numpy()
    bbu = ma20 + 2 * sd20; bbl = ma20 - 2 * sd20; prev = lambda a: np.vstack([np.full((1, N), np.nan), a[:-1]])
    Cp = prev(Cf.to_numpy()); r1 = Cf.to_numpy() / Cp - 1; upb = r1 > 0; dnb = r1 < 0
    up3 = upb & prev(upb).astype(bool) & prev(prev(upb)).astype(bool) if False else (upb & np.roll(upb, 1, 0) & np.roll(upb, 2, 0)); dn3 = dnb & np.roll(dnb, 1, 0) & np.roll(dnb, 2, 0)
    body = C - O; rng = np.where(H > L, H - L, np.nan); lw = np.minimum(O, C) - L
    r5, r15, r30, r60 = ret(k(5)), ret(k(15)), ret(k(30)), ret(k(60))
    d6 = Cf.diff(); u6 = d6.clip(lower=0).ewm(alpha=1 / 6, adjust=False).mean(); l6 = (-d6.clip(upper=0)).ewm(alpha=1 / 6, adjust=False).mean(); rsi6 = (100 - 100 / (1 + u6 / l6)).to_numpy()
    mday = np.nanmedian(daychg, axis=1)[:, None] * np.ones((1, N)); m15 = np.nanmedian(r15, axis=1)[:, None] * np.ones((1, N))
    pd_first = D["prevc"][D["first"]]; pret = np.full_like(pd_first, np.nan); pret[1:] = pd_first[1:] / pd_first[:-1] - 1; pret = pret[dc]
    mins = (pos * bar)[:, None] * np.ones((1, N)); left = (rem * bar)[:, None] * np.ones((1, N))
    n5 = f"{k(5)*bar}분"; n15 = f"{k(15)*bar}분"; n30 = f"{k(30)*bar}분"
    cd = [
        ("급등락", f"{n5} +1% 이상", r5 >= .01), ("급등락", f"{n5} +2% 이상", r5 >= .02), ("급등락", f"{n5} +3% 이상", r5 >= .03),
        ("급등락", f"{n5} -1% 이하", r5 <= -.01), ("급등락", f"{n5} -2% 이하", r5 <= -.02), ("급등락", f"{n5} -3% 이하", r5 <= -.03), ("급등락", f"{n5} +5% 이상", r5 >= .05), ("급등락", f"{n5} -5% 이하", r5 <= -.05),
        ("단기추세", f"{n15} +2% 이상", r15 >= .02), ("단기추세", f"{n15} -2% 이하", r15 <= -.02), ("단기추세", f"{n30} +3% 이상", r30 >= .03), ("단기추세", f"{n30} -3% 이하", r30 <= -.03), ("단기추세", "60분 +5% 이상", r60 >= .05), ("단기추세", "60분 -5% 이하", r60 <= -.05),
        ("당일등락", "전일 대비 +3% 이상", daychg >= .03), ("당일등락", "전일 대비 +5% 이상", daychg >= .05), ("당일등락", "전일 대비 +10% 이상", daychg >= .10), ("당일등락", "전일 대비 +15% 이상", daychg >= .15),
        ("당일등락", "전일 대비 -3% 이하", daychg <= -.03), ("당일등락", "전일 대비 -5% 이하", daychg <= -.05), ("당일등락", "전일 대비 +20% 이상", daychg >= .20), ("당일등락", "전일 대비 -10% 이하", daychg <= -.10), ("당일등락", "전일 대비 ±1% 이내", np.abs(daychg) < .01),
        ("시가", "갭상승 +2% 이상", gap >= .02), ("시가", "갭하락 -2% 이하", gap <= -.02), ("시가", "시가 대비 +3% 이상", fromopen >= .03), ("시가", "시가 대비 -3% 이하", fromopen <= -.03),
        ("VWAP", "VWAP 위 1% 이상", C >= vwap * 1.01), ("VWAP", "VWAP 위 3% 이상", C >= vwap * 1.03), ("VWAP", "VWAP 아래 1% 이상", C <= vwap * .99), ("VWAP", "VWAP 아래 3% 이상", C <= vwap * .97),
        ("VWAP", "VWAP 상향 돌파", (C > vwap) & (Cp <= prev(vwap))),
        ("일중위치", "당일 신고가", C > phi), ("일중위치", "당일 신저가", C < plo), ("일중위치", "당일 범위 상위 10%", (rngpos >= .9) & ~(C > phi)), ("일중위치", "당일 범위 하위 10%", (rngpos <= .1) & ~(C < plo)),
        ("일중위치", "고점 대비 -3% 눌림 (당일 +5% 이상)", (C <= dhi * .97) & (daychg >= .05)),
        ("거래량", "봉 거래량 3배 이상", vr >= 3), ("거래량", "봉 거래량 5배 이상", vr >= 5), ("거래량", "봉 거래량 10배 이상", vr >= 10), ("거래량", "누적 거래량이 평소 하루치 이상", relcum >= 1), ("거래량", "누적 거래량이 평소 하루치 3배 이상", relcum >= 3),
        ("RSI", "RSI(14) < 20", rsi < 20), ("RSI", "RSI(14) < 30", rsi < 30), ("RSI", "RSI(14) > 70", rsi > 70), ("RSI", "RSI(14) > 80", rsi > 80), ("RSI", "RSI(6) < 15", rsi6 < 15), ("RSI", "RSI(6) > 85", rsi6 > 85),
        ("볼린저", "볼린저 하단 이탈", C < bbl), ("볼린저", "볼린저 상단 돌파", C > bbu), ("볼린저", "볼린저 하단 재진입", (C >= bbl) & (Cp < prev(bbl))),
        ("이평", "20이평 위 & 5>20", (C > ma20) & (ma5 > ma20)), ("이평", "20이평 아래 & 5<20", (C < ma20) & (ma5 < ma20)), ("이평", "5/20 골든크로스", (ma5 > ma20) & (prev(ma5) <= prev(ma20))), ("이평", "5/20 데드크로스", (ma5 < ma20) & (prev(ma5) >= prev(ma20))),
        ("캔들", "3봉 연속 상승", up3), ("캔들", "3봉 연속 하락", dn3), ("캔들", "장대양봉(+0.5% 이상, 고가 마감)", (body / O >= .005) & ((H - C) / rng <= .2)), ("캔들", "아래꼬리 긴 봉", (lw / O >= .003) & (lw >= 2 * np.abs(body))),
        ("시간대", "장 시작 30분", mins < 30), ("시간대", "30~90분", (mins >= 30) & (mins < 90)), ("시간대", "장중", (mins >= 90) & (left > 60)), ("시간대", "마감 전 1시간", left <= 60),
        ("시장", "시장 강세 (중앙값 +0.5% 이상)", mday >= .005), ("시장", "시장 약세 (중앙값 -0.5% 이하)", mday <= -.005), ("시장", f"시장 {n15} 급반등", m15 >= .002), ("시장", f"시장 {n15} 급락", m15 <= -.002),
        ("전일", "전일 +5% 이상 상승", pret >= .05), ("전일", "전일 -5% 이하 하락", pret <= -.05), ("전일", "전일 +10% 이상 상승", pret >= .10),
    ]
    return cd

def _work(pairs):
    A, Y, cat, bnd, E, cost = G["A"], G["Y"], G["cat"], G["bnd"], G["E"], G["cost"]; nc = A.shape[0]; res = []
    for i, j in pairs:
        idx = np.flatnonzero(A[i] & A[j]) if j >= 0 else np.flatnonzero(A[i])
        ks = np.array([k for k in range(max(j, i) + 1, nc) if cat[k] != cat[i] and (j < 0 or cat[k] != cat[j])], dtype=int) if j >= 0 else np.array([], dtype=int)
        cut = np.searchsorted(idx, bnd); n = np.zeros((1 + len(ks), 3), np.float64); s = np.zeros((1 + len(ks), 3, E)); w = np.zeros((1 + len(ks), 3, E))
        for b in range(3):
            ib = idx[cut[b]:cut[b + 1]]
            for c0 in range(0, len(ib), 250000):
                ic = ib[c0:c0 + 250000]; Ys = Y[ic].astype(np.float32); Ws = (Ys > cost).astype(np.float32)
                n[0, b] += len(ic); s[0, b] += Ys.sum(0, dtype=np.float64); w[0, b] += Ws.sum(0, dtype=np.float64)
                if len(ks):
                    As = A[np.ix_(ks, ic)].astype(np.float32); n[1:, b] += As.sum(1); s[1:, b] += As @ Ys; w[1:, b] += As @ Ws
        res.append((i, j, ks, n, s, w))
    return res

def run(market, iv):
    t0 = time.time(); D = sub(S.prep(market, iv)); bar = D["bar"]; cost = S.COST[market]; T, N = D["C"].shape; nd = D["nd"]
    Ms = [max(1, h // bar) for h in HOLDS[bar]]; t = np.arange(T); e = np.minimum(t + 1, T - 1)
    elig = (D["pos"] >= 1)[:, None] & (D["rem"] >= max(2, int(np.ceil(5 / bar))))[:, None] & (D["V"] > 0) & (D["V"][e] > 0) & np.isfinite(D["O"][e]) & np.isfinite(D["C"])
    if market == "KR": elig &= ~(D["O"][e] >= D["prevc"] * 1.29)
    G["D"] = D; base = outcomes(D, None, None, Ms); elig &= np.isfinite(base[max(Ms)])
    ts, ns = np.nonzero(elig); ncell = len(ts); print(f"[{market} {iv}] days={nd} tickers={N} bars={T} cells={ncell:,}", flush=True)
    exits = [(tp, sl, h) for tp in TPS for sl in SLS for h in HOLDS[bar]]; E = len(exits); Y = np.zeros((ncell, E), np.float16)
    with mp.get_context("fork").Pool(4) as pool:
        for tp, sl, o in pool.imap_unordered(_out_job, [(tp, sl, Ms, elig) for tp in TPS for sl in SLS]):
            for h, M in zip(HOLDS[bar], Ms): Y[:, exits.index((tp, sl, h))] = o[M]
    print("  outcomes", round(time.time() - t0), "s", flush=True)
    cd = conditions(D); cat = [c[0] for c in cd]; A = np.stack([np.asarray(c[2], bool)[ts, ns] for c in cd]); nc = len(cd)
    dcell = D["dcode"][ts]; b1, b2 = nd // 3, 2 * nd // 3; bnd = np.searchsorted(dcell, [0, b1, b2, nd])
    G.update(A=A, Y=Y, cat=cat, bnd=bnd, E=E, cost=cost)
    pairs = [(i, -1) for i in range(nc)] + [(i, j) for i in range(nc) for j in range(i + 1, nc) if cat[i] != cat[j]]
    order = np.argsort([-int((A[i] & A[j]).sum()) if j >= 0 else -int(A[i].sum()) for i, j in pairs]); chunks = [[pairs[x] for x in order[c::64]] for c in range(64)]
    combos = []; Ns = []; Ss = []; Ws = []
    with mp.get_context("fork").Pool(4) as pool:
        for res in pool.imap_unordered(_work, chunks):
            for i, j, ks, n, s, w in res:
                keys = [(i,) if j < 0 else (i, j)] + [(i, j, int(k)) for k in ks]
                combos += keys; Ns.append(n); Ss.append(s.astype(np.float32)); Ws.append(w.astype(np.float32))
    out = dict(market=market, iv=iv, days=D["days"], bounds=[D["days"][b1], D["days"][b2]], tickers=N, cost=cost, exits=exits, conds=[(c[0], c[1]) for c in cd], cond_n=A.sum(1).tolist(), ncell=ncell,
               combos=combos, n=np.concatenate(Ns), s=np.concatenate(Ss), w=np.concatenate(Ws), base_n=np.diff(bnd), base_s=np.stack([Y[bnd[b]:bnd[b + 1]].astype(np.float32).sum(0, dtype=np.float64) for b in range(3)]))
    pickle.dump(out, open(f"out/bf_{market}_{iv}.pkl", "wb"), protocol=4)
    print(f"  done combos={len(combos):,} x exits={E} = {len(combos)*E:,} variants, {round(time.time()-t0)} s", flush=True)

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
