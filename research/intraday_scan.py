"""급등주 추격매수(분봉) 이벤트 스터디.
신호: t 봉 종가 기준 급등 조건 충족 -> 다음 봉 시가 매수 -> M봉 뒤 종가(또는 당일 마지막 봉) 매도. 당일 청산만.
같은 종목·같은 신호는 30분 동안 재진입하지 않음."""
import sys, os, glob, json, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
COST = {"US": 0.0010, "KR": 0.0030}
MINTV = {"US": 2e7, "KR": 5e8}; MINPX = {"US": 5, "KR": 1000}

def load(market, iv):
    fp = f"data/intra/{market}_{iv}_panel.pkl"
    if os.path.exists(fp): return pd.read_pickle(fp)
    d = {}
    for f in glob.glob(f"data/intra/{market}_{iv}/*.pkl"):
        x = pd.read_pickle(f); x = x[x.index.second == 0]
        d[os.path.basename(f)[:-4]] = x[~x.index.duplicated()]
    idx = pd.Index(sorted(set().union(*[x.index for x in d.values()])))
    cov = pd.Series(0, index=idx)
    for x in d.values(): cov[x.index] += 1
    idx = idx[(cov >= 0.03 * len(d)).values]
    P = {k: pd.DataFrame({t: x[k] for t, x in d.items()}).reindex(idx).astype("float32") for k in ("open", "high", "low", "close", "volume")}
    pd.to_pickle(P, fp); return P

def prep(market, iv):
    P = load(market, iv); idx = P["close"].index; bar = 1 if iv == "1m" else 5
    day = idx.normalize(); dcode = pd.factorize(day)[0]; T, N = P["close"].shape
    C = P["close"].groupby(dcode).ffill().to_numpy(); V = P["volume"].fillna(0).to_numpy()
    O = P["open"].to_numpy(); O = np.where(np.isfinite(O), O, C); H = P["high"].to_numpy(); H = np.where(np.isfinite(H), H, C); L = P["low"].to_numpy(); L = np.where(np.isfinite(L), L, C)
    nd = dcode.max() + 1
    first = np.array([np.argmax(dcode == k) for k in range(nd)]); last = np.array([T - 1 - np.argmax(dcode[::-1] == k) for k in range(nd)])
    pos = np.arange(T) - first[dcode]; rem = last[dcode] - np.arange(T)
    # 전일 종가, 전 5일 평균 봉당 거래량, 유동성
    dclose = np.stack([pd.DataFrame(C[first[k]:last[k] + 1]).ffill().iloc[-1].to_numpy() for k in range(nd)])
    dvol = np.stack([V[first[k]:last[k] + 1].sum(0) for k in range(nd)]); dbars = (last - first + 1)[:, None]
    dtv = dvol * dclose
    prevc = np.vstack([np.full((1, N), np.nan), pd.DataFrame(dclose).ffill().to_numpy()[:-1]])
    vbase = pd.DataFrame(dvol / dbars).rolling(5, min_periods=1).mean().shift(1).to_numpy()
    liq = (np.nanmedian(dtv, 0) >= MINTV[market]) & (np.nanmedian(dclose, 0) >= MINPX[market])
    liq &= ~np.isin(P["close"].columns, ["PARA"])                    # 합병 후 시세가 깨진 종목
    return dict(market=market, iv=iv, bar=bar, idx=idx, cols=P["close"].columns, O=O, H=H, L=L, C=C, V=V, dcode=dcode, first=first, last=last, pos=pos, rem=rem,
                prevc=prevc[dcode], vbase=vbase[dcode], liq=liq, nd=nd, days=[str(x.date()) for x in pd.unique(day)])

def fwd(D, M):
    """t 신호 -> t+1 시가 진입, 진입 봉 포함 M번째 봉 종가 청산(당일 마지막 봉에서 절단). M=None 이면 당일 종가."""
    T, N = D["C"].shape; t = np.arange(T); e = np.minimum(t + 1, T - 1)
    x = D["last"][D["dcode"]] if M is None else np.minimum(t + M, D["last"][D["dcode"]])
    r = D["C"][x] / D["O"][e] - 1
    ok = (D["rem"] >= 1)[:, None] & (D["V"][e] > 0) & np.isfinite(r)
    if D["market"] == "KR": ok &= ~(D["O"][e] >= D["prevc"] * 1.29)      # 상한가 부근은 매수 체결 불가로 간주
    return np.where(ok, r, np.nan).astype(np.float32)

def dedupe(S, cool):
    ts, ns = [], []
    for n in np.flatnonzero(S.any(0)):
        last = -10 ** 9
        for t in np.flatnonzero(S[:, n]):
            if t - last >= cool: ts.append(t); ns.append(n); last = t
    return np.array(ts, dtype=int), np.array(ns, dtype=int)

def stats(r, d, cost, nd):
    ok = np.isfinite(r); r = r[ok]; d = d[ok]
    if len(r) < 30: return None
    net = r - cost; g = pd.Series(net).groupby(d)
    dm = g.mean(); days = len(dm)
    return dict(n=int(len(r)), days=int(days), gross=float(r.mean()), net=float(net.mean()), med=float(np.median(net)), wr=float((net > 0).mean()), wr_gross=float((r > 0).mean()),
                dmean=float(dm.mean()), dpos=float((dm > 0).mean()), dwr=float(g.apply(lambda x: (x > 0).mean()).mean()),
                t=float(dm.mean() / dm.std() * np.sqrt(days)) if days > 2 and dm.std() > 0 else 0.0, worst=float(net.min()), best=float(net.max()))

def tpsl(D, ts, ns, tp, sl, maxb, cost):
    out = np.full(len(ts), np.nan)
    for i, (t, n) in enumerate(zip(ts, ns)):
        e = t + 1; end = min(t + maxb, D["last"][D["dcode"][t]])
        if e > end or D["V"][e, n] <= 0: continue
        ep = D["O"][e, n]; xp = D["C"][end, n]
        for b in range(e, end + 1):
            if D["L"][b, n] <= ep * (1 - sl): xp = min(D["O"][b, n], ep * (1 - sl)); break
            if D["H"][b, n] >= ep * (1 + tp): xp = max(D["O"][b, n], ep * (1 + tp)); break
        out[i] = xp / ep - 1
    return out

def run(market, iv):
    D = prep(market, iv); bar = D["bar"]; cost = COST[market]; C, V = D["C"], D["V"]; T, N = C.shape
    print(f"[{market} {iv}] bars={T} tickers={N} liquid={int(D['liq'].sum())} days={D['nd']} {D['days'][0]}~{D['days'][-1]}", flush=True)
    def ret(nb):
        r = np.full_like(C, np.nan); r[nb:] = C[nb:] / C[:-nb] - 1; r[D["pos"] < nb] = np.nan; return r
    def vsum(nb):
        cs = np.cumsum(V, 0); s = cs.copy(); s[nb:] = cs[nb:] - cs[:-nb]; s[D["pos"] < nb - 1] = np.nan; return s / nb
    daychg = C / D["prevc"] - 1
    late = 15 // bar + (2 if market == "KR" else 0)
    base_ok = D["liq"][None, :] & (D["rem"] >= max(late, 2))[:, None] & np.isfinite(C) & (D["pos"] >= 1)[:, None]
    surges = {}
    grid = [(1, .01), (1, .02), (3, .02), (3, .03), (5, .03), (5, .05), (10, .05)] if bar == 1 else [(1, .02), (1, .03), (1, .05), (2, .03), (2, .05), (3, .05)]
    for nb, x in grid: surges[f"{nb*bar}분 +{x*100:.0f}%"] = (ret(nb) >= x, nb)
    # 등락률 돌파: 당일 처음으로 전일 대비 +Y% 를 넘은 순간
    runmax = pd.DataFrame(daychg).groupby(D["dcode"]).cummax().shift(1).to_numpy().copy(); runmax[D["pos"] == 0] = -1
    for y in (.05, .10, .15, .20): surges[f"전일 대비 +{y*100:.0f}% 첫 돌파"] = ((daychg >= y) & ~(runmax >= y), 3 if bar == 1 else 1)
    hi = pd.DataFrame(D["H"]).groupby(D["dcode"]).cummax().shift(1).to_numpy().copy(); hi[D["pos"] == 0] = np.inf
    surges["당일 고가 돌파 & 전일 대비 +3% 이상"] = ((C > hi) & (daychg >= .03), 3 if bar == 1 else 1)
    holds = ([1, 3, 5, 10, 30, 60] if bar == 1 else [1, 2, 3, 6, 12]) + [None]
    F = {M: fwd(D, M) for M in holds}
    hname = lambda M: "당일 종가" if M is None else f"{M*bar}분"
    tod = np.where(D["pos"] < 30 // bar, 0, np.where(D["rem"] <= 60 // bar, 2, 1)); TOD = ["장 초반 30분", "장중", "마감 전 1시간"]
    rows = []
    # 기준선: 조건 없이 아무 때나 진입
    for M in holds:
        r = np.where(base_ok, F[M], np.nan); sub = np.isfinite(r); rr = r[sub]; dd = np.broadcast_to(D["dcode"][:, None], r.shape)[sub]
        if len(rr) > 2_000_000:
            k = np.random.default_rng(0).choice(len(rr), 2_000_000, replace=False); rr, dd = rr[k], dd[k]
        s = stats(rr, dd, cost, D["nd"]); s.update(sig="기준선 (무작위 시점)", vol="-", dayf="-", tod="전체", hold=hname(M), base=True); rows.append(s)
    events = {}
    for sname, (S, nb) in surges.items():
        vr = vsum(nb) / D["vbase"]
        for vname, vmask in (("제한 없음", True), ("거래량 3배 이상", vr >= 3), ("거래량 5배 이상", vr >= 5)):
            for dname, dmask in (("제한 없음", True), ("전일 대비 +5% 이상", daychg >= .05)):
                if dname != "제한 없음" and "전일 대비" in sname: continue
                ts, ns = dedupe(S & base_ok & vmask & dmask, 30 // bar)
                if len(ts) < 30: continue
                events[(sname, vname, dname)] = (ts, ns)
                for M in holds:
                    r = F[M][ts, ns]
                    for tn, tm in [("전체", np.ones(len(ts), bool))] + [(TOD[k], tod[ts] == k) for k in range(3)]:
                        s = stats(r[tm], D["dcode"][ts][tm], cost, D["nd"])
                        if s: s.update(sig=sname, vol=vname, dayf=dname, tod=tn, hold=hname(M), base=False); rows.append(s)
    df = pd.DataFrame(rows)
    # 익절/손절 변형: 대표 신호 몇 개
    tps = []
    for key in list(events):
        if key[2] != "제한 없음" or key[1] == "거래량 5배 이상": continue
        ts, ns = events[key]
        if len(ts) > 60000: continue
        for tp, sl in ((.02, .01), (.03, .02), (.01, .02), (.05, .03)):
            s = stats(tpsl(D, ts, ns, tp, sl, 60 // bar, cost), D["dcode"][ts], cost, D["nd"])
            if s: s.update(sig=key[0], vol=key[1], exit=f"익절 +{tp*100:.0f}% / 손절 -{sl*100:.0f}% / 최대 60분"); tps.append(s)
    # 표본 내/외: 앞쪽 날짜 2/3 로 고르고 뒤쪽 1/3 로 검증
    cut = int(D["nd"] * 2 / 3); split = []
    for key, (ts, ns) in events.items():
        dd = D["dcode"][ts]
        for M in holds:
            r = F[M][ts, ns]; a = stats(r[dd < cut], dd[dd < cut], cost, D["nd"]); b = stats(r[dd >= cut], dd[dd >= cut], cost, D["nd"])
            if a and b: split.append(dict(sig=key[0], vol=key[1], dayf=key[2], hold=hname(M), n_a=a["n"], net_a=a["net"], wr_a=a["wr"], n_b=b["n"], net_b=b["net"], wr_b=b["wr"], dpos_b=b["dpos"]))
    out = dict(market=market, iv=iv, days=D["days"], n_tickers=int(D["liq"].sum()), cost=cost, rows=rows, tpsl=tps, split=split, cut_day=D["days"][cut])
    json.dump(out, open(f"out/intra_{market}_{iv}.json", "w"), ensure_ascii=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 40)
    b = df[df.base]; print(b[["hold", "n", "gross", "net", "wr", "wr_gross"]].round(5).to_string())
    a = df[(~df.base) & (df.tod == "전체")]
    print("variants:", len(df), "| share with net mean > 0:", round((a.net > 0).mean(), 3), "| gross > 0:", round((a.gross > 0).mean(), 3))
    cols = ["sig", "vol", "dayf", "hold", "n", "days", "gross", "net", "wr", "dpos", "t", "worst"]
    print(a[(a.vol == "제한 없음") & (a.dayf == "제한 없음") & a.hold.isin([hname(holds[0]), hname(holds[2]), hname(holds[4]), "당일 종가"])][cols].round(4).to_string())
    print("TOP by net (n>=100):"); print(a[a.n >= 100].sort_values("net", ascending=False).head(12)[cols].round(4).to_string())
    sp = pd.DataFrame(split); sp = sp[(sp.n_a >= 100) & (sp.n_b >= 40)]
    top = sp.sort_values("net_a", ascending=False).head(20)
    print(f"SPLIT (cut {D['days'][cut]}): top20 by first-part net {top.net_a.mean()*100:.3f}% -> later {top.net_b.mean()*100:.3f}% ; wr {top.wr_a.mean():.3f}->{top.wr_b.mean():.3f}; all variants later net {sp.net_b.mean()*100:.3f}%")
    print(pd.DataFrame(tps).sort_values("net", ascending=False).head(6)[["sig", "vol", "exit", "n", "net", "wr", "dpos"]].round(4).to_string() if tps else "no tpsl")

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
