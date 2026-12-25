"""2단계: 최종 후보 정밀 검증."""
import json, sys, warnings
import numpy as np
import pandas as pd
from scan import prepare, CFG, HORIZONS

warnings.filterwarnings("ignore")
CFG["USETF"] = dict(cost=0.0010, min_price=5.0, min_tv=1e7, bounds=CFG["US"]["bounds"])
CFG["KRETF"] = dict(cost=0.0010, min_price=1000.0, min_tv=3e8, bounds=CFG["KR"]["bounds"])  # ETF는 거래세 없음

FINAL = {
    "US": [
        ("U1", "rsi14<40|obv>ma|rs63_top20", 20, "강한 종목의 눌림 (RSI14<40 + OBV 우상향 + 상대강도 상위)"),
        ("U2", "rsi2<10|mfi<20|rs63_top20", 5, "강한 종목의 단기 과매도 (RSI2<10 + MFI<20 + 상대강도 상위)"),
        ("U3", "rsi2<5|macd_hist_turn|mfi<20", 10, "과매도 + MACD 히스토그램 개선"),
        ("U4", "ret5<-7|mkt_down3|mom6m>20", 5, "시장 3일 연속 하락 중 급락한 주도주"),
        ("U5", "low20|ret20<-15|mom6m>20", 5, "6개월 주도주의 20일 급락"),
        ("U6", "bb_reentry|adx>25_up", 20, "상승추세 중 볼린저 하단 재진입"),
        ("U7", "c>ma200|wr<-90|mkt<ma200", 5, "약세장 속 200일선 위 종목의 과매도"),
        ("U8", "c>ma200|rsi2<10|mkt_rsi2<10", 5, "지수·종목 동시 단기 과매도 (200일선 위)"),
        ("U9", "c>ma200|bb<lower|mkt_rsi2<10", 5, "지수 과매도 + 볼린저 하단 이탈 (200일선 위)"),
    ],
    "KR": [
        ("K1", "ret20<-15|mkt_rsi14<35|rs63_bot20", 20, "지수 공포 구간의 낙폭과대주"),
        ("K2", "rsi2<5|mkt_rsi14<35|rs63_bot20", 20, "지수 공포 구간 + 종목 RSI2<5"),
        ("K3", "ma50>ma200|vol5>1.5x|mom6m<-20", 20, "장기 상승추세 종목의 거래량 실린 급락"),
        ("K4", "ma50>ma200|low60|mom6m<-20", 20, "장기 상승추세 종목의 60일 신저가"),
        ("K5", "rsi2<25|ret5>+7|mom12_1>0", 1, "급등 후 이틀 눌림 (당일 매매)"),
        ("K6", "gapdn|adx>25_dn|mkt_rsi2<10", 10, "지수 과매도 + 하락추세 갭하락"),
        ("K7", "c>ma200|bb<lower|mkt_rsi2<10", 5, "지수 과매도 + 볼린저 하단 이탈 (200일선 위)"),
        ("K8", "rsi2<10|mfi<20|rs63_top20", 5, "강한 종목의 단기 과매도"),
        ("K9", "c>ma200|low60|adx>25_dn", 5, "200일선 위 종목의 60일 신저가"),
        ("K10", "rsi14<30|bb<lower|mom6m>20", 5, "6개월 주도주의 과매도"),
    ],
}
REFS = [
    ("R1", "rsi2<5", 5, "RSI(2) < 5 단독"),
    ("R2", "c>ma200|rsi2<10", 5, "200일선 위 + RSI(2) < 10 (코너스식)"),
    ("R3", "rsi14<30", 10, "RSI(14) < 30 단독"),
    ("R4", "bb<lower", 5, "볼린저 하단 이탈 단독"),
    ("R5", "gc5_20", 20, "5/20 골든크로스"),
    ("R6", "macd_xup", 10, "MACD 골든크로스"),
    ("R7", "high252|vol>2x", 20, "52주 신고가 + 거래량 2배"),
    ("R8", "align_up|bigup", 5, "정배열 + 장대양봉"),
    ("R9", "stoch_xup", 5, "스토캐스틱 과매도권 상향교차"),
]
EXITS = [
    dict(name="고정 보유(선정 기간)", kind="fixed"),
    dict(name="익절 +3% / 손절 없음 / 최대 20일", kind="tpsl", tp=0.03, sl=None, maxh=20),
    dict(name="익절 +5% / 손절 -10% / 최대 20일", kind="tpsl", tp=0.05, sl=0.10, maxh=20),
    dict(name="익절 +5% / 손절 -5% / 최대 20일", kind="tpsl", tp=0.05, sl=0.05, maxh=20),
    dict(name="익절 +10% / 손절 -5% / 최대 20일", kind="tpsl", tp=0.10, sl=0.05, maxh=20),
    dict(name="종가 > 5일선 회복 시 청산 / 최대 10일", kind="ma5", maxh=10),
]


def signal(P, key):
    m = P["elig"].copy()
    for k in key.split("|"):
        m &= P["conds"][k]
    return m


def sim_trades(sig, A, cost, ex, h):
    """종목별 비중복 매매. 진입: 신호 다음날 시가."""
    O, H, L, C, V, MA5 = A
    T, N = sig.shape
    out = []
    for n in range(N):
        ts = np.flatnonzero(sig[:, n])
        last = -1
        for t in ts:
            e = t + 1
            if e <= last or e >= T:
                continue
            ep = O[e, n]
            if not np.isfinite(ep) or V[e, n] <= 0 or ep / C[t, n] - 1 >= 0.25:
                continue
            if ex["kind"] == "fixed":
                x = t + h
                if x >= T or not np.isfinite(C[x, n]):
                    continue
                xp = C[x, n]
            else:
                end = min(t + ex["maxh"], T - 1)
                x, xp = end, C[end, n]
                for d in range(e, end + 1):
                    if ex["kind"] == "tpsl":
                        if ex["sl"] is not None and L[d, n] <= ep * (1 - ex["sl"]):
                            x, xp = d, min(O[d, n], ep * (1 - ex["sl"])); break
                        if H[d, n] >= ep * (1 + ex["tp"]):
                            x, xp = d, max(O[d, n], ep * (1 + ex["tp"])); break
                    elif C[d, n] > MA5[d, n]:
                        x, xp = d, C[d, n]; break
                if not np.isfinite(xp):
                    continue
            out.append((n, t, e, x, xp / ep - 1 - cost))
            last = x
    return pd.DataFrame(out, columns=["n", "t", "e", "x", "ret"])


def tstats(tr):
    if len(tr) == 0:
        return dict(n=0)
    r = tr.ret.to_numpy()
    g, l = r[r > 0].sum(), -r[r <= 0].sum()
    return dict(n=int(len(r)), wr=float((r > 0).mean()), mean=float(r.mean()), median=float(np.median(r)),
                avg_win=float(r[r > 0].mean()) if (r > 0).any() else 0.0, avg_loss=float(r[r <= 0].mean()) if (r <= 0).any() else 0.0,
                pf=float(g / l) if l > 0 else None, worst=float(r.min()), hold=float((tr.x - tr.e + 1).mean()))


def portfolio(tr, C, dates, cost, slots=10, seed=0):
    """슬롯 10개 동일비중. 빈 슬롯이 있을 때만 진입(같은 날 신호가 많으면 무작위 선택)."""
    T = C.shape[0]
    rng = np.random.default_rng(seed)
    by_e = {e: g for e, g in tr.groupby("e")}
    eq = np.ones(T); cash = 1.0; pos = {}  # n -> (shares_value_at_entry, entry_price_ref, exit_day, ret)
    taken = 0; expo = np.zeros(T)
    first = int(tr.e.min()) if len(tr) else T
    for d in range(first, T):
        equity_prev = eq[d - 1] if d > first else 1.0
        if d in by_e:
            g = by_e[d]
            free = slots - len(pos)
            if free > 0:
                idx = rng.permutation(len(g))[:free]
                for i in idx:
                    row = g.iloc[i]
                    if int(row.n) in pos:
                        continue
                    size = equity_prev / slots
                    if size > cash + 1e-12:
                        size = max(cash, 0)
                    if size <= 0:
                        break
                    cash -= size
                    pos[int(row.n)] = [size, int(row.x), float(row.ret), int(row.e)]
                    taken += 1
        val = cash
        for n, (size, x, ret, e) in list(pos.items()):
            if d >= x:
                cash += size * (1 + ret); val += size * (1 + ret); del pos[n]
            else:
                # 보유 중 평가: 진입일 종가 기준 누적 (시가 진입 → 진입일 종가까지의 수익은 청산 시 반영, 근사)
                c0 = C[e, n]; cd = C[d, n]
                val += size * (cd / c0 if np.isfinite(cd) and np.isfinite(c0) and c0 > 0 else 1.0)
        eq[d] = val
        expo[d] = len(pos) / slots
    s = pd.Series(eq[first:], index=dates[first:])
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    dd = (s / s.cummax() - 1).min()
    dr = s.pct_change().dropna()
    return dict(cagr=float(s.iloc[-1] ** (1 / yrs) - 1), mdd=float(dd), exposure=float(expo[first:].mean()), taken=int(taken),
                sharpe=float(dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 0 else 0.0,
                start=str(s.index[0].date()), curve=[[str(d.date()), round(float(v), 4)] for d, v in s.resample("ME").last().items()])


def day_table(sig, fwd, dates, h):
    """신호일 단위 통계: 날짜별 승률/평균, 연도별, 에피소드."""
    r = fwd[h]
    ok = sig & np.isfinite(r)
    cnt = ok.sum(1); d = cnt > 0
    wr_d = (ok & (r > 0)).sum(1)[d] / cnt[d]
    mean_d = np.where(ok, np.nan_to_num(r), 0).sum(1)[d] / cnt[d]
    idx = np.flatnonzero(d)
    df = pd.DataFrame(dict(i=idx, date=dates[idx], n=cnt[d], wr=wr_d, mean=mean_d))
    if len(df) == 0:
        return df, [], dict(n=0)
    df["year"] = df.date.dt.year
    yearly = [dict(year=int(y), days=int(len(g)), trades=int(g.n.sum()), dwr=float(g.wr.mean()), dmean=float(g["mean"].mean()))
              for y, g in df.groupby("year")]
    # 에피소드: 신호일 간격이 h 거래일을 넘으면 새 에피소드
    ep = (df.i.diff().fillna(1e9) > h).cumsum()
    eg = df.groupby(ep).agg(start=("date", "first"), days=("i", "size"), trades=("n", "sum"), mean=("mean", "mean"), wr=("wr", "mean"))
    episodes = dict(n=int(len(eg)), win=float((eg["mean"] > 0).mean()), mean=float(eg["mean"].mean()),
                    worst=[dict(start=str(r_["start"].date()), days=int(r_["days"]), mean=float(r_["mean"])) for _, r_ in eg.nsmallest(3, "mean").iterrows()])
    return df, yearly, episodes


def run(market):
    P = prepare(market)
    p = P["panel"]; C = p["C"]; dates = C.index
    A = tuple(p[k].to_numpy() for k in "OHLCV") + (C.rolling(5).mean().to_numpy(),)
    cost = P["cfg"]["cost"]
    PE = prepare(market + "ETF"); pe = PE["panel"]
    AE = tuple(pe[k].to_numpy() for k in "OHLCV") + (pe["C"].rolling(5).mean().to_numpy(),)
    T1 = pd.read_pickle(f"out/table_{market}.pkl")
    T1["kset"] = T1.key.map(lambda s: frozenset(s.split("|")))
    out = dict(market=market, strategies=[], dates=[str(dates[0].date()), str(dates[-1].date())], n_tickers=int(C.shape[1]),
               n_etf=int(pe["C"].shape[1]), cost=cost)
    # 기준선: 무작위 진입에 같은 청산 규칙을 적용
    rng = np.random.default_rng(1)
    base_sig = P["elig"] & (rng.random(P["elig"].shape) < (0.01 if market == "US" else 0.02))
    out["baseline_exits"] = []
    for ex in EXITS:
        for h in ((1, 5, 10, 20) if ex["kind"] == "fixed" else (0,)):
            s = tstats(sim_trades(base_sig, A, cost, ex, h))
            s["exit"] = ex["name"] + (f" {h}일" if h else ""); out["baseline_exits"].append(s)
    for sid, key, h, title in FINAL[market] + REFS:
        sig = signal(P, key)
        row = T1[(T1.kset == frozenset(key.split("|"))) & (T1.h == h)].iloc[0]
        _, yearly, episodes = day_table(sig, P["fwd"], dates, h)
        st = dict(id=sid, key=key, h=h, title=title, label=row.label, ref=sid.startswith("R"),
                  s1={k: float(row[k]) for k in ["days_all", "n_all", "dwr_all", "base_dwr_all", "wr_all", "dmean_all", "base_dmean_all", "dt_all", "pf_all",
                                                 "edge_p1", "edge_p2", "edge_p3", "dwr_p1", "dwr_p2", "dwr_p3", "days_p1", "days_p2", "days_p3",
                                                 "dwr_tr", "dwr_te", "base_dwr_tr", "base_dwr_te", "days_tr", "days_te", "dmean_tr", "dmean_te"]},
                  yearly=yearly, episodes=episodes, exits=[])
        trades_fixed = None
        for ex in EXITS:
            tr = sim_trades(sig, A, cost, ex, h)
            s = tstats(tr); s["exit"] = ex["name"] if ex["kind"] != "fixed" else f"고정 {h}일 보유"
            st["exits"].append(s)
            if ex["kind"] == "fixed":
                trades_fixed = tr
        st["portfolio"] = portfolio(trades_fixed, A[3], dates, cost) if len(trades_fixed) else None
        # ETF 유니버스(생존편향 없음) 재검증
        try:
            sige = signal(PE, key)
            edf, _, eep = day_table(sige, PE["fwd"], pe["C"].index, h)
            r = PE["fwd"][h]; okb = PE["elig"] & np.isfinite(r)
            cb = okb.sum(1); db = cb > 0
            base = float(((okb & (r > 0)).sum(1)[db] / cb[db]).mean())
            st["etf"] = dict(days=int(len(edf)), trades=int(edf.n.sum()) if len(edf) else 0, dwr=float(edf.wr.mean()) if len(edf) else None,
                             dmean=float(edf["mean"].mean()) if len(edf) else None, base_dwr=base, episodes=eep.get("n", 0))
        except Exception as e:  # noqa
            st["etf"] = dict(error=str(e)[:100])
        out["strategies"].append(st)
        pf = st["portfolio"] or {}
        print(f"{sid:4s} h={h:2d} dWR {row.dwr_all:.3f} (base {row.base_dwr_all:.3f}) ep={episodes['n']} epwin={episodes['win']:.2f} | "
              f"trades {st['exits'][0]['n']} wr {st['exits'][0]['wr']:.3f} mean {st['exits'][0]['mean']*100:.2f}% | port CAGR {pf.get('cagr',0)*100:.1f}% MDD {pf.get('mdd',0)*100:.0f}% expo {pf.get('exposure',0):.2f} | "
              f"ETF days {st['etf'].get('days')} dWR {st['etf'].get('dwr')} base {st['etf'].get('base_dwr')}", flush=True)
    idx = p["idx"].dropna()
    out["index_curve"] = [[str(d.date()), round(float(v), 4)] for d, v in idx.resample("ME").last().items()]
    json.dump(out, open(f"out/stage2_{market}.json", "w"), ensure_ascii=False)
    return out


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
