"""1단계 스캔 결과 -> 조합 x 보유기간 지표 테이블.

핵심 지표 (날짜 단위, 폭락 직후 며칠에 몰린 신호가 과대평가되지 않도록):
  dwr  = 신호 발생일마다 그날 신호들의 승률을 구해 날짜별로 동일가중 평균  ("하루에 신호 하나를 무작위로 골랐을 때의 승률")
  dmean= 신호 발생일의 동일가중 바스켓 평균 수익률의 평균
  dt   = dmean 의 t-값 (날짜 단위)
  days = 신호가 1개 이상 나온 날짜 수
train = P1+P2 (선정용), test = P3 (검증용)
"""
import pickle
import numpy as np
import pandas as pd

MIN_DAYS_TR = {"US": 200, "KR": 120}
MIN_DAYS_TE = {"US": 80, "KR": 60}


def load(market):
    res = pickle.load(open(f"out/scan_{market}.pkl", "rb"))
    nC = len(res["combos"]); nH = len(res["horizons"])
    S = res["stats"].astype(np.float64).reshape(nC, nH, 3, 5)
    return res, S, res["dstats"].astype(np.float64), res["days"].astype(np.float64)


def _trade(x):
    n = x[..., 0]; nn = np.maximum(n, 1)
    mean = x[..., 2] / nn
    return n, x[..., 1] / nn, mean, x[..., 4] / np.maximum(x[..., 4] - x[..., 2], 1e-9)


def _day(d, days):
    dd = np.maximum(days, 1)
    mean = d[..., 0] / dd
    sd = np.sqrt(np.maximum(d[..., 1] / dd - mean ** 2, 1e-12))
    return d[..., 3] / dd, mean, mean / sd * np.sqrt(dd), d[..., 2] / dd  # dwr, dmean, dt, basket-win-day share


def table(market):
    res, S, D, days = load(market)
    names, meta, combos = res["names"], res["meta"], res["combos"]
    B = res["base"].reshape(len(res["horizons"]), 3, 5); BD = res["base_d"].astype(np.float64); Bdays = res["base_days"].astype(np.float64)
    frames = []
    for hi, h in enumerate(res["horizons"]):
        cols = dict(cid=np.arange(len(S)), h=h)
        for nm, sl in (("tr", slice(0, 2)), ("te", slice(2, 3)), ("all", slice(0, 3))):
            n, wr, mean, pf = _trade(S[:, hi, sl].sum(1))
            dy = days[:, sl].sum(1)
            dwr, dmean, dt, bwd = _day(D[:, hi, sl].sum(1), dy)
            cols.update({f"n_{nm}": n, f"wr_{nm}": wr, f"mean_{nm}": mean, f"pf_{nm}": pf, f"days_{nm}": dy,
                         f"dwr_{nm}": dwr, f"dmean_{nm}": dmean, f"dt_{nm}": dt, f"bwd_{nm}": bwd})
            bdy = Bdays[sl].sum()
            bdwr, bdmean, _, _ = _day(BD[hi, sl].sum(0), bdy)
            cols[f"base_dwr_{nm}"] = bdwr; cols[f"base_dmean_{nm}"] = bdmean
            bn, bwr, bmean, _ = _trade(B[hi, sl].sum(0))
            cols[f"base_wr_{nm}"] = bwr
        for s in range(3):
            cols[f"dwr_p{s+1}"] = D[:, hi, s, 3] / np.maximum(days[:, s], 1)
            cols[f"days_p{s+1}"] = days[:, s]
        frames.append(pd.DataFrame(cols))
    df = pd.concat(frames, ignore_index=True)
    df["k"] = (combos[df.cid.values] >= 0).sum(1)
    labs = [" + ".join(meta[names[i]][1] for i in c if i >= 0) for c in combos]
    keys = ["|".join(names[i] for i in c if i >= 0) for c in combos]
    df["label"] = [labs[c] for c in df.cid.values]
    df["key"] = [keys[c] for c in df.cid.values]
    df["edge_tr"] = df.dwr_tr - df.base_dwr_tr
    df["edge_te"] = df.dwr_te - df.base_dwr_te
    df["edge_all"] = df.dwr_all - df.base_dwr_all
    return res, df


def eligible(market, df):
    return df[(df.days_tr >= MIN_DAYS_TR[market]) & (df.days_te >= MIN_DAYS_TE[market]) & (df.days_p1 >= 30) & (df.days_p2 >= 30)]


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 80); pd.set_option("display.max_rows", 300)
    for market in sys.argv[1:]:
        res, df = table(market)
        print(f"\n===== {market}  {res['dates']}  tickers={res['n_tickers']} cells={res['n_cells']:,} combos={len(res['combos']):,} bounds={res['bounds']} base_days={res['base_days']}")
        print(df.groupby("h")[["base_wr_tr", "base_wr_te", "base_dwr_tr", "base_dwr_te", "base_dmean_tr", "base_dmean_te"]].first().round(4))
        d = eligible(market, df)
        print("eligible combo-horizons:", len(d), "of", len(df), "| unique combos", d.cid.nunique())
        print("corr(train dWR, test dWR) =", round(d.dwr_tr.corr(d.dwr_te), 3), " corr(edge) =", round(d.edge_tr.corr(d.edge_te), 3))
        for h in res["horizons"]:
            dh = d[d.h == h].sort_values("dwr_tr", ascending=False)
            top = dh.head(100)
            print(f"h={h:2d}: top100 by train dWR: train {top.dwr_tr.mean():.3f} -> test {top.dwr_te.mean():.3f} (base tr {top.base_dwr_tr.iloc[0]:.3f} te {top.base_dwr_te.iloc[0]:.3f}); dmean train {top.dmean_tr.mean()*100:.2f}% -> test {top.dmean_te.mean()*100:.2f}%; share test>base {np.mean(top.dwr_te>top.base_dwr_te):.2f}")
        cols = ["h", "label", "days_tr", "n_tr", "dwr_tr", "dmean_tr", "dt_tr", "days_te", "n_te", "dwr_te", "dmean_te", "dt_te"]
        print(d[d.dmean_tr > 0].sort_values("dwr_tr", ascending=False).head(45)[cols].round(4).to_string())
