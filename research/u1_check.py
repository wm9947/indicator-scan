import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
import profit as pf
from stage2 import prepare, FINAL
sid, key, h, title = FINAL["US"][0]; print(sid, key, h, title)
P = prepare("US"); p = P["panel"]; C = p["C"]; dates = C.index; O = p["O"].to_numpy(); Cn = C.to_numpy(); cost = P["cfg"]["cost"]; T = len(dates)
E = prepare("USETF")["panel"]; SO = E["O"]["SPY"].reindex(dates).ffill().to_numpy(); SC = E["C"]["SPY"].reindex(dates).ffill().to_numpy()
first = int(np.argmax(P["elig"].any(1))); test0 = int(np.searchsorted(dates.to_numpy(), np.datetime64(P["cfg"]["bounds"][1]))); b0 = int(np.searchsorted(dates.to_numpy(), np.datetime64(P["cfg"]["bounds"][0])))
cands = pf.candidates(P, [(sid, key, h)])
# 거래 단위 통계 (모든 신호, 겹침 허용) vs 같은 날 SPY 20일 보유
rows = []
for e, lst in cands.items():
    for n, x, _ in lst:
        rows.append((e, Cn[x, n] / O[e, n] - 1 - cost, SC[x] / SO[e] - 1))
df = pd.DataFrame(rows, columns=["e", "net", "spy"]).dropna(); df["per"] = np.where(df.e < b0, "P1 2006-12", np.where(df.e < test0, "P2 2013-19", "P3 2020-26"))
g = df.groupby("per").agg(signals=("net", "size"), days=("e", "nunique"), mean=("net", "mean"), median=("net", "median"), wr=("net", lambda s: (s > 0).mean()), spy_same=("spy", "mean"), worst=("net", "min"))
print(g.round(4).to_string()); print("all", len(df), df.net.mean().round(4), "spy same windows", df.spy.mean().round(4), "excess t (day-clustered):")
dm = (df.net - df.spy).groupby(df.e).mean(); print("  day-mean excess %.4f t=%.2f days=%d" % (dm.mean(), dm.mean() / dm.std() * np.sqrt(len(dm)), len(dm)))
for per, d in df.groupby("per"):
    dm = (d.net - d.spy).groupby(d.e).mean(); print("  ", per, "excess %.4f t=%.2f" % (dm.mean(), dm.mean() / dm.std() * np.sqrt(len(dm))))
yr = df.groupby(dates[df.e].year).agg(n=("net", "size"), mean=("net", "mean"), spy=("spy", "mean")); print(yr.round(3).T.to_string())

def sim(start, end, seed, idle_spy):
    rng = np.random.default_rng(seed); cash = 1.0; pos = {}; eq = []
    for d in range(start, end + 1):
        if idle_spy and d > start: cash *= SO[d] / SC[d - 1]          # 밤사이 SPY
        if d in cands and len(pos) < 10:
            lst = cands[d]; equity = cash + sum(sh * px for sh, x, px in pos.values())
            for i in rng.permutation(len(lst)):
                if len(pos) >= 10: break
                n, x, _ = lst[i]
                if n in pos or x > end: continue
                size = min(equity / 10, cash)
                if size <= 1e-9: break
                cash -= size; pos[n] = [size / O[d, n], x, O[d, n]]
        if idle_spy: cash *= SC[d] / SO[d]                              # 장중 SPY
        val = cash
        for n in list(pos):
            sh, x, px = pos[n]
            if np.isfinite(Cn[d, n]): px = Cn[d, n]; pos[n][2] = px
            if d >= x: cash += sh * px * (1 - cost); val += sh * px * (1 - cost); del pos[n]
            else: val += sh * px
        eq.append(val)
    return pd.Series(eq, index=dates[start:end + 1])
def rep(name, s):
    yrs = (s.index[-1] - s.index[0]).days / 365.25; print(f"{name:42s} x{s.iloc[-1]:.2f} CAGR {100*(s.iloc[-1]**(1/yrs)-1):.1f}% MDD {100*(s/s.cummax()-1).min():.0f}%")
for nm, st in (("전체 2006~", first), ("검증 2020~", test0)):
    for idle in (False, True):
        ss = [sim(st, T - 1, k, idle) for k in range(20)]; fin = sorted(ss, key=lambda s: s.iloc[-1])
        rep(f"{nm} U1 단독, 쉬는 돈 {'SPY' if idle else '현금'}", fin[10]); print("     range x%.2f ~ x%.2f" % (fin[0].iloc[-1], fin[-1].iloc[-1]))
    spy = pd.Series(SC[st:], index=dates[st:]) / SO[st]; rep(f"{nm} SPY 보유", spy)
