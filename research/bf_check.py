import numpy as np, pickle, bf_scalp as B, intraday_scan as S, scalp as SC, warnings
warnings.filterwarnings("ignore")
# 1) 전체 패널 청산 계산 vs 이벤트 단위 계산(scalp.outcome) 일치 확인
D = B.sub(S.prep("US", "5m")); T, N = D["C"].shape
rng = np.random.default_rng(0); t = np.arange(T)
ok = (D["rem"] >= 2)[:, None] & (D["V"] > 0) & np.isfinite(D["C"]) & np.isfinite(D["O"][np.minimum(t + 1, T - 1)])
ts, ns = np.nonzero(ok); k = rng.choice(len(ts), 50000, replace=False); ts, ns = ts[k], ns[k]
for tp, sl, M in [(0.01, 0.01, 3), (0.005, None, 12), (None, 0.02, 6), (0.03, 0.02, 12), (None, None, 1)]:
    a = B.outcomes(D, tp, sl, [M])[M][ts, ns]; W = SC.windows(D, ts, ns, M)
    b = SC.outcome(W, tp if tp else 9.0, sl, M)[0]; print(tp, sl, M, "max abs diff", float(np.nanmax(np.abs(a - b))), "n", int(np.isfinite(a).sum()))
