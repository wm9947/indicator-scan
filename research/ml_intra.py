"""분봉(5분) 무작위 진입 학습: 앞 40거래일로 학습, 뒤 20거래일로 검증."""
import sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import lightgbm as lgb
from sklearn.tree import DecisionTreeRegressor, _tree
import intraday_scan as S, bf_scalp as B
from ml_state import dstat
HOLD = {"15분": 3, "30분": 6, "60분": 12}

def features(D):
    bar = D["bar"]; O, H, L, C, V = D["O"], D["H"], D["L"], D["C"], D["V"]; T, N = C.shape; dc = D["dcode"]; pos, rem = D["pos"], D["rem"]
    def ret(nb):
        r = np.full_like(C, np.nan); r[nb:] = C[nb:] / C[:-nb] - 1; r[pos < nb] = np.nan; return r
    Cf = pd.DataFrame(C).ffill(); gb = lambda a: pd.DataFrame(a).groupby(dc); F = {}; lab = {}
    def add(k, name, a): F[k] = np.asarray(a, np.float32); lab[k] = name
    daychg = C / D["prevc"] - 1; dopen = gb(O).transform("first").to_numpy()
    for nb, nm in ((1, "5분"), (3, "15분"), (6, "30분"), (12, "60분")): add(f"r{nb}", f"{nm} 수익률", ret(nb))
    add("daychg", "전일 대비 등락률", daychg); add("gap", "시가 갭", dopen / D["prevc"] - 1); add("fromopen", "시가 대비", C / dopen - 1)
    vwap = gb((H + L + C) / 3 * V).cumsum().to_numpy() / np.maximum(gb(V).cumsum().to_numpy(), 1); add("vwapd", "VWAP 대비", C / vwap - 1)
    dhi = gb(H).cummax().to_numpy(); dlo = gb(L).cummin().to_numpy(); add("rngpos", "당일 범위 내 위치", (C - dlo) / np.where(dhi > dlo, dhi - dlo, np.nan)); add("fromhi", "당일 고점 대비", C / dhi - 1); add("fromlo", "당일 저점 대비", C / dlo - 1); add("dayrange", "당일 변동폭", (dhi - dlo) / C)
    nbars = (D["last"] - D["first"] + 1)[dc][:, None]; add("vr", "봉 거래량 배율", V / D["vbase"]); add("relcum", "누적 거래량/평소 하루치", gb(V).cumsum().to_numpy() / (D["vbase"] * nbars))
    d = Cf.diff()
    for n in (14, 6):
        u = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); l = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean(); add(f"rsi{n}", f"RSI({n})", (100 - 100 / (1 + u / l)).to_numpy())
    ma20 = Cf.rolling(20).mean().to_numpy(); sd20 = Cf.rolling(20).std().to_numpy(); ma5 = Cf.rolling(5).mean().to_numpy()
    add("bbp", "볼린저 %b", (C - (ma20 - 2 * sd20)) / np.where(sd20 > 0, 4 * sd20, np.nan)); add("dma20", "20봉 이평 이격", C / ma20 - 1); add("ma5_20", "5봉/20봉 이평", ma5 / ma20 - 1)
    r1 = (Cf / Cf.shift(1) - 1); add("ivol", "최근 12봉 변동성", r1.rolling(12).std().to_numpy())
    add("body", "봉 몸통", C / O - 1); add("brange", "봉 변동폭", (H - L) / C); add("lwick", "봉 아랫꼬리", (np.minimum(O, C) - L) / C); add("uwick", "봉 윗꼬리", (H - np.maximum(O, C)) / C)
    up = (r1 > 0).to_numpy(); dn = (r1 < 0).to_numpy(); st = np.zeros(up.shape, np.float32); run = np.zeros(N, np.float32)
    for t in range(T):
        run = np.where(up[t], np.maximum(run, 0) + 1, np.where(dn[t], np.minimum(run, 0) - 1, 0)); st[t] = run
    add("streak", "연속 상승(+)/하락(-) 봉 수", st)
    one = np.ones((1, N), np.float32); add("mins", "장 시작 후 경과(분)", (pos * bar)[:, None] * one); add("left", "장 마감까지(분)", (rem * bar)[:, None] * one)
    add("m_day", "시장 중앙값 등락률", np.nanmedian(daychg, axis=1)[:, None] * one); add("m_r15", "시장 15분 수익률", np.nanmedian(ret(3), axis=1)[:, None] * one); add("m_breadth", "상승 종목 비율", np.nanmean(np.where(np.isfinite(daychg), daychg > 0, np.nan), axis=1)[:, None] * one)
    pdf = D["prevc"][D["first"]]; pret = np.full_like(pdf, np.nan); pret[1:] = pdf[1:] / pdf[:-1] - 1; add("pret", "전일 수익률", pret[dc]); add("price", "주가(log10)", np.log10(C))
    return F, lab

def run(market):
    t0 = time.time(); D = B.sub(S.prep(market, "5m")); cost = S.COST[market]; T, N = D["C"].shape; t = np.arange(T); e = np.minimum(t + 1, T - 1); nd = D["nd"]
    elig = (D["pos"] >= 1)[:, None] & (D["rem"] >= 2)[:, None] & (D["V"] > 0) & (D["V"][e] > 0) & np.isfinite(D["O"][e]) & np.isfinite(D["C"])
    if market == "KR": elig &= ~(D["O"][e] >= D["prevc"] * 1.29)
    out_ = B.outcomes(D, None, None, list(HOLD.values())); last = D["last"][D["dcode"]]; ep = np.full((T, N), np.nan, np.float32); ep[:-1] = D["O"][1:]
    Yall = {k: out_[M] for k, M in HOLD.items()}; Yall["장 마감까지"] = D["C"][last] / ep - 1; elig &= np.isfinite(Yall["60분"])
    ts, ns = np.nonzero(elig); F, lab = features(D); names = list(F); X = np.stack([F[k][ts, ns] for k in names], 1); X[~np.isfinite(X)] = np.nan
    Y = {k: (v[ts, ns] - cost).astype(np.float64) for k, v in Yall.items()}; day = D["dcode"][ts]; cut = 2 * nd // 3; tr = day < cut; te = ~tr
    print(f"[{market} 5m] cells {len(ts):,} feats {len(names)} train<{D['days'][cut]} ({round(time.time()-t0)}s)", flush=True)
    res = dict(market=market, start=D["days"][0], end=D["days"][-1], ndays=nd, cut=D["days"][cut], cells=int(len(ts)), cost=cost, tickers=N, features=[dict(k=k, name=lab[k]) for k in names], holds={})
    rng = np.random.default_rng(0)
    for hk in Y:
        y = Y[hk]; base = dict(train=dstat(day[tr], y[tr]), test=dstat(day[te], y[te])); M = HOLD.get(hk)
        # 변수별 십분위 (전체 기간, 날짜 군집)
        uni = {}
        for j, k in enumerate(names):
            x = X[:, j]; v = np.isfinite(x); edges = np.unique(np.nanquantile(x[v], np.linspace(0, 1, 11)))
            if len(edges) < 3: continue
            b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2); rows = []
            for q in range(len(edges) - 1):
                m = v & (b == q)
                if m.sum() < 500: continue
                a = dstat(day[m & tr], y[m & tr]) if (m & tr).sum() > 100 else None; c = dstat(day[m & te], y[m & te]) if (m & te).sum() > 100 else None
                rows.append(dict(q=q, lo=float(edges[q]), hi=float(edges[q + 1]), n=int(m.sum()), train=None if a is None else a["mean"], test=None if c is None else c["mean"], wr=float((y[m] > 0).mean())))
            uni[k] = rows
        # 결정나무 상태
        Xn = np.nan_to_num(X, nan=-999.0); itr = np.flatnonzero(tr); itr = rng.choice(itr, min(len(itr), 800000), replace=False)
        tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=max(2000, len(itr) // 200), random_state=0).fit(Xn[itr], np.clip(y[itr], -.1, .1)); Tt = tree.tree_; paths = {}
        def walk(node, conds):
            if Tt.feature[node] == _tree.TREE_UNDEFINED: paths[node] = conds; return
            f = names[Tt.feature[node]]; th = float(Tt.threshold[node]); walk(Tt.children_left[node], conds + [(f, "<=", th)]); walk(Tt.children_right[node], conds + [(f, ">", th)])
        walk(0, []); la = tree.apply(Xn[tr]); lb = tree.apply(Xn[te]); leaves = []
        for lf, conds in paths.items():
            simp = {}
            for f, op, th in conds:
                cur = simp.get((f, op)); simp[(f, op)] = th if cur is None else (min(cur, th) if op == "<=" else max(cur, th))
            a = dstat(day[tr][la == lf], y[tr][la == lf]); m = lb == lf; c = dstat(day[te][m], y[te][m]) if m.sum() > 50 else None
            leaves.append(dict(rule=[dict(f=f, name=lab[f], op=op, th=th) for (f, op), th in simp.items()], train=a, test=c))
        leaves.sort(key=lambda r: -r["train"]["mean"])
        # GBM
        m_ = lgb.LGBMRegressor(objective="huber", alpha=0.03, n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=1500, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=4, verbose=-1).fit(X[itr], np.clip(y[itr], -.1, .1))
        pte = m_.predict(X[te]); ptr = m_.predict(X[itr[:300000]]); yt = y[te]; dt_ = day[te]; q = np.quantile(pte, np.linspace(0, 1, 11)); bq = np.clip(np.searchsorted(q, pte, side="right") - 1, 0, 9)
        dec = [dstat(dt_[bq == k], yt[bq == k]) for k in range(10)]; t1 = pte >= np.quantile(pte, 0.99); top1 = dstat(dt_[t1], yt[t1]); thr = float(np.quantile(ptr, 0.995)); sel = pte >= thr
        imp = m_.booster_.feature_importance("gain"); imp = imp / imp.sum(); order = np.argsort(-imp)[:12]
        r = dict(base=base, uni=uni, leaves=leaves, dec=dec, top1=top1, sel=dstat(dt_[sel], yt[sel]) if sel.sum() > 30 else None, imp=[dict(k=names[j], name=lab[names[j]], w=float(imp[j])) for j in order])
        # 계좌: 한 번에 한 종목, 빈 순간마다 임계 이상 중 최고 점수 (무작위 대조)
        if M:
            tts = ts[te]; xb = np.minimum(tts + M, D["last"][D["dcode"][tts]])
            def acct(mask, score, seed=None):
                idx = np.flatnonzero(mask); 
                if not len(idx): return dict(acc=1.0, trades=0, wr=None)
                key = -score[idx] if seed is None else np.random.default_rng(seed).random(len(idx)); o = idx[np.lexsort((key, tts[idx]))]; tt = tts[o]; i = 0; eq = 1.0; w = 0; n = 0; eg = 1.0
                while i < len(o):
                    rr = yt[o[i]]; eq *= 1 + rr; eg *= 1 + rr + cost; w += rr > 0; n += 1; i = int(np.searchsorted(tt, xb[o[i]], "left"))
                return dict(acc=float(eq), gross=float(eg), trades=n, wr=float(w / n))
            rs = sorted([acct(np.ones(len(pte), bool), pte, s) for s in range(10)], key=lambda a: a["acc"])
            r["acct"] = dict(sel=acct(sel, pte), top1=acct(t1, pte), best=acct(np.ones(len(pte), bool), pte), random=rs[5], test_days=nd - cut)
        res["holds"][hk] = r
        print(f"  {hk}: base train {base['train']['mean']*100:.3f}% test {base['test']['mean']*100:.3f}% wr {base['test']['wr']:.3f} | test deciles% {[round(d['mean']*100,2) for d in dec]} | top1% {top1['mean']*100:.2f}% wr {top1['wr']:.3f} t {top1['t']:.1f} days {top1['days']} n {top1['n']} | sel {None if r['sel'] is None else (round(r['sel']['mean']*100,2), round(r['sel']['wr'],3), r['sel']['n'], r['sel']['days'])}")
        print("     imp:", [(d["name"], round(d["w"], 3)) for d in r["imp"][:7]])
        if M: print("     acct:", {k: (round(v["acc"], 3), v["trades"], None if v["wr"] is None else round(v["wr"], 3)) for k, v in r["acct"].items() if k != "test_days"})
        for lf in leaves[:3] + leaves[-1:]: print("     ", " & ".join(f"{c['name']} {c['op']} {c['th']:.3g}" for c in lf["rule"]), "| train", round(lf["train"]["mean"] * 100, 2), round(lf["train"]["wr"], 3), lf["train"]["n"], "| test", None if lf["test"] is None else (round(lf["test"]["mean"] * 100, 2), round(lf["test"]["wr"], 3), lf["test"]["n"], lf["test"]["days"]))
        sys.stdout.flush()
    json.dump(res, open(f"out/mli_{market}.json", "w"), ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))

if __name__ == "__main__":
    for m in sys.argv[1:]: run(m)
