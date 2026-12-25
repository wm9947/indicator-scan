"""무작위 진입 학습: 모든 (날짜, 종목) 진입을 표본으로 진입 시점의 상태(연속 변수)와 이후 순수익을 모아
(1) 변수별 십분위 수익 지도 (2) 결정나무로 뽑은 상태 규칙 (3) 연도별 전진 학습 GBM 점수 (4) 점수 상위 매매의 실제 계좌."""
import sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import lightgbm as lgb
from sklearn.tree import DecisionTreeRegressor, _tree
import scan
from conditions import wilder, rsi
HS = [1, 5, 20]; CLIP = {1: 0.10, 5: 0.20, 20: 0.35}; SLOTS = 10

def features(p):
    O, H, L, C, V, idx = (p[k] for k in ("O", "H", "L", "C", "V", "idx")); idx = idx.reindex(C.index).ffill()
    F = {}; lab = {}
    def add(k, name, df): F[k] = df; lab[k] = name
    r1 = C.pct_change(fill_method=None)
    for k in (1, 2, 3, 5, 10, 20, 60, 120, 250): add(f"ret{k}", f"{k}일 수익률", C / C.shift(k) - 1)
    add("mom12_1", "12-1개월 모멘텀", C.shift(21) / C.shift(252) - 1)
    ma = {k: C.rolling(k).mean() for k in (5, 20, 50, 60, 120, 200)}
    for k in (5, 20, 60, 120, 200): add(f"dma{k}", f"{k}일선 이격", C / ma[k] - 1)
    add("ma50_200", "50일선/200일선", ma[50] / ma[200] - 1)
    add("rsi2", "RSI(2)", rsi(C, 2)); add("rsi14", "RSI(14)", rsi(C, 14))
    hh, ll = H.rolling(14).max(), L.rolling(14).min(); add("stoch14", "스토캐스틱 %K(14)", (C - ll) / (hh - ll).replace(0, np.nan))
    macd = C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean(); add("macdh", "MACD 히스토그램/가격", (macd - macd.ewm(span=9, adjust=False).mean()) / C)
    sd = C.rolling(20).std(); add("bbp", "볼린저 %b", (C - (ma[20] - 2 * sd)) / (4 * sd).replace(0, np.nan)); add("bbw", "볼린저 밴드폭", 4 * sd / ma[20])
    pc = C.shift(1); tr = pd.concat([H - L, (H - pc).abs(), (L - pc).abs()]).groupby(level=0).max(); atr = wilder(tr, 14); add("atrp", "ATR(14)/가격", atr / C)
    v20 = r1.rolling(20).std(); add("vol20", "20일 변동성", v20); add("volchg", "변동성 5일/60일", r1.rolling(5).std() / r1.rolling(60).std())
    vm20 = V.rolling(20).mean(); add("vr1", "거래량/20일 평균", V / vm20); add("vr5", "5일 거래량/20일 평균", V.rolling(5).mean() / vm20)
    add("tv", "20일 평균 거래대금(log10)", np.log10((C * V).rolling(20).mean().replace(0, np.nan)))
    for k in (20, 60, 252): add(f"hi{k}", f"{k}일 고점 대비", C / H.rolling(k).max() - 1); add(f"lo{k}", f"{k}일 저점 대비", C / L.rolling(k).min() - 1)
    add("gap", "시가 갭", O / pc - 1); add("body", "몸통(종가/시가)", C / O - 1); rg = (H - L).replace(0, np.nan)
    add("uwick", "윗꼬리/가격", (H - np.maximum(O, C)) / C); add("lwick", "아랫꼬리/가격", (np.minimum(O, C) - L) / C); add("range", "당일 변동폭/가격", (H - L) / C); add("clv", "종가의 당일 범위 내 위치", (C - L) / rg)
    up = (r1 > 0).to_numpy(); dn = (r1 < 0).to_numpy(); st = np.zeros(up.shape, np.float32); run = np.zeros(up.shape[1], np.float32)
    for t in range(up.shape[0]):
        run = np.where(up[t], np.maximum(run, 0) + 1, np.where(dn[t], np.minimum(run, 0) - 1, 0)); st[t] = run
    add("streak", "연속 상승(+)/하락(-) 일수", pd.DataFrame(st, index=C.index, columns=C.columns))
    upm = H.diff(); dnm = -L.diff(); pdm = upm.where((upm > dnm) & (upm > 0), 0.0); mdm = dnm.where((dnm > upm) & (dnm > 0), 0.0)
    pdi = 100 * wilder(pdm, 14) / atr; mdi = 100 * wilder(mdm, 14) / atr; add("adx", "ADX(14)", wilder(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), 14)); add("didiff", "+DI - -DI", pdi - mdi)
    tp = (H + L + C) / 3; mf = tp * V; pmf = mf.where(tp > tp.shift(1), 0.0).rolling(14).sum(); nmf = mf.where(tp < tp.shift(1), 0.0).rolling(14).sum(); add("mfi", "MFI(14)", 100 - 100 / (1 + pmf / nmf.replace(0, np.nan)))
    add("obv20", "20일 OBV 방향성", (np.sign(r1).fillna(0) * V).rolling(20).sum() / V.rolling(20).sum().replace(0, np.nan))
    add("rs60", "60일 상대강도 순위", (C / C.shift(60) - 1).rank(axis=1, pct=True)); add("rs20", "20일 상대강도 순위", (C / C.shift(20) - 1).rank(axis=1, pct=True)); add("volrank", "변동성 순위", v20.rank(axis=1, pct=True))
    add("price", "주가(log10)", np.log10(C))
    bc = lambda s: pd.DataFrame(np.repeat(s.to_numpy()[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
    mr = idx.pct_change()
    for k in (1, 5, 20): add(f"m_ret{k}", f"지수 {k}일 수익률", bc(idx / idx.shift(k) - 1))
    add("m_rsi2", "지수 RSI(2)", bc(rsi(idx.to_frame(), 2).iloc[:, 0])); add("m_rsi14", "지수 RSI(14)", bc(rsi(idx.to_frame(), 14).iloc[:, 0]))
    add("m_d200", "지수 200일선 이격", bc(idx / idx.rolling(200).mean() - 1)); add("m_vol20", "지수 20일 변동성", bc(mr.rolling(20).std()))
    add("m_hi252", "지수 52주 고점 대비", bc(idx / idx.rolling(252).max() - 1))
    add("breadth50", "50일선 위 종목 비율", bc((C > ma[50]).where(C.notna()).mean(axis=1))); add("breadth1", "당일 상승 종목 비율", bc((r1 > 0).where(r1.notna()).mean(axis=1)))
    add("xdisp", "종목 간 수익률 분산", bc(r1.std(axis=1))); add("dow", "요일(0=월)", bc(pd.Series(C.index.dayofweek, index=C.index).astype(float)))
    return F, lab

def build(market):
    cfg = scan.CFG[market]; p = scan.load_panel(market); O, C, V = p["O"], p["C"], p["V"]
    tv = (C * V).rolling(20).mean(); hist = C.notna().rolling(252).sum() >= 252
    elig = ((V > 0) & (C >= cfg["min_price"]) & (tv >= cfg["min_tv"]) & hist).to_numpy()
    entry = O.shift(-1).where(V.shift(-1) > 0); entry = entry.where(entry / C - 1 < 0.25)
    fwd = {h: (C.shift(-h) / entry - 1 - cfg["cost"]).to_numpy(np.float32) for h in HS}
    F, lab = features(p); import os; drop = [x for x in os.environ.get("DROP", "").split(",") if x]; names = [k for k in F if not any(k == d or (d.endswith("*") and k.startswith(d[:-1])) for d in drop)]
    ok = elig & np.isfinite(fwd[1]); ts, ns = np.nonzero(ok)
    X = np.stack([F[k].to_numpy(np.float32)[ts, ns] for k in names], 1); X[~np.isfinite(X)] = np.nan
    Y = {h: fwd[h][ts, ns] for h in HS}
    return dict(market=market, cfg=cfg, p=p, dates=C.index, cols=C.columns, ts=ts, ns=ns, X=X, Y=Y, names=names, lab=lab, entry=entry.to_numpy(), C=C.to_numpy(), O=O.to_numpy())

def dstat(day, y):
    """날짜별 평균을 다시 평균 (날짜 군집)"""
    ok = np.isfinite(y); s = pd.DataFrame(dict(d=day[ok], y=y[ok])); g = s.groupby("d").y
    dm = g.mean(); dw = s.assign(w=s.y > 0).groupby("d").w.mean()
    return dict(n=int(ok.sum()), days=int(len(dm)), mean=float(dm.mean()), wr=float(dw.mean()), dpos=float((dm > 0).mean()), t=float(dm.mean() / dm.std() * np.sqrt(len(dm))) if len(dm) > 2 and dm.std() > 0 else 0.0)

def univariate(B, seg):
    X, names = B["X"], B["names"]; day = B["ts"]; out = {}; base = {}
    for h in HS:
        y = B["Y"][h].astype(np.float64); ok = np.isfinite(y); dfb = pd.DataFrame(dict(d=day[ok], y=y[ok])); dmean = dfb.groupby("d").y.mean()
        base[h] = dict(dstat(day, y), seg=[dstat(day[seg == s], y[seg == s])["mean"] for s in range(3)]); ex = y - dmean.reindex(day).to_numpy()
        for j, k in enumerate(names):
            x = X[:, j]; v = np.isfinite(x) & ok
            if k == "dow": edges = np.array([-.5, .5, 1.5, 2.5, 3.5, 4.5])
            else: edges = np.unique(np.nanquantile(x[v], np.linspace(0, 1, 11)))
            b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2); rows = []
            for q in range(len(edges) - 1):
                m = v & (b == q)
                if m.sum() < 500: continue
                st = dstat(day[m], y[m]); se = [dstat(day[m & (seg == s)], y[m & (seg == s)])["mean"] if (m & (seg == s)).sum() > 100 else None for s in range(3)]
                dx = pd.Series(ex[m]).groupby(day[m]).mean()
                rows.append(dict(q=q, lo=float(edges[q]), hi=float(edges[q + 1]), n=st["n"], days=st["days"], mean=st["mean"], wr=st["wr"], t=st["t"], seg=se, ex=float(dx.mean()), ex_t=float(dx.mean() / dx.std() * np.sqrt(len(dx))) if dx.std() > 0 else 0.0))
            out.setdefault(k, {})[h] = rows
    return out, base

def tree_states(B, seg, h, depth=4):
    X = np.nan_to_num(B["X"], nan=-999.0); y = B["Y"][h].astype(np.float64); ok = np.isfinite(y); tr = ok & (seg < 2); te = ok & (seg == 2)
    rng = np.random.default_rng(0); idx = np.flatnonzero(tr); idx = rng.choice(idx, min(len(idx), 800000), replace=False)
    t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=max(2000, len(idx) // 200), random_state=0).fit(X[idx], np.clip(y[idx], -CLIP[h], CLIP[h])); T = t.tree_
    leaf_tr = t.apply(X[tr]); leaf_te = t.apply(X[te]); paths = {}
    def walk(node, conds):
        if T.feature[node] == _tree.TREE_UNDEFINED: paths[node] = conds; return
        f = B["names"][T.feature[node]]; th = float(T.threshold[node]); walk(T.children_left[node], conds + [(f, "<=", th)]); walk(T.children_right[node], conds + [(f, ">", th)])
    walk(0, []); rows = []
    for lf, conds in paths.items():
        a = dstat(B["ts"][tr][leaf_tr == lf], y[tr][leaf_tr == lf]); m = leaf_te == lf
        b = dstat(B["ts"][te][m], y[te][m]) if m.sum() > 50 else None
        simp = {}
        for f, op, th in conds:
            cur = simp.get((f, op)); simp[(f, op)] = th if cur is None else (min(cur, th) if op == "<=" else max(cur, th))
        rows.append(dict(rule=[dict(f=f, name=B["lab"][f], op=op, th=th) for (f, op), th in simp.items()], train=a, test=b))
    return sorted(rows, key=lambda r: -r["train"]["mean"])

def walk_forward(B, h, first_year, step):
    X = B["X"]; y = B["Y"][h].astype(np.float64); day = B["ts"]; dates = B["dates"]; yr = dates.year.to_numpy()[day]; ok = np.isfinite(y)
    pred = np.full(len(y), np.nan, np.float32); thr = np.full(len(y), np.nan, np.float32); imp = np.zeros(X.shape[1]); rng = np.random.default_rng(h); nfit = 0
    for y0 in range(first_year, int(yr.max()) + 1, step):
        d0 = int(np.searchsorted(dates.to_numpy(), np.datetime64(f"{y0}-01-01"))); tr = np.flatnonzero(ok & (day < d0 - h - 1)); te = np.flatnonzero((yr >= y0) & (yr < y0 + step))
        if len(tr) < 50000 or not len(te): continue
        trs = rng.choice(tr, min(len(tr), 700000), replace=False)
        m = lgb.LGBMRegressor(objective="huber", alpha=CLIP[h] / 2, n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=1500, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=4, verbose=-1)
        m.fit(X[trs], np.clip(y[trs], -CLIP[h], CLIP[h])); pred[te] = m.predict(X[te]); thr[te] = np.quantile(m.predict(X[trs[:200000]]), 0.99); imp += m.booster_.feature_importance("gain"); nfit += 1
    return pred, thr, imp / max(imp.sum(), 1), nfit

def simulate(B, h, score, mask, start, end, mode, seed=0):
    """10칸. 매일 빈 칸을 점수 상위(또는 무작위)로 채우고 h일 뒤 종가 청산."""
    T, N = B["C"].shape; S = np.full((T, N), -np.inf, np.float32); S[B["ts"][mask], B["ns"][mask]] = score[mask] if mode != "random" else 0.0
    rng = np.random.default_rng(seed); O, C = B["O"], B["C"]; cost = B["cfg"]["cost"]; cash = 1.0; pos = {}; eq = []; trades = []; expo = 0
    for d in range(start, end + 1):
        sig = d - 1
        if sig >= 0 and len(pos) < SLOTS:
            c = np.flatnonzero(np.isfinite(S[sig]))
            if len(c):
                order = c[np.argsort(-S[sig, c])] if mode != "random" else rng.permutation(c); equity = cash + sum(sh * px for sh, x, px, ep in pos.values())
                for n in order:
                    if len(pos) >= SLOTS: break
                    if n in pos or d + h - 1 > end or not np.isfinite(O[d, n]): continue
                    size = min(equity / SLOTS, cash)
                    if size <= 1e-9: break
                    cash -= size; pos[n] = [size / O[d, n], d + h - 1, O[d, n], O[d, n]]
        val = cash; expo += len(pos) / SLOTS
        for n in list(pos):
            sh, x, px, ep = pos[n]
            if np.isfinite(C[d, n]): px = C[d, n]; pos[n][2] = px
            if d >= x: cash += sh * px * (1 - cost); val += sh * px * (1 - cost); trades.append(px / ep - 1 - cost); del pos[n]
            else: val += sh * px
        eq.append(val)
    s = pd.Series(eq, index=B["dates"][start:end + 1]); yrs = (s.index[-1] - s.index[0]).days / 365.25; tr = np.array(trades); yr = s.resample("YE").last(); yret = yr / yr.shift(1).fillna(1.0) - 1
    return dict(final=float(s.iloc[-1]), cagr=float(s.iloc[-1] ** (1 / yrs) - 1), mdd=float((s / s.cummax() - 1).min()), years=round(yrs, 2), trades=int(len(tr)), wr=float((tr > 0).mean()) if len(tr) else None, avg=float(tr.mean()) if len(tr) else None,
                exposure=float(expo / len(eq)), neg_years=int((yret < 0).sum()), yearly=[[int(d.year), round(float(v), 4)] for d, v in yret.items()], curve=[[str(d.date()), round(float(v), 4)] for d, v in s.resample("ME").last().items()])

def run(market):
    t0 = time.time(); B = build(market); X = B["X"]; day = B["ts"]; dates = B["dates"]; b = pd.to_datetime(B["cfg"]["bounds"]).to_numpy(); seg = np.searchsorted(b, dates.to_numpy()[day], side="right")
    print(f"[{market}] cells {len(day):,} features {X.shape[1]} {dates[day.min()].date()}~{dates[day.max()].date()} ({round(time.time()-t0)}s)", flush=True)
    uni, base = univariate(B, seg); print("  univariate", round(time.time() - t0), "s | base", {h: (round(base[h]["mean"], 5), round(base[h]["wr"], 4)) for h in HS}, flush=True)
    out = dict(market=market, start=str(dates[day.min()].date()), end=str(dates[day.max()].date()), cells=int(len(day)), features=[dict(k=k, name=B["lab"][k]) for k in B["names"]], base=base, uni=uni, bounds=B["cfg"]["bounds"], cost=B["cfg"]["cost"], trees={}, gbm={})
    for h in (5, 20):
        out["trees"][h] = tree_states(B, seg, h)
        print(f"  tree h={h}:"); [print("     ", " & ".join(f"{c['name']} {c['op']} {c['th']:.3g}" for c in r["rule"]), "| train", round(r["train"]["mean"] * 100, 2), "wr", round(r["train"]["wr"], 3), "n", r["train"]["n"], "| test", None if r["test"] is None else (round(r["test"]["mean"] * 100, 2), round(r["test"]["wr"], 3), r["test"]["n"], r["test"]["days"])) for r in out["trees"][h][:4] + out["trees"][h][-2:]]
    fy, step = (2011, 2) if market == "US" else (2019, 1)
    import profit as PF
    E = PF.prepare(market + "ETF")["panel"]["C"]; ixs = E["SPY" if market == "US" else "069500"].reindex(dates)
    for h in HS:
        pred, thr, imp, nfit = walk_forward(B, h, fy, step); y = B["Y"][h].astype(np.float64); m = np.isfinite(pred) & np.isfinite(y); start = int(day[m].min()); end = len(dates) - 1
        dmean = pd.Series(y[m]).groupby(day[m]).mean(); ex = y[m] - dmean.reindex(day[m]).to_numpy()
        q = np.quantile(pred[m], np.linspace(0, 1, 11)); bq = np.clip(np.searchsorted(q, pred[m], side="right") - 1, 0, 9)
        rk = pd.Series(pred[m]).groupby(day[m]).rank(pct=True).to_numpy(); bx = np.clip((rk * 10).astype(int), 0, 9)
        dec = [dict(dstat(day[m][bq == k], y[m][bq == k]), ex=float(pd.Series(ex[bq == k]).groupby(day[m][bq == k]).mean().mean())) for k in range(10)]
        xdec = [dict(dstat(day[m][bx == k], y[m][bx == k]), ex=float(pd.Series(ex[bx == k]).groupby(day[m][bx == k]).mean().mean())) for k in range(10)]
        t1 = pred[m] >= np.quantile(pred[m], 0.99); top1 = dstat(day[m][t1], y[m][t1]); sel = pred[m] >= thr[m]; topthr = dstat(day[m][sel], y[m][sel]) if sel.sum() > 30 else None
        allm = dstat(day[m], y[m]); ic = float(pd.DataFrame(dict(d=day[m], p=pred[m], y=y[m])).groupby("d").apply(lambda g: g.p.corr(g.y, method="spearman")).mean())
        sims = dict(top=simulate(B, h, pred, m, start, end, "top"), sel=simulate(B, h, pred, m & (pred >= thr), start, end, "top"))
        rnd = [simulate(B, h, pred, m, start, end, "random", s) for s in range(10)]; rf = sorted(rnd, key=lambda r: r["final"]); sims["random"] = rf[5]; sims["random_range"] = [rf[0]["final"], rf[-1]["final"]]
        sims["index"] = PF.bench(ixs, dates, start, end)
        r_ = pd.DataFrame(B["C"], index=dates).pct_change(fill_method=None); el = np.zeros(B["C"].shape, bool); el[B["ts"], B["ns"]] = True; ew = (1 + r_.where(el | np.roll(el, 1, 0)).mean(axis=1).fillna(0)).cumprod(); sims["ew"] = PF.bench(ew, dates, start, end)
        order = np.argsort(-imp)[:15]
        # 생존 편향 점검: 상위 1% 표본의 성격, 당시 규모·변동성 구간별 선별력과 계좌
        prof = {}; nm = B["names"]
        for k in ("volrank", "lo252", "hi252", "ret250", "ret20", "atrp", "m_vol20", "m_hi252", "breadth50"):
            if k in nm: j = nm.index(k); prof[k] = dict(name=B["lab"][k], top=float(np.nanmedian(X[m][t1, j])), all=float(np.nanmedian(X[m][:, j])))
        subs = {}
        if "tv" in nm and "volrank" in nm:
            tvr = pd.Series(X[m][:, nm.index("tv")]).groupby(day[m]).rank(pct=True).to_numpy(); vrk = X[m][:, nm.index("volrank")]
            for sn, sm in (("large", tvr >= 2 / 3), ("small", tvr < 1 / 3), ("lowvol", vrk <= 1 / 3), ("highvol", vrk > 2 / 3), ("large_lowvol", (tvr >= .5) & (vrk <= .5))):
                dd = day[m][sm]; pp_ = pred[m][sm]; yy = y[m][sm]; rr = pd.Series(pp_).groupby(dd).rank(pct=True).to_numpy(); exs = yy - pd.Series(yy).groupby(dd).mean().reindex(dd).to_numpy(); tq = rr >= 0.9
                full = np.zeros(len(y), bool); full[np.flatnonzero(m)[sm]] = True
                st_ = simulate(B, h, pred, full, start, end, "top"); sr = sorted([simulate(B, h, pred, full, start, end, "random", s_)["final"] for s_ in range(5)])
                subs[sn] = dict(n=int(sm.sum()), mean=float(pd.Series(yy).groupby(dd).mean().mean()), top_ex=float(pd.Series(exs[tq]).groupby(dd[tq]).mean().mean()), top_wr=float((yy[tq] > 0).mean()), sim=dict(final=st_["final"], cagr=st_["cagr"], mdd=st_["mdd"], wr=st_["wr"]), random=sr[2])
        out["gbm"][h] = dict(oos_start=str(dates[start].date()), nfit=nfit, n=int(m.sum()), all=allm, ic=ic, dec=dec, xdec=xdec, top1=top1, topthr=topthr, imp=[dict(k=B["names"][j], name=B["lab"][B["names"][j]], w=float(imp[j])) for j in order], sims=sims, prof=prof, subs=subs)
        print("      profile top1% vs all:", {v["name"]: (round(v["top"], 3), round(v["all"], 3)) for v in prof.values()})
        for sn, v in subs.items(): print(f"      sub {sn:12s} mean {v['mean']*100:.2f}% top-decile excess {v['top_ex']*100:.2f}% | sim top x{v['sim']['final']:.2f} CAGR {v['sim']['cagr']*100:.1f}% MDD {v['sim']['mdd']*100:.0f}% vs random x{v['random']:.2f}")
        print(f"  gbm h={h} fits {nfit} OOS {dates[start].date()}~ n {m.sum():,} IC {ic:.4f} | all {allm['mean']*100:.3f}% wr {allm['wr']:.3f} | score deciles mean% {[round(d['mean']*100,2) for d in dec]} | wr {[round(d['wr'],3) for d in dec]}")
        print(f"      xs-deciles excess% {[round(d['ex']*100,2) for d in xdec]} | top1% mean {top1['mean']*100:.2f}% wr {top1['wr']:.3f} days {top1['days']} t {top1['t']:.1f} | thr-sel {None if topthr is None else (round(topthr['mean']*100,2), round(topthr['wr'],3), topthr['n'], topthr['days'])}")
        print("      imp:", [(d["name"], round(d["w"], 3)) for d in out["gbm"][h]["imp"][:8]])
        for k in ("top", "sel", "random", "index", "ew"):
            s = sims[k]; print(f"      sim {k:6s} x{s['final']:.2f} CAGR {s['cagr']*100:.1f}% MDD {s['mdd']*100:.0f}% " + (f"trades {s['trades']} wr {s['wr']} expo {s['exposure']:.2f}" if "trades" in s else ""))
        print("      random range", [round(x, 2) for x in sims["random_range"]], round(time.time() - t0), "s", flush=True)
    import os; json.dump(out, open(f"out/ml_{market}{os.environ.get('TAG', '')}.json", "w"), ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))

if __name__ == "__main__":
    for m in sys.argv[1:]: run(m)
