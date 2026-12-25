"""전수 탐색 결과 정리: 보유 시간별 생존율, 학습 구간 선정 -> 검증 구간 실매매(한 종목씩), 지연·비용 강건성."""
import sys, json, pickle, collections, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import intraday_scan as S, scalp as SC, bf_scalp as B, bf_analyze as BA
STRESS = {"KR": 0.002, "US": 0.001}; SEEDS = 10

def setup(market, iv):
    D = B.sub(S.prep(market, iv)); bar = D["bar"]; T, N = D["C"].shape; t = np.arange(T); e = np.minimum(t + 1, T - 1); Ms = [max(1, h // bar) for h in B.HOLDS[bar]]
    elig = (D["pos"] >= 1)[:, None] & (D["rem"] >= max(2, int(np.ceil(5 / bar))))[:, None] & (D["V"] > 0) & (D["V"][e] > 0) & np.isfinite(D["O"][e]) & np.isfinite(D["C"])
    if market == "KR": elig &= ~(D["O"][e] >= D["prevc"] * 1.29)
    elig &= np.isfinite(B.outcomes(D, None, None, [max(Ms)])[max(Ms)])
    return D, elig, [np.asarray(c[2], bool) for c in B.conditions(D)]

def events(elig, conds, combo):
    m = elig.copy()
    for i in combo: m &= conds[i]
    return np.nonzero(m)

def ev_out(D, ts, ns, ex, delay=0):
    tp, sl, h = ex; M = max(1, h // D["bar"])
    if delay:
        keep = D["rem"][ts] >= 1 + delay; ts, ns = ts[keep], ns[keep]
    W = SC.windows(D, ts + delay, ns, M); r, xb, _, _ = SC.outcome(W, tp if tp else 9.0, sl, M)
    ok = np.isfinite(r); return ts[ok], ns[ok], r[ok], xb[ok]

def cl_stats(D, ts, ns, r, cost):
    """종목-일 단위로 묶은 뒤 날짜 평균"""
    if len(r) < 5: return dict(n=int(len(r)), days=0, sd=0, mean=None, t=None, wr=None, dpos=None)
    df = pd.DataFrame(dict(d=D["dcode"][ts], n=ns, x=r - cost)); sd = df.groupby(["d", "n"]).x.mean(); dm = sd.groupby(level=0).mean()
    return dict(n=int(len(r)), days=int(len(dm)), sd=int(len(sd)), mean=float(dm.mean()), t=float(dm.mean() / dm.std() * np.sqrt(len(dm))) if len(dm) > 2 and dm.std() > 0 else 0.0, wr=float((df.x > 0).mean()), dpos=float((dm > 0).mean()))

def acct(D, evs, cost, lo, cool):
    """evs: [(ts, ns, r, xb)] 여러 전략 합집합. 한 번에 한 종목."""
    ts = np.concatenate([e[0] for e in evs]); ns = np.concatenate([e[1] for e in evs]); r = np.concatenate([e[2] for e in evs]); xb = np.concatenate([e[3] for e in evs])
    A = [SC.account(ts, ns, r, xb, cost, s, cool, lo=lo) for s in range(SEEDS)]; fin = np.array([a[0] for a in A]); k = int(np.argsort(fin)[len(fin) // 2]); tr = A[k][2]
    rr = np.array([x[1] for x in tr]) if tr else np.array([])
    return dict(acc=float(np.median(fin)), acc_min=float(fin.min()), acc_max=float(fin.max()), gross=float(A[k][1]), trades=len(tr), wr=float((rr > 0).mean()) if len(rr) else None)

def pick(R, mask_e, K=20, mode="train"):
    m = R["m"]; ok = R["ok"]
    good = ok[:, None] & (m[:, 0] > 0) & (m[:, 1] > 0) & mask_e[None, :]
    if mode == "all": good &= m[:, 2] > 0
    sc = np.where(good, np.minimum(m[:, 0], m[:, 1]) if mode == "train" else m.min(1), -np.inf); order = np.argsort(sc, axis=None)[::-1]; out = []
    for f in order:
        c, e = np.unravel_index(f, sc.shape)
        if not np.isfinite(sc[c, e]): break
        cs = set(R["combos"][c])
        if any(len(cs & set(R["combos"][o[0]])) >= min(2, len(cs)) for o in out): continue
        out.append((int(c), int(e)))
        if len(out) == K: break
    return out

def run(market, iv):
    R = BA.load(market, iv); D, elig, conds = setup(market, iv); bar = D["bar"]; cost = R["cost"]; m = R["m"]; ok = R["ok"]; exits = R["exits"]; E = len(exits)
    nd = D["nd"]; cut_t = int(D["first"][2 * nd // 3]); cool = max(1, 30 // bar); hs = np.array([e[2] for e in exits]); res = dict(market=market, iv=iv, days=R["days"], bounds=R["bounds"], cost=cost, tickers=R["tickers"], n_combos=len(R["combos"]), n_exits=E, n_conds=len(R["conds"]))
    M = m[ok]; both = (M[:, 0] > 0) & (M[:, 1] > 0); res["n_variants"] = len(R["combos"]) * E; res["n_tested"] = int(M.shape[0] * E)
    print(f"=== {market} {iv} | {R['days'][0]}~{R['days'][-1]} | train < {R['bounds'][1]} | variants {res['n_variants']:,} (표본 충분 {res['n_tested']:,})")
    # 1) 보유 시간별
    res["by_hold"] = []
    for h in B.HOLDS[bar]:
        e = hs == h; Mh = M[:, :, e]; bh = both[:, e]; sc = np.where(bh, np.minimum(Mh[:, 0], Mh[:, 1]), -np.inf); top = np.unravel_index(np.argsort(sc, axis=None)[::-1][:100], sc.shape); v = np.isfinite(sc[top])
        row = dict(hold=h, tested=int(Mh.shape[0] * e.sum()), train_pos=int(bh.sum()), test_pos_of_train=float((Mh[:, 2][bh] > 0).mean()) if bh.sum() else None, all3=int((bh & (Mh[:, 2] > 0)).sum()),
                   top_n=int(v.sum()), top_train=float(np.minimum(Mh[:, 0], Mh[:, 1])[top][v].mean()) if v.any() else None, top_test=float(Mh[:, 2][top][v].mean()) if v.any() else None, top_test_pos=float((Mh[:, 2][top][v] > 0).mean()) if v.any() else None,
                   best_test_any=float(Mh[:, 2].max()), base_test=float(R["base"][2][e].max()))
        res["by_hold"].append(row); print("  hold", h, {k: (round(x, 5) if isinstance(x, float) else x) for k, x in row.items() if k != "hold"})
    # 2) 학습 구간 선정 -> 검증 구간
    res["walk"] = {}
    for tag, me in (("scalp", hs <= 10), ("any", np.ones(E, bool))):
        sel = pick(R, me, 20, "train"); rows = []; evs = []; evs_d = []
        for c, e in sel:
            ts, ns = events(elig, conds, R["combos"][c]); t1, n1, r1, x1 = ev_out(D, ts, ns, exits[e]); te = t1 >= cut_t
            st = cl_stats(D, t1[te], n1[te], r1[te], cost); t2, n2, r2, x2 = ev_out(D, ts, ns, exits[e], delay=1); te2 = t2 >= cut_t; sd_ = cl_stats(D, t2[te2], n2[te2], r2[te2], cost)
            rows.append(dict(combo=BA.cname(R, R["combos"][c]), exit=BA.exname(exits[e]), hold=exits[e][2], tr_a=float(m[c, 0, e]), tr_b=float(m[c, 1, e]), tr_wr=float(R["wr"][c, :2, e].mean()), te=st, te_delay=sd_["mean"]))
            evs.append((t1, n1, r1, x1)); evs_d.append((t2, n2, r2, x2))
        if not sel: res["walk"][tag] = dict(rows=[], acct=None); print("  walk", tag, "none"); continue
        a = acct(D, evs, cost, cut_t, cool); a2 = acct(D, evs, cost + STRESS[market], cut_t, cool); a3 = acct(D, evs_d, cost, cut_t, cool)
        tm = [r["te"]["mean"] for r in rows if r["te"]["mean"] is not None]
        res["walk"][tag] = dict(rows=rows, acct=a, acct_stress=a2, acct_delay=a3, test_days=nd - 2 * nd // 3, mean_test=float(np.mean(tm)) if tm else None, pos_test=int(sum(x > 0 for x in tm)), sig_test=int(sum(1 for r in rows if r["te"]["t"] and r["te"]["t"] >= 2 and r["te"]["mean"] > 0)))
        w = res["walk"][tag]; print(f"  walk[{tag}] picked {len(rows)} | test mean {w['mean_test']} pos {w['pos_test']} sig {w['sig_test']} | acct x{a['acc']:.3f} ({a['acc_min']:.3f}~{a['acc_max']:.3f}) trades {a['trades']} wr {a['wr']} gross x{a['gross']:.3f} | stress x{a2['acc']:.3f} | delay x{a3['acc']:.3f}")
        for r in rows[:8]: print(f"      {r['combo']} | {r['exit']} | train {r['tr_a']*100:.2f}/{r['tr_b']*100:.2f}% -> test {None if r['te']['mean'] is None else round(r['te']['mean']*100,2)}% t {None if r['te']['t'] is None else round(r['te']['t'],1)} n {r['te']['n']} sd {r['te']['sd']} days {r['te']['days']} | delay {None if r['te_delay'] is None else round(r['te_delay']*100,2)}%")
    # 3) 세 구간 모두 이익(사후) 후보의 강건성
    res["surv"] = {}
    for tag, me in (("scalp", hs <= 10), ("any", np.ones(E, bool))):
        sel = pick(R, me, 10, "all"); rows = []
        cnt = int(((m > 0).all(1) & ok[:, None] & me[None, :]).sum())
        for c, e in sel:
            ts, ns = events(elig, conds, R["combos"][c]); t1, n1, r1, x1 = ev_out(D, ts, ns, exits[e]); st = cl_stats(D, t1, n1, r1, cost); stS = cl_stats(D, t1, n1, r1, cost + STRESS[market])
            t2, n2, r2, x2 = ev_out(D, ts, ns, exits[e], delay=1); sd_ = cl_stats(D, t2, n2, r2, cost); a = acct(D, [(t1, n1, r1, x1)], cost, None, cool); ad = acct(D, [(t2, n2, r2, x2)], cost + STRESS[market], None, cool)
            rows.append(dict(combo=BA.cname(R, R["combos"][c]), exit=BA.exname(exits[e]), hold=exits[e][2], blocks=[float(x) for x in m[c, :, e]], wr=float(R["w"][c, :, e].sum() / R["n"][c].sum()), full=st, stress=stS["mean"], delay=sd_["mean"], delay_t=sd_["t"], acct=a, acct_hard=ad))
        res["surv"][tag] = dict(count=cnt, rows=rows); print(f"  survivors[{tag}] {cnt:,}")
        for r in rows[:10]: print(f"      {r['combo']} | {r['exit']} | blocks {[round(x*100,2) for x in r['blocks']]} | 종목-일 {r['full']['sd']} days {r['full']['days']} mean {r['full']['mean']*100:.2f}% t {r['full']['t']:.1f} wr {r['wr']:.2f} | stress {r['stress']*100:.2f}% | delay {r['delay']*100:.2f}% (t {r['delay_t']:.1f}) | acct x{r['acct']['acc']:.2f} tr {r['acct']['trades']} | delay+stress acct x{r['acct_hard']['acc']:.2f}")
    json.dump(res, open(f"out/bf_final_{market}_{iv}.json", "w"), ensure_ascii=False, default=lambda o: o.item())

if __name__ == "__main__":
    for a in sys.argv[1:]: run(*a.split("_"))
