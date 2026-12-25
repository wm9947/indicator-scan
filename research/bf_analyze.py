import pickle, numpy as np, pandas as pd, sys, warnings
warnings.filterwarnings("ignore")
NMIN = 150
def load(market, iv):
    R = pickle.load(open(f"out/bf_{market}_{iv}.pkl", "rb")); n = R["n"]; cost = R["cost"]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = R["s"] / n[:, :, None] - cost; wr = R["w"] / n[:, :, None]
    R["m"] = m; R["wr"] = wr; R["ok"] = (n >= NMIN).all(1)
    R["mtr"] = (R["s"][:, 0] + R["s"][:, 1]) / (n[:, 0] + n[:, 1])[:, None] - cost
    R["mall"] = R["s"].sum(1) / n.sum(1)[:, None] - cost
    R["base"] = R["base_s"] / R["base_n"][:, None] - cost
    return R
def exname(e, short=False):
    tp, sl, h = e; return f"익절 {'없음' if tp is None else '+%g%%' % (tp*100)} / 손절 {'없음' if sl is None else '-%g%%' % (sl*100)} / 최대 {h}분"
def cname(R, c): return " + ".join(R["conds"][i][1] for i in c)
def summary(market, iv):
    R = load(market, iv); m = R["m"]; ok = R["ok"]; K, _, E = m.shape
    M = m[ok]; nv = M.shape[0] * E
    pA, pB, pC = [(M[:, b] > 0).mean() for b in range(3)]; both = (M[:, 0] > 0) & (M[:, 1] > 0); allp = both & (M[:, 2] > 0)
    print(f"=== {market} {iv} days {R['days'][0]}~{R['days'][-1]} | blocks cut {R['bounds']} | cost {R['cost']}")
    print(f"combos {K:,} (n>={NMIN}/block: {ok.sum():,}) x exits {E} -> variants {nv:,}")
    print(f"share net>0: A {pA:.4f} B {pB:.4f} C {pC:.4f} | A&B {both.mean():.4f} ({both.sum():,}) | of those C>0: {(M[:,2][both]>0).mean() if both.sum() else float('nan'):.4f} | all three {allp.sum():,}")
    print(f"baseline(any bar) best exit net by block: {R['base'].max(1).round(5)}")
    score = np.where(both, np.minimum(M[:, 0], M[:, 1]), -np.inf); flat = np.argsort(score, axis=None)[::-1]
    for top in (20, 100, 1000):
        ii = np.unravel_index(flat[:top], score.shape)
        print(f"  top{top} by min(train A,B): train {np.minimum(M[:,0],M[:,1])[ii].mean()*100:.3f}% -> test {M[:,2][ii].mean()*100:.3f}% (test>0 {(M[:,2][ii]>0).mean():.2f}; wr tr {R['wr'][ok][:,:2].mean(1)[ii].mean():.3f} te {R['wr'][ok][:,2][ii].mean():.3f})")
    return R
if __name__ == "__main__":
    for a in sys.argv[1:]:
        summary(*a.split("_"))
