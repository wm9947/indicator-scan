import numpy as np, pandas as pd, sys, collections, warnings
warnings.filterwarnings("ignore")
import bf_analyze as BA
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
for a in sys.argv[1:]:
    mk, iv = a.split("_"); R = BA.load(mk, iv); m = R["m"]; ok = R["ok"]; n = R["n"]
    pos = (m > 0).all(1) & ok[:, None]; ci, ei = np.nonzero(pos); mn = m.min(1)[ci, ei]
    print(f"=== {mk} {iv}: survivors {len(ci):,} variants in {len(set(ci)):,} combos")
    cc = collections.Counter(); 
    for c in set(ci):
        for i in R["combos"][c]: cc[R["conds"][i][1]] += 1
    print("  conds:", [(k, v) for k, v in cc.most_common(14)])
    ec = collections.Counter(); 
    for e in ei: ec[("tp", R["exits"][e][0])] += 1; ec[("sl", R["exits"][e][1])] += 1; ec[("h", R["exits"][e][2])] += 1
    print("  exits:", sorted(ec.items(), key=lambda x: str(x[0])))
    df = pd.DataFrame(dict(c=ci, e=ei, mn=mn)); best = df.sort_values("mn", ascending=False).drop_duplicates("c").head(15)
    for r in best.itertuples():
        print(f"  {BA.cname(R, R['combos'][r.c])} | {BA.exname(R['exits'][r.e])} | n {n[r.c].astype(int)} | net% {(m[r.c,:,r.e]*100).round(2)} | wr {R['wr'][r.c,:,r.e].round(2)}")
