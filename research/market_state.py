"""현재 시장 상태 평가: 지표별 현재 값, 과거 분포에서의 위치, 같은 위치였던 날 이후의 지수 수익률.

입력  Yahoo Finance 일봉(^GSPC, SPY, ^KS11, ^KQ11, ^VIX, ^VIX3M, ^TNX, ^IRX, HYG, IEF, KRW=X; data/macro.pkl),
      종목 일봉 패널(미국 581종목 Yahoo, 한국 539종목 네이버 금융; data/{US,KR}_panel.pkl, 현재 상장 종목만)
출력  state/{summary,indicators,zones,history,analogs}.json  ({rows, meta})
정의  백분위 = 그 지표의 전체 기간 값 가운데 현재 값 이하인 날의 비율(0~100)
      상태 점수 = 백분위를 '낮을수록 공포·침체, 높을수록 과열'이 되도록 방향을 맞춘 값
      종합 점수 = 지수 기반 지표 6개(52주 고점 대비, 200일선 이격, 20일·60일 수익률, RSI 14, 20일 변동성) 상태 점수의 평균
      같은 위치 = 현재 백분위 ±5포인트(양 끝에서는 하위·상위 10%) 안에 있던 과거 거래일
      이후 수익률 = 그날 종가에서 20·60·120거래일 뒤 종가까지 (미국 SPY 배당 포함, 한국 코스피 지수)
      독립 국면 = 해당 거래일을 20거래일 넘게 떨어진 묶음으로 센 수
"""
import json, pickle, datetime
import numpy as np, pandas as pd
import scan
from conditions import rsi

MAC = pickle.load(open("data/macro.pkl", "rb")); c = lambda k: MAC[k]["C"]
# 쉬운 말 풀이: 지표 키 -> (쉬운 이름, 한 줄 설명)
EASY = {
    "dd252": ("52주 고점 대비 하락률", "최근 1년(252거래일) 중 최고치와 비교한 현재 지수 수준입니다. 낙폭이 클수록 공포 쪽으로 봅니다."),
    "d200": ("200일 이동평균 대비", "최근 200거래일 종가의 평균(200일 이동평균선)보다 지수가 몇 % 위나 아래에 있는지입니다. 장기 추세를 가늠하는 기준으로, 아래에 있으면 장기 하락 추세로 봅니다."),
    "ret20": ("최근 20일 수익률", "20거래일(약 1개월) 전과 비교한 지수 등락률입니다. 단기 흐름을 나타냅니다."),
    "ret60": ("최근 60일 수익률", "60거래일(약 3개월) 전과 비교한 지수 등락률입니다. 중기 흐름을 나타냅니다."),
    "rsi14": ("RSI(14일)", "최근 14거래일의 상승폭과 하락폭을 비교해 0~100으로 나타낸 상대강도지수입니다. 통상 70 이상이면 단기 과열(과매수), 30 이하면 단기 침체(과매도)로 해석합니다."),
    "rv20": ("20일 변동성(연율)", "최근 20거래일 일간 등락률의 표준편차를 1년 기준으로 환산한 값입니다. 클수록 지수가 크게 흔들린다는 뜻이며, 급락기에 커지므로 공포 쪽으로 봅니다."),
    "vix": ("VIX(미국 변동성 지수)", "S&P 500 옵션 가격에 반영된 향후 30일 예상 변동성입니다. '공포 지수'로 불리며, 높을수록 투자자들이 큰 변동을 예상한다는 뜻입니다."),
    "vixts": ("VIX ÷ 3개월 VIX", "향후 1개월 예상 변동성을 3개월 예상 변동성으로 나눈 값입니다. 평소에는 1보다 작고, 1을 넘으면 당장의 불안이 더 크다는 뜻으로 급락기에 나타납니다."),
    "b50": ("50일선 위 종목 비율", "주가가 자신의 50일 이동평균보다 높은 종목의 비율입니다. 지수는 대형주 몇 개가 좌우할 수 있어서, 종목 전반이 함께 오르는지(시장 폭)를 따로 봅니다. 단기 기준입니다."),
    "b200": ("200일선 위 종목 비율", "주가가 자신의 200일 이동평균보다 높은 종목의 비율입니다. 장기 상승 추세에 있는 종목이 얼마나 많은지를 나타냅니다."),
    "hl": ("52주 신고가 − 신저가 종목 비율", "52주 신고가를 기록한 종목 비율에서 52주 신저가 종목 비율을 뺀 값의 5일 평균입니다. 음수면 신저가 종목이 더 많다는 뜻입니다."),
    "credit": ("하이일드 채권 ÷ 국채(60일 변화)", "신용도가 낮은 회사채(하이일드, HYG)가 미국 국채(IEF)보다 60거래일 동안 얼마나 더 올랐는지입니다. 기업 부도 걱정이 커지면 음수가 되어 공포 쪽으로 봅니다."),
    "curve": ("장단기 금리차(10년 − 3개월)", "미국 10년 국채 금리에서 3개월 국채 금리를 뺀 값입니다. 음수(금리 역전)는 경기 침체의 선행 신호로 자주 거론되지만, 주가 방향과의 관계가 일정하지 않아 방향을 정하지 않은 참고 지표로 둡니다."),
    "t10": ("미국 10년 국채 금리", "미국 정부가 10년 만기로 돈을 빌릴 때의 금리로, 여러 자산 가격의 기준이 됩니다. 방향을 정하지 않은 참고 지표입니다."),
    "kqrel": ("코스닥 − 코스피 수익률 차(60일)", "중소형·성장주 비중이 큰 코스닥이 코스피보다 60거래일 동안 얼마나 더 올랐는지입니다. 양수면 투자자들이 위험을 더 감수하는 분위기로 봅니다."),
    "fx60": ("원/달러 환율 60일 변화", "60거래일 동안 원/달러 환율이 얼마나 올랐는지입니다. 환율 상승(원화 약세)은 대개 외국인 자금 이탈이나 불안과 함께 나타나므로 공포 쪽으로 봅니다."),
    "fx": ("원/달러 환율", "1달러를 사는 데 필요한 원화입니다. 방향을 정하지 않은 참고 지표입니다."),
}
GEASY = {"추세·낙폭": "추세·낙폭", "변동성·공포": "변동성·투자 심리", "시장 폭": "시장 폭(종목 전반의 흐름)", "신용·금리·환율": "신용·금리·환율"}
ZONES = [("공포", 0, 10), ("약세", 10, 30), ("중립", 30, 70), ("강세", 70, 90), ("과열", 90, 100.001)]
zone = lambda s: next(z for z, lo, hi in ZONES if lo <= s < hi)
r2 = lambda x, d=2: None if x is None or not np.isfinite(x) else round(float(x), d)

def episodes(pos):
    return int(1 + (np.diff(pos) > 20).sum()) if len(pos) else 0

def build(m):
    px = c("^GSPC") if m == "US" else c("^KS11"); tr = scan.load_panel("US")["idx"].reindex(px.index).ffill() if m == "US" else px
    P = scan.load_panel(m); C = P["C"]; idx = px.index; al = lambda s: s.reindex(idx).ffill()
    I = []  # (key, group, name, series, unit, orient, in_comp)
    add = lambda *a: I.append(a)
    add("dd252", "추세·낙폭", "52주 고점 대비", (px / px.rolling(252).max() - 1) * 100, "%", 1, 1)
    add("d200", "추세·낙폭", "200일선 이격", (px / px.rolling(200).mean() - 1) * 100, "%", 1, 1)
    add("ret20", "추세·낙폭", "20일 수익률", (px / px.shift(20) - 1) * 100, "%", 1, 1)
    add("ret60", "추세·낙폭", "60일 수익률", (px / px.shift(60) - 1) * 100, "%", 1, 1)
    add("rsi14", "추세·낙폭", "RSI(14)", rsi(px.to_frame(), 14).iloc[:, 0], "", 1, 1)
    add("rv20", "변동성·공포", "20일 실현 변동성(연율)", px.pct_change().rolling(20).std() * np.sqrt(252) * 100, "%", -1, 1)
    add("vix", "변동성·공포", "VIX" if m == "US" else "미국 VIX", al(c("^VIX")), "", -1, 0)
    if m == "US": add("vixts", "변동성·공포", "VIX ÷ 3개월 VIX", al(c("^VIX") / c("^VIX3M")), "", -1, 0)
    ok = C.notna(); ma50 = C.rolling(50).mean(); ma200 = C.rolling(200).mean()
    add("b50", "시장 폭", "50일선 위 종목 비율", al(((C > ma50) & ma50.notna()).sum(axis=1) / ma50.notna().sum(axis=1) * 100), "%", 1, 0)
    add("b200", "시장 폭", "200일선 위 종목 비율", al(((C > ma200) & ma200.notna()).sum(axis=1) / ma200.notna().sum(axis=1) * 100), "%", 1, 0)
    hi = C.rolling(252).max(); lo = C.rolling(252).min(); n = hi.notna().sum(axis=1)
    add("hl", "시장 폭", "52주 신고가 − 신저가 종목 비율(5일 평균)", al((((C >= hi) & hi.notna()).sum(axis=1) - ((C <= lo) & lo.notna()).sum(axis=1)) / n * 100).rolling(5).mean(), "%p", 1, 0)
    if m == "US":
        cr = al(c("HYG") / c("IEF")); add("credit", "신용·금리·환율", "하이일드 ÷ 국채 60일 변화", (cr / cr.shift(60) - 1) * 100, "%", 1, 0)
        add("curve", "신용·금리·환율", "장단기 금리차(10년 − 3개월)", al(c("^TNX") - c("^IRX")), "%p", 0, 0)
        add("t10", "신용·금리·환율", "10년 국채 금리", al(c("^TNX")), "%", 0, 0)
    else:
        kq = al(c("^KQ11")); add("kqrel", "신용·금리·환율", "코스닥 − 코스피 60일 수익률 차", ((kq / kq.shift(60)) - (px / px.shift(60))) * 100, "%p", 1, 0)
        fx = al(c("KRW=X")); add("fx60", "신용·금리·환율", "원/달러 환율 60일 변화", (fx / fx.shift(60) - 1) * 100, "%", -1, 0)
        add("fx", "신용·금리·환율", "원/달러 환율", fx, "원", 0, 0)
        add("t10", "신용·금리·환율", "미국 10년 국채 금리", al(c("^TNX")), "%", 0, 0)
    # 패널이 시작되기 전(252일 미만) 구간과 워밍업 구간 제거
    first = {"US": "2006-01-03", "KR": "2006-01-03"}[m]; pstart = C.index[252]
    F = pd.DataFrame({k: s for k, g, nm, s, u, o, ic in I}, index=idx)
    for k in ("b50", "b200", "hl"): F.loc[F.index < pstart, k] = np.nan
    F = F[F.index >= first]; px = px[F.index]; tr = tr[F.index]
    fwd = {h: (tr.shift(-h) / tr - 1) * 100 for h in (20, 60, 120)}
    PCT = F.rank(pct=True) * 100; S = PCT.copy()
    for k, g, nm, s, u, o, ic in I:
        if o == -1: S[k] = 100 - PCT[k] + 100 / PCT[k].notna().sum()
    core = [k for k, g, nm, s, u, o, ic in I if ic]; comp = S[core].mean(axis=1, skipna=False); comp_pct = comp.rank(pct=True) * 100
    t = F.index[-1]; pos = np.arange(len(F))
    base = {h: (float(fwd[h].dropna().mean()), float((fwd[h].dropna() > 0).mean() * 100)) for h in fwd}
    def after(mask):
        mk = mask & fwd[60].notna(); o = dict(days=int(mk.sum()), episodes=episodes(pos[mk.to_numpy()]))
        for h in (20, 60):
            x = fwd[h][mask & fwd[h].notna()]; o[f"f{h}"] = r2(x.mean()); o[f"w{h}"] = r2((x > 0).mean() * 100, 1)
        x = fwd[60][mk]; o["p10_60"] = r2(x.quantile(.1)); o["p90_60"] = r2(x.quantile(.9)); return o
    rows = []
    for j, (k, g, nm, s, u, o, ic) in enumerate(I):
        p = float(PCT[k].iloc[-1]); lo_, hi_ = max(0, min(90, p - 5)), min(100, max(10, p + 5)); mk = (PCT[k] >= lo_) & (PCT[k] <= hi_); a = after(mk); v = F[k][mk]
        sc = float(S[k].iloc[-1]) if o else None
        rows.append(dict(id=f"{m}_{k}", market=m, ord=j, grp=g, grp_easy=GEASY[g], name=nm, easy=EASY[k][0], what=EASY[k][1], value=r2(F[k].iloc[-1]), unit=u, signed="Y" if k in ("dd252", "d200", "ret20", "ret60", "hl", "credit", "curve", "kqrel", "fx60") else "", pct=r2(p, 1), score=r2(sc, 1), zone=zone(sc) if o else "방향 없음", in_comp="포함" if ic else "",
                         since=int(F[k].first_valid_index().year), lo=r2(v.min()), hi=r2(v.max()), **a, e20=r2(a["f20"] - base[20][0]), e60=r2(a["f60"] - base[60][0])))
    zrows = []; cz = zone(float(comp_pct.iloc[-1]))
    for z, lo_, hi_ in ZONES:
        zrows.append(dict(id=f"{m}_{z}", market=m, zone=z, lo=lo_, hi=min(hi_, 100), **after((comp_pct >= lo_) & (comp_pct < hi_)), current="현재" if z == cz else ""))
    zr = next(r for r in zrows if r["current"]); sc_now = [r for r in rows if r["score"] is not None]
    ML = json.load(open(f"out/ml_{m}.json")); b50 = F["b50"].iloc[-1] / 100; ur = ML["uni"]["breadth50"]["20"]; st = min(ur, key=lambda r: 0 if r["lo"] <= b50 <= r["hi"] else min(abs(b50 - r["lo"]), abs(b50 - r["hi"])))
    summary = dict(market=m, name={"US": "미국", "KR": "한국"}[m], index_name={"US": "S&P 500", "KR": "코스피"}[m], asof=str(t.date()), level=r2(px.iloc[-1]), chg1d=r2((px.iloc[-1] / px.iloc[-2] - 1) * 100),
                   high252=r2(px.iloc[-252:].max()), high_date=str(px.iloc[-252:].idxmax().date()), dd252=r2(F["dd252"].iloc[-1]), comp=r2(comp.iloc[-1], 1), comp_pct=r2(comp_pct.iloc[-1], 1), zone=cz,
                   n_fear=sum(r["zone"] == "공포" for r in sc_now), n_weak=sum(r["zone"] == "약세" for r in sc_now), n_mid=sum(r["zone"] == "중립" for r in sc_now), n_strong=sum(r["zone"] == "강세" for r in sc_now), n_hot=sum(r["zone"] == "과열" for r in sc_now), n_ind=len(sc_now),
                   z_f20=zr["f20"], z_w20=zr["w20"], z_f60=zr["f60"], z_w60=zr["w60"], z_p10_60=zr["p10_60"], z_p90_60=zr["p90_60"], z_days=zr["days"], z_eps=zr["episodes"],
                   base20=r2(base[20][0]), bw20=r2(base[20][1], 1), base60=r2(base[60][0]), bw60=r2(base[60][1], 1), since=int(F.index[0].year),
                   best_thr=r2(ur[0]["hi"] * 100, 1), best_f20=r2(ur[0]["mean"] * 100), best_w20=r2(ur[0]["wr"] * 100, 1), last_low_date=str(F["b50"][F["b50"] <= ur[0]["hi"] * 100].index[-1].date()), b50=r2(F["b50"].iloc[-1], 1), n_stocks=int(C.shape[1]),
                   study_lo=r2(st["lo"] * 100, 1), study_hi=r2(st["hi"] * 100, 1), study_f20=r2(st["mean"] * 100), study_w20=r2(st["wr"] * 100, 1), study_base20=r2(ML["base"]["20"]["mean"] * 100), study_bw20=r2(ML["base"]["20"]["wr"] * 100, 1))
    H = pd.DataFrame(dict(close=px, ma200=px.rolling(200).mean(), b50=F["b50"], comp_pct=comp_pct)).iloc[-756:]
    hrows = [dict(id=f"{m}_{d.date()}", market=m, date=str(d.date()), close=r2(r.close), ma200=r2(r.ma200), b50=r2(r.b50, 1), comp_pct=r2(r.comp_pct, 1)) for d, r in H.iterrows()]
    # 유사 국면: 지수 기반 6개 상태 점수가 가장 가까웠던 과거 날짜 (120일 이후 수익률이 있는 날, 60거래일 안의 중복 제외)
    cand = S[core].dropna(); cand = cand[fwd[120].reindex(cand.index).notna()]; dist = np.sqrt(((cand - S[core].iloc[-1]) ** 2).mean(axis=1)).sort_values(); pick = []
    for d in dist.index:
        i = F.index.get_loc(d)
        if all(abs(i - q) > 60 for q in pick): pick.append(i)
        if len(pick) == 6: break
    arows = [dict(id=f"{m}_{k + 1}", market=m, rank=k + 1, date=str(F.index[i].date()), level=r2(px.iloc[i]), dd252=r2(F["dd252"].iloc[i]), comp_pct=r2(comp_pct.iloc[i], 1), dist=r2(dist[F.index[i]], 1),
                  f20=r2(fwd[20].iloc[i]), f60=r2(fwd[60].iloc[i]), f120=r2(fwd[120].iloc[i])) for k, i in enumerate(pick)]
    return summary, rows, zrows, hrows, arows

if __name__ == "__main__":
    out = dict(summary=[], indicators=[], zones=[], history=[], analogs=[])
    for m in ("US", "KR"):
        s, r, z, h, a = build(m); out["summary"].append(s); out["indicators"] += r; out["zones"] += z; out["history"] += h; out["analogs"] += a
    code = open(__file__, encoding="utf-8").read(); now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = [dict(label="market_state.py", value=code, type="code", lang="python"), dict(label="입력", value="Yahoo Finance 일봉 · 네이버 금융 일봉 (" + out["summary"][0]["asof"] + " 종가까지)"), dict(label="계산 시각", value=now)]
    for k, rows in out.items(): json.dump(dict(rows=rows, meta=meta), open(f"state/{k}.json", "w"), ensure_ascii=False, allow_nan=False)
    for s in out["summary"]: print(json.dumps(s, ensure_ascii=False))
    for r in out["indicators"]: print(r["market"], f"{r['name']:<28}", r["value"], r["unit"], "| pct", r["pct"], "score", r["score"], r["zone"], "| since", r["since"], "range", r["lo"], r["hi"], "| days", r["days"], "eps", r["episodes"], "| f20", r["f20"], r["w20"], "f60", r["f60"], r["w60"], "p10/90", r["p10_60"], r["p90_60"])
    for r in out["zones"]: print(r)
    for r in out["analogs"]: print(r)
