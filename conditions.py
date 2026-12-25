"""지표 계산 + 조건(불리언 신호) 생성.

입력: O,H,L,C,V = (날짜 x 종목) wide DataFrame (수정주가), idx = 시장지수 종가 Series
출력: conds = {name: bool ndarray [T,N]}, meta = {name: (category, 한글 라벨)}
모든 조건은 t일 종가까지의 정보만 사용한다 (미래 참조 없음).
"""
import numpy as np
import pandas as pd


def wilder(df, n):
    return df.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(C, n):
    d = C.diff()
    up = wilder(d.clip(lower=0), n)
    dn = wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan)).fillna(np.inf).where(up.notna())


def rolling_mad(df, n):
    a = df.to_numpy(dtype=np.float64)
    out = np.full_like(a, np.nan)
    w = np.lib.stride_tricks.sliding_window_view(a, n, axis=0)  # [T-n+1, N, n]
    m = w.mean(axis=2, keepdims=True)
    out[n - 1:] = np.abs(w - m).mean(axis=2)
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def streak(sign_bool):
    """연속 True 일수 (오늘 포함)."""
    a = sign_bool.to_numpy()
    out = np.zeros(a.shape, dtype=np.int16)
    run = np.zeros(a.shape[1], dtype=np.int16)
    for t in range(a.shape[0]):
        run = np.where(a[t], run + 1, 0)
        out[t] = run
    return pd.DataFrame(out, index=sign_bool.index, columns=sign_bool.columns)


def build_conditions(O, H, L, C, V, idx):
    conds, meta = {}, {}

    def add(name, cat, label, df):
        if isinstance(df, pd.Series):  # 시장 레짐: 날짜별 값 -> 전 종목에 브로드캐스트
            arr = np.repeat(df.reindex(C.index).fillna(False).to_numpy(bool)[:, None], C.shape[1], axis=1)
        else:
            arr = df.fillna(False).to_numpy(bool)
        conds[name] = arr
        meta[name] = (cat, label)

    Cp = C.shift(1)
    ret1 = C / Cp - 1
    sma = {n: C.rolling(n).mean() for n in (5, 10, 20, 50, 60, 120, 200)}

    # 1. 장기 추세
    add("c>ma200", "장기추세", "종가 > 200일선", C > sma[200])
    add("c<ma200", "장기추세", "종가 < 200일선", C < sma[200])
    add("ma50>ma200", "장기추세", "50일선 > 200일선", sma[50] > sma[200])
    add("ma50<ma200", "장기추세", "50일선 < 200일선", sma[50] < sma[200])

    # 2. 중기 추세/배열
    add("c>ma20", "중기추세", "종가 > 20일선", C > sma[20])
    add("c<ma20", "중기추세", "종가 < 20일선", C < sma[20])
    add("c>ma60", "중기추세", "종가 > 60일선", C > sma[60])
    add("c<ma60", "중기추세", "종가 < 60일선", C < sma[60])
    add("align_up", "중기추세", "정배열(5>20>60>120)", (sma[5] > sma[20]) & (sma[20] > sma[60]) & (sma[60] > sma[120]))
    add("align_dn", "중기추세", "역배열(5<20<60<120)", (sma[5] < sma[20]) & (sma[20] < sma[60]) & (sma[60] < sma[120]))

    # 3. 이평 교차 이벤트
    gc520 = (sma[5] > sma[20]) & (sma[5].shift(1) <= sma[20].shift(1))
    dc520 = (sma[5] < sma[20]) & (sma[5].shift(1) >= sma[20].shift(1))
    gc2060 = (sma[20] > sma[60]) & (sma[20].shift(1) <= sma[60].shift(1))
    add("gc5_20", "이평교차", "5/20 골든크로스(당일)", gc520)
    add("dc5_20", "이평교차", "5/20 데드크로스(당일)", dc520)
    add("gc20_60", "이평교차", "20/60 골든크로스(최근3일)", gc2060.rolling(3).max() > 0)
    add("xup_ma20", "이평교차", "종가 20일선 상향돌파(당일)", (C > sma[20]) & (Cp <= sma[20].shift(1)))
    add("xdn_ma20", "이평교차", "종가 20일선 하향이탈(당일)", (C < sma[20]) & (Cp >= sma[20].shift(1)))

    # 4. RSI(14)
    r14 = rsi(C, 14)
    add("rsi14<30", "RSI14", "RSI(14) < 30", r14 < 30)
    add("rsi14<40", "RSI14", "RSI(14) < 40", r14 < 40)
    add("rsi14>60", "RSI14", "RSI(14) > 60", r14 > 60)
    add("rsi14>70", "RSI14", "RSI(14) > 70", r14 > 70)
    add("rsi14_xup30", "RSI14", "RSI(14) 30 상향돌파", (r14 > 30) & (r14.shift(1) <= 30))

    # 5. 단기 RSI(2)
    r2 = rsi(C, 2)
    add("rsi2<5", "RSI2", "RSI(2) < 5", r2 < 5)
    add("rsi2<10", "RSI2", "RSI(2) < 10", r2 < 10)
    add("rsi2<25", "RSI2", "RSI(2) < 25", r2 < 25)
    add("rsi2>90", "RSI2", "RSI(2) > 90", r2 > 90)

    # 6. 스토캐스틱 (14,3,3)
    ll, hh = L.rolling(14).min(), H.rolling(14).max()
    k = (100 * (C - ll) / (hh - ll).replace(0, np.nan)).rolling(3).mean()
    d = k.rolling(3).mean()
    add("stoch<20", "스토캐스틱", "Stoch %K < 20", k < 20)
    add("stoch>80", "스토캐스틱", "Stoch %K > 80", k > 80)
    add("stoch_xup", "스토캐스틱", "Stoch %K>%D 상향교차(과매도권 <30)", (k > d) & (k.shift(1) <= d.shift(1)) & (d < 30))
    add("stoch_xdn", "스토캐스틱", "Stoch %K<%D 하향교차(과매수권 >70)", (k < d) & (k.shift(1) >= d.shift(1)) & (d > 70))

    # 7. MACD (12,26,9)
    macd = C.ewm(span=12, adjust=False, min_periods=26).mean() - C.ewm(span=26, adjust=False, min_periods=26).mean()
    sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    hist = macd - sig
    add("macd_hist>0", "MACD", "MACD 히스토그램 > 0", hist > 0)
    add("macd_hist<0", "MACD", "MACD 히스토그램 < 0", hist < 0)
    add("macd_xup", "MACD", "MACD 시그널 상향교차(당일)", (hist > 0) & (hist.shift(1) <= 0))
    add("macd_xup_neg", "MACD", "MACD 상향교차 & MACD<0(바닥권)", (hist > 0) & (hist.shift(1) <= 0) & (macd < 0))
    add("macd>0&hist>0", "MACD", "MACD > 0 & 히스토그램 > 0", (macd > 0) & (hist > 0))
    add("macd_hist_turn", "MACD", "히스토그램 음수권 3일 연속 개선",
        (hist < 0) & (hist > hist.shift(1)) & (hist.shift(1) > hist.shift(2)) & (hist.shift(2) > hist.shift(3)))

    # 8. 볼린저밴드 (20,2)
    sd = C.rolling(20).std(ddof=0)
    up, lo = sma[20] + 2 * sd, sma[20] - 2 * sd
    pb = (C - lo) / (up - lo).replace(0, np.nan)
    bw = (up - lo) / sma[20]
    add("bb<lower", "볼린저", "종가 < 볼린저 하단", C < lo)
    add("bb_pb<0.2", "볼린저", "%B < 0.2", pb < 0.2)
    add("bb>upper", "볼린저", "종가 > 볼린저 상단", C > up)
    add("bb_pb>0.8", "볼린저", "%B > 0.8", pb > 0.8)
    add("bb_squeeze", "볼린저", "밴드폭 스퀴즈(126일 하위10%)", bw.rolling(126).rank(pct=True) < 0.10)
    add("bb_reentry", "볼린저", "하단 이탈 후 재진입(당일)", (C > lo) & (Cp <= lo.shift(1)))

    # 9. 신고가/신저가
    h20, h60, h252 = (H.rolling(n).max() for n in (20, 60, 252))
    l20, l60 = (L.rolling(n).min() for n in (20, 60))
    add("high20", "고저돌파", "20일 신고가(종가 돌파)", C > h20.shift(1))
    add("high60", "고저돌파", "60일 신고가(종가 돌파)", C > h60.shift(1))
    add("high252", "고저돌파", "52주 신고가(종가 돌파)", C > h252.shift(1))
    add("near_high252", "고저돌파", "52주 고가 대비 -5% 이내", C > 0.95 * h252)
    add("low20", "고저돌파", "20일 신저가(종가 이탈)", C < l20.shift(1))
    add("low60", "고저돌파", "60일 신저가(종가 이탈)", C < l60.shift(1))
    add("dd30_high252", "고저돌파", "52주 고가 대비 -30% 이상 하락", C < 0.70 * h252)

    # 10. 거래량
    v20 = V.rolling(20).mean()
    vr = V / v20.shift(1)
    obv = (np.sign(C.diff()).fillna(0) * V).cumsum()
    add("vol>2x", "거래량", "거래량 > 20일평균 2배", vr > 2)
    add("vol>3x", "거래량", "거래량 > 20일평균 3배", vr > 3)
    add("vol<0.5x", "거래량", "거래량 < 20일평균 0.5배", vr < 0.5)
    add("obv>ma", "거래량", "OBV > OBV 20일선", obv > obv.rolling(20).mean())
    add("vol5>1.5x", "거래량", "5일평균 거래량 > 20일평균 1.5배", V.rolling(5).mean() > 1.5 * v20)

    # 11. 캔들/가격행동
    rng = (H - L).replace(0, np.nan)
    ibs = (C - L) / rng
    dn_st, up_st = streak(C < Cp), streak(C > Cp)
    body = (C - O).abs()
    add("down3", "캔들", "3일 연속 하락", dn_st == 3)
    add("down4+", "캔들", "4일 이상 연속 하락", dn_st >= 4)
    add("up3+", "캔들", "3일 이상 연속 상승", up_st >= 3)
    add("ibs<0.2", "캔들", "IBS < 0.2 (저가 부근 마감)", ibs < 0.2)
    add("ibs>0.8", "캔들", "IBS > 0.8 (고가 부근 마감)", ibs > 0.8)
    add("bigdown", "캔들", "당일 -3% 이하 급락", ret1 < -0.03)
    add("bigup", "캔들", "당일 +3% 이상 & 고가부근 마감(장대양봉)", (ret1 > 0.03) & (ibs > 0.7))
    add("gapdn", "캔들", "갭하락 -2% 이하", O / Cp - 1 < -0.02)
    add("gapup", "캔들", "갭상승 +2% 이상", O / Cp - 1 > 0.02)
    add("engulf", "캔들", "상승 장악형", (C > O) & (Cp < O.shift(1)) & (C > O.shift(1)) & (O < Cp))
    add("hammer", "캔들", "망치형(긴 아래꼬리)", ((np.minimum(O, C) - L) > 2 * body) & ((H - np.maximum(O, C)) < body) & (rng / C > 0.015))

    # 12. 단기 수익률/이격도
    r5, r20 = C / C.shift(5) - 1, C / C.shift(20) - 1
    disp = C / sma[20]
    add("ret5<-7", "단기수익률", "5일 수익률 < -7%", r5 < -0.07)
    add("ret5>+7", "단기수익률", "5일 수익률 > +7%", r5 > 0.07)
    add("disp20<95", "단기수익률", "20일 이격도 < 95", disp < 0.95)
    add("disp20>105", "단기수익률", "20일 이격도 > 105", disp > 1.05)
    add("ret20<-15", "단기수익률", "20일 수익률 < -15%", r20 < -0.15)
    add("ret20>+15", "단기수익률", "20일 수익률 > +15%", r20 > 0.15)

    # 13. ADX/DMI (14)
    tr = pd.concat([H - L, (H - Cp).abs(), (L - Cp).abs()], keys=[0, 1, 2]).groupby(level=1).max().reindex(C.index)
    um, dm = H.diff(), -L.diff()
    pdm = um.where((um > dm) & (um > 0), 0.0)
    mdm = dm.where((dm > um) & (dm > 0), 0.0)
    atr = wilder(tr, 14)
    pdi, mdi = 100 * wilder(pdm, 14) / atr, 100 * wilder(mdm, 14) / atr
    adx = wilder(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), 14)
    add("adx>25_up", "ADX", "ADX > 25 & +DI > -DI", (adx > 25) & (pdi > mdi))
    add("adx>25_dn", "ADX", "ADX > 25 & -DI > +DI", (adx > 25) & (mdi > pdi))
    add("adx<20", "ADX", "ADX < 20 (무추세)", adx < 20)
    add("di_xup", "ADX", "+DI가 -DI 상향교차(당일)", (pdi > mdi) & (pdi.shift(1) <= mdi.shift(1)))

    # 14. CCI / MFI / Williams %R
    tp = (H + L + C) / 3
    cci = (tp - tp.rolling(20).mean()) / (0.015 * rolling_mad(tp, 20)).replace(0, np.nan)
    mf = tp * V
    pmf = mf.where(tp > tp.shift(1), 0.0).rolling(14).sum()
    nmf = mf.where(tp < tp.shift(1), 0.0).rolling(14).sum()
    mfi = 100 - 100 / (1 + pmf / nmf.replace(0, np.nan))
    wr = -100 * (hh - C) / (hh - ll).replace(0, np.nan)
    add("cci<-100", "기타오실레이터", "CCI(20) < -100", cci < -100)
    add("cci>100", "기타오실레이터", "CCI(20) > +100", cci > 100)
    add("mfi<20", "기타오실레이터", "MFI(14) < 20", mfi < 20)
    add("mfi>80", "기타오실레이터", "MFI(14) > 80", mfi > 80)
    add("wr<-90", "기타오실레이터", "Williams %R < -90", wr < -90)

    # 15. 변동성
    atrp = atr / C
    atr_rank = atrp.rolling(252).rank(pct=True)
    add("atr_low", "변동성", "ATR% 1년 하위 20% (저변동)", atr_rank < 0.2)
    add("atr_high", "변동성", "ATR% 1년 상위 20% (고변동)", atr_rank > 0.8)
    add("nr7", "변동성", "NR7 (7일 중 최소 변동폭)", (H - L) <= (H - L).rolling(7).min())

    # 16. 시장 레짐 (지수 기준)
    im200, im20 = idx.rolling(200).mean(), idx.rolling(20).mean()
    ir14, ir2 = rsi(idx.to_frame("i"), 14)["i"], rsi(idx.to_frame("i"), 2)["i"]
    idn = streak((idx < idx.shift(1)).to_frame("i"))["i"]
    add("mkt>ma200", "시장레짐", "지수 > 200일선", idx > im200)
    add("mkt<ma200", "시장레짐", "지수 < 200일선", idx < im200)
    add("mkt>ma20", "시장레짐", "지수 > 20일선", idx > im20)
    add("mkt_rsi14<35", "시장레짐", "지수 RSI(14) < 35", ir14 < 35)
    add("mkt_rsi2<10", "시장레짐", "지수 RSI(2) < 10", ir2 < 10)
    add("mkt_down3", "시장레짐", "지수 3일 이상 연속 하락", idn >= 3)

    # 17. 중장기 모멘텀 / 상대강도
    r126 = C / C.shift(126) - 1
    r12_1 = C.shift(21) / C.shift(252) - 1
    rs63 = (C / C.shift(63) - 1).rank(axis=1, pct=True)
    add("mom6m>20", "모멘텀", "6개월 수익률 > +20%", r126 > 0.20)
    add("mom6m<-20", "모멘텀", "6개월 수익률 < -20%", r126 < -0.20)
    add("mom12_1>0", "모멘텀", "12-1개월 모멘텀 > 0", r12_1 > 0)
    add("rs63_top20", "모멘텀", "3개월 상대강도 상위 20%", rs63 > 0.8)
    add("rs63_bot20", "모멘텀", "3개월 상대강도 하위 20%", rs63 < 0.2)

    return conds, meta
