"""가격 데이터 수집.
US: 나스닥 스크리너(시총 상위 종목 목록) + Yahoo chart API(수정주가 일봉)
KR: 네이버 시가총액 순위(목록) + 네이버 fchart(수정주가 일봉)
결과: data/{US,KR,USETF,KRETF}_panel.pkl  = dict(O,H,L,C,V wide DataFrame, idx Series, info DataFrame)
"""
import sys, os, time, json, pickle, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
      "Accept": "application/json,text/plain,*/*", "Accept-Language": "en-US,en;q=0.9,ko;q=0.8"}
START = "2005-01-01"
S = requests.Session()
S.headers.update(UA)


def get(url, tries=4, **kw):
    err = None
    for a in range(tries):
        try:
            r = S.get(url, timeout=30, **kw)
            if r.status_code == 200:
                return r
            err = f"HTTP {r.status_code}"
            if r.status_code in (404, 400):
                break
        except Exception as e:  # noqa
            err = repr(e)[:120]
        time.sleep(1.5 * (a + 1))
    raise RuntimeError(f"{url[:90]} -> {err}")


# ---------------- US ----------------
US_TICKERS = """
AAPL MSFT NVDA AMZN GOOGL META TSLA BRK-B AVGO LLY JPM V UNH XOM MA COST HD PG JNJ WMT NFLX ABBV BAC CRM ORCL CVX KO MRK AMD
PEP ADBE TMO LIN ACN MCD CSCO ABT WFC GE IBM DHR QCOM TXN PM INTU CAT VZ NOW AMGN ISRG DIS PFE NEE GS SPGI RTX CMCSA UBER AMAT
T LOW UNP AXP HON PGR BKNG MS TJX ETN COP BLK SYK VRTX C ELV LMT BSX PLD MU ADI REGN PANW MMC ADP CB MDT LRCX KLAC FI SBUX GILD
BMY DE AMT SCHW CI UPS BX SO INTC MDLZ TMUS NKE MO ICE ZTS DUK CL SHW SNPS BA EQIX CDNS CME APH WM TT KKR MCK ANET EOG GD TDG
PH MCO AON CMG ITW CVS PYPL USB PNC NOC MSI HCA TGT EMR CTAS BDX ORLY FDX ECL WELL CSX MAR CEG MMM FCX SLB APD ROP AJG CARR
WMB NSC COF ABNB TFC PSX GM MPC AFL OKE NXPI HLT PCAR AZO SPG ADSK DLR TRV SRE ROST AEP JCI PSA NEM URI GWW BK MET KMI ALL O
DHI FTNT CPRT AIG CCI AMP D FIS PAYX VLO TEL MSCI KMB LHX PWR HUM PRU FAST IQV CMI OXY STZ F KVUE PEG A ODFL KR AME COR GIS
CTVA RSG EW IDXX IR YUM VRSK EXC MNST CNC CTSH HES OTIS KDP IT DOW EA SYY GEHC ACGL DD VMC MLM XEL HPQ NUE EXR BKR ED RCL
DFS MCHP HIG GLW EFX LULU CSGP XYL FANG ON IRM PPG VICI AVB EIX WAB ROK CBRE TSCO HWM MPWR WEC CDW MTD BIIB TRGP EBAY ANSS
FITB KHC WTW GPN DAL CHTR NVR ADM TROW AWK DXCM KEYS DOV CAH STT FTV PHM MTB BR EQR TTWO IFF HPE VTR ETR NDAQ LYB DTE WST
RJF DECK SBAC BRO FSLR HAL STE TYL PPL CHD AXON ES ZBH GRMN WY HUBB FE VLTO PTC DVN HBAN WDC NTAP CBOE LDOS STLD GPC TDY
INVH AEE WAT CPAY RF CINF MKC ARE COO CCL BALL TER SYF ALGN ULTA OMC STX HOLX K ATO CNP CLX MOH ESS LH DRI CMS WBD EXPD LUV
BAX TSN NTRS PFG APTV J AVY IEX MAA BBY FDS LVS JBHT TXT DGX EXPE ZBRA VRSN CE BLDR MAS EG SWKS L DG ILMN SNA NRG EQT WRB
PKG UAL IP CF KEY ALB DLTR AMCR CAG LNT NI POOL RVTY DOC PNR LYV GEN TRMB SWK KIM AKAM ENPH NDSN JBL VTRS ROL EVRG UDR HST
CPT MGM LW AES JKHY SJM REG INCY TECH EMN UHS CHRW BXP KMX TAP ALLE FFIV IPG CRL AOS EPAM NWSA BG TPR LKQ HII CTLT QRVO
HRL TFX GNRC WYNN DAY MOS HSIC AIZ PAYC MKTX APA HAS CPB MTCH BWA FMC PNW FRT NCLH IVZ GL CZR RL BEN DVA MHK BIO PARA FOXA
PLTR MRVL CRWD MELI ASML PDD AZN LIN WDAY DASH TEAM DDOG ZS TTD MDB CSX COIN SNOW NET SHOP SQ ROKU APP ARM SMCI VST DELL
KKR GEV SW CRH TPL ERIE LII WSM BURL TKO IBKR HOOD RBLX SPOT LPLA VRT EME FIX CVNA RDDT AFRM SOFI TOST NU MSTR ALNY TW
ARES APO OWL BAH CSL RPM WSO LECO GGG TOL NVT PSTG ENTG MANH NBIX UTHR EXEL DOCU ZM OKTA PINS SNAP TWLO HUBS VEEV NTNX
CHWY ETSY W DKNG RIVN LCID NIO XPEV LI BABA JD BIDU TSM TM SONY NVO SAP UL RY TD SHEL BP TTE HSBC SAN ING UBS DEO BTI
RIO BHP VALE PBR INFY HDB IBN MUFG SMFG NVS SNY GSK TAK ABEV ITUB BBD KB SHG PKX LPL CPNG SE GRAB
""".split()


def us_list():
    seen, t = set(), []
    for x in US_TICKERS:
        if x not in seen:
            seen.add(x); t.append(x)
    return pd.DataFrame({"ticker": t})


def yahoo(sym):
    p1 = int(pd.Timestamp(START).timestamp()); p2 = int(time.time())
    last = None
    for host in ("query1", "query2"):
        try:
            r = get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d&events=div%2Csplits&includeAdjustedClose=true", tries=3)
            res = r.json()["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                              index=pd.to_datetime(res["timestamp"], unit="s").normalize())
            df["adj"] = res["indicators"]["adjclose"][0]["adjclose"]
            df = df.dropna(subset=["close"])
            f = df["adj"] / df["close"]
            out = pd.DataFrame({"O": df["open"] * f, "H": df["high"] * f, "L": df["low"] * f, "C": df["adj"], "V": df["volume"]})
            return out[~out.index.duplicated()]
        except Exception as e:  # noqa
            last = e
    raise last


# ---------------- KR ----------------
def kr_list(n_kospi=350, n_kosdaq=250):
    out = []
    for mkt, n in (("KOSPI", n_kospi), ("KOSDAQ", n_kosdaq)):
        got, page = [], 1
        while len(got) < n * 1.4 and page <= 12:
            j = get(f"https://m.stock.naver.com/api/stocks/marketValue/{mkt}?page={page}&pageSize=100").json()
            st = j.get("stocks", [])
            if not st:
                break
            got += st; page += 1
        df = pd.DataFrame(got)
        df["market"] = mkt
        out.append((df, n))
    res = []
    for df, n in out:
        df = df[df.get("stockEndType", "stock") == "stock"] if "stockEndType" in df else df
        df = df[df["itemCode"].str.match(r"^\d{5}0$")]          # 보통주만 (우선주 제외)
        df = df[~df["stockName"].str.contains("스팩|리츠|인프라|호$", regex=True)]
        df["mcap"] = pd.to_numeric(df["marketValue"].astype(str).str.replace(",", ""), errors="coerce")
        res.append(df.sort_values("mcap", ascending=False).head(n))
    df = pd.concat(res)
    return df.rename(columns={"itemCode": "ticker", "stockName": "name"})[["ticker", "name", "mcap", "market"]].reset_index(drop=True)


def naver(code, count=5400):
    r = get(f"https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count={count}&requestType=0")
    items = re.findall(r'<item data="([^"]+)"', r.content.decode("euc-kr", "ignore"))
    rows = [x.split("|") for x in items]
    df = pd.DataFrame(rows, columns=["d", "O", "H", "L", "C", "V"])
    df.index = pd.to_datetime(df.pop("d"))
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df[df.index >= START]
    # 거래정지일: 시가/고가/저가가 0 으로 내려옴 -> 종가로 채우고 거래량 0 유지
    for c in "OHL":
        df[c] = df[c].where(df[c] > 0, df["C"])
    return df[~df.index.duplicated()]


US_ETF = "SPY QQQ IWM DIA MDY XLK XLF XLE XLV XLI XLY XLP XLU XLB SMH XBI IBB XRT KRE XHB XOP EFA EEM EWJ EWY".split()
KR_ETF = {"069500": "KODEX 200", "229200": "KODEX 코스닥150", "102110": "TIGER 200", "091160": "KODEX 반도체",
          "091170": "KODEX 은행", "091180": "KODEX 자동차", "102970": "KODEX 증권", "117680": "KODEX 철강",
          "117700": "KODEX 건설", "117460": "KODEX 에너지화학", "098560": "TIGER 방송통신", "139260": "TIGER 200 IT",
          "139220": "TIGER 200 건설", "139250": "TIGER 200 에너지화학", "139270": "TIGER 200 금융",
          "139230": "TIGER 200 중공업", "139240": "TIGER 200 철강소재", "143860": "TIGER 헬스케어",
          "157490": "TIGER 소프트웨어", "228790": "TIGER 화장품", "228800": "TIGER 여행레저",
          "226490": "KODEX 코스피", "232080": "TIGER 코스닥150", "152100": "ARIRANG 200", "148020": "KBSTAR 200"}


def fetch_all(tickers, fn, cache_dir, workers=6):
    os.makedirs(cache_dir, exist_ok=True)
    def one(t):
        fp = f"{cache_dir}/{t}.pkl"
        if os.path.exists(fp):
            return t, pd.read_pickle(fp), None
        try:
            df = fn(t)
            if len(df) < 300:
                return t, None, f"short({len(df)})"
            df.to_pickle(fp)
            return t, df, None
        except Exception as e:  # noqa
            return t, None, repr(e)[:150]
    data, errs = {}, {}
    with ThreadPoolExecutor(workers) as ex:
        for i, (t, df, e) in enumerate(ex.map(one, tickers)):
            if df is not None:
                data[t] = df
            else:
                errs[t] = e
            if i % 100 == 0:
                print(f"  {i}/{len(tickers)} ok={len(data)} err={len(errs)}", flush=True)
    return data, errs


def to_panel(data, idx, info, name):
    cal = idx.index
    P = {k: pd.DataFrame({t: d[k] for t, d in data.items()}).reindex(cal).astype("float64") for k in "OHLCV"}
    P["C"] = P["C"].ffill(limit=5)
    for k in "OHL":
        P[k] = P[k].fillna(P["C"])
    P["V"] = P["V"].fillna(0)
    first = P["C"].notna().idxmax()
    for k in "OHLCV":   # 상장 이전 구간은 NaN 유지
        P[k] = P[k].where(P["C"].notna())
    P["idx"] = idx
    P["info"] = info
    pd.to_pickle(P, f"data/{name}_panel.pkl")
    print(f"saved {name}: {P['C'].shape}, {cal[0].date()} ~ {cal[-1].date()}")


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "US":
        info = us_list(); info.to_csv("data/US_list.csv", index=False)
        print("US list", len(info), info.head(8).ticker.tolist())
        idx = yahoo("SPY")["C"]
        data, errs = fetch_all(info.ticker.tolist(), yahoo, "data/raw/US")
        print("errors:", dict(list(errs.items())[:20]), len(errs))
        to_panel(data, idx, info, "US")
        data, errs = fetch_all(US_ETF, yahoo, "data/raw/US")
        to_panel(data, idx, pd.DataFrame({"ticker": US_ETF}), "USETF")
    elif which == "KR":
        info = kr_list(); info.to_csv("data/KR_list.csv", index=False)
        print("KR list", len(info), info.head(8).name.tolist())
        idx = naver("KOSPI")["C"]
        data, errs = fetch_all(info.ticker.tolist(), naver, "data/raw/KR")
        print("errors:", dict(list(errs.items())[:20]), len(errs))
        to_panel(data, idx, info, "KR")
        data, errs = fetch_all(list(KR_ETF), naver, "data/raw/KR")
        print("etf errors:", errs)
        to_panel(data, idx, pd.DataFrame({"ticker": list(KR_ETF), "name": list(KR_ETF.values())}), "KRETF")
