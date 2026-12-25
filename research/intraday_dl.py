"""분봉 수집: Yahoo chart API. 1m = 최근 29일(8일 단위 4회), 5m = 최근 60일."""
import sys, os, time, pickle
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
import download as d
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"}
NOW = int(time.time())

def chart(sym, iv, **kw):
    q = "&".join(f"{k}={v}" for k, v in kw.items())
    for a in range(4):
        try:
            r = requests.get(f"https://query{1 + a % 2}.finance.yahoo.com/v8/finance/chart/{sym}?interval={iv}&includePrePost=false&{q}", headers=UA, timeout=30)
            if r.status_code == 200:
                res = r.json()["chart"]["result"][0]
                if "timestamp" not in res: return None
                df = pd.DataFrame(res["indicators"]["quote"][0], index=pd.to_datetime(res["timestamp"], unit="s"))
                return df[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
            if r.status_code in (404, 400, 422): return None
        except Exception: pass
        time.sleep(2 * (a + 1))
    raise RuntimeError("fail " + sym)

def fetch(sym, iv):
    if iv == "5m": return chart(sym, "5m", range="60d")
    parts = [chart(sym, "1m", period1=NOW - (k + 7) * 86400 - 3600, period2=NOW - k * 86400) for k in (22, 15, 8)] + [chart(sym, "1m", range="7d")]
    parts = [p for p in parts if p is not None and len(p)]
    if not parts: return None
    df = pd.concat(parts); return df[~df.index.duplicated()].sort_index()

def run(market, iv):
    if market == "US":
        syms = {t: t for t in pd.read_csv("data/US_list.csv").ticker}
    else:
        fp = "data/KR_list_wide.csv"
        if not os.path.exists(fp): d.kr_list(400, 700).to_csv(fp, index=False)
        L = pd.read_csv(fp, dtype={"ticker": str})
        syms = {r.ticker: r.ticker + (".KS" if r.market == "KOSPI" else ".KQ") for r in L.itertuples()}
    cdir = f"data/intra/{market}_{iv}"; os.makedirs(cdir, exist_ok=True)
    def one(item):
        t, s = item; fp = f"{cdir}/{t}.pkl"
        if os.path.exists(fp): return t, True
        try:
            df = fetch(s, iv)
            if df is None or len(df) < 500: return t, False
            df.astype("float32").to_pickle(fp); return t, True
        except Exception: return t, False
    ok = 0
    with ThreadPoolExecutor(6) as ex:
        for i, (t, g) in enumerate(ex.map(one, syms.items())):
            ok += g
            if i % 200 == 0: print(market, iv, i, len(syms), "ok", ok, flush=True)
    print("done", market, iv, ok, "/", len(syms), flush=True)

if __name__ == "__main__":
    for m in ("US", "KR"):
        for iv in ("1m", "5m"): run(m, iv)
