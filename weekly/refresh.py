"""주간 갱신: 시세를 처음부터 새로 받아 state/*.json 다섯 개를 다시 만든다.

사용   python3 refresh.py            (이 파일이 있는 폴더에서 실행)
필요   pandas, numpy, requests / 접속: query1·query2.finance.yahoo.com, fchart.stock.naver.com
결과   state/{summary,indicators,zones,history,analogs}.json
실패   내려받은 종목이 너무 적거나 마지막 거래일이 10일보다 오래되면 0 이 아닌 코드로 끝난다. 그때는 게시하지 않는다.
"""
import os, sys, shutil, pickle, json, subprocess, datetime
import pandas as pd
import download as D

MACRO = ["^VIX", "^VIX3M", "^TNX", "^IRX", "^GSPC", "^KS11", "^KQ11", "KRW=X", "HYG", "IEF"]
MIN_OK = {"US": 520, "KR": 480}   # 첫 계산 때 미국 582, 한국 539 종목


def fail(msg):
    print("REFRESH FAILED:", msg, flush=True); sys.exit(2)


def main():
    here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
    for d in ("data", "state", "out"): os.makedirs(d, exist_ok=True)
    shutil.rmtree("data/raw", ignore_errors=True)
    mac = {}
    for s in MACRO:
        mac[s] = D.yahoo(s); print("macro", s, len(mac[s]), mac[s].index[-1].date(), flush=True)
    pickle.dump(mac, open("data/macro.pkl", "wb"))
    today = pd.Timestamp(datetime.datetime.now(datetime.timezone.utc).date())
    for s in ("^GSPC", "^KS11"):
        if (today - mac[s].index[-1]).days > 10: fail(f"{s} 마지막 거래일 {mac[s].index[-1].date()} 이 너무 오래됨")
    jobs = (("US", D.us_list(), D.yahoo, lambda: D.yahoo("SPY")["C"]),
            ("KR", pd.read_csv("KR_list.csv", dtype={"ticker": str}), D.naver, lambda: D.naver("KOSPI")["C"]))
    for name, info, fn, idxfn in jobs:
        idx = idxfn(); data, errs = D.fetch_all(info.ticker.tolist(), fn, f"data/raw/{name}")
        print(name, "ok", len(data), "err", len(errs), list(errs.items())[:8], flush=True)
        if len(data) < MIN_OK[name]: fail(f"{name} 종목 {len(data)}개만 받음 (최소 {MIN_OK[name]})")
        D.to_panel(data, idx, info, name)
    r = subprocess.run([sys.executable, "market_state.py"], capture_output=True, text=True)
    if r.returncode: fail("market_state.py 오류\n" + r.stderr[-2000:])
    S = json.load(open("state/summary.json"))["rows"]
    H = json.load(open("state/history.json"))["rows"]
    for s in S:
        h = [r for r in H if r["market"] == s["market"]]; p = h[-6]   # 5거래일 전
        print("RESULT", s["market"], "asof", s["asof"], s["index_name"], s["level"], "| 종합 점수", s["comp_pct"], s["zone"], "| 5거래일 전(" + p["date"] + ")", s["index_name"], p["close"], "종합 점수", p["comp_pct"],
              "| 52주 고점 대비", s["dd252"], "| 구간별 지표 수 공포", s["n_fear"], "약세", s["n_weak"], "중립", s["n_mid"], "강세", s["n_strong"], "과열", s["n_hot"], "| 종목", s["n_stocks"], flush=True)
    for k in ("summary", "indicators", "zones", "history", "analogs"):
        n = len(json.load(open(f"state/{k}.json"))["rows"]); print("rows", k, n)
        if n == 0: fail(f"{k} 가 비어 있음")
    print("REFRESH OK")


if __name__ == "__main__":
    main()
