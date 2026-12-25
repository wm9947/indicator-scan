# indicator-scan

Research code that tests indicator combinations, scalping, and random-entry state learning on the US and Korean stock markets, plus the calculation behind the "Current market state" dashboard built from that research.

## Layout

| Path | Contents |
|---|---|
| `market_state_*.json` | Latest weekly market-state data (overwritten every Sunday) |
| `results/YYYY/MM/` | Past weekly results, one set per week, named by the last trading day |
| `weekly/` | Everything the Sunday refresh runs: download, indicator calculation, publishing scripts, and the two `out/ml_*.json` inputs it reads |
| `research/` | Earlier research the dashboard grew out of. Not used by the weekly refresh |

Inside `research/` (run its scripts from that folder):

| Path | Contents |
|---|---|
| `download.py`, `conditions.py`, `scan.py` | Price download (Yahoo, Naver Finance), indicator conditions, indicator-combination scan |
| `profit.py`, `intraday_scan.py`, `scalp.py`, `bf_*.py` | Profit simulation, 1-minute and 5-minute surge chasing, brute-force scalping search |
| `ml_state.py`, `ml_intra.py`, `ml_extra.py` | Learning which states were most profitable for randomly timed entries |
| `out/*.json` | Result summaries of the searches above |
| `site/` | Research results page and its data |
| `market_state.py` | Market-state calculation (same file as `weekly/market_state.py`) |
| `state/page/` | Dashboard page generator (`build.py`) |
| `skills/eli5/` | Skill for explaining things to non-specialists |

## Weekly refresh

```
cd weekly && python3 refresh.py
```

Downloads prices from scratch and writes five JSON files to `weekly/state/`: `summary`, `indicators`, `zones`, `history`, `analogs`. It needs `pandas`, `numpy` and `requests`, and connects to `query1`/`query2.finance.yahoo.com` and `fchart.stock.naver.com`. It exits with an error if too few stocks were downloaded or the last trading day is more than 10 days old.

## Weekly results

Every Sunday a scheduled run recalculates the market state through the last Friday close, updates the dashboard, and commits the results here.

- Latest: `market_state_summary.json`, `market_state_indicators.json`, `market_state_zones.json`, `market_state_history.json`, `market_state_analogs.json` in the repository root.
- Archive: `results/YYYY/MM/<last trading day>_{summary,indicators,zones,analogs}.json`. `history` is left out of the archive because each week's file already holds the last three years.

`weekly/publish_git.py` copies the output of `refresh.py` into this layout.

`download.py`, `conditions.py`, `scan.py` and `market_state.py` in `weekly/` are the ones the refresh uses; `research/` holds identical copies for the research scripts. Change both when the calculation changes.

## Notes

These are statistics computed from past prices, not investment advice. The stock panel holds only currently listed stocks, so it has survivorship bias. Downloaded prices (`data/`) are not stored in the repository.

## Support

If the code or data here is useful to you, you can support its upkeep with a coffee. Support is for maintaining the code and data, not for investment advice.

<a href="https://buymeacoffee.com/dan.park"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" height="48"></a>

---

# indicator-scan (한국어)

미국·한국 주식시장에서 지표 조합, 단타, 무작위 진입 학습을 검증한 연구 코드와, 그 결과로 만든 "현재 시장 상태 평가" 대시보드의 계산 코드입니다.

## 구성

| 경로 | 내용 |
|---|---|
| `market_state_*.json` | 최신 주간 시장 상태 데이터(매주 일요일에 덮어씀) |
| `results/YYYY/MM/` | 지난 주간 결과. 주마다 한 묶음이며 파일 이름은 마지막 거래일 |
| `weekly/` | 일요일 갱신이 실행하는 전부: 시세 수집, 지표 계산, 발행 스크립트, 그리고 계산이 읽는 `out/ml_*.json` 두 개 |
| `research/` | 대시보드의 바탕이 된 예전 연구. 주간 갱신에는 쓰이지 않음 |

`research/` 안(스크립트는 그 폴더에서 실행):

| 경로 | 내용 |
|---|---|
| `download.py`, `conditions.py`, `scan.py` | 시세 수집(Yahoo, 네이버 금융), 지표 조건, 지표 조합 탐색 |
| `profit.py`, `intraday_scan.py`, `scalp.py`, `bf_*.py` | 실제 손익 시뮬레이션, 1분·5분 급등 추격, 단타 전수 탐색 |
| `ml_state.py`, `ml_intra.py`, `ml_extra.py` | 무작위 진입 매매에서 이익이 큰 상태를 학습 |
| `out/*.json` | 위 탐색의 결과 요약 |
| `site/` | 연구 결과 페이지("지표 조합 승률 탐색")와 그 데이터 |
| `market_state.py` | 시장 상태 계산(`weekly/market_state.py`와 같은 파일) |
| `state/page/` | 대시보드 페이지 생성기(`build.py`) |
| `skills/eli5/` | 비전문가용 설명 스킬 |

## 주간 갱신

```
cd weekly && python3 refresh.py
```

시세를 처음부터 새로 받아 `weekly/state/`에 `summary`, `indicators`, `zones`, `history`, `analogs` 다섯 개의 JSON을 만듭니다. `pandas`, `numpy`, `requests`가 필요하고, `query1`/`query2.finance.yahoo.com`과 `fchart.stock.naver.com`에 접속합니다. 내려받은 종목이 너무 적거나 마지막 거래일이 10일보다 오래되면 실패로 끝납니다.

## 주간 결과

매주 일요일 예약 작업이 직전 금요일 종가까지의 시장 상태를 다시 계산해 대시보드를 갱신하고, 결과를 이 저장소에 커밋합니다.

- 최신: 저장소 루트의 `market_state_summary.json`, `market_state_indicators.json`, `market_state_zones.json`, `market_state_history.json`, `market_state_analogs.json`.
- 보관: `results/YYYY/MM/<마지막 거래일>_{summary,indicators,zones,analogs}.json`. `history`는 매주 파일에 최근 3년치가 통째로 들어 있어 보관본에서 뺍니다.

`weekly/publish_git.py`가 `refresh.py`의 출력을 이 구조로 복사합니다.

주간 갱신은 `weekly/`의 `download.py`, `conditions.py`, `scan.py`, `market_state.py`를 씁니다. `research/`에는 연구 스크립트용으로 같은 내용의 사본이 있습니다. 계산을 바꾸면 양쪽을 함께 고칩니다.

## 주의

과거 시세로 계산한 통계이며 투자 권유가 아닙니다. 종목 패널은 현재 상장 종목만 담아 생존 편향이 있습니다. 내려받은 시세(`data/`)는 저장소에 넣지 않습니다.

## 후원

이 코드와 데이터가 도움이 되었다면 커피 한 잔으로 유지 작업을 후원하실 수 있습니다. 후원은 코드와 데이터 유지에 대한 것이며 투자 조언의 대가가 아닙니다.

<a href="https://buymeacoffee.com/dan.park"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" height="48"></a>
