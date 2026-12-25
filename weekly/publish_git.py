"""refresh.py 가 만든 결과를 저장소에 정리한다 (커밋과 푸시는 하지 않는다).

사용   python3 publish_git.py        (저장소를 clone 한 폴더의 weekly/ 에서, refresh.py 다음에 실행)
최신   저장소 루트의 market_state_{summary,indicators,zones,history,analogs}.json  (매주 덮어씀)
보관   results/YYYY/MM/<기준일>_{summary,indicators,zones,analogs}.json            (기준일 = 마지막 거래일)
       history 는 최근 3년치가 매주 통째로 들어 있어 보관본에는 넣지 않는다.
"""
import os, sys, json, shutil

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
if not os.path.isdir(os.path.join(root, ".git")): sys.exit("PUBLISH FAILED: 저장소 폴더가 아님 " + root)
names = ("summary", "indicators", "zones", "history", "analogs")
for k in names:
    if not json.load(open(os.path.join(here, "state", k + ".json"), encoding="utf-8"))["rows"]: sys.exit(f"PUBLISH FAILED: {k} 가 비어 있음")
asof = max(r["asof"] for r in json.load(open(os.path.join(here, "state", "summary.json"), encoding="utf-8"))["rows"])
y, m, _ = asof.split("-"); arch = os.path.join(root, "results", y, m); os.makedirs(arch, exist_ok=True)
for k in names:
    src = os.path.join(here, "state", k + ".json"); shutil.copyfile(src, os.path.join(root, f"market_state_{k}.json"))
    if k != "history": shutil.copyfile(src, os.path.join(arch, f"{asof}_{k}.json"))
print("PUBLISH OK asof", asof, "| latest: market_state_*.json | archive:", os.path.relpath(arch, root))
