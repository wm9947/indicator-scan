"""새로 올린 데이터 파일 주소로 datasets/<이름> 문서에 덮어쓸 내용을 만든다.

사용   python3 make_docs.py summary=/_blob/xxx indicators=/_blob/yyy zones=... history=... analogs=...
결과   docs/ds_<이름>.json  = {"source": {...}, "updated": {...}}   (db_write_files 의 update 로 쓴다)
"""
import sys, os, json, datetime
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("docs", exist_ok=True)
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
names = ("summary", "indicators", "zones", "history", "analogs"); got = dict(a.split("=", 1) for a in sys.argv[1:])
assert set(got) == set(names), f"다섯 개가 모두 필요함: {names}"
for k, u in got.items():
    assert u.startswith("/_blob/"), u
    json.dump({"source": {"kind": "file", "url": u, "name": k + ".json", "format": "json"}, "updated": {"at": now, "by": "Claude"}}, open(f"docs/ds_{k}.json", "w"), ensure_ascii=False)
    print(os.path.abspath(f"docs/ds_{k}.json"))
