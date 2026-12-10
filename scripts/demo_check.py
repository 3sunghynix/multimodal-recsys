"""발표 전 데모 점검 — docs/project/데모시나리오.md 0 ~ 6절을 API로 한 번에 따라 한다.

    docker compose up -d        # 1 ~ 2분 뒤 (검색 필터 · FAISS 색인 · 신규 고객 집계 예열)
    python scripts/demo_check.py

각 줄 PASS / FAIL 과 응답 시간을 찍는다. 3 · 6절에서 랭커 · 재학습 후보로 교체했다가 끝나면 (실패해도) 운영 모델 v1-g1 으로
되돌린다. 호스트 python + requests (`pip install requests`).

- 관리자 키: 서버에 ADMIN_API_KEY가 있으면 모델 교체(POST /models/{id}/activate)에 X-Admin-Key가 필요하다.
  --admin-key → 환경변수 ADMIN_API_KEY → 저장소 루트 .env 의 ADMIN_API_KEY 순서로 찾는다 (없으면 헤더 없이).
- 응답 시간: 1 · 2절은 서버가 잰 시간(검색 latency_ms · 추천 pipeline_latency.total_ms, 반복 중앙값),
  3 · 4 · 6절은 클라이언트 왕복 시간(한 번, 교체 직후 첫 요청 포함)이다. 출력에 "서버" · "왕복"으로 표시한다.
- 4절은 실행할 때마다 시뮬레이터 고객(source=sim) 1명과 클릭 2건을 DB에 남긴다. 인기 집계에서는 빠지지만 리허설을 여러 번 하면 쌓인다.
"""
from __future__ import annotations                              # 호스트 Python 3.8+ 에서도 `str | None` 주석이 import 시 깨지지 않게

import argparse
import os
from pathlib import Path
import statistics as st
import time
import uuid

import requests


def _admin_key(cli: str | None) -> str:
    if cli:
        return cli
    if os.environ.get("ADMIN_API_KEY"):
        return os.environ["ADMIN_API_KEY"]
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):                      # `export KEY=값` 형식
                line = line[len("export "):].lstrip()
            k, _, v = line.partition("=")
            if k.strip() != "ADMIN_API_KEY":
                continue
            v = v.strip()
            if v[:1] in ("'", '"') and v[:1] in v[1:]:            # 따옴표 값: 닫는 따옴표까지 (안의 # 은 값)
                return v[1:v.index(v[0], 1)]
            return v.split(" #", 1)[0].strip()                  # 줄 끝 주석 제거
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--dashboard", default="http://localhost:8501")
    ap.add_argument("--active", default="v1-g1", help="되돌릴 운영 모델 version")
    ap.add_argument("--image", default="data/dev_subset/images/amazon/10003.jpg")
    ap.add_argument("--admin-key", default=None, help="X-Admin-Key (없으면 환경변수 · .env 의 ADMIN_API_KEY)")
    a = ap.parse_args()
    B = a.base
    headers = {"X-Admin-Key": k} if (k := _admin_key(a.admin_key)) else {}
    fails = []

    def ok(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    def rec(u, **kw):
        t = time.perf_counter()
        r = requests.get(f"{B}/recommend/{u}", params={"k": 8, **kw}, timeout=30)
        r.raise_for_status()
        return r.json(), (time.perf_counter() - t) * 1000

    def activate(i) -> bool:
        r = requests.post(f"{B}/models/{i}/activate", headers=headers, timeout=30)
        if r.status_code != 200:
            hint = " (ADMIN_API_KEY 확인: --admin-key 또는 .env)" if r.status_code == 401 else ""
            ok(False, f"모델 {i} 교체 실패 HTTP {r.status_code}{hint}")
            return False
        return True

    models = requests.get(f"{B}/models", timeout=10).json()
    by_version = {m["version"]: m for m in models if m["name"] == "ume"}
    active_id = by_version[a.active]["id"]
    print("== 0 준비")
    ok(by_version[a.active]["status"] == "active", f"{a.active} active")
    ok(not [e for e in requests.get(f"{B}/experiments", timeout=10).json() if e["status"] == "running"], "running 실험 없음")
    ok(requests.get(a.dashboard, timeout=10).status_code == 200, f"대시보드 {a.dashboard}")
    ok(requests.get(f"{B}/app/", timeout=10).status_code == 200, "쇼핑 화면 /app/")
    try:
        print("== 1 검색")
        for q in ["검은색 가죽 부츠", "여름 꽃무늬 원피스", "남자 데님 자켓"]:
            rs = [requests.post(f"{B}/search", data={"q": q, "k": 10}, timeout=30).json() for _ in range(4)]
            ok(rs[-1]["total_count"] > 0, f"{q} → {rs[-1]['query_en']} · 필터 {rs[-1]['parsed_query']['labels']} · "
                                         f"서버 {round(st.median(x['latency_ms'] for x in rs[1:]))}ms")
        try:
            with open(a.image, "rb") as f:
                body = f.read()
            rs = [requests.post(f"{B}/search", files={"file": ("q.jpg", body, "image/jpeg")}, data={"k": 10}, timeout=30).json()
                  for _ in range(3)]
            ok(rs[-1].get("total_count", 0) > 0, f"이미지 검색 · 서버 {round(st.median(x['latency_ms'] for x in rs[1:]))}ms")
        except FileNotFoundError:
            print(f"SKIP 이미지 없음 ({a.image})")
        print("== 2 개인화")
        for u in (83229, 90409):
            rs = [rec(u) for _ in range(4)]
            b = rs[-1][0]
            ok(b["applied_rule"] == "personalized", f"{u} · {b['applied_rule']} · "
                                                   f"서버 {round(st.median(x[0]['pipeline_latency']['total_ms'] for x in rs[1:]))}ms")
        print("== 3 랭커 교체 → 되돌리기")
        rk = by_version.get(f"{a.active}-rk")
        if rk and activate(rk["id"]):
            first = rec(90409)
            ok(first[0]["recommendations"][0]["score_basis"] == "ranker_probability",
               f"{rk['version']} score_basis {first[0]['recommendations'][0]['score_basis']} · 왕복 첫 요청 {round(first[1])}ms")
            activate(active_id)
        else:
            print("SKIP 랭커 버전 없음")
        print("== 4 신규 고객 → 원피스 2번 클릭 → 세션 반영")    # 실행마다 sim 고객 1명 · 클릭 2건이 DB에 남는다
        u = requests.post(f"{B}/users", json={"source": "sim", "source_user_id": f"demo-{uuid.uuid4().hex[:8]}"}, timeout=10).json()["id"]
        b0, t0 = rec(u, k=10)
        sid = f"demo-{uuid.uuid4().hex[:8]}"
        for it in (106735, 101266):
            requests.post(f"{B}/events", json={"event_id": str(uuid.uuid4()), "user_id": u, "item_id": it, "type": "click",
                                               "session_id": sid}, timeout=10).raise_for_status()
        b1, t1 = rec(u, k=10)
        n = sum(r["reason"] == "cold_start_session_interest" for r in b1["recommendations"])
        ok(b0["applied_rule"].startswith("cold_start") and n > 0,
           f"클릭 전 {b0['applied_rule']} 왕복 {round(t0)}ms → 관심 {b1['session_context']['session_interest']}, 세션 상품 {n}/10, 왕복 {round(t1)}ms")
        print("== 5 A/B 실험 2")
        an = requests.get(f"{B}/experiments/2/stats", timeout=30).json().get("analysis", {})
        p = (an.get("primary") or [{}])[0]
        ok(an.get("decision") == "guardrail_fail",
           f"판정 {an.get('decision')} · 클릭 고객 {p.get('baseline_rate', 0):.1%} → {p.get('treatment_rate', 0):.1%}")
        print("== 6 재학습 후보 교체 → 되돌리기")
        cands = sorted((m for m in models if m["version"].startswith("retrain-")), key=lambda m: m["id"])
        if cands:
            c = cands[-1]
            if activate(c["id"]):
                f = rec(90409)
                ok(f[0]["model_version_id"] == c["id"], f"{c['version']} 응답 · 왕복 첫 요청 {round(f[1])}ms")
        else:
            print("SKIP 재학습 후보 없음 (docker compose --profile trainer run --rm trainer)")
    finally:
        try:
            if activate(active_id):
                ok(rec(83229)[0]["model_version_id"] == active_id, f"{a.active}로 복귀")
        except requests.RequestException as e:                 # 되돌리기 확인 실패도 FAIL 한 줄로 (traceback 대신)
            ok(False, f"{a.active} 복귀 확인 실패: {e}")
    print(f"\n{'모두 통과' if not fails else f'실패 {len(fails)}개'}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
