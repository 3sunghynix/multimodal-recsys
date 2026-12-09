"""실시간 시뮬레이터 (명세 2-4: `docker-compose up` → 시뮬레이터가 행동 로그를 실시간 생성).

docker-compose 의 simulator 서비스가 이 모듈을 띄운다. api 가 준비되면 라운드를 끝없이 반복한다:
  1. 추천 세션 — server_run.run (가상 고객 생성 → GET /recommend → view · click · (add_to_cart) · purchase 이벤트)
  2. 검색 — 같은 고객이 페르소나 검색어(simulator/queries.py)로 POST /api/search → search 이벤트 + 상위 결과 view,
     첫 결과를 SEARCH_FUNNEL 확률로 click → add_to_cart → purchase (고정 확률 모드에도 장바구니 이벤트가 나오게)
  3. SIM_INTERVAL_S 초 쉬고 다음 라운드 (라운드마다 새 run_id → 새 세션 · 새 이벤트, 재시작해도 겹치지 않음)
고객: SIM_POOL_ROUNDS 라운드 동안 같은 고객 SIM_CUSTOMERS명을 다시 쓰고, 그 뒤 새 고객으로 바꾼다.
  새 고객은 이력이 없어 신규 사용자 규칙(인기 + 트렌딩, #110)을 받고, 라운드가 지나 이력이 5건을 넘으면 개인화(UME · 세션 반영)
  추천을 받는다 — 실시간 로그에 두 경로가 모두 나온다.
실험(A/B)이 running이면 기본으로 쉰다 (SIM_DURING_EXPERIMENT=0): 고정 확률 가상 고객이 실험에 배정되면 결과가 섞인다.
이벤트 종류: search · view · click · add_to_cart(= 명세 cart) · purchase.

행동 모델: 기본은 고정 확률(SIM_CLICK_RATE · SIM_PURCHASE_RATE, 표준 라이브러리만). SIM_CATALOG · SIM_ITEM_SNAPSHOT 을
주면 페르소나 v0.3 행동(persona_behavior.py, 선호 · 가격 · 브랜드 반영, 장바구니 포함). 설정 파일은 SIM_CONFIG
(예: simulator/personas_calibrated_final.yaml), 없으면 simulator/personas.yaml.

환경 변수 (기본값)
  SIM_LIVE=1                 0 이면 아무것도 하지 않고 종료 (compose 에서 끄기)
  SIM_BASE_URL=http://api:8000
  SIM_CUSTOMERS=20 · SIM_SESSIONS=2 · SIM_K=10     라운드당 고객 수 · 고객당 추천 세션 · 추천 개수
  SIM_SEARCHES=20            라운드당 검색 수 (0 이면 검색 안 함)
  SIM_INTERVAL_S=30          라운드 사이 쉬는 시간
  SIM_MAX_ROUNDS=0           0 이면 무한
  SIM_POOL_ROUNDS=20         같은 고객을 다시 쓰는 라운드 수 (1 이면 라운드마다 새 고객 — 전부 신규 규칙)
  SIM_DURING_EXPERIMENT=0    1 이면 실험이 running이어도 계속 (실험에 가상 고객이 배정된다)
  SIM_SEED=42
대량(로그 100만 건)은 이 실시간 모드가 아니라 server_run 을 한 번에 돌린다 (simulator/README.md).
"""
from __future__ import annotations

import json
import os
import random
import time
from datetime import datetime, timezone

import numpy as np

from .queries import ITEM_WORDS, STYLE, text_query
from .server_adapter import ServerClient
from .server_run import _session_id, run

SEARCH_SESSION = 99                        # 검색 세션 번호 (추천 세션 0 .. SIM_SESSIONS-1 과 겹치지 않게)
VIEW_TOP = 3                               # 검색 결과 상위 몇 개를 view 로 남길지
SEARCH_FUNNEL = {"click": 0.3, "add_to_cart": 0.5, "purchase": 0.4}   # 검색 첫 결과: 클릭 · (클릭 뒤) 장바구니 · (담은 뒤) 구매


def env(name: str, default, cast=int):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


def log(msg: str, **kv) -> None:
    print(json.dumps({"t": datetime.now(timezone.utc).strftime("%H:%M:%S"), "msg": msg, **kv}, ensure_ascii=False),
          flush=True)


def wait_ready(client: ServerClient, interval: float = 5.0, max_wait: float | None = None) -> None:
    """api 가 뜨고 추천할 모델이 있을 때까지 기다린다 (/health 200 + /models 에 active 또는 실행 중 실험)."""
    t0 = time.monotonic()
    last = None
    while True:
        try:
            client._request("GET", "/health")
            models = client._request("GET", "/models")
            rows = models if isinstance(models, list) else models.get("items", [])
            if any(m.get("status") == "active" for m in rows):
                return
            reason = "active 모델 없음 (scripts.register_ume --activate 또는 seed_sample)"
        except Exception as e:                       # 연결 거부 · 시작 중
            reason = str(e)[:120]
        if reason != last:
            log("api 대기", reason=reason)
            last = reason
        if max_wait is not None and time.monotonic() - t0 > max_wait:
            raise TimeoutError(reason)
        time.sleep(interval)


def search_round(client: ServerClient, run_id: str, n_customers: int, n_searches: int, rng: np.random.Generator,
                 personas: dict[int, str] | None = None, customer_run_id: str | None = None) -> dict:
    """고객(customer_run_id(기본 run_id) 의 0 .. n_customers-1)마다 돌아가며 검색 → search 이벤트 + 상위 VIEW_TOP 결과 view."""
    c = {"searches": 0, "search_errors": 0, "events_created": 0, "events_duplicate": 0, "events_error": 0}
    events, leaves, names = [], sorted(ITEM_WORDS), sorted(STYLE)
    users: dict[int, int] = {}
    for j in range(n_searches):
        ci = j % n_customers
        if ci not in users:
            users[ci] = client.ensure_customer(customer_run_id or run_id, ci, persona=(personas or {}).get(ci))
        persona = (personas or {}).get(ci) or names[int(rng.integers(len(names)))]
        q = text_query(rng, persona if persona in STYLE else names[0], leaves[int(rng.integers(len(leaves)))])["query"]
        sid = _session_id(run_id, ci, SEARCH_SESSION)
        events.append({"event_id": client.event_id(run_id, ci, SEARCH_SESSION, f"q{j}:search"),
                       "user_id": users[ci], "type": "search", "query": q, "session_id": sid})
        try:
            r = client._request("POST", "/api/search", {"query": q, "top_k": 10})
            c["searches"] += 1
            hits = r.get("results", [])
            for pos, hit in enumerate(hits[:VIEW_TOP], start=1):
                events.append({"event_id": client.event_id(run_id, ci, SEARCH_SESSION, f"q{j}:view{pos}"),
                               "user_id": users[ci], "type": "view", "item_id": int(hit["product_id"]),
                               "session_id": sid})
            for action, prob in SEARCH_FUNNEL.items():          # 앞 단계가 일어나야 다음 단계
                if not hits or rng.random() >= prob:
                    break
                events.append({"event_id": client.event_id(run_id, ci, SEARCH_SESSION, f"q{j}:{action}"),
                               "user_id": users[ci], "type": action, "item_id": int(hits[0]["product_id"]),
                               "session_id": sid})
        except Exception as e:                       # 검색 인코더가 아직 없으면 503 → search 이벤트만 남긴다
            c["search_errors"] += 1
            if c["search_errors"] == 1:
                log("검색 실패 (search 이벤트만 기록)", error=str(e)[:160])
    for i in range(0, len(events), 1000):
        r = client.send_events_batch(events[i:i + 1000])
        for key in ("created", "duplicate", "error"):
            c[f"events_{key}"] += r.get(key, 0)
    return c


def running_experiment(client: ServerClient) -> int | None:
    """running 실험 id (없거나 조회 실패면 None)."""
    try:
        rows = client._request("GET", "/experiments")
    except Exception:
        return None
    rows = rows if isinstance(rows, list) else rows.get("items", [])
    return next((int(e["id"]) for e in rows if e.get("status") == "running"), None)


def make_behavior(n_customers: int, seed: int):
    catalog, snapshot = os.environ.get("SIM_CATALOG"), os.environ.get("SIM_ITEM_SNAPSHOT")
    if not (catalog and snapshot):
        return None
    from .config import load_config
    from .persona_behavior import PersonaBehavior
    cfg = os.environ.get("SIM_CONFIG")
    return PersonaBehavior(catalog, snapshot, n_customers, seed=seed, config=load_config(cfg) if cfg else None)


def main() -> None:
    if env("SIM_LIVE", 1) == 0:
        log("SIM_LIVE=0 — 실시간 시뮬레이터를 끕니다")
        return
    base = os.environ.get("SIM_BASE_URL", "http://api:8000")
    n, sessions, k = env("SIM_CUSTOMERS", 20), env("SIM_SESSIONS", 2), env("SIM_K", 10)
    n_search, interval = env("SIM_SEARCHES", 20), env("SIM_INTERVAL_S", 30, float)
    max_rounds, seed = env("SIM_MAX_ROUNDS", 0), env("SIM_SEED", 42)
    pool_rounds, during_exp = max(1, env("SIM_POOL_ROUNDS", 20)), env("SIM_DURING_EXPERIMENT", 0)
    click, buy = env("SIM_CLICK_RATE", 0.10, float), env("SIM_PURCHASE_RATE", 0.02, float)
    client = ServerClient(base)
    wait_ready(client)
    behavior = make_behavior(n, seed)
    personas = {ci: behavior.persona(ci) for ci in range(n)} if behavior is not None else None
    stamp = datetime.now(timezone.utc).strftime("%m%d%H%M")
    log("시작", base=base, customers=n, sessions=sessions, searches=n_search, interval_s=interval,
        behavior="persona" if behavior is not None else "fixed", pool_rounds=pool_rounds,
        during_experiment=bool(during_exp))
    total, r, paused = {"events_created": 0, "rounds": 0}, 0, None
    while max_rounds == 0 or r < max_rounds:
        exp = None if during_exp else running_experiment(client)
        if exp is not None:                          # 실험 중에는 쉰다 (가상 고객이 A/B에 섞이지 않게)
            if paused != exp:
                log("실험 진행 중 — 쉼 (SIM_DURING_EXPERIMENT=1 이면 계속)", experiment_id=exp)
                paused = exp
            time.sleep(interval + random.random())
            continue
        if paused is not None:
            log("실험 종료 — 다시 시작")
            paused = None
        run_id = f"L{stamp}r{r}"                     # 짧게: session_id 64자 제한 (server_run._check_run_id_fits)
        pool_id = f"L{stamp}p{r // pool_rounds}"     # 고객 묶음: pool_rounds 라운드마다 새 고객
        t0 = time.perf_counter()
        try:
            s = run(base, n, sessions, k, run_id, click_rate=click, purchase_rate=buy, seed=seed + r,
                    behavior=behavior, log=lambda *_: None, customer_run_id=pool_id)
            q = (search_round(client, run_id, n, n_search, np.random.default_rng(seed + r), personas, customer_run_id=pool_id)
                 if n_search else {})
            made = s.get("events_created", 0) + q.get("events_created", 0)
            total["events_created"] += made
            total["rounds"] += 1
            log("라운드", run_id=run_id, customers=pool_id, recommend_calls=s.get("recommend_calls"), searches=q.get("searches", 0),
                events=made, errors=s.get("events_error", 0) + q.get("events_error", 0),
                total_events=total["events_created"], sec=round(time.perf_counter() - t0, 1))
        except Exception as e:                       # api 재시작 · 일시 오류 → 기다렸다가 다음 라운드
            log("라운드 실패", run_id=run_id, error=str(e)[:200])
            wait_ready(client)
        r += 1
        if max_rounds == 0 or r < max_rounds:
            time.sleep(interval + random.random())
    log("종료", **total)


if __name__ == "__main__":
    main()
