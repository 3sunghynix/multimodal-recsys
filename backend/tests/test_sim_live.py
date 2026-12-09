"""실시간 시뮬레이터 (simulator/live.py, docker-compose simulator 서비스) — 실제 API 앱에 붙여 한 라운드.

ServerClient 의 HTTP 를 FastAPI TestClient 로 돌려, 추천 세션 + 검색이 search · view · click · purchase 이벤트를
서버 DB 에 남기는지 확인한다 (명세 2-4 "시뮬레이터가 행동 로그를 실시간 생성", 4-1 이벤트 유형).
"""
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app.config import settings
from app.main import app
from app.models import Event
from scripts.seed_sample import seed

live = pytest.importorskip("simulator.live")


@pytest.fixture()
def wired(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "load_image_encoder", False)
    monkeypatch.setattr(settings, "load_text_encoder", False)
    engine = app_db.make_engine(f"sqlite:///{tmp_path / 'live.db'}")
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    app_db.init_db(engine)
    with Session() as s:
        seed(s)

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[app_db.get_db] = override
    tc = TestClient(app)

    def request(self, method, path, body=None):                 # ServerClient._request → 앱 직접 호출
        r = tc.request(method, path, json=body)
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path} failed: HTTP {r.status_code} · {r.text[:200]}")
        return r.json() if r.content else {}

    monkeypatch.setattr(live.ServerClient, "_request", request)
    monkeypatch.setenv("SIM_BASE_URL", "http://test")
    yield Session
    app.dependency_overrides.clear()


def test_live_rounds_write_all_event_types(wired, monkeypatch, capsys):
    for k, v in {"SIM_CUSTOMERS": "6", "SIM_SESSIONS": "2", "SIM_SEARCHES": "6", "SIM_MAX_ROUNDS": "2",
                 "SIM_INTERVAL_S": "0", "SIM_CLICK_RATE": "0.5", "SIM_PURCHASE_RATE": "0.5"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    live.main()
    with wired() as s:
        by_type = dict(s.execute(select(Event.type, func.count()).where(Event.session_id.like("L%"))
                                 .group_by(Event.type)).all())
    # 검색 인코더가 없는 환경 → /api/search 503 → search 이벤트만 (view 는 추천 노출에서)
    assert by_type.get("search") == 12 and by_type.get("view", 0) >= 6 * 2 * 2 * 10
    assert by_type.get("click", 0) > 0 and by_type.get("purchase", 0) > 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    rounds = [x for x in lines if x["msg"] == "라운드"]
    assert len(rounds) == 2 and rounds[0]["run_id"] != rounds[1]["run_id"] and all(x["errors"] == 0 for x in rounds)


def test_live_disabled(monkeypatch, capsys):
    monkeypatch.setenv("SIM_LIVE", "0")
    live.main()
    assert "SIM_LIVE=0" in capsys.readouterr().out


def test_wait_ready_needs_active_model(monkeypatch):
    calls = []

    def request(self, method, path, body=None):
        calls.append(path)
        return [] if path == "/models" else {"status": "ok"}

    monkeypatch.setattr(live.ServerClient, "_request", request)
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    with pytest.raises(TimeoutError, match="active"):
        live.wait_ready(live.ServerClient("http://x"), interval=0, max_wait=0)
    assert calls[:2] == ["/health", "/models"]


def test_search_funnel_writes_cart(wired, monkeypatch):
    """검색이 결과를 돌려주면 상위 view + 첫 결과 click → add_to_cart → purchase (명세 이벤트 유형 cart 포함)."""
    import numpy as np
    real = live.ServerClient._request

    def request(self, method, path, body=None):
        if path == "/api/search":
            return {"results": [{"product_id": str(i)} for i in (3, 4, 5, 6)]}
        return real(self, method, path, body)

    monkeypatch.setattr(live.ServerClient, "_request", request)
    monkeypatch.setattr(live, "SEARCH_FUNNEL", {"click": 1.0, "add_to_cart": 1.0, "purchase": 1.0})
    c = live.search_round(live.ServerClient("http://test"), "Ltest", 2, 4, np.random.default_rng(0))
    assert c["searches"] == 4 and c["events_error"] == 0
    with wired() as s:
        by_type = dict(s.execute(select(Event.type, func.count()).where(Event.session_id.like("Ltest%"))
                                 .group_by(Event.type)).all())
    assert by_type == {"search": 4, "view": 12, "click": 4, "add_to_cart": 4, "purchase": 4}


def _live_users(Session) -> int:
    from app.models import User
    with Session() as s:
        return s.scalar(select(func.count(func.distinct(Event.user_id))).join(User, User.id == Event.user_id)
                        .where(Event.session_id.like("L%"), User.source == "sim"))


@pytest.mark.parametrize("pool_rounds,expected", [("2", 4), ("1", 8)])
def test_live_reuses_customers_within_pool(wired, monkeypatch, pool_rounds, expected):
    """#111 리뷰: 라운드마다 새 고객이면 이력이 없어 전부 신규 규칙(#110) 추천 → SIM_POOL_ROUNDS 동안 같은 고객을 다시 쓴다."""
    for k, v in {"SIM_CUSTOMERS": "4", "SIM_SESSIONS": "1", "SIM_SEARCHES": "0", "SIM_MAX_ROUNDS": "2",
                 "SIM_INTERVAL_S": "0", "SIM_POOL_ROUNDS": pool_rounds}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    live.main()
    assert _live_users(wired) == expected


def test_live_pauses_while_experiment_running(wired, monkeypatch, capsys):
    """#111 리뷰: 실험이 running이면 쉰다 (가상 고객이 A/B에 배정되지 않게). 끝나면 다시 시작."""
    for k, v in {"SIM_CUSTOMERS": "2", "SIM_SESSIONS": "1", "SIM_SEARCHES": "0", "SIM_MAX_ROUNDS": "1",
                 "SIM_INTERVAL_S": "0"}.items():
        monkeypatch.setenv(k, v)
    states = iter([7, 7, None])
    monkeypatch.setattr(live, "running_experiment", lambda client: next(states, None))
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    live.main()
    msgs = [json.loads(x)["msg"] for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    assert msgs.count("실험 진행 중 — 쉼 (SIM_DURING_EXPERIMENT=1 이면 계속)") == 1     # 같은 실험이면 한 번만 알림
    assert "실험 종료 — 다시 시작" in msgs and msgs.count("라운드") == 1


def test_running_experiment_reads_api(wired):
    """running 실험 id 조회 (없으면 None)."""
    from app.models import Experiment
    client = live.ServerClient("http://test")
    assert live.running_experiment(client) is None
    with wired() as s:
        s.add(Experiment(name="t", status="running", variants=[{"name": "A", "model_version_id": 1, "weight": 1}]))
        s.commit()
    assert live.running_experiment(client) is not None
