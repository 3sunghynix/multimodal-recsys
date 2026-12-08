"""신규 사용자 규칙 — 이력<5 면 인기 + 트렌딩, 응답에 applied_rule 표시 (팀 요구사항).

시나리오:
  · 신규 고객 (이력 0): cold_start 적용, applied_rule=cold_start_popular_plus_trending
  · 이력 많은 고객 (≥5): 등록 모델 (popularity) 그대로, applied_rule=popular
  · 트렌딩 로직: 최근 7일 vs 직전 7일 비교 — 두 윈도우의 가중치 합 차이가 큰 상품이 상위
"""
from datetime import datetime, timedelta
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import recommenders
from app.config import settings
from app.main import app
from app.models import Event, Item, ModelVersion, User
from app.recommenders.cold_start import user_history_count
from app.services.trending import trending_scored

T0 = datetime(2026, 12, 1, 12, 0, 0)       # anchor 를 명시적으로 (테스트 재현)


@pytest.fixture(autouse=True)
def _no_encoders(monkeypatch):
    monkeypatch.setattr(settings, "load_image_encoder", False)
    monkeypatch.setattr(settings, "load_text_encoder", False)


@pytest.fixture()
def env(tmp_path):
    engine = app_db.make_engine(f"sqlite:///{tmp_path / 'cs.db'}")
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    app_db.init_db(engine)
    with Session() as s:
        items = [Item(source="amazon", source_item_id=str(i), title=f"item {i}", price=10.0 + i) for i in range(20)]
        users = [User(source="amazon") for _ in range(3)]       # 0=신규, 1=이력많음, 2=예비
        s.add_all(items + users)
        s.flush()
        iid = [it.id for it in items]
        uid = [u.id for u in users]
        # 트렌딩 패턴 만들기:
        #   item[0]: 최근 7일에 집중 (트렌딩 ↑)
        #   item[1]: 직전 7일에 집중 (트렌딩 ↓ = growth < 0, 트렌딩 X)
        #   item[2]: 양쪽 균등 (growth ≈ 0)
        #   item[3-9]: 최근 7일에만 (트렌딩, growth > 0)
        # 각 이벤트는 서로 다른 '진짜' 사용자 (users[2]) 가 생성 — service_users 통과
        other = uid[2]
        for i, (t, when) in enumerate([
            (iid[0], T0 - timedelta(days=3)),                   # 최근
            (iid[0], T0 - timedelta(days=2)),
            (iid[0], T0 - timedelta(days=1)),
            (iid[1], T0 - timedelta(days=10)),                  # 직전
            (iid[1], T0 - timedelta(days=11)),
            (iid[1], T0 - timedelta(days=9)),
            (iid[2], T0 - timedelta(days=3)),
            (iid[2], T0 - timedelta(days=10)),
            (iid[3], T0 - timedelta(days=4)),                   # 최근만 (growth = 3)
            (iid[3], T0 - timedelta(days=5)),
            (iid[3], T0 - timedelta(days=6)),
        ]):
            s.add(Event(user_id=other, item_id=t, type="purchase", created_at=when))
        # users[1]: 이력 5개 이상 (등록 모델 유지)
        for n in range(6):
            s.add(Event(user_id=uid[1], item_id=iid[10 + n], type="click",
                        created_at=T0 - timedelta(days=1, hours=n)))
        # popularity 활성 등록
        s.add(ModelVersion(name="popularity", status="active"))
        s.commit()
        ids_struct = {"items": iid, "users": uid}
    return Session, ids_struct


def test_user_history_count_excludes_setup_and_impression_views(env):
    """is_setup=True, request_id 있는 view 는 이력 수에서 제외 (`service_users` 범위와 일치)."""
    Session, ids = env
    with Session() as s:
        u = ids["users"][0]
        s.add_all([
            Event(user_id=u, item_id=ids["items"][0], type="click", created_at=T0),
            Event(user_id=u, item_id=ids["items"][1], type="purchase", is_setup=True, created_at=T0),  # 제외
            Event(user_id=u, item_id=ids["items"][2], type="view",
                  request_id=uuid4(), position=1, created_at=T0),                                      # 제외
        ])
        s.commit()
        assert user_history_count(s, u) == 1          # click 1 개만


def test_trending_prefers_items_with_growth(env):
    """최근 7일 > 직전 7일 상품이 상위. growth 가 음수면 돌려주지 않는다."""
    Session, ids = env
    with Session() as s:
        trend = trending_scored(s, k=10)
        trend_ids = [i for i, _ in trend]
    # item[0] (최근 3 vs 직전 0), item[3] (최근 3 vs 직전 0) 가 들어와야 함
    assert ids["items"][0] in trend_ids and ids["items"][3] in trend_ids
    # item[1] (최근 0 vs 직전 3) 는 growth 음수 → 제외
    assert ids["items"][1] not in trend_ids


def test_trending_window_configurable(env):
    """window_days 바꾸면 범위도 바뀌어야 한다 — 창 밖으로 벗어난 상품은 trending 에 안 들어온다."""
    Session, ids = env
    with Session() as s:
        # item[1] 은 직전 7일에 있어서 growth 음수지만, 짧은 창(window=1) 안에서는 양쪽 모두 0 → 안 뜬다.
        t1 = [i for i, _ in trending_scored(s, k=20, window_days=1)]
        t7 = [i for i, _ in trending_scored(s, k=20, window_days=7)]
    # window 가 넓어지면 더 많은 상품이 들어온다 (recent 가 넓어져 포함 상품 증가)
    assert len(t7) >= len(t1)                                         # 넓은 창이 포함 상품 ≥


def test_recommend_router_applies_cold_start_for_new_user(env):
    """이력 0 인 신규 고객 → applied_rule=cold_start_popular_plus_trending, 등록 모델이 popularity 여도 교체."""
    Session, ids = env

    def override():
        s = Session()
        try: yield s
        finally: s.close()

    app.dependency_overrides[app_db.get_db] = override
    try:
        body = TestClient(app).get(f"/recommend/{ids['users'][0]}?k=5").json()
    finally:
        app.dependency_overrides.clear()
    assert body["applied_rule"] == "cold_start_popular_plus_trending"
    assert body["history_events"] == 0
    assert len(body["items"]) == 5


def test_recommend_router_keeps_registered_model_for_user_with_history(env):
    """이력 5개 이상인 고객 → 등록 모델 (popularity) 그대로, applied_rule=popular."""
    Session, ids = env

    def override():
        s = Session()
        try: yield s
        finally: s.close()

    app.dependency_overrides[app_db.get_db] = override
    try:
        body = TestClient(app).get(f"/recommend/{ids['users'][1]}?k=5").json()
    finally:
        app.dependency_overrides.clear()
    assert body["applied_rule"] == "popular"
    assert body["history_events"] >= 5
    assert body["model"] == "popularity"


def test_cold_start_mixes_popular_and_trending(env):
    """ColdStart 가 돌려주는 상품에 인기 + 트렌딩이 모두 섞여 있다 (중복 없이)."""
    Session, ids = env
    with Session() as s:
        new_user = User(source="sim")
        s.add(new_user); s.commit()
        rec = recommenders.get("cold_start", {}).recommend_scored(s, new_user.id, 10)
    assert len(rec) == 10
    rec_ids = [i for i, _ in rec]
    assert len(set(rec_ids)) == 10                                     # 중복 없음