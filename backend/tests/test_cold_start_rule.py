"""신규 사용자 규칙 — 이력<5 면 인기 + 트렌딩, 응답에 applied_rule 표시 (팀 요구사항).

시나리오:
  · 신규 고객 (이력 0): cold_start 적용, applied_rule=cold_start_popular_plus_trending
  · 이력 많은 고객 (≥5): 등록 모델 (popularity) 그대로, applied_rule=popular
  · 트렌딩 로직: 데이터셋별 anchor(dataset_end) 기준 recent vs prior window 비교

리뷰 #110 반영:
  · 트렌딩 anchor 를 데이터셋별 dataset_end 로 (전역 아님)
  · user_history_count 는 UME 입력 범위 (HISTORY_TYPES · is_setup 포함) 로
  · cold_start 적용 시 상품별 reason 도 applied_rule 과 같은 값
"""
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import recommenders
from app.config import settings
from app.main import app
from app.models import Event, Item, ModelVersion, User
from app.recommenders.cold_start import MIN_HISTORY_EVENTS, user_history_count
from app.recommenders.ume import HISTORY_TYPES
from app.services.trending import trending_scored, trending_scored_multi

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
        users = [User(source="amazon") for _ in range(3)]       # 0=신규, 1=이력많음, 2=예비('진짜 사용자', trending 이벤트 생성용)
        s.add_all(items + users)
        s.flush()
        iid = [it.id for it in items]
        uid = [u.id for u in users]
        # 트렌딩 패턴 (users[2] = 진짜 사용자, service_users 통과, dataset_end anchor 역할):
        #   item[0]: 최근 3건 (T0-1,-2,-3일) → recent=9, prior=0, growth=9
        #   item[1]: 직전 3건 (T0-9,-10,-11일) → recent=0, prior=9, growth=−9 (제외)
        #   item[2]: 양쪽 1건씩 → growth=0 (제외)
        #   item[3]: 최근 3건 (T0-4,-5,-6일) → growth=9
        # session_id=None 기본 → loaded_history 통과
        other = uid[2]
        for t, when in [
            (iid[0], T0 - timedelta(days=3)),
            (iid[0], T0 - timedelta(days=2)),
            (iid[0], T0 - timedelta(days=1)),       # 이게 최대 → anchor
            (iid[1], T0 - timedelta(days=10)),
            (iid[1], T0 - timedelta(days=11)),
            (iid[1], T0 - timedelta(days=9)),
            (iid[2], T0 - timedelta(days=3)),
            (iid[2], T0 - timedelta(days=10)),
            (iid[3], T0 - timedelta(days=4)),
            (iid[3], T0 - timedelta(days=5)),
            (iid[3], T0 - timedelta(days=6)),
        ]:
            s.add(Event(user_id=other, item_id=t, type="purchase", created_at=when))
        # users[1]: 이력 5개 이상 (등록 모델 유지). session_id 붙여서 loaded_history 에서 빠지게 (dataset_end 영향 X)
        for n in range(6):
            s.add(Event(user_id=uid[1], item_id=iid[10 + n], type="click",
                        created_at=T0 - timedelta(days=1, hours=n), session_id="test_session"))
        # 등록 모델 = ume (cold_start 교체 대상). popularity · brand_popularity 는 리뷰 #110 후속 (#124)으로 skip.
        # ume artifact_dirs 비워 두면 서빙 시 인기 폴백이지만, 이력<5 신규 고객은 cold_start 로 라우터에서 먼저 교체.
        s.add(ModelVersion(name="ume", status="active", params={}))
        s.commit()
        ids_struct = {"items": iid, "users": uid}
    return Session, ids_struct


# ─── user_history_count — UME 입력 범위 (리뷰 #110 수정) ───────────────────

def test_user_history_count_includes_setup_matching_ume_input(env):
    """리뷰 #110: is_setup=True 구매도 UME 는 이력으로 쓰므로 세야 한다 (A/B 가상 고객 보호)."""
    Session, ids = env
    with Session() as s:
        u = ids["users"][0]
        s.add_all([
            Event(user_id=u, item_id=ids["items"][0], type="click", created_at=T0),             # ✓
            Event(user_id=u, item_id=ids["items"][1], type="purchase", is_setup=True,           # ✓ (UME 입력에 포함)
                  created_at=T0),
            Event(user_id=u, item_id=ids["items"][2], type="add_to_cart", created_at=T0),      # ✓
        ])
        s.commit()
        assert user_history_count(s, u) == 3          # UME 입력 범위: click · setup purchase · cart 전부


def test_user_history_count_excludes_non_history_types(env):
    """search · view · rating 은 UME 입력이 아니므로 세지 않는다."""
    Session, ids = env
    with Session() as s:
        u = ids["users"][0]
        s.add_all([
            Event(user_id=u, item_id=ids["items"][0], type="click", created_at=T0),            # ✓ HISTORY_TYPES
            Event(user_id=u, item_id=ids["items"][1], type="view", created_at=T0),             # ✗ 노출/상세
            Event(user_id=u, item_id=ids["items"][2], type="search", created_at=T0),           # ✗ 검색
        ])
        s.commit()
        assert user_history_count(s, u) == 1          # click 1 개만 (HISTORY_TYPES)


def test_history_types_single_source_from_ume():
    """리뷰 #110 후속 (#124): cold_start 는 ume.HISTORY_TYPES 를 함수 안에서 import 해서 쓴다 (중복 제거).
    UME 에만 상수가 있고 cold_start 모듈에는 재선언 없음."""
    from app.recommenders import cold_start
    from app.recommenders.ume import HISTORY_TYPES as UME_HISTORY
    assert HISTORY_TYPES == UME_HISTORY == ("purchase", "add_to_cart", "click")
    assert not hasattr(cold_start, "HISTORY_TYPES")                # 모듈 상수로 더는 노출 안 함


# ─── 트렌딩 — 데이터셋별 anchor (리뷰 #110 수정) ───────────────────────────

def test_trending_uses_dataset_end_not_global_anchor(env):
    """리뷰 #110: anchor 는 전역 최신이 아니라 dataset_end(source) 로. 데이터셋별 fairness.

    테스트: amazon dataset_end = T0-1일 (users[2]의 마지막 amazon 구매). 다른 시각 이벤트가 생겨도
    dataset_end 는 변동하지 않는다 (loaded_history 가 session_id IS NULL 조건을 요구하므로).
    """
    Session, ids = env
    with Session() as s:
        trend = trending_scored(s, k=10, source="amazon")
    trend_ids = [i for i, _ in trend]
    # item[0] (recent 3건), item[3] (recent 3건) 는 들어와야 함
    assert ids["items"][0] in trend_ids and ids["items"][3] in trend_ids
    # item[1] (prior 3건, recent 0건) 는 growth 음수 → 제외
    assert ids["items"][1] not in trend_ids
    # item[2] (양쪽 1건, growth 0) → 제외
    assert ids["items"][2] not in trend_ids


def test_trending_empty_when_dataset_has_no_service_purchases(tmp_path):
    """dataset_end 가 None 이면 (서비스 구매 없음) 빈 결과."""
    engine = app_db.make_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    app_db.init_db(engine)
    with Session() as s:
        s.add(Item(source="hm", source_item_id="1", title="x"))
        s.commit()
        assert trending_scored(s, k=5, source="hm") == []


def test_trending_requires_source_arg(env):
    """source 는 필수 (리뷰 #110: 전역 anchor 금지)."""
    Session, _ = env
    with Session() as s:
        with pytest.raises(TypeError):
            trending_scored(s, k=10)                                                           # type: ignore[call-arg]


def test_trending_multi_combines_sources(env):
    """여러 데이터셋에서 라운드 로빈으로 섞어 돌려준다 (ColdStart 가 사용)."""
    Session, ids = env
    with Session() as s:
        multi = trending_scored_multi(s, k=10)
    multi_ids = [i for i, _ in multi]
    # amazon 만 있는 테스트 환경에서 amazon 트렌딩이 그대로 섞여 들어와야 함
    assert ids["items"][0] in multi_ids


# ─── 라우터 분기 + reason (리뷰 #110 #3 수정) ──────────────────────────────

def test_recommend_router_applies_cold_start_for_new_user(env):
    """이력 0 인 신규 고객 → applied_rule=cold_start_popular_plus_trending."""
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
    # 리뷰 #110 #3: 상품별 reason 도 cold_start... 여야 (등록 모델 popularity 의 "popular" 로 잘못 나오던 버그)
    assert all(r["reason"] == "cold_start_popular_plus_trending" for r in body["recommendations"])


def test_api_recommend_alias_keeps_applied_rule(env):
    """명세 경로 /api/recommend 도 같은 applied_rule · history_events 를 돌려준다.
    #110 · #111 동시 머지에서 두 필드가 ApiRecommendOut 에만 들어가 /recommend 응답에서 조용히 빠졌고,
    /api/recommend 는 /recommend 결과를 그대로 감싸서 둘 다 null 이 됐다 (회귀 방지)."""
    Session, ids = env

    def override():
        s = Session()
        try: yield s
        finally: s.close()

    app.dependency_overrides[app_db.get_db] = override
    try:
        body = TestClient(app).get("/api/recommend", params={"user_id": str(ids["users"][0]), "top_n": 5}).json()
    finally:
        app.dependency_overrides.clear()
    assert body["applied_rule"] == "cold_start_popular_plus_trending"
    assert body["history_events"] == 0


def test_recommend_router_keeps_registered_model_for_user_with_history(env):
    """이력 5개 이상인 고객 → 등록 모델 (ume) 그대로, applied_rule=personalized."""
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
    assert body["history_events"] >= MIN_HISTORY_EVENTS
    assert body["model"] == "ume"
    # ume 가 artifact 없어 인기 폴백 → recommender.fallback_reason="popular". applied_rule 은 등록 모델 라벨.
    assert body["applied_rule"] == "personalized"


# ─── 리뷰 #110 후속 (#124) #1: 등록 모델이 인기 계열이면 cold_start 교체 건너뛰기 ──

def test_cold_start_skipped_when_active_model_is_popularity(env):
    """A/B 로 A=popularity, B=cold_start 돌릴 때 신규 고객이 둘 다 cold_start 받는 문제 방지 — popularity 는 skip."""
    Session, ids = env

    with Session() as s:
        for mv in s.scalars(select(ModelVersion)).all():
            mv.status = "candidate"
        s.add(ModelVersion(name="popularity", status="active", params={}))
        s.commit()

    def override():
        s = Session()
        try: yield s
        finally: s.close()

    app.dependency_overrides[app_db.get_db] = override
    try:
        body = TestClient(app).get(f"/recommend/{ids['users'][0]}?k=5").json()      # 이력 0 신규 고객
    finally:
        app.dependency_overrides.clear()
    # 등록 모델 popularity → cold_start 교체 안 함 (리뷰 #110 후속, #124). applied_rule=popular 그대로.
    assert body["history_events"] == 0
    assert body["model"] == "popularity"
    assert body["applied_rule"] == "popular"
    assert all(r["reason"] == "popular" for r in body["recommendations"])


def test_cold_start_skipped_when_active_model_is_brand_popularity(env):
    """brand_popularity 도 같은 이유로 skip (A/B 설계 보호)."""
    Session, ids = env

    with Session() as s:
        for mv in s.scalars(select(ModelVersion)).all():
            mv.status = "candidate"
        s.add(ModelVersion(name="brand_popularity", status="active", params={"top_brands": 2}))
        s.commit()

    def override():
        s = Session()
        try: yield s
        finally: s.close()

    app.dependency_overrides[app_db.get_db] = override
    try:
        body = TestClient(app).get(f"/recommend/{ids['users'][0]}?k=5").json()
    finally:
        app.dependency_overrides.clear()
    assert body["history_events"] == 0
    assert body["model"] == "brand_popularity"
    assert body["applied_rule"] == "brand_match"              # cold_start 로 안 바뀜


def test_setup_history_counts_so_ab_customers_hit_personalized(env):
    """리뷰 #110 #2: 가상 고객 시뮬레이션에서 is_setup 구매 5개 로 personalized 받아야 (cold_start 아님)."""
    Session, ids = env

    def override():
        s = Session()
        try: yield s
        finally: s.close()

    with Session() as s:
        new_user = User(source="amazon")
        s.add(new_user); s.flush()
        uid = new_user.id
        # 가상 고객의 전형 — initial_purchase_keys 를 is_setup=True 로 주입
        for i in range(5):
            s.add(Event(user_id=uid, item_id=ids["items"][i], type="purchase", is_setup=True,
                        created_at=T0 - timedelta(days=30, hours=i)))
        s.commit()

    app.dependency_overrides[app_db.get_db] = override
    try:
        body = TestClient(app).get(f"/recommend/{uid}?k=5").json()
    finally:
        app.dependency_overrides.clear()
    # 5개 이력이 세졌으니 cold_start 로 안 떨어짐 — A/B 가상 고객 보호 (리뷰 #110 #2)
    assert body["history_events"] == 5
    assert body["applied_rule"] == "personalized"                     # 등록 모델 ume 그대로 (fixture 변경 반영)


def test_cold_start_mixes_popular_and_trending(env):
    """ColdStart 가 돌려주는 상품에 인기 + 트렌딩이 모두 섞여 있다 (중복 없이)."""
    Session, _ = env
    with Session() as s:
        new_user = User(source="sim")
        s.add(new_user); s.commit()
        rec = recommenders.get("cold_start", {}).recommend_scored(s, new_user.id, 10)
    assert len(rec) == 10
    rec_ids = [i for i, _ in rec]
    assert len(set(rec_ids)) == 10                                     # 중복 없음


# ─── 신규 고객 세션 반영 (데모 4절: 신규 고객 → 클릭 → 추천 변화) ─────────────

def _dress_session(Session, ids):
    """items[3] · [10] · [11] 을 원피스로. 신규 고객이 세션 s1 에서 items[10] 을 클릭 (이력 1건 → 여전히 cold_start)."""
    with Session() as s:
        for n in (3, 10, 11):
            s.get(Item, ids["items"][n]).category = "Ladieswear > Dresses"
        u = User(source="amazon")
        s.add(u); s.flush()
        s.add(Event(user_id=u.id, item_id=ids["items"][10], type="click", created_at=T0, session_id="s1"))
        s.commit()
        return u.id


def test_cold_start_puts_session_interest_items_first(env):
    """세션 클릭 소분류(원피스)의 인기 상품이 앞자리에, 클릭한 상품 자체는 빠진다. 이 상품들만 reason 이 세션 관심."""
    Session, ids = env
    uid = _dress_session(Session, ids)
    with Session() as s:
        rec = recommenders.get("cold_start", {})
        rec.session_id = "s1"
        scored = rec.recommend_scored(s, uid, 10)
    top = [i for i, _ in scored]
    assert set(top[:2]) == {ids["items"][3], ids["items"][11]}      # 원피스 인기 상품 (풀 안에 2개뿐 → 2자리)
    assert ids["items"][10] not in top                               # 클릭한 상품은 다시 추천하지 않는다
    assert len(top) == 10 and len(set(top)) == 10
    assert rec.item_reasons == {ids["items"][3]: "cold_start_session_interest",
                                ids["items"][11]: "cold_start_session_interest"}


def test_cold_start_without_session_clicks_is_unchanged(env):
    """세션 클릭이 없으면 세션 자리 없이 인기 + 트렌딩 그대로, item_reasons 비어 있음."""
    Session, ids = env
    uid = _dress_session(Session, ids)
    with Session() as s:
        rec = recommenders.get("cold_start", {})
        rec.session_id = "other"                                     # 클릭 없는 세션
        base = recommenders.get("cold_start", {"session_share": 0}).recommend_scored(s, uid, 10)
        assert rec.recommend_scored(s, uid, 10) == base
    assert rec.item_reasons == {}


def test_recommend_router_marks_session_interest_reason(env):
    """응답: applied_rule 은 cold_start 그대로, 세션 관심 상품만 reason=cold_start_session_interest."""
    Session, ids = env
    uid = _dress_session(Session, ids)

    def override():
        s = Session()
        try: yield s
        finally: s.close()

    app.dependency_overrides[app_db.get_db] = override
    try:
        body = TestClient(app).get(f"/recommend/{uid}", params={"k": 10, "session_id": "s1"}).json()
    finally:
        app.dependency_overrides.clear()
    assert body["applied_rule"] == "cold_start_popular_plus_trending"
    assert body["session_context"]["session_interest"] == "Dresses"
    by_reason = {}
    for r in body["recommendations"]:
        by_reason.setdefault(r["reason"], set()).add(int(r["product_id"]))
    assert by_reason["cold_start_session_interest"] == {ids["items"][3], ids["items"][11]}
    assert set(by_reason) == {"cold_start_session_interest", "cold_start_popular_plus_trending"}


# ─── 캐시 (settings.popularity_cache_s > 0) — 신규 고객 추천 1.4초 → 수십 ms ─────

def test_dataset_end_cached_until_load_mark_changes(env, monkeypatch):
    """적재 표시가 같으면 dataset_end 를 다시 구하지 않고, 표시가 바뀌면 다시 구한다."""
    from app.models import LoadMark
    from app.services.event_scope import dataset_end
    Session, ids = env
    monkeypatch.setattr(settings, "popularity_cache_s", 30.0)
    with Session() as s:
        s.add(LoadMark(max_event_id=10_000)); s.commit()
        before = dataset_end(s, "amazon")
        assert before == T0 - timedelta(days=1)
        s.add(Event(user_id=ids["users"][2], item_id=ids["items"][5], type="purchase", created_at=T0))
        s.commit()
        assert dataset_end(s, "amazon") == before                    # 캐시
        s.add(LoadMark(max_event_id=10_001)); s.commit()
        assert dataset_end(s, "amazon") == T0                         # 표시가 바뀌면 다시


def test_dataset_end_not_cached_when_cache_off(env):
    """popularity_cache_s=0 (테스트 기본) 이면 매번 구한다."""
    from app.services.event_scope import dataset_end
    Session, ids = env
    with Session() as s:
        assert dataset_end(s, "amazon") == T0 - timedelta(days=1)
        s.add(Event(user_id=ids["users"][2], item_id=ids["items"][5], type="purchase", created_at=T0))
        s.commit()
        assert dataset_end(s, "amazon") == T0


def test_trending_cache_applies_exclude_after_cache(env, monkeypatch):
    """트렌딩 캐시는 growth 순위만 재사용하고, 요청마다 다른 exclude 는 캐시 뒤에서 뺀다."""
    Session, ids = env
    monkeypatch.setattr(settings, "popularity_cache_s", 30.0)
    with Session() as s:
        full = [i for i, _ in trending_scored(s, k=10, source="amazon")]
        assert ids["items"][0] in full
        excl = [i for i, _ in trending_scored(s, k=10, source="amazon", exclude=(ids["items"][0],))]
        assert excl == [i for i in full if i != ids["items"][0]]
        # 캐시 안에서는 새 이벤트가 바로 반영되지 않는다 (popularity_cache_s 동안 같은 순위)
        for d in (1, 2, 3):
            s.add(Event(user_id=ids["users"][2], item_id=ids["items"][7], type="purchase",
                        created_at=T0 - timedelta(days=d, hours=1)))
        s.commit()
        assert ids["items"][7] not in full
        assert [i for i, _ in trending_scored(s, k=10, source="amazon")] == full
