"""UME 서빙 (recommenders/ume.py). 학습 산출물과 같은 형식의 가짜 가중치로 SQLite에서 확인한다."""
from datetime import datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import recommenders
from app.config import settings
from app.main import app
from app.models import Brand, Event, Item, ModelVersion, User
from app.recommenders.popularity import _popular
from app.recommenders.ume import _z, mlp

D, H, E = 8, 16, 4
T0 = datetime(2023, 1, 1)


def write_tower(path, seed):
    """recsys.ume.save_tower와 같은 키 (nn.Sequential의 0번 · 3번 Linear)."""
    rng = np.random.default_rng(seed)
    w = {}
    for side in ("user", "item"):
        w.update({f"{side}.0.weight": rng.normal(size=(H, D)), f"{side}.0.bias": rng.normal(size=H),
                  f"{side}.3.weight": rng.normal(size=(E, H)), f"{side}.3.bias": rng.normal(size=E)})
    w = {k: v.astype(np.float32) for k, v in w.items()}
    path.mkdir(parents=True)
    np.savez(path / "weights.npz", **w)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "load_image_encoder", False)
    monkeypatch.setattr(settings, "load_text_encoder", False)
    engine = app_db.make_engine(f"sqlite:///{tmp_path / 'ume.db'}")
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    app_db.init_db(engine)
    rng = np.random.default_rng(0)
    with Session() as s:
        brands = [Brand(name=f"b{i}") for i in range(3)]
        s.add_all(brands)
        s.flush()
        items = []
        for src, n in (("amazon", 30), ("hm", 10)):
            for i in range(n):
                v = rng.normal(size=D)
                items.append(Item(source=src, source_item_id=str(i), brand_id=brands[i % 3].id if src == "amazon" else brands[0].id,
                                  title=f"{src}-{i}", text_embedding=(v / np.linalg.norm(v)).tolist(),
                                  image_embedding=(v[::-1] / np.linalg.norm(v)).tolist()))
        users = [User(source="amazon"), User(source="sim"), User(source="amazon")]   # 2: 인기 통계에 들어가는 데이터셋 고객
        s.add_all(items + users)
        s.flush()
        amz = [it for it in items if it.source == "amazon"]
        hm = [it for it in items if it.source == "hm"]
        ev = [Event(user_id=users[0].id, item_id=amz[j].id, type="purchase", created_at=T0 + timedelta(days=j)) for j in (0, 3, 6, 4)]
        ev += [Event(user_id=users[1].id, item_id=it.id, type="click", created_at=T0) for it in (amz[1], hm[2])]
        ev += [Event(user_id=users[2].id, item_id=amz[5].id, type="purchase", created_at=T0 + timedelta(days=j)) for j in range(5)]
        s.add_all(ev)
        s.commit()
        ids = {"amazon": [it.id for it in amz], "hm": [it.id for it in hm], "users": [u.id for u in users]}
    for src in ("amazon", "hm"):
        for j, m in enumerate(("text", "image")):
            write_tower(tmp_path / "art" / src / m, seed=10 * j + len(src))
    params = {"artifact_dirs": {src: str(tmp_path / "art" / src) for src in ("amazon", "hm")}, "gamma": 0.0, "beta": {},
              "exclude_purchased": {}, "recency_decay": {}}             # 기존 테스트: 산 상품도 후보 · 이력은 단순 평균 (각각 아래 따로)
    return Session, ids, params, tmp_path


def test_cold_user_falls_back_to_popularity(env):
    Session, ids, params, _ = env
    with Session() as s:
        new = User(source="sim")
        s.add(new)
        s.commit()
        assert recommenders.get("ume", params).recommend(s, new.id, 5) == _popular(s, 5)


def test_scores_match_numpy_definition(env):
    Session, ids, params, tmp = env
    with Session() as s:
        rec = recommenders.get("ume", params).recommend(s, ids["users"][0], 30)
        assert sorted(rec) == sorted(ids["amazon"])                     # 이력이 Amazon뿐 → Amazon 상품만
        # 직접 계산: 이력 평균 → 고객 타워, 상품 타워, z 합
        items = {it.id: it for it in s.query(Item).all()}
        hist = [ids["amazon"][j] for j in (0, 3, 6, 4)]
        score = 0
        for m, col in (("text", "text_embedding"), ("image", "image_embedding")):
            w = dict(np.load(tmp / "art" / "amazon" / m / "weights.npz"))
            u = mlp(w, "user", np.mean([getattr(items[i], col) for i in hist], axis=0))
            V = mlp(w, "item", np.array([getattr(items[i], col) for i in ids["amazon"]], np.float32))
            score = score + _z(V @ u)
        assert rec[:5] == [ids["amazon"][i] for i in np.argsort(-score, kind="stable")[:5]]


def test_multi_source_user_gets_both_sources(env):
    Session, ids, params, _ = env
    with Session() as s:
        rec = recommenders.get("ume", params).recommend(s, ids["users"][1], 12)
        assert set(rec) & set(ids["amazon"]) and set(rec) & set(ids["hm"])
        assert sum(i in ids["hm"] for i in rec) == 3                     # 카탈로그 비율 10/40 × 12 = 3


def test_brand_boost_and_popularity(env):
    Session, ids, params, _ = env
    with Session() as s:
        items = {it.id: it for it in s.query(Item).all()}
        top_brand = items[ids["amazon"][0]].brand_id                    # 고객 0 이력: 0 · 3 · 6 → 브랜드 b0, 4 → b1
        rec = recommenders.get("ume", {**params, "beta": {"amazon": 100.0}}).recommend(s, ids["users"][0], 10)
        assert all(items[i].brand_id == top_brand for i in rec)
        # 인기: 고객 2가 amazon[5]를 5번 구매 → γ가 크면 모두에게 1위
        rec = recommenders.get("ume", {**params, "gamma": 100.0}).recommend(s, ids["users"][0], 3)
        assert rec[0] == ids["amazon"][5]


def test_api_serves_ume(env):
    Session, ids, params, _ = env

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    with Session() as s:
        s.add(ModelVersion(name="ume", version="test", status="active", params=params))
        s.commit()
    app.dependency_overrides[app_db.get_db] = override
    try:
        r = TestClient(app).get(f"/recommend/{ids['users'][0]}", params={"k": 5})
        assert r.status_code == 200 and r.json()["model"] == "ume" and len(r.json()["items"]) == 5
    finally:
        app.dependency_overrides.clear()


# ---- PR #24 리뷰 회귀 테스트 (광석 재현 시나리오)

def test_new_item_after_popularity_cache(env):
    Session, ids, params, _ = env
    p = {**params, "gamma": 2.0}
    with Session() as s:
        recommenders.get("ume", p).recommend(s, ids["users"][0], 5)          # 인기 캐시 생성 (amazon 30개)
        v = np.ones(D) / np.sqrt(D)
        new = Item(source="amazon", source_item_id="new", title="new", text_embedding=v.tolist(), image_embedding=v.tolist())
        s.add(new)
        s.commit()
        rec = recommenders.get("ume", p).recommend(s, ids["users"][0], 31)  # 이벤트 변화 없이 상품만 추가
        assert len(rec) == 31 and new.id in rec


def test_partial_weights_fall_back(env):
    Session, ids, params, tmp = env
    from app.recommenders.ume import tower_problem
    (tmp / "art" / "amazon" / "image" / "weights.npz").unlink()
    assert "없음" in tower_problem(params["artifact_dirs"]["amazon"])
    with Session() as s:
        assert recommenders.get("ume", params).recommend(s, ids["users"][0], 5) == _popular(s, 5)
    from scripts.register_ume import params_for
    assert set(params_for(tmp / "art_root_missing")["artifact_dirs"]) == set()


def test_history_per_source_not_crowded_out(env):
    Session, ids, params, _ = env
    with Session() as s:
        u = ids["users"][1]                                                   # amazon · hm 둘 다 이력
        s.add_all([Event(user_id=u, item_id=ids["amazon"][j % 30], type="click", created_at=T0 + timedelta(hours=j))
                   for j in range(1, 202)])
        s.commit()
        rec = recommenders.get("ume", params).recommend(s, u, 12)
        assert any(i in ids["hm"] for i in rec)


# ---- PR #24 2차 리뷰: 가중치 모양 · 손상 파일 · 활성화 거절

def test_shape_mismatch_and_corrupt_weights_fall_back(env):
    Session, ids, params, tmp = env
    from app.recommenders.ume import load_tower, tower_problem
    art = params["artifact_dirs"]["amazon"]
    f = tmp / "art" / "amazon" / "image" / "weights.npz"
    w = dict(np.load(f))
    w["item.0.weight"] = w["item.0.weight"][:, :D - 1]                     # 상품 타워 입력만 7차원 (고객은 8)
    np.savez(f, **w)
    load_tower.cache_clear()
    assert "불일치" in tower_problem(art, D)
    with Session() as s:
        assert recommenders.get("ume", params).recommend(s, ids["users"][0], 5) == _popular(s, 5)
    f.write_bytes(b"not a zip")                                             # 손상된 파일
    load_tower.cache_clear()
    assert "읽기 실패" in tower_problem(art, D)
    with Session() as s:
        assert recommenders.get("ume", params).recommend(s, ids["users"][0], 5) == _popular(s, 5)
    load_tower.cache_clear()


def test_register_refuses_activation_without_ready_weights(env):
    Session, ids, params, tmp = env
    from scripts.register_ume import register
    with Session() as s:
        s.add(ModelVersion(name="popularity", status="active"))
        s.commit()
        with pytest.raises(ValueError):
            register(s, tmp / "empty_root", activate=True)
        s.rollback()
        assert [m.name for m in s.query(ModelVersion).filter_by(status="active")] == ["popularity"]
        assert s.query(ModelVersion).filter_by(name="ume").count() == 0


# ---- 실제 점수 반환 (#32 recommend_scored)

def test_scored_values_match_numpy_and_api_labels_model(env):
    Session, ids, params, tmp = env
    with Session() as s:
        scored = recommenders.get("ume", params).recommend_scored(s, ids["users"][0], 5)
        items = {it.id: it for it in s.query(Item).all()}
        hist = [ids["amazon"][j] for j in (0, 3, 6, 4)]
        total = 0
        for m, col in (("text", "text_embedding"), ("image", "image_embedding")):
            w = dict(np.load(tmp / "art" / "amazon" / m / "weights.npz"))
            u = mlp(w, "user", np.mean([getattr(items[i], col) for i in hist], axis=0))
            V = mlp(w, "item", np.array([getattr(items[i], col) for i in ids["amazon"]], np.float32))
            total = total + _z(V @ u)
        expect = {ids["amazon"][i]: round(float(total[i]), 4) for i in range(30)}
        assert [sc for _, sc in scored] == sorted((sc for _, sc in scored), reverse=True)      # 내림차순
        assert all(abs(sc - expect[i]) < 1e-3 for i, sc in scored)                             # 정의대로 계산한 점수

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    with Session() as s:
        s.add(ModelVersion(name="ume", version="scored", status="active", params=params))
        s.commit()
    app.dependency_overrides[app_db.get_db] = override
    try:
        body = TestClient(app).get(f"/recommend/{ids['users'][0]}", params={"k": 5}).json()
        assert body["model"] == "ume" and {r["score_kind"] for r in body["recommendations"]} == {"model"}
        assert [r["product_id"] for r in body["recommendations"]] == [str(i) for i in body["items"]]
    finally:
        app.dependency_overrides.clear()


def test_reason_says_popular_when_ume_falls_back(env):
    """신규 사용자 규칙 (팀 요구사항): 이력<5 신규 고객은 cold_start_popular_plus_trending 로 바뀜.
    users[0] 는 이력 4개라 아래서 1개 추가해 UME 경로(personalized) 유지."""
    Session, ids, params, _ = env

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    with Session() as s:
        s.add(ModelVersion(name="ume", version="reason", status="active", params=params))
        # users[0] 는 기본 4개 → cold_start 임계값 미만. UME 경로 유지하려면 +1
        s.add(Event(user_id=ids["users"][0], item_id=ids["amazon"][7], type="click",
                    created_at=T0 + timedelta(days=10)))
        cold = User(source="sim")
        s.add(cold)
        s.commit()
        cold_id = cold.id
    app.dependency_overrides[app_db.get_db] = override
    try:
        client = TestClient(app)
        warm = client.get(f"/recommend/{ids['users'][0]}", params={"k": 3}).json()["recommendations"]
        new_body = client.get(f"/recommend/{cold_id}", params={"k": 3}).json()
        assert {r["reason"] for r in warm} == {"personalized"}
        # 리뷰 #110 #3: 신규 고객은 cold_start_popular_plus_trending 로 투명 표시 (이전엔 "popular" 로 모호)
        assert new_body["applied_rule"] == "cold_start_popular_plus_trending"
        assert {r["reason"] for r in new_body["recommendations"]} == {"cold_start_popular_plus_trending"}
    finally:
        app.dependency_overrides.clear()


def test_score_basis_per_path(env):
    """네 경로의 점수 단위가 달라서 응답 score_basis 로 구분한다 (#38 리뷰, 팀 요구사항 cold_start 추가).
    데이터셋 하나 → ume_zscore, 데이터셋 여럿 → rank_percentile (0 ~ 1), 신규 고객 → popular_plus_trending (cold_start)."""
    Session, ids, params, _ = env

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    with Session() as s:
        s.add(ModelVersion(name="ume", version="basis", status="active", params=params))
        # users[0] 는 기본 4건, users[1] 는 2건 → cold_start 임계값(5) 미만. UME 경로 유지하려면 추가 이벤트.
        s.add_all([Event(user_id=ids["users"][0], item_id=ids["amazon"][7], type="click",
                         created_at=T0 + timedelta(days=10))])
        s.add_all([Event(user_id=ids["users"][1], item_id=ids["amazon"][j], type="click",
                         created_at=T0 + timedelta(hours=j)) for j in range(2, 6)])
        cold = User(source="sim")
        s.add(cold)
        s.commit()
        cold_id = cold.id
    app.dependency_overrides[app_db.get_db] = override
    try:
        client = TestClient(app)

        def recs(uid):
            return client.get(f"/recommend/{uid}", params={"k": 8}).json()["recommendations"]

        single, multi, new = recs(ids["users"][0]), recs(ids["users"][1]), recs(cold_id)
        assert {r["score_basis"] for r in single} == {"ume_zscore"}
        assert {r["score_basis"] for r in multi} == {"rank_percentile"}
        assert all(0.0 <= r["score"] <= 1.0 for r in multi)
        # 신규 고객: cold_start 로 교체 → popular_plus_trending basis, cold_start_... reason
        assert {r["score_basis"] for r in new} == {"popular_plus_trending"}
        assert {r["score_kind"] for r in single + multi + new} == {"model"}
        assert {r["reason"] for r in new} == {"cold_start_popular_plus_trending"}
    finally:
        app.dependency_overrides.clear()


# ---- 세션 반영 · 재정렬 · 단계별 시간

def _ume_tower_score(tmp, items, ids_src, x_by_modality):
    """주어진 고객 타워 입력으로 정의대로 계산한 z(텍스트) + z(이미지)."""
    total = 0
    for m, col in (("text", "text_embedding"), ("image", "image_embedding")):
        w = dict(np.load(tmp / "art" / "amazon" / m / "weights.npz"))
        u = mlp(w, "user", x_by_modality[m])
        V = mlp(w, "item", np.array([getattr(items[i], col) for i in ids_src], np.float32))
        total = total + _z(V @ u)
    return total


def test_session_clicks_blend_into_user_vector(env):
    """세션(30분 안) 클릭이 있으면 고객 타워 입력 = (1 − w) · 이력 평균 + w · 세션 평균."""
    Session, ids, params, tmp = env
    uid = ids["users"][0]
    with Session() as s:
        s.add(Event(user_id=uid, item_id=ids["amazon"][20], type="click"))   # 지금 시각 → 현재 세션
        s.commit()
        items = {it.id: it for it in s.query(Item).all()}
        # 이력 = 최근 순 클릭 20 · 구매 4 · 6 · 3 · 0 (DB 이벤트 전체), 세션 = 클릭 20
        hist = [ids["amazon"][j] for j in (20, 4, 6, 3, 0)]
        sess = [ids["amazon"][20]]
        w = 0.5
        x = {m: (1 - w) * np.mean([getattr(items[i], col) for i in hist], axis=0)
                + w * np.mean([getattr(items[i], col) for i in sess], axis=0)
             for m, col in (("text", "text_embedding"), ("image", "image_embedding"))}
        expect = _ume_tower_score(tmp, items, ids["amazon"], x)
        rec = recommenders.get("ume", {**params, "session_weight": w, "rerank": None})
        got = rec.recommend(s, uid, 5)
        assert got == [ids["amazon"][i] for i in np.argsort(-expect, kind="stable")[:5]]
        assert rec.session_clicks_used == 1
        # 세션 반영을 끄면 (w=0) 이력 평균만 쓴다 → 세션 반영과 결과가 다를 수 있음 (같은 정의로 다시 계산)
        x0 = {m: np.mean([getattr(items[i], col) for i in hist], axis=0)
              for m, col in (("text", "text_embedding"), ("image", "image_embedding"))}
        expect0 = _ume_tower_score(tmp, items, ids["amazon"], x0)
        got0 = recommenders.get("ume", {**params, "session_weight": 0.0, "rerank": None}).recommend(s, uid, 5)
        assert got0 == [ids["amazon"][i] for i in np.argsort(-expect0, kind="stable")[:5]]


def test_rerank_caps_same_category(env):
    """재정렬: k개 중 한 소분류는 max(min_cap, ⌈k · share⌉)개까지. 후보 집합은 점수 상위 k × pool 안."""
    Session, ids, params, _ = env
    with Session() as s:
        for j, iid in enumerate(ids["amazon"]):                 # 소분류 4종을 돌아가며
            s.get(Item, iid).category = f"여성 > 상의 > C{j % 4}"
        s.commit()
    from app.services import catalog_index
    catalog_index._cache["key"] = None                          # 테스트에서 카테고리만 바꿨으니 색인 다시 만들기
    with Session() as s:
        uid = ids["users"][0]
        plain = recommenders.get("ume", {**params, "rerank": None}).recommend_scored(s, uid, 30)
        ranked = [i for i, _ in plain]
        rec = recommenders.get("ume", {**params, "rerank": {"max_category_share": 0.3, "min_cap": 2, "pool": 3}})
        out = [i for i, _ in rec.recommend_scored(s, uid, 8)]
        cat = {iid: s.get(Item, iid).category for iid in ids["amazon"]}
        counts = {}
        for i in out:
            counts[cat[i]] = counts.get(cat[i], 0) + 1
        assert len(out) == 8 and max(counts.values()) <= 3      # ⌈8 · 0.3⌉ = 3
        assert set(out) <= set(ranked[:24])                     # 상위 8 × 3 후보 안에서만
        assert out[0] == ranked[0]                              # 1위는 그대로
        assert set(rec.timings) == {"candidate_ms", "ranking_ms", "reranking_ms"}


def test_api_session_interest_and_stage_latency(env):
    Session, ids, params, _ = env

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    with Session() as s:
        s.add(ModelVersion(name="ume", version="session", status="active", params=params))
        for iid in (ids["amazon"][1], ids["amazon"][2]):
            s.get(Item, iid).category = "여성 > 원피스 > 미니 원피스"
        s.commit()
    from app.services import catalog_index
    catalog_index._cache["key"] = None
    app.dependency_overrides[app_db.get_db] = override
    try:
        client = TestClient(app)
        uid = ids["users"][0]
        before = client.get(f"/recommend/{uid}", params={"k": 5}).json()
        assert before["session_context"]["session_interest"] is None          # 세션 없음 (이력은 2023년)
        for iid in (ids["amazon"][1], ids["amazon"][2]):
            assert client.post("/events", json={"user_id": uid, "type": "click", "item_id": iid}).status_code == 201
        body = client.get(f"/recommend/{uid}", params={"k": 5}).json()
        assert body["session_context"]["session_interest"] == "미니 원피스"
        lat = body["pipeline_latency"]
        assert lat["candidate_ms"] > 0 and lat["ranking_ms"] >= 0 and lat["reranking_ms"] >= 0
        assert lat["candidate_ms"] + lat["ranking_ms"] + lat["reranking_ms"] <= lat["total_ms"]
    finally:
        app.dependency_overrides.clear()


def test_api_session_id_separates_sessions(env):
    """같은 고객이 몇 초 간격으로 세션 두 개 — session_id가 있으면 세션 관심 · 세션 반영이 세션별로 갈린다."""
    Session, ids, params, _ = env

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    with Session() as s:
        s.add(ModelVersion(name="ume", version="sid", status="active", params=params))
        s.get(Item, ids["amazon"][1]).category = "여성 > 원피스 > 미니 원피스"
        s.get(Item, ids["amazon"][2]).category = "남성 > 하의 > 청바지"
        s.commit()
    from app.services import catalog_index
    catalog_index._cache["key"] = None
    app.dependency_overrides[app_db.get_db] = override
    try:
        client = TestClient(app)
        uid = ids["users"][0]
        for iid, sid in ((ids["amazon"][1], "s1"), (ids["amazon"][2], "s2")):
            assert client.post("/events", json={"user_id": uid, "type": "click", "item_id": iid,
                                                "session_id": sid}).status_code == 201
        interest = lambda **p: client.get(f"/recommend/{uid}", params={"k": 5, **p}).json()["session_context"]["session_interest"]
        assert interest() == "청바지"                       # 마지막 이벤트의 세션 (s2)
        assert interest(session_id="s1") == "미니 원피스"    # 요청이 세션을 지정
        assert interest(session_id="s3") is None            # 새 세션 — 아직 클릭 없음
    finally:
        app.dependency_overrides.clear()


def test_exclude_purchased_per_source(env):
    """exclude_purchased가 켜진 데이터셋만 산 상품을 뺀다. 클릭만 한 상품 · 꺼진 데이터셋은 그대로."""
    Session, ids, params, _ = env
    with Session() as s:
        bought = {ids["amazon"][j] for j in (0, 3, 6, 4)}               # 고객 0의 Amazon 구매
        rec = recommenders.get("ume", {**params, "exclude_purchased": {"amazon": True}}).recommend(s, ids["users"][0], 30)
        assert len(rec) == 26 and not bought & set(rec)
        assert bought <= set(recommenders.get("ume", params).recommend(s, ids["users"][0], 30))   # 끄면 그대로
        # 고객 1은 클릭만 (amazon[1] · hm[2]) → 빠지지 않는다
        rec = recommenders.get("ume", {**params, "exclude_purchased": {"amazon": True, "hm": True}}).recommend(s, ids["users"][1], 40)
        assert ids["amazon"][1] in rec and ids["hm"][2] in rec


def test_exclude_purchased_with_rerank_fill_and_all_bought(env):
    """재정렬 빈 자리 채우기도 산 상품을 다시 넣지 않는다. 데이터셋 상품을 다 샀으면 그 데이터셋은 건너뛴다."""
    Session, ids, params, _ = env
    with Session() as s:
        bought = {ids["amazon"][j] for j in (0, 3, 6, 4)}
        p = {**params, "exclude_purchased": {"amazon": True}, "rerank": {"max_category_share": 0.1}}
        assert not bought & set(recommenders.get("ume", p).recommend(s, ids["users"][0], 20))
        u = User(source="sim")
        s.add(u)
        s.flush()
        s.add_all([Event(user_id=u.id, item_id=i, type="purchase", created_at=T0) for i in ids["hm"]])
        s.add(Event(user_id=u.id, item_id=ids["amazon"][2], type="click", created_at=T0))
        s.commit()
        rec = recommenders.get("ume", {**params, "exclude_purchased": {"hm": True}}).recommend(s, u.id, 10)
        assert rec and not set(rec) & set(ids["hm"])                    # H&M은 다 샀으니 Amazon만


def test_recency_decay_weights_recent_history(env):
    """recency_decay λ: 최근 순위 i에 λ^i 가중 평균 (C4). 고객 0 이력 최근 순 = amazon 6 · 4 · 3 · 0 (구매일 6 · 4 · 3 · 0)."""
    from app.recommenders.ume import _hist_mean
    Session, ids, params, tmp = env
    with Session() as s:
        items = {it.id: it for it in s.query(Item).all()}
        hist = [ids["amazon"][j] for j in (6, 4, 3, 0)]                # 최근 순
        rec = recommenders.get("ume", {**params, "recency_decay": {"amazon": 0.5}}).recommend(s, ids["users"][0], 30)
        lam = np.array([1, 0.5, 0.25, 0.125])
        score = 0
        for m, col in (("text", "text_embedding"), ("image", "image_embedding")):
            w = dict(np.load(tmp / "art" / "amazon" / m / "weights.npz"))
            x = np.array([getattr(items[i], col) for i in hist], np.float32)
            u = mlp(w, "user", (lam[:, None] * x).sum(0) / lam.sum())
            V = mlp(w, "item", np.array([getattr(items[i], col) for i in ids["amazon"]], np.float32))
            score = score + _z(V @ u)
        assert rec[:5] == [ids["amazon"][i] for i in np.argsort(-score, kind="stable")[:5]]
        # 다른 데이터셋에만 켜면 그대로 (단순 평균)
        assert recommenders.get("ume", {**params, "recency_decay": {"hm": 0.5}}).recommend(s, ids["users"][0], 30) ==             recommenders.get("ume", params).recommend(s, ids["users"][0], 30)
    x = np.arange(6, dtype=np.float32).reshape(3, 2)
    assert np.allclose(_hist_mean(x, np.array([2, 0]), 1.0), x[[2, 0]].mean(0))   # λ = 1 → 단순 평균
    assert np.allclose(_hist_mean(x, np.array([1]), 0.5), x[1])                    # 이력 1개
    for bad in (0.0, -0.5, 1.5, float("nan")):                                     # 범위 밖은 설정 오류
        with pytest.raises(ValueError):
            _hist_mean(x, np.array([2, 0]), bad)


def _write_ranker(path, prefer_low_rule: bool):
    """가짜 랭커: rule_rank만 보고, prefer_low_rule이면 규칙 하위(순위 5 ~ 9) 확률이 높게 학습한 GBDT + meta (services/ranker.py 형식)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from app.services.ranker import FEATURES, save_ranker
    rng = np.random.default_rng(0)
    X = np.zeros((2000, len(FEATURES)), np.float32)
    X[:, 2] = rng.integers(0, 10, 2000)
    y = (X[:, 2] >= 5) if prefer_low_rule else (X[:, 2] < 5)
    model = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(X, y.astype(int))
    save_ranker(str(path), model, FEATURES, {"source": "hm"})


def test_ranker_reorders_candidates_and_falls_back_when_missing(env):
    """ranker가 켜진 데이터셋은 후보를 랭커 확률 순으로. 랭커가 '규칙 하위'를 고르게 학습됐으면 규칙 순서가 뒤집힌다.
    랭커 폴더가 없으면 규칙 점수 그대로 (오류 없이)."""
    Session, ids, params, tmp = env
    with Session() as s:
        u = User(source="hm")
        s.add(u)
        s.flush()
        s.add_all([Event(user_id=u.id, item_id=ids["hm"][j], type="purchase", created_at=T0 + timedelta(days=j)) for j in (0, 1)])
        s.commit()
        rule = recommenders.get("ume", params).recommend(s, u.id, 10)
        assert len(rule) == 10                                          # H&M 10개 전부 (재정렬 없음 · 산 상품 남김)
        _write_ranker(tmp / "rk_low" / "hm", prefer_low_rule=True)
        m = recommenders.get("ume", {**params, "rerank": None, "ranker": {"hm": str(tmp / "rk_low" / "hm")}})
        rec = m.recommend(s, u.id, 10)
        plain = recommenders.get("ume", {**params, "rerank": None}).recommend(s, u.id, 10)   # 재정렬 없는 규칙 순서
        assert m.ranker_sources == ["hm"] and m.score_basis == "ranker_probability"
        assert sorted(rec) == sorted(plain) and rec[:3] != plain[:3]    # 같은 후보, 다른 순서
        assert set(rec[:3]) <= set(plain[-5:])                          # 규칙 하위가 위로
        _write_ranker(tmp / "rk_high" / "hm", prefer_low_rule=False)
        high = recommenders.get("ume", {**params, "rerank": None, "ranker": {"hm": str(tmp / "rk_high" / "hm")}}).recommend(s, u.id, 3)
        assert set(high) <= set(plain[:5])                              # 규칙 상위를 고르게 학습하면 규칙 상위 그대로
        m = recommenders.get("ume", {**params, "ranker": {"hm": str(tmp / "없음")}})
        assert m.recommend(s, u.id, 10) == rule and m.ranker_sources == []


def test_candidate_features_definitions():
    from app.services.ranker import FEATURES, candidate_features
    n = 6
    st, si, pz = np.arange(n, dtype=float), -np.arange(n, dtype=float), np.ones(n)
    brands = np.array([1, 1, 2, 2, -1, 1])
    cats = np.array(["a", "a", "b", "", "b", "c"], object)
    variants = np.array(["v1", "v1", "", "v2", "", ""], object)
    lp = np.log1p(np.array([10, 10, 20, np.nan, 40, 10.0]))
    t = np.datetime64("2020-09-01")
    bought, bought_ts = np.array([0, 0, 2]), np.array([t - np.timedelta64(3, "D"), t - np.timedelta64(1, "D"), t], "datetime64[ns]")
    f = candidate_features(np.array([0, 1, 2, 3]), st, si, pz, brands, cats, variants, lp, bought, bought_ts, t, 7)
    col = {k: f[:, i] for i, k in enumerate(FEATURES)}
    assert col["rule_rank"].tolist() == [0, 1, 2, 3] and col["hist_len"].tolist() == [7] * 4
    assert col["bought_n"].tolist() == [2, 0, 1, 0]
    assert col["days_since_bought"][0] == 1 and col["days_since_bought"][2] == 0 and np.isnan(col["days_since_bought"][1])
    assert col["variant_bought"].tolist() == [1, 1, 0, 0]                # 상품 1은 상품 0과 같은 옷(v1)
    assert np.allclose(col["cat_share"], [2 / 3, 2 / 3, 1 / 3, 0])
    assert col["brand_match"].tolist() == [1, 1, 0, 0]                  # 구매 브랜드: 1, 1, 2 → 최다 1
    mean_lp = np.mean(np.log1p([10, 10, 20]))
    assert np.allclose(col["price_gap"][:3], np.log1p([10, 10, 20]) - mean_lp) and np.isnan(col["price_gap"][3])
    g = candidate_features(np.array([0]), st, si, pz, brands, cats, variants, lp, np.array([], np.int64),
                           np.array([], "datetime64[ns]"), t, 0)                            # 구매 없는 고객
    assert g[0, FEATURES.index("bought_n")] == 0 and np.isnan(g[0, FEATURES.index("price_gap")])


def test_ranker_broken_file_falls_back_without_error(env):
    """랭커 폴더 검사는 통과했지만 model.joblib이 깨졌으면 그 데이터셋은 규칙 점수 (요청은 500 없이 성공, #78 리뷰)."""
    Session, ids, params, tmp = env
    with Session() as s:
        u = User(source="hm")
        s.add(u)
        s.flush()
        s.add_all([Event(user_id=u.id, item_id=ids["hm"][j], type="purchase", created_at=T0 + timedelta(days=j)) for j in (0, 1)])
        s.commit()
        _write_ranker(tmp / "rk_bad" / "hm", prefer_low_rule=True)
        (tmp / "rk_bad" / "hm" / "model.joblib").write_bytes(b"not a model")
        plain = recommenders.get("ume", {**params, "rerank": None}).recommend(s, u.id, 10)
        m = recommenders.get("ume", {**params, "rerank": None, "ranker": {"hm": str(tmp / "rk_bad" / "hm")}})
        assert m.recommend(s, u.id, 10) == plain and m.ranker_sources == [] and m.score_basis == "ume_zscore"


def test_rerank_fills_by_ranker_order_when_ranker_on(env, monkeypatch):
    """랭커가 순위를 정한 데이터셋은 재정렬 빈 자리 점수(fill_scores)도 랭커 점수 — 개인화 점수로 채우면 랭커가 뒤로 보낸
    상품이 다시 올라온다 (#78 리뷰)."""
    from app.recommenders import ume as ume_mod
    Session, ids, params, tmp = env
    seen = {}
    real = ume_mod.diversify

    def spy(top, k, cats, brands, rr, fill_scores=None, variants=None):
        seen["fill"] = fill_scores
        return real(top, k, cats, brands, rr, fill_scores=fill_scores, variants=variants)
    monkeypatch.setattr(ume_mod, "diversify", spy)
    with Session() as s:
        u = User(source="hm")
        s.add(u)
        s.flush()
        s.add_all([Event(user_id=u.id, item_id=ids["hm"][j], type="purchase", created_at=T0 + timedelta(days=j)) for j in (0, 1)])
        s.commit()
        _write_ranker(tmp / "rk_low" / "hm", prefer_low_rule=True)
        no_rerank = recommenders.get("ume", {**params, "rerank": None, "ranker": {"hm": str(tmp / "rk_low" / "hm")}})
        order = no_rerank.recommend(s, u.id, 10)                                       # 랭커 순서
        m = recommenders.get("ume", {**params, "ranker": {"hm": str(tmp / "rk_low" / "hm")}})
        m.recommend(s, u.id, 10)
        assert m.ranker_sources == ["hm"]
        ix_ids = ume_mod.get_index(s).ids
        hm_ids = np.array(sorted(ids["hm"]))
        fill = seen["fill"]
        by_fill = [int(hm_ids[i]) for i in np.argsort(-fill, kind="stable")]           # 빈 자리 채우는 순서 = 랭커 순서
        assert by_fill[:10] == order and len(ix_ids)


# ─── Stage-1 FAISS 후보 (명세 4-3, candidate_index) ────────────────────────────────

def _faiss_env(monkeypatch):
    pytest.importorskip("faiss")
    import functools

    from app.recommenders import ume
    from app.services import ann
    monkeypatch.setattr(ann, "MIN_TRAIN", 0)                         # 테스트 카탈로그(30 · 10개)에서도 색인
    monkeypatch.setattr(ume, "candidate_index", functools.partial(ume.candidate_index, wait=True))   # 백그라운드 대신 즉시
    ume._cand_cache.clear()
    return ume


def test_faiss_stage1_matches_exact(env, monkeypatch):
    """flat 색인(정확한 내적)이면 FAISS 후보 경로의 상위 k가 전체 점수와 같다 — 인기 · 브랜드 가산 · 산 상품 제외 ·
    두 데이터셋 백분위 섞기 · 재정렬까지. 후보 수(candidate_n)가 데이터셋보다 작아야 실제로 후보만 쓴다."""
    _faiss_env(monkeypatch)
    Session, ids, params, tmp = env
    base = {**params, "gamma": 1.0, "beta": {"amazon": 2.0}, "exclude_purchased": {"amazon": True}, "pop_recent_days": {}}
    with Session() as s:
        for k, rr, n_cand in ((5, None, 12), (3, None, 8), (2, {}, 16)):
            for uid in ids["users"]:                                 # amazon 구매 · 두 데이터셋 클릭 · amazon 반복 구매
                want = recommenders.get("ume", {**base, "rerank": rr, "candidate_index": "exact"}).recommend_scored(s, uid, k)
                m = recommenders.get("ume", {**base, "rerank": rr, "candidate_index": "flat", "candidate_n": n_cand})
                got = m.recommend_scored(s, uid, k)
                assert m.candidate_index_used == "faiss-flat"
                assert [i for i, _ in got] == [i for i, _ in want], (k, rr, n_cand, uid)
                assert [v for _, v in got] == pytest.approx([v for _, v in want], abs=1e-3)


def test_faiss_stage1_falls_back_when_index_missing(env, monkeypatch):
    """색인을 만들 수 없으면(상품 수 < MIN_TRAIN · exact) 전체 점수, 응답 candidate_index 로 구분."""
    Session, ids, params, tmp = env
    from app.recommenders import ume
    ume._cand_cache.clear()
    with Session() as s:
        m = recommenders.get("ume", {**params, "candidate_index": "ivfpq"})   # MIN_TRAIN 5000 > 30개 → 정확 방식
        assert m.recommend_scored(s, ids["users"][0], 5) and m.candidate_index_used == "exact"
        s.add(ModelVersion(name="ume", version="v-f", params={**params, "candidate_index": "ivfpq"}, status="active"))
        s.commit()

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[app_db.get_db] = override
    try:
        # users[2] = 이력 5건 — 신규 사용자 규칙(이력 < 5 → cold_start)에 걸리지 않고 UME 경로를 탄다
        r = TestClient(app).get(f"/recommend/{ids['users'][2]}", params={"k": 3})
        assert r.status_code == 200 and r.json()["candidate_index"] == "exact"
    finally:
        app.dependency_overrides.clear()


def test_faiss_stage1_with_ranker(env, monkeypatch):
    """랭커 데이터셋(H&M)도 FAISS 후보 안에서 랭커 확률 순 — 특성은 데이터셋 전체 순번 기준이라 오류 없이 돈다."""
    _faiss_env(monkeypatch)
    Session, ids, params, tmp = env
    with Session() as s:
        u = User(source="hm")
        s.add(u)
        s.flush()
        s.add_all([Event(user_id=u.id, item_id=ids["hm"][j], type="purchase", created_at=T0 + timedelta(days=j)) for j in (0, 1)])
        s.commit()
        _write_ranker(tmp / "rk" / "hm", prefer_low_rule=False)
        p = {**params, "rerank": None, "ranker": {"hm": str(tmp / "rk" / "hm")}, "gamma": 1.0, "pop_recent_days": {}}
        m = recommenders.get("ume", {**p, "candidate_index": "flat", "candidate_n": 6})
        got = m.recommend(s, u.id, 4)
        assert m.ranker_sources == ["hm"] and m.candidate_index_used == "faiss-flat"
        assert len(got) == 4 and set(got) <= set(ids["hm"])
        exact = recommenders.get("ume", {**p, "candidate_index": "exact"})
        assert set(got) <= set(exact.recommend(s, u.id, 10))


# ─── C6: 평점 1~2점 상품은 UME 고객 벡터 입력에서 제외 ─────────────────────

def test_low_rating_items_excluded_from_user_history(env):
    """type='rating' + rating ≤ 2 로 평가한 상품은 이력에서 · 후보에서 모두 빠진다. 순서는 rerank 영향으로
    수동 재계산과 미묘하게 달라질 수 있어 (기존 test_recency_decay_... 테스트와 같은 flakiness) 멤버십만 검증."""
    Session, ids, params, _ = env
    uid = ids["users"][0]
    bad = ids["amazon"][0]                                             # 이력 중 하나 (j=0)
    with Session() as s:
        base = recommenders.get("ume", params).recommend(s, uid, 30)
        assert bad in base                                             # 사전 조건: 평점 전에는 후보 안에 있다
        s.add(Event(user_id=uid, item_id=bad, type="rating", rating=2, created_at=T0 + timedelta(hours=1)))
        s.commit()
        after = recommenders.get("ume", params).recommend(s, uid, 30)
    assert bad not in after and base != after                          # 후보에서 빠지고 추천도 달라짐


def test_high_rating_or_no_rating_keeps_items_in_history(env):
    """평점 3 이상이거나 평점 없음은 UME 이력 그대로 — 기존 동작 보존."""
    Session, ids, params, _ = env
    uid = ids["users"][0]
    with Session() as s:
        base = recommenders.get("ume", params).recommend(s, uid, 30)
        # 이력 4개 전부 ≥3 점으로 평가 → UME 는 전부 포함 → 결과 동일
        for j in (0, 3, 6, 4):
            s.add(Event(user_id=uid, item_id=ids["amazon"][j], type="rating", rating=5, created_at=T0 + timedelta(hours=1)))
        s.commit()
        same = recommenders.get("ume", params).recommend(s, uid, 30)
    assert same == base                                                # 5점 평가해도 결과 그대로


def test_low_rating_from_other_user_does_not_affect_me(env):
    """다른 고객의 저평점은 내 추천에 영향 없음 — 평점 필터는 (user, item) 쌍 기준."""
    Session, ids, params, _ = env
    me, other = ids["users"][0], ids["users"][2]
    with Session() as s:
        base = recommenders.get("ume", params).recommend(s, me, 30)
        # 다른 고객이 내 이력 상품 j=0 에 1점을 줘도, 내 추천은 그대로여야 함
        s.add(Event(user_id=other, item_id=ids["amazon"][0], type="rating", rating=1, created_at=T0 + timedelta(hours=1)))
        s.commit()
        same = recommenders.get("ume", params).recommend(s, me, 30)
    assert same == base


def test_low_rating_items_removed_from_recommendations(env):
    """1~2점 준 상품은 추천 결과에 **안 나온다** (화면 안내 '1~2점은 다음 추천에서 뺍니다' 와 동작 일치, PR #97 리뷰).
    user[0] 은 amazon 이력만 있어 amazon 후보만 나옴 → amazon 상품으로 검증."""
    Session, ids, params, _ = env
    uid = ids["users"][0]
    bad1, bad2 = ids["amazon"][5], ids["amazon"][7]
    with Session() as s:
        s.add_all([
            Event(user_id=uid, item_id=bad1, type="rating", rating=1, created_at=T0 + timedelta(hours=1)),
            Event(user_id=uid, item_id=bad2, type="rating", rating=2, created_at=T0 + timedelta(hours=1)),
        ])
        s.commit()
        rec = recommenders.get("ume", params).recommend(s, uid, 30)    # amazon 30개 전체 요청
    assert bad1 not in rec and bad2 not in rec and len(rec) == 28       # 30개 중 2개 제외


def test_high_rating_items_stay_in_candidates(env):
    """3점 이상 평가는 후보에서 **안 뺀다** (평점 없음과 동치)."""
    Session, ids, params, _ = env
    uid = ids["users"][0]
    ok = ids["amazon"][9]
    with Session() as s:
        base = recommenders.get("ume", params).recommend(s, uid, 30)
        assert ok in base                                               # 사전 조건
        s.add(Event(user_id=uid, item_id=ok, type="rating", rating=3, created_at=T0 + timedelta(hours=1)))
        s.commit()
        after = recommenders.get("ume", params).recommend(s, uid, 30)
    assert ok in after                                                  # 3점은 제외 안 됨


def test_low_rating_excluded_from_popularity_fallback(env):
    """신규 고객 등 UME 가 아무 데이터셋도 못 돌릴 때(= 인기 대체 경로) 도 저평점 상품은 뺀다."""
    from app.recommenders.popularity import _popular
    Session, ids, params, _ = env
    with Session() as s:
        new = User(source="sim")
        s.add(new); s.commit()
        pop_all = _popular(s, 50)                                       # 평점 없이 인기 50개
        assert len(pop_all) > 2                                         # 뺄 여유가 있어야 테스트 의미
        bad_a, bad_b = pop_all[0], pop_all[1]                           # 인기 상위 2개를 저평점으로
        s.add_all([
            Event(user_id=new.id, item_id=bad_a, type="rating", rating=1, created_at=T0 + timedelta(hours=1)),
            Event(user_id=new.id, item_id=bad_b, type="rating", rating=2, created_at=T0 + timedelta(hours=1)),
        ])
        s.commit()
        rec = recommenders.get("ume", params).recommend(s, new.id, 10)
    assert bad_a not in rec and bad_b not in rec


def test_latest_rating_beats_earlier_low_rating(env):
    """2차 리뷰 반영: (user, item) 별 **최신** rating 을 기준으로 저평점 판정.
    먼저 2점 → 나중에 5점으로 바꾸면 더 이상 제외되지 않는다."""
    Session, ids, params, _ = env
    uid = ids["users"][0]
    item = ids["amazon"][0]
    with Session() as s:
        s.add(Event(user_id=uid, item_id=item, type="rating", rating=2, created_at=T0 + timedelta(hours=1)))
        s.commit()
        after_low = recommenders.get("ume", params).recommend(s, uid, 30)
        assert item not in after_low                                    # 사전 조건: 저평점 상태 → 제외
        # 같은 상품을 5점으로 다시 평가 (최신 평점 = 5) → 포함돼야 함
        s.add(Event(user_id=uid, item_id=item, type="rating", rating=5, created_at=T0 + timedelta(hours=2)))
        s.commit()
        after_high = recommenders.get("ume", params).recommend(s, uid, 30)
    assert item in after_high                                           # 최신 5점 → 포함


def test_latest_rating_from_high_to_low_still_excludes(env):
    """반대 방향: 5 → 2 로 바꾸면 최신이 2 점이라 제외돼야 한다."""
    Session, ids, params, _ = env
    uid = ids["users"][0]
    item = ids["amazon"][3]                                             # 이력 안에 있는 상품
    with Session() as s:
        s.add(Event(user_id=uid, item_id=item, type="rating", rating=5, created_at=T0 + timedelta(hours=1)))
        s.commit()
        after_high = recommenders.get("ume", params).recommend(s, uid, 30)
        assert item in after_high                                       # 사전 조건: 5점 상태 → 포함
        # 같은 상품을 1점으로 다시 평가 → 최신 1점 → 제외
        s.add(Event(user_id=uid, item_id=item, type="rating", rating=1, created_at=T0 + timedelta(hours=2)))
        s.commit()
        after_low = recommenders.get("ume", params).recommend(s, uid, 30)
    assert item not in after_low


def test_low_rated_items_removed_from_session_clicks(env):
    """세션 클릭 중 저평점 상품은 세션 벡터에 들어가지 않는다 (리뷰 반영 — 화면 안내와 일치)."""
    Session, ids, params, _ = env
    uid = ids["users"][0]
    clicked_bad = ids["amazon"][0]                                     # 세션에서 클릭한 저평점 상품
    with Session() as s:
        session_id = "sess_rating_test"
        # (1) 세션에서 상품 클릭 (2) 그 상품에 1점. session_weight > 0 에서 세션 벡터가 이 클릭을 통상 포함함.
        s.add_all([
            Event(user_id=uid, item_id=clicked_bad, type="click", session_id=session_id,
                  created_at=T0 + timedelta(hours=1)),
            Event(user_id=uid, item_id=clicked_bad, type="rating", rating=1,
                  created_at=T0 + timedelta(hours=1, minutes=1)),
        ])
        s.commit()
        rec_obj = recommenders.get("ume", {**params, "session_weight": 0.5})
        rec_obj.session_id = session_id
        rec = rec_obj.recommend(s, uid, 30)
    # 저평점 상품은 추천에서도 빠지고, 세션 클릭 집계에서도 빠져 session_clicks_used 가 감소
    assert clicked_bad not in rec
    assert rec_obj.session_clicks_used == 0                            # 유일한 세션 클릭이 저평점이라 전부 제거
