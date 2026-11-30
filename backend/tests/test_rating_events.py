"""C6: 평점 이벤트 수용 · 검증.

type='rating' 전용 필드 rating (1~5). 다른 타입이 rating 을 보내면 422 (의도적 분리).
UME 이력 필터링 로직은 test_ume_recommender.py 참고.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app.config import settings
from app.main import app
from app.models import Brand, Event, Item, User


@pytest.fixture(autouse=True)
def _no_encoders(monkeypatch):
    monkeypatch.setattr(settings, "load_image_encoder", False)
    monkeypatch.setattr(settings, "load_text_encoder", False)


@pytest.fixture()
def client(tmp_path):
    engine = app_db.make_engine(f"sqlite:///{tmp_path / 'r.db'}")
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    app_db.init_db(engine)
    with Session() as s:
        b = Brand(name="b")
        s.add(b); s.flush()
        s.add(Item(source="hm", source_item_id="h1", brand_id=b.id, title="h1"))
        s.add(User(source="hm"))
        s.commit()

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[app_db.get_db] = override
    yield TestClient(app), Session
    app.dependency_overrides.clear()


def test_rating_event_stores_rating(client):
    c, Session = client
    r = c.post("/events", json={"user_id": 1, "type": "rating", "item_id": 1, "rating": 4})
    assert r.status_code == 201 and r.json()["rating"] == 4
    with Session() as s:
        ev = s.query(Event).filter_by(type="rating").one()
        assert ev.rating == 4 and ev.item_id == 1


def test_rating_requires_rating_value(client):
    c, _ = client
    r = c.post("/events", json={"user_id": 1, "type": "rating", "item_id": 1})
    assert r.status_code == 422 and "rating" in r.json()["detail"]


def test_rating_requires_item_id(client):
    """type='rating' 은 공통 search 분기 때문에 item_id 없이는 422 로 거절."""
    c, _ = client
    r = c.post("/events", json={"user_id": 1, "type": "rating", "rating": 3})
    assert r.status_code == 422


def test_other_event_types_cannot_carry_rating(client):
    """구매 · 클릭 등은 rating 전용 필드를 못 보냄 — 평점은 별도 이벤트."""
    c, _ = client
    r = c.post("/events", json={"user_id": 1, "type": "purchase", "item_id": 1, "rating": 5})
    assert r.status_code == 422 and "rating" in r.json()["detail"]


def test_rating_bounds_enforced_by_schema(client):
    """Pydantic ge=1 le=5 로 0 · 6 거절."""
    c, _ = client
    for bad in (0, 6, -1, 10):
        r = c.post("/events", json={"user_id": 1, "type": "rating", "item_id": 1, "rating": bad})
        assert r.status_code == 422


def test_rating_idempotent_on_resend(client):
    """같은 event_id + 같은 rating 재전송 → 멱등 200. 다른 rating 이면 409."""
    c, _ = client
    e = "12345678-1234-1234-1234-123456789abc"
    r1 = c.post("/events", json={"user_id": 1, "type": "rating", "item_id": 1, "rating": 4, "event_id": e})
    assert r1.status_code == 201
    r2 = c.post("/events", json={"user_id": 1, "type": "rating", "item_id": 1, "rating": 4, "event_id": e})
    assert r2.status_code == 200                                       # 멱등
    r3 = c.post("/events", json={"user_id": 1, "type": "rating", "item_id": 1, "rating": 2, "event_id": e})
    assert r3.status_code == 409                                       # 다른 내용 → 409
