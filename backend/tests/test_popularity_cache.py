"""인기 집계 캐시 (recommenders/popularity.py, settings.popularity_cache_s)."""
import pytest
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app.config import settings
from app.models import Event
from app.recommenders import popularity
from scripts.seed_sample import seed


@pytest.fixture()
def Session(tmp_path):
    engine = app_db.make_engine(f"sqlite:///{tmp_path / 'pop.db'}")
    S = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    app_db.init_db(engine)
    with S() as s:
        seed(s)
    popularity._agg_cache.clear()
    return S


def _boost(s, item_id, n=50):
    s.add_all([Event(user_id=1, item_id=item_id, type="purchase") for _ in range(n)])
    s.commit()


def test_cache_off_by_default_sees_new_events(Session):
    with Session() as s:
        top = popularity._popular(s, 5)
        tail = popularity._popular(s, 30)[-1]
        _boost(s, tail)
        assert popularity._popular(s, 5)[0] == tail and tail not in top


def test_cache_reuses_ranking_until_ttl(Session, monkeypatch):
    monkeypatch.setattr(settings, "popularity_cache_s", 60.0)
    clock = [1000.0]
    monkeypatch.setattr(popularity.time, "monotonic", lambda: clock[0])
    with Session() as s:
        top = popularity._popular_scored(s, 5)
        tail = popularity._popular(s, 30)[-1]
        _boost(s, tail)
        assert popularity._popular_scored(s, 5) == top                # 60초 안: 캐시
        assert popularity._popular(s, 5, exclude={top[0][0]})[0] == top[1][0]   # 제외는 캐시 뒤에서
        clock[0] += 61
        assert popularity._popular(s, 5)[0] == tail                   # 만료 → 다시 집계
