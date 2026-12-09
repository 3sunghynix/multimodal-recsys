"""테스트 공통 설정."""
import pytest

from app.config import settings
from app.recommenders import popularity
from app.services import event_scope, trending


def _clear_caches():
    popularity._agg_cache.clear()
    trending._trend_cache.clear()
    event_scope._end_cache.clear()


@pytest.fixture(autouse=True)
def _popularity_cache_off(monkeypatch):
    """인기 집계 캐시 (+ 같은 설정을 쓰는 트렌딩 · dataset_end 캐시) 는 테스트마다 끄고 비운다.

    compose 의 api 서비스는 POPULARITY_CACHE_S=30 이라 `docker compose run api pytest` 에서는 캐시가 켜진다.
    캐시는 프로세스 전역이라 켜진 채로 두면 앞 테스트 DB 의 집계가 다음 테스트로 넘어간다.
    캐시를 시험하는 테스트는 직접 monkeypatch 로 켠다 (test_popularity_cache.py).
    """
    monkeypatch.setattr(settings, "popularity_cache_s", 0.0)
    _clear_caches()
    yield
    _clear_caches()
