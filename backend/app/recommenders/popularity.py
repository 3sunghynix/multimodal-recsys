"""기준 모델: 전체 인기 상품, 고객이 선호하는 브랜드 안의 인기 상품.

집계 캐시: 인기 순위는 이벤트 전체 GROUP BY 라 전체 카탈로그(이벤트 약 140만)에서 요청마다 250 ~ 350ms 걸린다
(명세 추천 200ms 초과). settings.popularity_cache_s > 0 이면 집계 상위 목록을 그 시간 동안 재사용한다
(docker-compose 30초, 테스트 · 기본 0 = 매번 집계). 산 상품 제외 · 색상 변형 묶기 · k 자르기는 캐시 뒤에서 요청마다.
"""
import threading
import time

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Event, Item
from ..services.event_scope import not_impression, service_users
from ..services.variants import first_per_variant, variant_key
from .base import Recommender, register

WEIGHTS = {"purchase": 3.0, "add_to_cart": 2.0, "click": 1.0, "view": 0.2}   # 이벤트 종류별 인기도 가중치


_agg_cache: dict = {}
_agg_lock = threading.Lock()
CACHE_ROWS = 2000                                                   # 캐시할 상위 행 수 (요청이 더 많이 필요하면 바로 집계)


def _ranked(db: Session, brand_ids, n: int) -> list[tuple[int, float]]:
    """이벤트 가중치 합 상위 n개 (item_id, score). popularity_cache_s 동안 같은 결과 재사용."""
    w = case(*[(Event.type == t, v) for t, v in WEIGHTS.items()], else_=0.0)
    q = service_users(select(Event.item_id, func.sum(w).label("s"))
                      .where(Event.item_id.is_not(None), Event.is_setup == False, not_impression())   # noqa: E712
                      .group_by(Event.item_id).order_by(func.sum(w).desc(), Event.item_id))
    if brand_ids:
        q = q.join(Item, Item.id == Event.item_id).where(Item.brand_id.in_(brand_ids))
    ttl = float(settings.popularity_cache_s or 0)
    if ttl <= 0 or n > CACHE_ROWS:
        return [(int(r.item_id), float(r.s)) for r in db.execute(q.limit(n))]
    key = (str(db.bind.url), tuple(sorted(brand_ids)) if brand_ids else None)
    now = time.monotonic()
    with _agg_lock:
        hit = _agg_cache.get(key)
    if hit is None or now - hit[0] > ttl:
        rows = [(int(r.item_id), float(r.s)) for r in db.execute(q.limit(CACHE_ROWS))]
        with _agg_lock:
            if len(_agg_cache) > 256:
                _agg_cache.clear()
            _agg_cache[key] = hit = (now, rows)
    return hit[1][:n]


def _popular_scored(db: Session, k: int, brand_ids=None, exclude=(), per_variant: int | None = 1) -> list[tuple[int, float]]:
    """공통 인기도 (id, score) 쌍. score 는 이벤트 가중치 합계(view 0.2 ~ purchase 3.0).
    is_setup=True 는 초기 이력 적재 전용이므로 집계에서 제외 (개인화 경로는 포함).
    추천 노출 view(request_id 있음)와 시뮬레이터 고객 이벤트도 제외 (services/event_scope.py).
    per_variant: 같은 옷(H&M product_code)은 이 개수까지만 (services/variants.py). None이면 묶지 않는다."""
    excluded = set(exclude)
    over = 4 if per_variant else 1                                  # 묶으면 빠지는 만큼 넉넉히 읽는다
    scored: list[tuple[int, float]] = _ranked(db, brand_ids, (k + len(excluded)) * over)
    scored = [(i, s) for i, s in scored if i not in excluded]
    if per_variant and scored:
        keys = {r.id: variant_key(r.source, r.source_item_id) for r in
                db.execute(select(Item.id, Item.source, Item.source_item_id).where(Item.id.in_([i for i, _ in scored])))}
        score_of = dict(scored)
        keep = first_per_variant([i for i, _ in scored], [keys.get(i, "") for i, _ in scored], k, per_variant)
        scored = [(i, score_of[i]) for i in keep]
    if len(scored) < k:   # 로그가 적으면 상품 id 순으로 채운다 (score=0 백필, 시작 단계용)
        seen = {i for i, _ in scored}
        fill = select(Item.id).order_by(Item.id)
        if brand_ids:
            fill = fill.where(Item.brand_id.in_(brand_ids))
        for (i,) in db.execute(fill.limit(k * 3 + len(excluded))):   # 제외 상품만큼 더 읽는다 (제외가 앞 id 를 차지해도 k 개)
            if i not in seen and i not in excluded:
                scored.append((i, 0.0))
                seen.add(i)
            if len(scored) >= k:
                break
    return scored[:k]


def _popular(db: Session, k: int, brand_ids=None, exclude=()) -> list[int]:
    """하위호환: id 만 돌려준다. UME 등 다른 모델에서 폴백으로 호출됨."""
    return [i for i, _ in _popular_scored(db, k, brand_ids, exclude)]


@register
class Popularity(Recommender):
    name = "popularity"
    scored_native = True              # 이벤트 가중치 합계가 실제 모델 점수
    score_basis = "event_weight_sum"

    def recommend(self, db, user_id, k):
        return _popular(db, k)

    def recommend_scored(self, db, user_id, k):
        return _popular_scored(db, k)


@register
class BrandPopularity(Recommender):
    """고객이 가장 많이 상호작용한 브랜드(params.top_brands개) 안의 인기 상품. 브랜드 충성도 기준 모델."""
    name = "brand_popularity"
    scored_native = True              # 브랜드 안의 인기도 가중치 합계가 실제 모델 점수
    score_basis = "event_weight_sum"

    def recommend(self, db, user_id, k):
        return [i for i, _ in self.recommend_scored(db, user_id, k)]

    def recommend_scored(self, db, user_id, k):
        n = int(self.params.get("top_brands", 2))
        q = (select(Item.brand_id, func.count().label("c"))
             .join(Event, Event.item_id == Item.id)
             .where(Event.user_id == user_id, Item.brand_id.is_not(None))
             .group_by(Item.brand_id).order_by(func.count().desc()).limit(n))
        brands = [r.brand_id for r in db.execute(q)]
        if not brands:
            return _popular_scored(db, k)
        scored = _popular_scored(db, k, brand_ids=brands)
        if len(scored) >= k:
            return scored
        excluded = {i for i, _ in scored}
        return scored + _popular_scored(db, k - len(scored), exclude=excluded)
