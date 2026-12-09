"""트렌딩 상품 — 최근 판매가 직전 기간보다 늘어난 상품 (팀 요구사항: 신규 사용자 규칙).

정의
    데이터셋마다 **그 데이터셋의 적재 이력 마지막 구매 시각**(`event_scope.dataset_end`)을 anchor 로 잡고,
    상품마다 recent window vs prior window 가중치 합 차이 비교.
        growth(i) = recent_window(i) − prior_window(i)
    트렌딩 상품 = growth > 0 인 상품, growth 내림차순.

왜 데이터셋별 anchor 인가 (리뷰 #110 피드백)
    전역 최신 이벤트 시각을 쓰면 데이터셋 적재 시점이 달라 (H&M 2020-09 끝 · Amazon 2023-03 끝)
    오래된 데이터셋 상품이 트렌딩 창에 절대 못 들어옵니다. 실시간 데모 클릭 하나로 anchor 가 흔들리는
    문제도 있습니다. 인기 창 · 배지 · 랭커 t_ref 가 쓰는 dataset_end 와 같은 기준으로 맞춥니다.

왜 "증가량" 인가
    단순 최근 창 인기는 Popularity 가 이미 cover. 증가량이어야 인기 리스트와 겹치지 않고
    "지금 뜨고 있는 것" 이라는 보완 정보가 됨.

집계 범위
    popularity.py 와 같은 범위: `service_users` (시뮬 고객 제외) · `not_impression` (추천 view 제외) ·
    `is_setup=False`. 가중치 WEIGHTS 재사용.

여러 데이터셋 묶기: `trending_scored_multi()` — source 별 trending_scored 결과를 데이터셋 비율대로
섞어 돌려준다 (ColdStart 가 쓴다).

캐시
    settings.popularity_cache_s > 0 이면 데이터셋별 growth 상위 CACHE_ROWS 행을 그 시간 동안 재사용한다
    (popularity._ranked 와 같은 방식). 제외 상품 · 색상 변형 묶기 · k 자르기는 캐시 뒤에서 요청마다.
    캐시 전에는 신규 고객 추천 한 번이 dataset_end 포함 1.2 ~ 1.3초 걸렸다 (H&M · Amazon 전체 카탈로그).
"""
from __future__ import annotations

import threading
import time
from datetime import timedelta

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Event, Item
from ..recommenders.popularity import WEIGHTS
from ..services.event_scope import dataset_end, not_impression, service_users
from ..services.variants import first_per_variant, variant_key

__all__ = ["trending_scored", "trending_scored_multi", "catalog_sources"]

_trend_cache: dict = {}
_trend_lock = threading.Lock()
CACHE_ROWS = 500                                                    # 데이터셋별 캐시할 growth 상위 행 수


def catalog_sources(db: Session) -> list[str]:
    """카탈로그에 있는 데이터셋 목록 (amazon · hm · ...). popularity · 집계 등과 같은 범위."""
    return [s for (s,) in db.execute(select(Item.source).distinct()).all() if s]


def _growth_query(db: Session, source: str, window_days: int):
    """growth > 0 상품을 growth 순으로 고르는 select. anchor(dataset_end) 없으면 None."""
    anchor = dataset_end(db, source)
    if anchor is None:
        return None
    recent_from = anchor - timedelta(days=window_days)
    prior_from = anchor - timedelta(days=2 * window_days)
    w = case(*[(Event.type == t, v) for t, v in WEIGHTS.items()], else_=0.0)
    recent_sum = func.sum(case((Event.created_at >= recent_from, w), else_=0.0)).label("recent")
    prior_sum = func.sum(case(
        ((Event.created_at >= prior_from) & (Event.created_at < recent_from), w), else_=0.0
    )).label("prior")
    growth = (recent_sum - prior_sum).label("growth")

    q = service_users(select(Event.item_id, recent_sum, prior_sum, growth)
                      .join(Item, Item.id == Event.item_id)
                      .where(Event.item_id.is_not(None), Event.is_setup == False,       # noqa: E712
                             not_impression(),
                             Item.source == source,
                             Event.created_at >= prior_from, Event.created_at <= anchor)
                      .group_by(Event.item_id)
                      .having(recent_sum > prior_sum)                   # growth > 0 만
                      .order_by(growth.desc(), Event.item_id))
    return q


def _growth_rows(db: Session, source: str, window_days: int, n: int) -> list[tuple[int, float]]:
    """growth 상위 n개 (item_id, growth). popularity_cache_s 동안 같은 결과 재사용 (모듈 docstring '캐시')."""
    ttl = float(settings.popularity_cache_s or 0)
    if ttl <= 0 or n > CACHE_ROWS:
        q = _growth_query(db, source, window_days)
        return [] if q is None else [(int(r.item_id), float(r.growth)) for r in db.execute(q.limit(n))]
    key = (str(db.bind.url), source, int(window_days))
    now = time.monotonic()
    with _trend_lock:
        hit = _trend_cache.get(key)
    if hit is None or now - hit[0] > ttl:
        q = _growth_query(db, source, window_days)
        rows = [] if q is None else [(int(r.item_id), float(r.growth)) for r in db.execute(q.limit(CACHE_ROWS))]
        with _trend_lock:
            if len(_trend_cache) > 64:
                _trend_cache.clear()
            _trend_cache[key] = hit = (now, rows)
    return hit[1][:n]


def trending_scored(db: Session, k: int, source: str, window_days: int = 7,
                    exclude: tuple[int, ...] = (), per_variant: int | None = 1) -> list[tuple[int, float]]:
    """(id, growth) 쌍, growth = recent 가중치 합 − prior 가중치 합. growth 큰 순.

    **source**: 데이터셋 (amazon · hm). 반드시 지정 — 데이터셋별 anchor 로 창을 잡는다 (리뷰 #110).
    anchor 없으면 (= 서비스 구매 없음) 빈 결과.
    """
    excluded = set(exclude)
    over = 4 if per_variant else 1
    rows = _growth_rows(db, source, window_days, (k + len(excluded)) * over)
    scored = [(i, g) for i, g in rows if i not in excluded]
    if per_variant and scored:
        keys = {r.id: variant_key(r.source, r.source_item_id) for r in
                db.execute(select(Item.id, Item.source, Item.source_item_id)
                           .where(Item.id.in_([i for i, _ in scored])))}
        score_of = dict(scored)
        keep = first_per_variant([i for i, _ in scored], [keys.get(i, "") for i, _ in scored], k, per_variant)
        scored = [(i, score_of[i]) for i in keep]
    return scored[:k]


def trending_scored_multi(db: Session, k: int, window_days: int = 7,
                          exclude: tuple[int, ...] = (), per_variant: int | None = 1) -> list[tuple[int, float]]:
    """카탈로그 모든 데이터셋에서 트렌딩을 뽑고 라운드 로빈으로 섞는다. 각 데이터셋 결과는 그 데이터셋의
    dataset_end 기준으로 공정 — 적재 시점이 달라도 공정 비교. 반환 순서는 데이터셋별 1위 → 2위 → ... 라운드 로빈.
    """
    sources = catalog_sources(db)
    per_src = {src: trending_scored(db, k, src, window_days, exclude, per_variant) for src in sources}
    # 라운드 로빈 섞기 — 데이터셋별 1위 → 2위 → ... (한 데이터셋이 빠지면 다른 데이터셋이 자연스럽게 채움).
    out: list[tuple[int, float]] = []
    seen: set[int] = set()
    for i in range(k):
        for src in sources:
            if i < len(per_src[src]):
                item_id, growth = per_src[src][i]
                if item_id not in seen:
                    out.append((item_id, growth))
                    seen.add(item_id)
                    if len(out) >= k:
                        return out
    return out
