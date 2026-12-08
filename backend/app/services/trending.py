"""트렌딩 상품 — 최근 판매가 직전 기간보다 늘어난 상품 (팀 요구사항: 신규 사용자 규칙).

정의
    상품마다 **최근 7일 이벤트 가중치 합계** vs **직전 7일 가중치 합계** 를 비교.
    growth(i) = recent_7d(i) − prior_7d(i)
    트렌딩 상품 = growth > 0 인 상품, growth 내림차순 정렬.

왜 "증가" 인가
    단순 최근 7일 누적 인기는 "인기 상품" 과 겹친다 (Popularity 가 이미 최근 창 사용). 신규
    사용자에게 인기 + 트렌딩 을 함께 보일 때 두 리스트가 겹치지 않으려면 **상대적 변화** 가
    필요하다. 트렌딩은 "지금 뜨고 있는 상품" (예: 계절 전환 · 신규 브랜드 런칭), 인기는 "지난
    7일 많이 팔린 상품" — 정보가 보완적.

집계 범위
    popularity.py 와 같은 범위: `event_scope.service_users()` (시뮬레이터 고객 제외) ·
    `not_impression()` (추천 노출 view 제외, request_id 없는 '진짜' 이벤트만) · `is_setup=False`
    (초기 이력 적재 제외). 가중치는 popularity.WEIGHTS 재사용.

구현
    두 윈도우를 CASE 로 한 번에 계산 → GROUP BY item_id → ORDER BY growth DESC.
    기준 시각 anchor: 전역 최신 이벤트 시각 (데이터셋 혼합 서비스 — 상품 단위). 데이터셋별로
    다른 시각을 쓰면 트렌딩 비교가 데이터셋 간 불공평해진다.
"""
from __future__ import annotations

from datetime import timedelta

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from ..models import Event, Item
from ..recommenders.popularity import WEIGHTS
from ..services.event_scope import not_impression, service_users
from ..services.variants import first_per_variant, variant_key

__all__ = ["trending_scored"]


def trending_scored(db: Session, k: int, window_days: int = 7,
                    exclude: tuple[int, ...] = (), per_variant: int | None = 1) -> list[tuple[int, float]]:
    """(id, growth) 쌍, growth = 최근 window_days 가중치 합 − 직전 window_days 합. growth 큰 순.

    growth > 0 인 상품만 돌려준다 (하락 상품은 트렌딩 아님). 결과가 k 보다 적으면 그대로 반환.
    exclude · per_variant 는 popularity 와 같은 의미 (이미 추천된 상품 제외, 같은 옷 N개까지).
    """
    # 기준 시각: 서비스 이벤트의 최신 created_at. 없으면 DB 의 현재 시각 (테스트 환경).
    anchor = db.scalar(service_users(
        select(func.max(Event.created_at))
        .where(Event.is_setup == False, not_impression())               # noqa: E712
    ))
    if anchor is None:
        return []
    recent_from = anchor - timedelta(days=window_days)
    prior_from = anchor - timedelta(days=2 * window_days)
    # 두 윈도우 각각의 가중치 합. recent: [recent_from, anchor]. prior: [prior_from, recent_from).
    w_recent = case(*[(Event.type == t, v) for t, v in WEIGHTS.items()], else_=0.0)
    w_prior = case(*[(Event.type == t, v) for t, v in WEIGHTS.items()], else_=0.0)
    recent_sum = func.sum(case((Event.created_at >= recent_from, w_recent), else_=0.0)).label("recent")
    prior_sum = func.sum(case(
        ((Event.created_at >= prior_from) & (Event.created_at < recent_from), w_prior), else_=0.0
    )).label("prior")
    growth = (recent_sum - prior_sum).label("growth")

    q = service_users(select(Event.item_id, recent_sum, prior_sum, growth)
                      .where(Event.item_id.is_not(None), Event.is_setup == False,         # noqa: E712
                             not_impression(),
                             Event.created_at >= prior_from)
                      .group_by(Event.item_id)
                      .having(recent_sum > prior_sum)                   # growth > 0 만
                      .order_by(growth.desc(), Event.item_id))
    excluded = set(exclude)
    over = 4 if per_variant else 1
    rows = db.execute(q.limit((k + len(excluded)) * over)).all()
    scored = [(int(r.item_id), float(r.growth)) for r in rows if r.item_id not in excluded]
    if per_variant and scored:
        keys = {r.id: variant_key(r.source, r.source_item_id) for r in
                db.execute(select(Item.id, Item.source, Item.source_item_id)
                           .where(Item.id.in_([i for i, _ in scored])))}
        score_of = dict(scored)
        keep = first_per_variant([i for i, _ in scored], [keys.get(i, "") for i, _ in scored], k, per_variant)
        scored = [(i, score_of[i]) for i in keep]
    return scored[:k]
