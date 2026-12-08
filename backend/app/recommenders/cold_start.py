"""신규 사용자 추천 — 인기 + 트렌딩 믹스 (팀 요구사항, hywooga).

언제 쓰이나
    사용자의 비 setup 이벤트(구매 · 장바구니 · 클릭) 가 `min_history_events` (기본 5) 미만이면
    routers/recommend.py 가 등록 모델 대신 이 추천기를 쓴다. 응답 `applied_rule` 에
    "cold_start_popular_plus_trending" 으로 표시된다.

왜 두 가지를 섞나
    - **인기 상품** 은 안전한 기본 (전체 사용자 CTR 이 평균 이상 보장).
    - **트렌딩 상품** 은 '지금 뜨는' 상품 — 계절 변화 · 바이럴 · 신규 런칭. 신규 사용자는 이력이 없어
      개인화할 수 없으므로 "현재 흐름" 반영이 중요.

믹스 방식
    상위 k 자리를 `trending_share` (기본 0.3 = 30%) 만큼 트렌딩, 나머지는 인기. 중복 상품은 인기
    쪽 우선 (더 안정적). 트렌딩 후보가 부족하면 인기로 채운다.

파라미터 (model_versions.params 또는 ColdStart(params=...))
    min_history_events : 몇 개 미만이면 신규로 판정 (기본 5). 라우터가 이 값으로 분기.
    trending_share     : 0 ~ 1, k 중 트렌딩 비율 (기본 0.3).
    window_days        : 트렌딩 윈도우 (기본 7, services/trending.py).

점수 의미
    인기 상품의 score = 이벤트 가중치 합계. 트렌딩 상품의 score = growth (최근 7일 − 직전 7일).
    두 값은 단위가 다르지만 응답에서는 position 기반 rank 로 표시되므로 비교 가능.
"""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import Event
from .base import Recommender, register
from .popularity import _popular_scored

DEFAULTS = {"min_history_events": 5, "trending_share": 0.3, "window_days": 7}


def user_history_count(db: Session, user_id: int) -> int:
    """비 setup 비 노출 이벤트 수. is_setup 과 추천 노출 view(request_id 있음) 는 제외."""
    return int(db.scalar(select(func.count(Event.id)).where(
        Event.user_id == user_id, Event.is_setup == False,                  # noqa: E712
        # 추천 노출 view 가 아닌 '진짜' 이벤트. request_id 없는 view/click/add_to_cart/purchase
        (Event.request_id.is_(None)) | (Event.type != "view"),
    )) or 0)


@register
class ColdStart(Recommender):
    """인기 상품 + 트렌딩 상품 섞기. 신규 사용자용."""
    name = "cold_start"
    scored_native = True                                                     # 이벤트 가중치 합/성장 모두 '실제 점수'
    score_basis = "popular_plus_trending"

    def recommend(self, db, user_id, k):
        return [i for i, _ in self.recommend_scored(db, user_id, k)]

    def recommend_scored(self, db, user_id, k):
        from ..services.trending import trending_scored
        p = {**DEFAULTS, **self.params}
        share = max(0.0, min(1.0, float(p["trending_share"])))
        n_trend = int(round(k * share))
        n_pop = k - n_trend
        pop = _popular_scored(db, n_pop)
        pop_ids = {i for i, _ in pop}
        # 인기와 겹치지 않는 트렌딩 상품만 — 신규 사용자에게 두 리스트 섞으면 다양성 확보.
        trend = trending_scored(db, n_trend, window_days=int(p["window_days"]), exclude=tuple(pop_ids))
        # 부족한 자리는 인기로 채운다 (트렌딩 후보가 부족할 수 있다).
        if len(trend) < n_trend:
            extra = _popular_scored(db, n_trend - len(trend), exclude=tuple(pop_ids | {i for i, _ in trend}))
            trend = trend + extra
        # 섞기: 인기 Top-pop_ids 를 앞에, 트렌딩을 중간에 끼워 넣는다 (인기 → 트렌딩 → 인기 교차).
        # 간단히 인기 먼저 pop 전부, 그 뒤 트렌딩 — 신규 사용자에겐 "인기 상품을 먼저, 그 뒤 '뜨고 있는 것'".
        return (pop + trend)[:k]
