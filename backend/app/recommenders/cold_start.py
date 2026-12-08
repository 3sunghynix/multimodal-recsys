"""신규 사용자 추천 — 인기 + 트렌딩 믹스 (팀 요구사항, hywooga).

언제 쓰이나
    사용자의 **UME 입력 범위와 같은** 이력 (purchase · add_to_cart · click, is_setup 포함) 이
    MIN_HISTORY_EVENTS (기본 5) 미만이면 routers/recommend.py 가 등록 모델 대신 이 추천기를 쓴다.
    응답 `applied_rule` 에 "cold_start_popular_plus_trending" 으로 표시된다.

왜 UME 입력과 같은 범위인가 (리뷰 #110 피드백)
    is_setup 구매(가상 고객 초기 이력 주입) 를 빼면 서버 A/B 가상 고객의 81% 가 이력 4건 미만이 되어
    A · B 두 그룹이 같은 cold_start 추천을 받습니다. UME 는 고객 벡터에 setup 이력을 쓰므로 판정은
    UME 입력과 같은 HISTORY_TYPES · setup 포함으로 세야 일관됩니다. search · view · rating 은 UME
    입력이 아니므로 세지 않습니다.

왜 두 가지를 섞나
    - **인기 상품** 은 안전한 기본 (전체 사용자 CTR 이 평균 이상 보장).
    - **트렌딩 상품** 은 '지금 뜨는' 상품 — 계절 변화 · 바이럴 · 신규 런칭. 신규 사용자는 이력이 없어
      개인화할 수 없으므로 "현재 흐름" 반영이 중요.

믹스 방식
    상위 k 자리를 `trending_share` (기본 0.3 = 30%) 만큼 트렌딩, 나머지는 인기. 중복 상품은 인기
    쪽 우선. 트렌딩 후보가 부족하면 인기로 채운다.

파라미터
    MIN_HISTORY_EVENTS : 몇 개 미만이면 신규 판정 (기본 5, 라우터와 라이브러리가 **같은 상수** 참조).
    trending_share     : 0 ~ 1, k 중 트렌딩 비율 (기본 0.3).
    window_days        : 트렌딩 윈도우 (기본 7, services/trending.py).

점수 의미
    인기 상품 score = 이벤트 가중치 합계. 트렌딩 상품 score = growth (recent − prior).
    단위가 다르지만 응답에서는 position 기반 rank 로 표시되므로 비교 가능.
"""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import Event
from .base import Recommender, register
from .popularity import _popular_scored

# UME.ume.HISTORY_TYPES 와 같은 값 — 라우터 판정이 UME 입력과 일치해야 cold_start 교체가 공정.
# cross-module 순환 import 방지로 같은 튜플을 여기에도 둔다 (상수라 동기화 필요시 양쪽 수정).
HISTORY_TYPES = ("purchase", "add_to_cart", "click")
MIN_HISTORY_EVENTS = 5

DEFAULTS = {"trending_share": 0.3, "window_days": 7}


def user_history_count(db: Session, user_id: int) -> int:
    """UME 고객 벡터 입력과 **같은 범위** — HISTORY_TYPES(purchase·add_to_cart·click) · is_setup 포함.

    리뷰 #110: is_setup 을 빼면 가상 고객 대부분이 이력 5건 미만이 되어 A/B 실험이 무너진다.
    UME 는 is_setup 구매도 고객 벡터에 쓰므로 판정은 UME 입력과 일치해야 한다.
    """
    return int(db.scalar(select(func.count(Event.id)).where(
        Event.user_id == user_id,
        Event.type.in_(HISTORY_TYPES),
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
        from ..services.trending import trending_scored_multi
        p = {**DEFAULTS, **self.params}
        share = max(0.0, min(1.0, float(p["trending_share"])))
        n_trend = int(round(k * share))
        n_pop = k - n_trend
        pop = _popular_scored(db, n_pop)
        pop_ids = {i for i, _ in pop}
        # 데이터셋별 anchor 로 trending — 적재 시점 다른 데이터셋도 공정 (리뷰 #110).
        trend = trending_scored_multi(db, n_trend, window_days=int(p["window_days"]),
                                      exclude=tuple(pop_ids))
        # 부족한 자리는 인기로 채운다 (트렌딩 후보가 부족할 수 있다).
        if len(trend) < n_trend:
            extra = _popular_scored(db, n_trend - len(trend), exclude=tuple(pop_ids | {i for i, _ in trend}))
            trend = trend + extra
        # 섞기: 인기 먼저 → 그 뒤 트렌딩 (신규 사용자에게 "안전한 인기 먼저, 그 뒤 '뜨고 있는 것'").
        return (pop + trend)[:k]
