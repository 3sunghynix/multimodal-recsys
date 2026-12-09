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

세션 반영 (데모 시나리오 4절: 신규 고객 → 클릭 → 추천 변화)
    이력이 5건 미만이어도 현재 세션 클릭이 있으면 (services/session.session_click_ids, 요청 session_id 우선)
    세션 관심 소분류 (session_interest — 응답 session_interest 와 같은 값) 의 인기 상품을 앞 `session_share`
    (기본 0.5) 자리에 둔다. 후보는 인기 집계 상위 CACHE_ROWS (popularity._ranked, 캐시 공유) 안에서 고르고,
    방금 클릭한 상품 자체는 목록 전체에서 뺀다. 그 소분류 상품이 모자라면 남은 자리는 원래 인기 + 트렌딩. 해당 상품의 reason 은
    `cold_start_session_interest` (item_reasons). UME 의 세션 반영 (고객 벡터 혼합) 과 달리 이력 벡터가 없으므로
    소분류 규칙으로 한다.

파라미터
    MIN_HISTORY_EVENTS : 몇 개 미만이면 신규 판정 (기본 5, 라우터와 라이브러리가 **같은 상수** 참조).
    trending_share     : 0 ~ 1, k 중 트렌딩 비율 (기본 0.3).
    window_days        : 트렌딩 윈도우 (기본 7, services/trending.py).
    session_share      : 0 ~ 1, 세션 클릭이 있을 때 k 중 세션 관심 소분류 비율 (기본 0.5, 0 이면 끔).

점수 의미
    인기 상품 score = 이벤트 가중치 합계. 트렌딩 상품 score = growth (recent − prior).
    단위가 다르지만 응답에서는 position 기반 rank 로 표시되므로 비교 가능.
"""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import Event, Item
from ..services.variants import first_per_variant, variant_key
from .base import Recommender, register
from .popularity import CACHE_ROWS, _popular_scored, _ranked

MIN_HISTORY_EVENTS = 5                                    # 라우터 분기 임계값 — 이 미만이면 cold_start 교체 후보
DEFAULTS = {"trending_share": 0.3, "window_days": 7, "session_share": 0.5}
SESSION_REASON = "cold_start_session_interest"


def user_history_count(db: Session, user_id: int) -> int:
    """UME 고객 벡터 입력과 **같은 범위** — ume.HISTORY_TYPES(purchase·add_to_cart·click) · is_setup 포함.

    리뷰 #110: is_setup 을 빼면 가상 고객 대부분이 이력 5건 미만이 되어 A/B 실험이 무너진다.
    UME 는 is_setup 구매도 고객 벡터에 쓰므로 판정은 UME 입력과 일치해야 한다.
    리뷰 #110 후속 (#124): 상수를 하나(ume.HISTORY_TYPES)로 두기 위해 함수 안에서 늦게 import — 순환 없음.
    """
    from .ume import HISTORY_TYPES
    return int(db.scalar(select(func.count(Event.id)).where(
        Event.user_id == user_id,
        Event.type.in_(HISTORY_TYPES),
    )) or 0)


def _leaf(category: str | None) -> str:
    return (category or "").split(">")[-1].strip()


def session_interest_scored(db: Session, leaf: str, n: int, exclude: set[int],
                            per_variant: int | None = 1) -> list[tuple[int, float]]:
    """소분류 leaf 의 인기 상품 n개 (id, 이벤트 가중치 합). 인기 집계 상위 CACHE_ROWS 안에서 고른다."""
    if n <= 0 or not leaf:
        return []
    pool = [(i, s) for i, s in _ranked(db, None, CACHE_ROWS) if i not in exclude]
    if not pool:
        return []
    meta = {r.id: r for r in db.execute(select(Item.id, Item.category, Item.source, Item.source_item_id)
                                        .where(Item.id.in_([i for i, _ in pool])))}
    hits = [(i, s) for i, s in pool if i in meta and _leaf(meta[i].category) == leaf]
    if per_variant and hits:
        score_of = dict(hits)
        keep = first_per_variant([i for i, _ in hits],
                                 [variant_key(meta[i].source, meta[i].source_item_id) for i, _ in hits], n, per_variant)
        hits = [(i, score_of[i]) for i in keep]
    return hits[:n]


@register
class ColdStart(Recommender):
    """인기 상품 + 트렌딩 상품 섞기. 신규 사용자용."""
    name = "cold_start"
    scored_native = True                                                     # 이벤트 가중치 합/성장 모두 '실제 점수'
    score_basis = "popular_plus_trending"

    def recommend(self, db, user_id, k):
        return [i for i, _ in self.recommend_scored(db, user_id, k)]

    def recommend_scored(self, db, user_id, k):
        from ..services.session import session_click_ids, session_interest
        from ..services.trending import trending_scored_multi
        p = {**DEFAULTS, **self.params}
        self.item_reasons = {}
        # 세션 반영: 현재 세션 클릭의 관심 소분류 인기 상품을 앞자리에 (모듈 docstring '세션 반영').
        sess: list[tuple[int, float]] = []
        clicks: list[int] = []
        sess_share = max(0.0, min(1.0, float(p["session_share"] or 0.0)))
        if sess_share > 0:
            clicks = session_click_ids(db, user_id, session_id=self.session_id)
            leaf = session_interest(db, clicks)
            if leaf:
                sess = session_interest_scored(db, leaf, int(round(k * sess_share)), set(clicks))
                self.item_reasons = {i: SESSION_REASON for i, _ in sess}
        sess_ids = {i for i, _ in sess} | set(clicks)                # 방금 클릭한 상품은 목록 어디에도 다시 넣지 않는다
        k_rest = k - len(sess)
        share = max(0.0, min(1.0, float(p["trending_share"])))
        n_trend = int(round(k_rest * share))
        n_pop = k_rest - n_trend
        pop = _popular_scored(db, n_pop, exclude=tuple(sess_ids)) if n_pop > 0 else []
        pop_ids = {i for i, _ in pop} | sess_ids
        # 데이터셋별 anchor 로 trending — 적재 시점 다른 데이터셋도 공정 (리뷰 #110).
        trend = trending_scored_multi(db, n_trend, window_days=int(p["window_days"]),
                                      exclude=tuple(pop_ids))
        # 부족한 자리는 인기로 채운다 (트렌딩 후보가 부족할 수 있다).
        if len(trend) < n_trend:
            extra = _popular_scored(db, n_trend - len(trend), exclude=tuple(pop_ids | {i for i, _ in trend}))
            trend = trend + extra
        # 섞기: (세션 관심 →) 인기 → 트렌딩 (신규 사용자에게 "안전한 인기 먼저, 그 뒤 '뜨고 있는 것'").
        return (sess + pop + trend)[:k]
