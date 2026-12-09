"""UME 서빙 (numpy만, torch 불필요). 학습: recsys/ume.py, 결과 · 설정 근거: docs/project/오프라인결과.md

요청 1건
  1. 고객 최근 행동(purchase · add_to_cart · click) 중 데이터셋마다 최근 max_hist개
  2. 그 상품들의 콘텐츠 임베딩(DB, 검색 색인과 공유) 평균 → 고객 타워 MLP → 고객 벡터 (텍스트 · 이미지 각각)
     recency_decay가 있는 데이터셋은 최근 순위 i(가장 최근 = 0)에 λ^i 가중 평균 (H&M 0.9, Amazon은 단순 평균)
  3. 그 데이터셋 전체 상품 벡터(상품 타워 MLP, 메모리 캐시)와 내적 → 고객별 z(텍스트) + z(이미지)
  4. + γ · 인기 점수(데이터셋별 구매 수 log1p 표준화, 최근 N일) + β · [상품 브랜드 = 고객 최다 브랜드]
     exclude_purchased가 켜진 데이터셋은 고객이 이미 산 상품을 후보에서 뺀다 (Amazon만, H&M은 재구매가 많아 남긴다)
  5. 데이터셋이 여럿이면 데이터셋 안 순위 백분위로 합침 (검색과 같은 per_source_rank)
  5-1. ranker가 있는 데이터셋(H&M)은 규칙 점수 상위 300개를 학습형 랭커(GBDT) 확률 순으로 다시 매긴다 (services/ranker.py, B1)
  6. 재정렬: 점수 상위 k × pool 후보에서 같은 소분류가 몰리지 않게 고른다 (services/rerank.py).
     빈 자리는 개인화 점수(인기 · 브랜드 보정 전) 순으로 채운다 — 인기 상품이 고객마다 겹치지 않게
  이력이 없거나 모델이 없는 데이터셋뿐이면 인기 모델로 대체.

세션 반영: 현재 세션(30분 안) 클릭이 있으면 고객 타워 입력 = (1 − w) · 이력 평균 + w · 세션 클릭 평균 (w = session_weight).
  이력은 장기 취향, 세션은 지금 보고 있는 것. 이력이 없어도 세션 클릭이 있으면 그것만으로 개인화한다.
단계별 시간(self.timings): candidate = 타워 점수 계산, ranking = 인기 · 브랜드 · 데이터셋 결합, reranking = 재정렬.

Stage-1 FAISS 후보 (명세 4-3, candidate_index = hnsw · ivfpq · flat, 기본 settings.candidate_index):
  상품 타워 벡터(오프라인 계산, 메모리 캐시)로 데이터셋별 FAISS 색인을 만들어 두고(services/ann.py, 백그라운드 생성),
  3 · 4의 규칙 점수 z(텍스트) + z(이미지) + γ · 인기 상위 candidate_n(기본 400)개만 색인에서 뽑는다.
  z는 데이터셋 전체 평균 · 공분산으로 정확히 계산하고(전체 내적과 같은 값), 브랜드 가산 · 산 상품 제외 · 랭커 · 재정렬은
  그 후보 안에서 정확 방식과 똑같이 한다. 데이터셋 백분위(5)는 전체 상품 수 기준. 색인이 아직 없거나 상품이
  ann.MIN_TRAIN개 미만이면 전체 점수(정확 방식). 응답의 candidate_index 로 어느 쪽이었는지 나온다.

model_versions.params 예 (드라이브 results/ume/{source}_test_pca = train + valid로 학습한 가중치):
  {"artifact_dirs": {"hm": "/data/models/ume/hm_test_pca", "amazon": "/data/models/ume/amazon_test_pca"},
   "gamma": 1.0, "beta": {"amazon": 2.0}, "pop_recent_days": {"hm": 7}, "max_hist": 50,
   "session_weight": 0.3, "rerank": {"max_category_share": 0.3}, "exclude_purchased": {"amazon": true}}
  rerank: null 이면 재정렬 끔. exclude_purchased: 근거는 docs/project/추천모델설계.md "재구매 정책" (11-23, 다음작업 C3)
  recency_decay: {"hm": 0.9} — 근거는 같은 문서 "최근성 반영" (11-23, 다음작업 C4). 없거나 1이면 단순 평균
"""
import logging
import math
import threading
import time
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Event, Item
from ..services import ann
from ..services.catalog_index import CatalogIndex, catalog_signature, get_index
from ..services.event_scope import dataset_end, service_users
from ..services.ranker import CANDIDATES, candidate_features, log_price, predict, ranker_problem
from ..services.rerank import DEFAULT as RERANK_DEFAULT
from ..services.rerank import diversify
from ..services.search_core import rank_percentile
from ..services.session import session_click_ids
from .base import Recommender, register
from .popularity import _popular_scored

log = logging.getLogger(__name__)

HISTORY_TYPES = ("purchase", "add_to_cart", "click")
DEFAULTS = {"gamma": 1.0, "beta": {"amazon": 2.0}, "pop_recent_days": {"hm": 7}, "max_hist": 50,
            "session_weight": 0.3, "rerank": {}, "exclude_purchased": {"amazon": True}, "recency_decay": {"hm": 0.9}}


def _hist_mean(mat: np.ndarray, hist: np.ndarray, decay: float = 1.0) -> np.ndarray:
    """이력 평균. hist는 최근 순(가장 최근이 0번). decay < 1이면 λ^순위 가중 평균 (C4 최근성 반영).
    decay는 (0, 1]: 1이면 단순 평균, 0에 가까울수록 가장 최근 이력만. 범위 밖(0 이하 · 1 초과 · nan)은 설정 오류로 막는다."""
    if not 0.0 < decay <= 1.0:                                  # nan도 여기서 걸린다
        raise ValueError(f"recency_decay는 0 초과 1 이하여야 합니다: {decay}")
    if decay == 1.0 or len(hist) < 2:
        return mat[hist].mean(0)
    wts = np.power(float(decay), np.arange(len(hist)), dtype=np.float32)
    return (wts[:, None] * mat[hist]).sum(0) / wts.sum()


def _user_input(mat: np.ndarray, hist: np.ndarray, sess: np.ndarray, w: float, decay: float = 1.0) -> np.ndarray:
    """고객 타워 입력: 이력 평균과 세션 클릭 평균을 w로 섞는다. 한쪽만 있으면 그쪽 평균.
    이력은 decay로 최근 가중하고, 세션 클릭은 단순 평균이다 (30분 창이라 안에서 감쇠해도 차이가 작다)."""
    if len(hist) and len(sess) and w > 0:
        return (1 - w) * _hist_mean(mat, hist, decay) + w * mat[sess].mean(0)
    return _hist_mean(mat, hist, decay) if len(hist) else mat[sess].mean(0)


@lru_cache(maxsize=16)
def load_tower(path: str) -> dict:
    """weights.npz: user.0.weight · user.0.bias · user.3.weight · user.3.bias, item.* 같은 구성 (recsys.ume.save_tower)."""
    return dict(np.load(Path(path) / "weights.npz"))


REQUIRED_KEYS = [f"{side}.{i}.{kind}" for side in ("user", "item") for i in (0, 3) for kind in ("weight", "bias")]


def tower_problem(art: str, dim: int | None = None) -> str | None:
    """가중치 폴더 검사. 문제가 없으면 None, 있으면 이유 문자열 (서빙은 그 데이터셋을 빼고 인기로 대체, 등록은 제외 · 활성화 거절).

    텍스트 · 이미지 각각: weights.npz 존재 · 읽기 가능 · 필수 키, 고객 · 상품 타워마다 층 모양
    (0층 (H, D) · bias (H,), 3층 (E, H) · bias (E,)), 두 타워의 입력 D가 같고 상품 임베딩 차원 dim과 같으며 출력 E가 같은지.
    """
    for m in ("text", "image"):
        f = Path(art) / m / "weights.npz"
        if not f.exists():
            return f"{f} 없음"
        try:
            w = load_tower(f"{art}/{m}")
        except Exception as e:                                    # 손상된 npz 등
            return f"{f} 읽기 실패: {type(e).__name__}"
        missing = [k for k in REQUIRED_KEYS if k not in w]
        if missing:
            return f"{f} 키 없음: {missing}"
        shapes = {}
        for side in ("user", "item"):
            w0, b0, w3, b3 = (np.shape(w[f"{side}.{i}.{k}"]) for i, k in ((0, "weight"), (0, "bias"), (3, "weight"), (3, "bias")))
            if len(w0) != 2 or len(w3) != 2 or b0 != (w0[0],) or w3[1] != w0[0] or b3 != (w3[0],):
                return f"{f} {side} 타워 층 모양 불일치: 0층 {w0} · {b0}, 3층 {w3} · {b3}"
            shapes[side] = (w0[1], w3[0])                         # (입력 D, 출력 E)
        if shapes["user"] != shapes["item"]:
            return f"{f} 고객 · 상품 타워 차원 불일치: 고객 {shapes['user']} · 상품 {shapes['item']} (입력, 출력)"
        if dim is not None and shapes["user"][0] != dim:
            return f"{f} 입력 차원 {shapes['user'][0]} ≠ 상품 임베딩 {dim}"
    return None


def mlp(w: dict, side: str, x: np.ndarray) -> np.ndarray:
    """Linear → ReLU → (Dropout: 추론 때 없음) → Linear → L2. x: (d,) 또는 (n, d)."""
    h = np.maximum(x @ w[f"{side}.0.weight"].T + w[f"{side}.0.bias"], 0)
    v = h @ w[f"{side}.3.weight"].T + w[f"{side}.3.bias"]
    return (v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def _rows_of(ix: CatalogIndex, item_ids: np.ndarray) -> np.ndarray:
    """상품 id → 색인 행 번호 (순서 유지). 색인에 없는 상품은 뺀다."""
    if len(ix) == 0 or len(item_ids) == 0:
        return np.zeros(0, np.int64)
    pos = np.searchsorted(ix.ids, item_ids)
    ok = pos < len(ix.ids)
    ok[ok] = ix.ids[pos[ok]] == item_ids[ok]
    return pos[ok]


def _z(s: np.ndarray) -> np.ndarray:
    return (s - s.mean()) / (s.std() + 1e-6)


_item_cache: dict = {}
_pop_cache: dict = {}


def _item_vectors(ix: CatalogIndex, sel: np.ndarray, art: str):
    """데이터셋 상품 벡터 (텍스트, 이미지). 색인이 바뀌거나(상품 추가) 모델이 바뀌면 다시 계산."""
    key = (id(ix), art)
    if key not in _item_cache:
        if len(_item_cache) > 8:
            _item_cache.clear()
        _item_cache[key] = (mlp(load_tower(f"{art}/text"), "item", ix.text[sel]),
                            mlp(load_tower(f"{art}/image"), "item", ix.image[sel]))
    return _item_cache[key]


CANDIDATE_N = 400                          # Stage-1 FAISS 후보 수 (명세 300개 이상 + 산 상품 제외 여유)
_cand_cache: dict = {}
_cand_building: set = set()
_cand_lock = threading.Lock()


def candidate_index(ix: CatalogIndex, art: str, source: str, kind: str | None, v_text: np.ndarray, v_image: np.ndarray,
                    pop_z: np.ndarray, pop_days, wait: bool = False):
    """데이터셋 상품 타워 벡터의 FAISS 색인 (ann.AnnIndex, 인기 열 포함). 없으면 백그라운드로 만들고 None (호출부는 정확 방식).
    faiss 없음 · kind 가 exact · 상품 수 < ann.MIN_TRAIN 이면 항상 None. 카탈로그 · 모델 · 인기 기간이 바뀌면 다시 만든다."""
    if kind not in ann.KINDS or not ann.available() or len(v_text) < ann.MIN_TRAIN:
        return None
    key = (id(ix), art, source, kind, pop_days)
    with _cand_lock:
        if key in _cand_cache:
            return _cand_cache[key]
        if key in _cand_building:
            return None
        _cand_building.add(key)

    def build():
        try:
            a = ann.AnnIndex(np.full(len(v_text), source, object), v_text, v_image, kind=kind,
                             pop={source: np.asarray(pop_z, np.float32)})
            with _cand_lock:
                for old in [k for k in _cand_cache if k[1:] == key[1:] or len(_cand_cache) > 8]:
                    del _cand_cache[old]                            # 예전 카탈로그 색인 해제
                _cand_cache[key] = a
            log.info("Stage-1 FAISS 색인 생성 (%s, %s, 상품 %d)", source, kind, len(v_text))
        except Exception as e:                                      # 실패해도 요청은 정확 방식으로 계속
            log.warning("Stage-1 FAISS 색인 생성 실패 (%s, %s): %s", source, kind, e)
        finally:
            with _cand_lock:
                _cand_building.discard(key)

    if wait:
        build()
        return _cand_cache.get(key)
    threading.Thread(target=build, daemon=True).start()
    return None


def _z_global(v: np.ndarray, u: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """_z(전체 v @ u)와 같은 값을 후보 행 v 에만: (v·u − μ·u) / (√(uᵀΣu) + 1e-6), Σ = 데이터셋 전체 공분산(ddof 0)."""
    u64 = np.asarray(u, np.float64).ravel()
    return ((v @ u64) - float(mu @ u64)) / (math.sqrt(max(float(u64 @ cov @ u64), 0.0)) + 1e-6)


def _pct_full(s: np.ndarray, g: np.ndarray, n_full: dict) -> np.ndarray:
    """rank_percentile 과 같지만 분모 = 데이터셋 전체 상품 수 (FAISS 후보만 있는 데이터셋도 카탈로그 비율대로 섞이게)."""
    out = np.empty(len(s), np.float32)
    for src in np.unique(g):
        m = np.flatnonzero(g == src)
        r = (-s[m]).argsort(kind="stable").argsort()
        out[m] = 1.0 - r / n_full[src]
    return out


def _popularity_z(db: Session, source: str, item_ids: np.ndarray, days: int | None) -> np.ndarray:
    """데이터셋 상품별 인기 점수 (len(item_ids),). 학습 때와 같은 정의: 구매 수(최근 days일) log1p 표준화.
    is_setup=True (초기 이력 적재) 는 공통 통계에서 제외 — 캐시 갱신 판단 · 최근 구매 기준 시각 · 집계 모두.
    시뮬레이터 고객 구매도 제외 (services/event_scope.py) — 현재 시각 구매가 H&M 최근 7일 창을 차지하지 않게.

    캐시는 두 단계로 확인한다 (요청마다 실행되므로 가볍게):
    1) 가장 큰 id 이벤트 한 행(id · 고객 · 상품 · 시각)이 그대로면 바로 캐시 사용 — 기본 키 역순 한 행, 1ms 안팎.
       --reset 재적재로 id가 1부터 다시 매겨져도 그 행의 고객 · 상품 · 시각까지 보므로 잡힌다.
    2) 바뀌었으면 집계에 쓰이는 이벤트(이 데이터셋의 비 setup 구매)의 마지막 행만 다시 본다.
       그것도 그대로면 (초기 이력 · 조회 · 클릭만 추가) 집계를 다시 하지 않는다.
    상품 목록(개수 · 처음 · 끝 id)이나 카탈로그 지문이 바뀌어도 다시 계산한다."""
    non_setup = (Event.is_setup == False)                                               # noqa: E712
    raw = db.execute(select(Event.id, Event.user_id, Event.item_id, Event.created_at)
                     .order_by(Event.id.desc()).limit(1)).first()
    raw = tuple(raw) if raw is not None else None
    catalog = (len(item_ids), int(item_ids[0]) if len(item_ids) else None, int(item_ids[-1]) if len(item_ids) else None)
    scope = (str(db.bind.url), days, catalog_signature(db), catalog)
    cached = _pop_cache.get(source)
    if cached is not None and cached["scope"] == scope and cached["raw"] == raw:
        return cached["z"]
    purchases = service_users(select(Event.id, Event.user_id, Event.item_id, Event.created_at)
                              .join(Item, Item.id == Event.item_id)
                              .where(Event.type == "purchase", Item.source == source, non_setup))
    sig = db.execute(purchases.order_by(Event.id.desc()).limit(1)).first()
    sig = tuple(sig) if sig is not None else None
    if cached is not None and cached["scope"] == scope and cached["sig"] == sig:
        cached["raw"] = raw                                     # 집계와 무관한 이벤트만 늘었음
        return cached["z"]
    q = service_users(select(Event.item_id, func.count()).join(Item, Item.id == Event.item_id)
                      .where(Event.type == "purchase", Item.source == source, non_setup))
    latest = dataset_end(db, source)                               # 적재 이력의 마지막 구매 (실시간 구매가 창을 옮기지 않게)
    if latest is not None:
        q = q.where(Event.created_at <= latest)
        if days is not None:
            q = q.where(Event.created_at >= latest - timedelta(days=days))
    counts = dict(db.execute(q.group_by(Event.item_id)).all())
    c = np.log1p(np.array([counts.get(int(i), 0) for i in item_ids], np.float32))
    _pop_cache[source] = {"scope": scope, "raw": raw, "sig": sig, "z": (c - c.mean()) / (c.std() + 1e-6), "latest": latest}
    return _pop_cache[source]["z"]


_price_cache: dict = {}


def _log_prices(db: Session, source: str, item_ids: np.ndarray) -> np.ndarray:
    """데이터셋 상품 log(1 + 가격) (랭커 특성 price_gap). 카탈로그가 바뀌면 다시 읽는다."""
    key = (str(db.bind.url), catalog_signature(db), len(item_ids), int(item_ids[0]) if len(item_ids) else None)
    if _price_cache.get(source, {}).get("key") != key:
        price = dict(db.execute(select(Item.id, Item.price).where(Item.source == source)).all())
        _price_cache[source] = {"key": key, "lp": log_price([price.get(int(i)) for i in item_ids])}
    return _price_cache[source]["lp"]


@register
class UME(Recommender):
    """점수 (`recommend_scored`, 응답 score_kind="model"):
    - 데이터셋 하나: z(텍스트) + z(이미지) + γ · 인기 점수 + β · [선호 브랜드] — 고객별 표준화 점수 단위
    - 데이터셋 여럿: 데이터셋 안 순위 백분위 (0 ~ 1, 1 = 그 데이터셋 1위)
    - 신규 고객 · 모델 없는 데이터셋뿐: 인기 모델 점수(이벤트 가중치 합)
    """
    name = "ume"
    scored_native = True

    def recommend(self, db: Session, user_id: int, k: int) -> list[int]:
        return [i for i, _ in self.recommend_scored(db, user_id, k)]

    def _rerank_with_ranker(self, db, user_id, source, rk, s, kept, sel0, st, si, pz, ix, hist_len) -> np.ndarray:
        """규칙 점수 s 상위 CANDIDATES개를 랭커 확률(0 ~ 1) 순으로. 나머지는 원래 순서대로 그 아래 (음수로 내림).
        특성은 평가 · 학습과 같은 candidate_features (제외 전 데이터셋 순번 sel0 기준, 산 상품 통계도 제외와 무관)."""
        n_c = min(CANDIDATES, len(s))
        cand = np.argpartition(-s, n_c - 1)[:n_c]
        cand = cand[np.argsort(-s[cand], kind="stable")]
        cand0 = kept[cand] if kept is not None else cand
        rows = db.execute(select(Event.item_id, Event.created_at).join(Item, Item.id == Event.item_id)
                          .where(Event.user_id == user_id, Event.type == "purchase", Item.source == source)).all()
        ids0 = ix.ids[sel0]
        got = np.array([r[0] for r in rows], np.int64)
        pos = np.searchsorted(ids0, got)
        ok = (pos < len(ids0)) & (ids0[np.minimum(pos, len(ids0) - 1)] == got) if len(got) else np.zeros(0, bool)
        bought, bought_ts = pos[ok], np.array([r[1] for r in rows], "datetime64[ns]")[ok]
        t_ref = _pop_cache.get(source, {}).get("latest")           # 그 데이터셋 서비스 구매의 마지막 시각 (학습과 같은 기준)
        if t_ref is None:
            t_ref = bought_ts.max() if len(bought_ts) else np.datetime64("now")
        empty = np.full(len(sel0), "", object)
        feats = candidate_features(cand0, st, si, pz, ix.brands[sel0],
                                   ix.cats[sel0] if ix.cats is not None else empty,
                                   ix.variants[sel0] if ix.variants is not None else empty,
                                   _log_prices(db, source, ids0), bought, bought_ts, t_ref, hist_len)
        try:
            prob = predict(rk, feats)
        except Exception as e:                                      # 파일이 깨졌거나 사라짐 → 그 데이터셋은 규칙 점수 (요청은 성공)
            log.warning("랭커 예측 실패 (%s, %s): %s — 규칙 점수로 대체", source, rk, e)
            return s
        out = s - (s.max() + 10.0)
        out[cand] = prob
        self.ranker_sources.append(source)
        return out

    def recommend_scored(self, db: Session, user_id: int, k: int) -> list[tuple[int, float]]:
        p = {**DEFAULTS, **self.params}
        dirs: dict = p.get("artifact_dirs", {})
        max_hist = int(p["max_hist"])
        w = float(p["session_weight"] or 0.0)
        ix = get_index(db)
        dim = ix.text.shape[1] if len(ix) else None
        t_cand = t_rank = 0.0
        kind = p.get("candidate_index", settings.candidate_index)
        n_cand = int(p.get("candidate_n") or CANDIDATE_N)
        n_full: dict = {}

        self.ranker_sources = []
        self.candidate_index_used = "exact"
        # C6: 1~2점 준 상품은 명시적 '싫어함' 신호 → 고객 벡터 입력(이력 + 세션) 과 **추천 후보 모두에서** 제외
        # (화면 안내 "1~2점은 다음 추천에서 뺍니다", PR #97 리뷰). 데이터셋 불문, 쿼리는 요청당 1회.
        # 인기 집계 · 재학습 · A/B 에는 영향 없음 — 평점은 개인화만 바꾼다.
        # **최신 평점 기준** (2차 리뷰): 같은 상품을 2 → 5 로 다시 평가하면 포함된다. ROW_NUMBER 윈도우 함수로
        # (user, item) 별 가장 최근 rating 만 보고 ≤ 2 인 상품 집합을 뽑는다 (Postgres · SQLite 공통 동작).
        _rn = func.row_number().over(partition_by=Event.item_id,
                                     order_by=[Event.created_at.desc(), Event.id.desc()]).label("rn")
        _latest = select(Event.item_id.label("item_id"), Event.rating.label("rating"), _rn).where(
            Event.user_id == user_id, Event.type == "rating", Event.item_id.is_not(None)).subquery()
        low_rated_ids = set(db.scalars(select(_latest.c.item_id).where(
            _latest.c.rn == 1, _latest.c.rating <= 2)).all())
        # 세션 클릭에서도 저평점 상품 제외 (리뷰 반영 — 안내 "다음 추천에서 뺍니다" 와 일치시키기 위해)
        sess_raw = session_click_ids(db, user_id, session_id=self.session_id) if w > 0 else []
        sess_raw = [i for i in sess_raw if i not in low_rated_ids]
        sess_all = _rows_of(ix, np.asarray(sess_raw, np.int64))
        self.session_clicks_used = len(sess_all)
        scores, personal, groups, ids, cats, brands, variants = [], [], [], [], [], [], []
        for source, art in dirs.items():
            if tower_problem(art, dim):                             # 가중치가 없거나 불완전 → 이 데이터셋은 인기로 대체
                continue
            recent_q = select(Event.item_id).join(Item, Item.id == Event.item_id).where(
                Event.user_id == user_id, Event.type.in_(HISTORY_TYPES), Item.source == source)
            if low_rated_ids:
                recent_q = recent_q.where(Event.item_id.notin_(low_rated_ids))
            recent = db.scalars(recent_q.order_by(Event.created_at.desc(), Event.id.desc()).limit(max_hist)).all()
            hist = _rows_of(ix, np.asarray(recent, np.int64))       # 임베딩 없는 상품은 빠짐
            sess = sess_all[ix.sources[sess_all] == source]
            if len(hist) == 0 and len(sess) == 0:
                continue
            t = time.perf_counter()
            sel = np.flatnonzero(ix.sources == source)
            v_text, v_image = _item_vectors(ix, sel, art)
            decay = float((p["recency_decay"] or {}).get(source, 1.0))
            u_text = mlp(load_tower(f"{art}/text"), "user", _user_input(ix.text, hist, sess, w, decay))
            u_image = mlp(load_tower(f"{art}/image"), "user", _user_input(ix.image, hist, sess, w, decay))
            gamma = float(p["gamma"])
            rk = (p.get("ranker") or {}).get(source)
            rk = rk if rk and not ranker_problem(rk) else None     # 랭커 파일이 없거나 이상하면 규칙 점수 그대로
            days = (p["pop_recent_days"] or {}).get(source)
            a = None
            if kind not in (None, "", "exact"):
                pz = _popularity_z(db, source, ix.ids[sel], days)
                a = candidate_index(ix, art, source, kind, v_text, v_image, pz, days)
            n_full[source] = len(sel)
            sel0, kept = sel, None                                  # 제외 전 데이터셋 전체 (랭커 특성은 이 순번으로)
            if a is not None and n_cand < len(sel):                 # Stage-1: FAISS 후보만 (나머지 단계는 이 안에서 똑같이)
                rows, _ = a.candidates(source, u_text, u_image, gamma, n_cand)
                # 선호 브랜드 가산(β)은 색인에 없다 → 그 브랜드 상품은 후보에 항상 합친다. 그러면 최종 상위 k(산 상품 제외 포함,
                # 제외 수 < candidate_n − k)는 정확 방식과 같다: 가산 없는 상품이 상위에 들려면 규칙 점수부터 상위여야 한다.
                if (p["beta"] or {}).get(source, 0.0):
                    b = ix.brands[hist if len(hist) else sess]
                    b = b[b >= 0]
                    if len(b):
                        rows = np.union1d(rows, np.flatnonzero(ix.brands[sel] == np.bincount(b).argmax()))
                src_ix = a.sources[source]
                st_c = _z_global(v_text[rows], u_text, src_ix.mu["text"], src_ix.cov["text"])
                si_c = _z_global(v_image[rows], u_image, src_ix.mu["image"], src_ix.cov["image"])
                st, si = np.zeros(len(sel)), np.zeros(len(sel))     # 랭커 특성용 전체 길이 (후보 자리만 쓰인다)
                st[rows], si[rows] = st_c, si_c
                s = st_c + si_c
                sel, kept = sel[rows], rows
                self.candidate_index_used = f"faiss-{kind}"
            else:
                st, si = _z(v_text @ u_text), _z(v_image @ u_image)
                s = st + si
            personal.append(s)                                      # 재정렬 빈 자리 채우기용 (인기 · 브랜드 보정 전)
            t_cand += time.perf_counter() - t
            t = time.perf_counter()
            if a is None:
                pz = _popularity_z(db, source, ix.ids[sel], days) if (gamma or rk) else None
            if gamma:
                s = s + gamma * (pz if kept is None else pz[kept])
            beta = (p["beta"] or {}).get(source, 0.0)
            if beta:
                b = ix.brands[hist if len(hist) else sess]
                b = b[b >= 0]
                if len(b):
                    top = np.bincount(b).argmax()
                    s = s + float(beta) * (ix.brands[sel] == top)
            pers = personal[-1]
            # 산 상품 (exclude_purchased, C3) 과 저평점 상품 (1~2점, C6) 둘 다 후보에서 뺀다 — 같은 keep 마스크로.
            drop_ids: set[int] = set(low_rated_ids)                 # 저평점은 데이터셋 불문 항상 뺌
            if (p["exclude_purchased"] or {}).get(source):
                drop_ids |= set(db.scalars(select(Event.item_id).join(Item, Item.id == Event.item_id).distinct()
                                           .where(Event.user_id == user_id, Event.type == "purchase",
                                                  Item.source == source)).all())
            if drop_ids:
                keep = ~np.isin(ix.ids[sel], np.fromiter(drop_ids, dtype=np.int64, count=len(drop_ids)))
                if not keep.any():                                  # 데이터셋 상품을 다 산/뺀 경우 (테스트용 작은 카탈로그)
                    personal.pop()
                    t_rank += time.perf_counter() - t
                    continue
                if not keep.all():
                    sel, s, pers = sel[keep], s[keep], pers[keep]
                    personal[-1] = pers
                    kept = np.flatnonzero(keep) if kept is None else kept[keep]
            if rk:
                n_rk = len(self.ranker_sources)
                s = self._rerank_with_ranker(db, user_id, source, rk, s, kept, sel0, st, si, pz, ix, len(hist))
                if len(self.ranker_sources) > n_rk:                 # 랭커가 순위를 정한 데이터셋은 재정렬 빈 자리도 랭커 순으로
                    personal[-1] = s                                # (개인화 점수로 채우면 랭커가 뒤로 보낸 상품이 다시 올라온다, #78 리뷰)
            t_rank += time.perf_counter() - t
            scores.append(s)
            groups.append(np.full(len(sel), source, object))
            ids.append(ix.ids[sel])
            cats.append(ix.cats[sel] if ix.cats is not None else np.full(len(sel), "", object))
            brands.append(ix.brands[sel])
            variants.append(ix.variants[sel] if ix.variants is not None else np.full(len(sel), "", object))
        if not scores:
            self.fallback_reason = "popular"                        # 응답 reason: 개인화가 아니라 인기
            self.score_basis = "event_weight_sum"
            # C6: 인기 대체 경로도 저평점 상품은 뺀다. 더 뽑고 필터 후 k 로 자름 — 저평점이 많으면 k 미달 가능 (허용).
            pop = _popular_scored(db, k + len(low_rated_ids) if low_rated_ids else k)
            if low_rated_ids:
                pop = [(iid, sc) for iid, sc in pop if iid not in low_rated_ids][:k]
            return pop
        t = time.perf_counter()
        s, g, all_ids = np.concatenate(scores), np.concatenate(groups), np.concatenate(ids)
        self.score_basis = "ranker_probability" if self.ranker_sources else "ume_zscore"
        subset = self.candidate_index_used != "exact"
        if len(scores) > 1:                                         # 여러 데이터셋: 카탈로그 비율대로 섞기
            s = _pct_full(s, g, n_full) if subset else rank_percentile(s[None, :], g)[0]
            self.score_basis = "rank_percentile"
        rr = p["rerank"]
        k = min(k, len(s))
        n_pool = k if rr is None else min(len(s), k * int({**RERANK_DEFAULT, **rr}["pool"]))
        top = np.argpartition(-s, n_pool - 1)[:n_pool]              # 상위 후보만 정렬 (상품 8.7만 기준 p95 약 4ms)
        top = top[np.argsort(-s[top], kind="stable")]
        t_rank += time.perf_counter() - t
        t = time.perf_counter()
        if rr is not None:                                          # 재정렬: 같은 소분류가 몰리지 않게 · 같은 옷은 한 번
            pers = np.concatenate(personal)
            if len(scores) > 1:
                pers = _pct_full(pers, g, n_full) if subset else rank_percentile(pers[None, :], g)[0]
            top = diversify(top, k, np.concatenate(cats), np.concatenate(brands), rr, fill_scores=pers,
                            variants=np.concatenate(variants))
        self.timings = {"candidate_ms": t_cand * 1000, "ranking_ms": t_rank * 1000,
                        "reranking_ms": (time.perf_counter() - t) * 1000}
        return [(int(i), round(float(v), 4)) for i, v in zip(all_ids[top], s[top])]
