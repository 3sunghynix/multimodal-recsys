"""FAISS 근사 최근접 색인 — 검색(명세 4-2)과 Stage-1 후보 생성(명세 4-3, 300개 · 100ms 이내).

왜 그냥 상위 k 질의가 아닌가
  검색 · 추천 점수는 "데이터셋 안에서 표준화한 코사인"(search_core.combine per_source_z, UME 규칙 점수)이라
  질의마다 그 데이터셋 전체 점수의 평균 · 표준편차가 필요하다. 그런데 둘 다 질의 q의 함수로 미리 계산된다:
      평균  = q · μ_s            (μ_s: 데이터셋 s 상품 벡터 평균)
      분산  = qᵀ Σ_s q           (Σ_s: 데이터셋 s 상품 벡터 공분산, ddof 0 = numpy std와 같음)
  따라서 z 점수의 가중 합(+ γ · 인기 z)은 상품 벡터 [텍스트, 이미지, 인기]에 대한 **내적 하나 + 상수**다.
      Σ_m w_m (q_m · x_m − q_m · μ_m) / σ_m  =  a · x + c,   a_m = w_m q_m / σ_m
  데이터셋마다 [텍스트 | 이미지 | 인기] 를 이어 붙인 벡터로 내적(MIPS) 색인을 만들고, 질의마다 a를 만들어 찾으면
  전체 상품 점수를 계산하지 않고도 정확 방식(search_core.search)과 같은 순위를 근사한다 (flat이면 완전히 같다).

색인 종류 (KINDS)
  flat   정확 내적 (기준선, 검증용)
  hnsw   IndexHNSWFlat(M=32, efSearch=256), k × 4개를 찾아 앞 k개 — 기본
  ivfpq  IndexIVFPQ(nlist ≈ √n, nprobe = nlist/4, 8비트 PQ) + IndexRefineFlat(k×16 재채점) — 메모리 절약형
  상품이 적은 데이터셋(< MIN_TRAIN)은 학습형 색인 대신 flat.

검증: tests/test_ann.py (flat = 정확 방식과 같은 결과), recsys/ann_bench.py (실제 카탈로그 일치율 · 지연).
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

try:
    import faiss
except ImportError:                      # faiss-cpu 미설치 환경 → 호출부가 정확 방식으로 대체
    faiss = None

KINDS = ("flat", "hnsw", "ivfpq")
MIN_TRAIN = 5000
HNSW_K_FACTOR = 4                          # HNSW는 k × 4개를 찾아 앞 k개 (그래프 탐색이 내적에서 놓치는 이웃 보완)
EPS = 1e-6                                # search_core.standardize 와 같은 분모 보정
ITEM_MAT = {"text": "text", "text_image": "image", "image": "image"}   # 검색 모달리티 → 상품 행렬


def available() -> bool:
    return faiss is not None


def make_index(X: np.ndarray, kind: str = "hnsw", seed: int = 0):
    """X: (n, d) float32. 내적 기준 색인."""
    assert kind in KINDS, kind
    X = np.ascontiguousarray(X, np.float32)
    n, d = X.shape
    if kind == "flat" or n < MIN_TRAIN:
        idx = faiss.IndexFlatIP(d)
    elif kind == "hnsw":
        # HNSWFlat은 원래 벡터로 정확한 내적을 돌려주므로 재채점(IndexRefineFlat)은 벡터만 두 벌 저장한다 (+220MB).
        # 대신 _search에서 k × HNSW_K_FACTOR개를 찾아 앞 k개를 쓴다 (같은 효과).
        idx = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = 80
        idx.hnsw.efSearch = 256
    else:
        nlist = max(16, int(math.sqrt(n)))
        quant = faiss.IndexFlatIP(d)
        base = faiss.IndexIVFPQ(quant, d, nlist, d // 8, 8, faiss.METRIC_INNER_PRODUCT)
        base.cp.seed = seed
        base.nprobe = max(8, nlist // 4)     # 내적(MIPS)은 L2보다 군집 경계 밖 정답이 많아 넉넉히
        base.train(X)
        idx = faiss.IndexRefineFlat(base)
        idx.k_factor = 16
    idx.add(X)
    return idx


@dataclass
class _Source:
    rows: np.ndarray          # 이 데이터셋 상품의 CatalogIndex 행 번호
    mu: dict                  # {"text": (d,), "image": (d,)}
    cov: dict                 # {"text": (d, d), "image": (d, d)}  float64
    index: object             # FAISS 색인, 벡터 = [text | image | pop | 0 패딩]


class AnnIndex:
    """CatalogIndex(또는 같은 모양의 배열)로 데이터셋별 FAISS 색인을 만든다.

    pop: {source: (n_s,) 인기 z} — Stage-1(규칙 점수의 γ · 인기 항)용. 없으면 인기 열은 0 (검색용)."""

    def __init__(self, sources: np.ndarray, text: np.ndarray, image: np.ndarray, kind: str = "hnsw",
                 pop: dict | None = None):
        if faiss is None:
            raise RuntimeError("faiss-cpu 가 설치되어 있지 않습니다")
        self.kind, self.d = kind, text.shape[1]
        self.dim = -(-(2 * self.d + 2) // 8) * 8          # [텍스트 | 이미지 | 인기 | 길이 보정], PQ 부분공간(8차원)으로 나뉘게 패딩
        self.sources: dict[str, _Source] = {}
        srcs = np.asarray(sources)
        for s in sorted(set(srcs.tolist())):
            rows = np.flatnonzero(srcs == s)
            mats = {"text": np.asarray(text[rows], np.float32), "image": np.asarray(image[rows], np.float32)}
            X = np.zeros((len(rows), self.dim), np.float32)
            X[:, :self.d], X[:, self.d:2 * self.d] = mats["text"], mats["image"]
            if pop is not None and s in pop:
                X[:, 2 * self.d] = pop[s]
            # MIPS → 최근접 변환 (Bachrach et al., RecSys 2014): 모든 벡터 길이를 최대 길이로 맞추는 열을 더한다.
            # 질의 쪽 이 열은 0이라 내적은 그대로. 길이가 제각각이면(이미지 없는 상품, 인기 열) 그래프 · 군집 탐색이 크게 틀린다
            # (실측 HNSW 일치율 0.72 · Stage-1 재현율 0.22 → 아래 ann_bench).
            nrm2 = (X.astype(np.float64) ** 2).sum(1)
            X[:, 2 * self.d + 1] = np.sqrt(np.maximum(nrm2.max() - nrm2, 0.0))
            mu = {m: v.astype(np.float64).mean(0) for m, v in mats.items()}
            cov = {m: np.cov(v.astype(np.float64), rowvar=False, ddof=0) for m, v in mats.items()}
            self.sources[s] = _Source(rows, mu, cov, make_index(X, kind))

    # ---- 질의 벡터 ----
    def _vec(self, a_text, a_image, c_pop: float = 0.0) -> np.ndarray:
        v = np.zeros((1, self.dim), np.float32)
        v[0, :self.d], v[0, self.d:2 * self.d], v[0, 2 * self.d] = a_text, a_image, c_pop
        return v

    def _z_linear(self, src: _Source, queries: dict, weights: dict):
        """Σ_m w_m · z_m(x) = a · x + c 의 (a_text, a_image, c). queries: {모달리티: (d,)}."""
        a = {"text": np.zeros(self.d), "image": np.zeros(self.d)}
        c = 0.0
        for m, w in weights.items():
            mat, q = ITEM_MAT[m], np.asarray(queries[m], np.float64).ravel()
            sd = math.sqrt(max(float(q @ src.cov[mat] @ q), 0.0)) + EPS
            a[mat] += w * q / sd
            c -= w * float(q @ src.mu[mat]) / sd
        return a["text"], a["image"], c

    def _search(self, src: _Source, v: np.ndarray, k: int):
        k = min(k, len(src.rows))
        kk = min(k * HNSW_K_FACTOR, len(src.rows)) if isinstance(src.index, faiss.IndexHNSWFlat) else k
        D, I = src.index.search(v, kk)
        ok = I[0] >= 0
        return I[0][ok][:k], D[0][ok][:k].astype(np.float64)

    # ---- 검색 (search_core.search 의 per_source_z · per_source_rank 와 같은 규칙) ----
    def search(self, queries: dict, weights: dict, k: int = 20, merge: str = "per_source_rank",
               min_rel: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """queries: {"text": (d,) 또는 (1, d)}, weights: 모달리티 가중치. 반환: (k,) CatalogIndex 행 번호, (k,) 점수."""
        assert merge in ("per_source_z", "per_source_rank"), merge
        used = {m: w for m, w in weights.items() if w > 0 and m in queries}
        total = sum(used.values())
        used = {m: w / total for m, w in used.items()}
        per = {}
        for s, src in self.sources.items():
            at, ai, c = self._z_linear(src, queries, used)
            loc, score = self._search(src, self._vec(at, ai), k)
            per[s] = (src.rows[loc], score + c)
        if merge == "per_source_z":
            rows = np.concatenate([r for r, _ in per.values()])
            sc = np.concatenate([z for _, z in per.values()])
        else:
            absent = set()
            if min_rel:
                raw = {}
                rt, ri = np.zeros(self.d), np.zeros(self.d)
                for m, w in used.items():
                    q = np.asarray(queries[m], np.float64).ravel()
                    if ITEM_MAT[m] == "text":
                        rt = rt + w * q
                    else:
                        ri = ri + w * q
                for s, src in self.sources.items():
                    raw[s] = self._search(src, self._vec(rt, ri), k)
                best = {s: (sc_[0] if len(sc_) else -np.inf) for s, (_, sc_) in raw.items()}
                floor = max(best.values()) * min_rel
                absent = {s for s, b in best.items() if b < floor}
            rows_l, sc_l = [], []
            for s, src in self.sources.items():
                if s in absent:                                   # 후순위: 원래 코사인 순, raw − 5
                    loc, r = raw[s]
                    rows_l.append(src.rows[loc]); sc_l.append(r - 5.0)
                else:
                    r_rows, _ = per[s]
                    rows_l.append(r_rows)
                    sc_l.append(1.0 - np.arange(len(r_rows)) / len(src.rows))
            rows, sc = np.concatenate(rows_l), np.concatenate(sc_l)
        order = np.argsort(-sc, kind="stable")[:k]
        return rows[order], sc[order].astype(np.float32)

    # ---- Stage-1 후보 (UME 규칙 점수 z(텍스트) + z(이미지) + γ · 인기 z) ----
    def candidates(self, source: str, u_text, u_image, gamma: float, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
        """고객 벡터(텍스트 · 이미지)로 규칙 점수 상위 n개 (CatalogIndex 행 번호, 점수). 인기 열을 넣어 만든 색인이어야 한다.
        선호 브랜드 가산 · 산 상품 제외는 호출부가 이 후보 안에서 정확히 다시 계산한다(필요하면 n을 넉넉히)."""
        src = self.sources[source]
        at, ai, c = self._z_linear(src, {"text": u_text, "image": u_image}, {"text": 1.0, "image": 1.0})
        loc, score = self._search(src, self._vec(at, ai, gamma), n)
        return src.rows[loc], score + c


# ---- 서빙용 캐시: 카탈로그 색인(catalog_index.get_index)이 바뀌면 다시 만든다 ----
_cache: dict = {}
_lock = threading.Lock()


def _build_into(ix, kind: str) -> None:
    try:
        built = AnnIndex(ix.sources, ix.text, ix.image, kind=kind)
        with _lock:
            _cache[kind] = (ix, built)
    except Exception as e:                                # noqa: BLE001 — 색인 실패해도 검색은 정확 방식으로 계속
        print(f"[FAISS 색인 생성 실패 → 정확 방식 유지] {e}")
    finally:
        with _lock:
            if _cache.get(("building", kind)) is ix:      # 예전 카탈로그 색인을 붙잡아 두지 않게
                del _cache[("building", kind)]


def get(ix, kind: str, wait: bool = False, min_items: int | None = None):
    """ix(CatalogIndex)용 FAISS 색인. 아직 없으면 wait=False는 백그라운드로 만들고 None (호출부가 정확 방식으로 대체).
    faiss 미설치 · 알 수 없는 종류 · 상품이 min_items개 미만(작은 카탈로그는 정확 방식이 더 빠르고, 테스트 결과도 고정)이면 None."""
    min_items = MIN_TRAIN if min_items is None else min_items
    if faiss is None or kind not in KINDS or len(ix) < max(min_items, 1):
        return None
    with _lock:
        hit = _cache.get(kind)
        if hit is not None and hit[0] is ix:
            return hit[1]
        building = _cache.get(("building", kind)) is ix
        if not wait and not building:
            _cache[("building", kind)] = ix
    if wait:
        _build_into(ix, kind)
        hit = _cache.get(kind)
        return hit[1] if hit is not None and hit[0] is ix else None
    if not building:
        threading.Thread(target=_build_into, args=(ix, kind), daemon=True).start()
    return None
