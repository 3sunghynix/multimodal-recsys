"""명세 8 "지표 산출 기준" 평가 스크립트 — Offline top-k (검색 k = 10, 추천 k = 50).

모든 명세 지표를 이 파일 하나에서 정의한다. 추천 지표 구현은 `recsys/eval/metrics.py`(오프라인 실험 전부가 쓰는
검증된 벡터화 구현)를 그대로 가져와 쓰고, 검색 지표는 여기서 정의한다.

검색 (질의별 값 → 평균, 상위 k = 10)
  MRR@k   = 1 / (첫 정답의 순위),  상위 k 안에 정답이 없으면 0
  NDCG@k  = DCG@k / IDCG@k,  DCG@k = Σ_{i<k} (2^{rel_i} − 1) / log2(i + 2)
            rel_i = i번째 결과의 관련도 (이진이면 0/1, 등급이면 0 · 1 · 2 …).
            IDCG@k = 그 질의의 **전체 정답 집합**을 관련도 내림차순으로 놓았을 때의 DCG@k
            (정답 목록을 모르면 반환된 결과 안의 관련도로 대신 — 값이 커지므로 리포트에 명시).
추천 (고객별 값 → 평균, 상위 k = 50, 정답 = 테스트 구간 구매)
  HitRate@k = 상위 k 안에 정답이 하나라도 있으면 1
  NDCG@k    = Σ_{정답 순위 r < k} 1 / log2(r + 2)  ÷  Σ_{j < min(n, k)} 1 / log2(j + 2)
  Recall@k  = 상위 k 안의 정답 수 / 정답 수 n  (Stage-1 후보는 k = 300)
  Coverage@k = 평가 고객 전체의 상위 k에 한 번이라도 나온 상품 수 / 카탈로그 상품 수
랭킹 모델
  AUC = 양성 · 음성 쌍 중 양성 점수가 더 큰 비율 (동점 0.5) = Mann–Whitney U / (n⁺ · n⁻)

사용 (저장소 루트에서):
  from src.evaluation.metrics import search_metrics, recommendation_metrics, check_spec
  python -m src.evaluation.metrics          # 작은 예시로 정의 확인 · 명세 목표 출력
"""
from __future__ import annotations

import math
import os
import sys
from collections.abc import Mapping, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from recsys.eval.metrics import accuracy_at_k, coverage_at_k  # noqa: E402

K_SEARCH = 10
K_REC = 50
K_CAND = 300
SEED = 42

# 명세 목표 (지표 이름 → 최소값)
SPEC = {
    "search/mrr@10": 0.55, "search/ndcg@10": 0.50,
    "rec/hitrate@50": 0.20, "rec/ndcg@50": 0.08, "rec/coverage@50": 0.20,
    "candidate/recall@300": 0.30, "ranker/auc": 0.70,
}


# ─── 검색 ──────────────────────────────────────────────────────────────────

def mrr_at_k(rels: Sequence[float], k: int = K_SEARCH) -> float:
    """rels = 반환 순서대로 관련도 (0이면 오답). 첫 번째 관련도 > 0 결과 순위의 역수."""
    for i, r in enumerate(rels[:k]):
        if r > 0:
            return 1.0 / (i + 1)
    return 0.0


def dcg_at_k(rels: Sequence[float], k: int = K_SEARCH) -> float:
    return float(sum((2.0 ** r - 1.0) / math.log2(i + 2) for i, r in enumerate(rels[:k])))


def ndcg_at_k(rels: Sequence[float], k: int = K_SEARCH, ideal: Sequence[float] | None = None) -> float:
    """ideal = 그 질의의 전체 정답 관련도 목록 (없으면 rels 안에서). IDCG = 0이면 0."""
    best = sorted(ideal if ideal is not None else rels, reverse=True)
    idcg = dcg_at_k(best, k)
    return dcg_at_k(rels, k) / idcg if idcg > 0 else 0.0


def search_metrics(ranked: Mapping[str, Sequence], qrels: Mapping[str, Mapping], k: int = K_SEARCH) -> dict:
    """ranked: 질의 → 반환 상품 id 목록 (점수 순). qrels: 질의 → {상품 id: 관련도}.
    qrels 에 없는 상품은 관련도 0. 반환: {"mrr@k", "ndcg@k", "n_queries"} (질의 평균)."""
    mrr, ndcg = [], []
    for q, ids in ranked.items():
        judged = qrels.get(q, {})
        rels = [float(judged.get(i, 0)) for i in ids[:k]]
        mrr.append(mrr_at_k(rels, k))
        ndcg.append(ndcg_at_k(rels, k, ideal=list(judged.values()) or None))
    n = len(mrr)
    return {f"mrr@{k}": float(np.mean(mrr)) if n else 0.0, f"ndcg@{k}": float(np.mean(ndcg)) if n else 0.0,
            "n_queries": n}


# ─── 추천 ──────────────────────────────────────────────────────────────────

def recommendation_metrics(rec: np.ndarray, users: np.ndarray, truth, n_catalog: int, k: int = K_REC,
                           k_cand: int | None = None) -> dict:
    """rec: (평가 고객 수 × K) 상품 id 행렬 (점수 내림차순, 행 순서 = users). truth: DataFrame(user_id, item_id).
    k_cand 를 주면 (rec 열 수 ≥ k_cand) Stage-1 후보 Recall@k_cand 도 낸다."""
    ks = (k,) if k_cand is None else (k, k_cand)
    acc, _ = accuracy_at_k(rec, users, truth, ks=ks)
    out = {f"hitrate@{k}": acc[f"hitrate@{k}"], f"ndcg@{k}": acc[f"ndcg@{k}"], f"recall@{k}": acc[f"recall@{k}"],
           f"coverage@{k}": coverage_at_k(rec, k, n_catalog), "n_users": int(len(users))}
    if k_cand is not None:
        out[f"recall@{k_cand}"] = acc[f"recall@{k_cand}"]
    return out


# ─── 랭킹 모델 ──────────────────────────────────────────────────────────────

def auc(y_true: Sequence[int], score: Sequence[float]) -> float:
    """순위 기반 AUC (동점은 평균 순위). 양성 또는 음성이 없으면 nan."""
    y = np.asarray(y_true, bool)
    s = np.asarray(score, float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    sorted_s = s[order]
    i = 0
    while i < len(s):                                         # 동점 구간은 평균 순위
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ─── 명세 목표 확인 ─────────────────────────────────────────────────────────

def check_spec(results: Mapping[str, float]) -> dict:
    """results: {"search/mrr@10": 0.6, ...} (SPEC 의 이름). 반환: 이름 → {"value", "target", "pass"}."""
    return {name: {"value": results[name], "target": t, "pass": bool(results[name] >= t)}
            for name, t in SPEC.items() if name in results}


if __name__ == "__main__":
    import pandas as pd
    ranked = {"black knit": ["a", "b", "c"], "red dress": ["d", "e", "f"]}
    qrels = {"black knit": {"b": 2, "c": 1, "z": 2}, "red dress": {"d": 1}}
    print("search", search_metrics(ranked, qrels, k=3))
    rec = np.array([[1, 2, 3], [4, 5, 6]])
    truth = pd.DataFrame({"user_id": [10, 11], "item_id": [3, 9]})
    print("rec", recommendation_metrics(rec, np.array([10, 11]), truth, n_catalog=10, k=3))
    print("auc", auc([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.4]))
    print("spec targets", SPEC)
