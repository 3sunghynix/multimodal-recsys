"""src/evaluation/metrics.py (명세 8 평가 스크립트): 손으로 계산한 값과 일치하는지."""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.isdir(os.path.join(ROOT, "src")):
    sys.path.insert(0, ROOT)
m = pytest.importorskip("src.evaluation.metrics")


def test_search_mrr_ndcg_by_hand():
    assert m.mrr_at_k([0, 0, 1, 1]) == pytest.approx(1 / 3)
    assert m.mrr_at_k([0] * 10 + [1]) == 0.0                         # 상위 10 밖
    # 이진: 순위 2에 정답 1개, 전체 정답 1개 → 1/log2(3)
    assert m.ndcg_at_k([0, 1, 0], ideal=[1]) == pytest.approx(1 / math.log2(3))
    # 등급: 결과 [1, 2], 이상 [2, 1] → (1 + 3/log2 3) / (3 + 1/log2 3)
    want = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert m.ndcg_at_k([1, 2], ideal=[2, 1]) == pytest.approx(want)
    assert m.ndcg_at_k([0, 0], ideal=[]) == 0.0


def test_search_metrics_uses_full_judged_set_for_idcg():
    ranked = {"q1": ["a", "b"], "q2": ["x"]}
    qrels = {"q1": {"b": 1, "z": 1}, "q2": {}}                       # q1 정답 z 를 못 찾음 → IDCG 는 2개 기준
    r = m.search_metrics(ranked, qrels, k=2)
    q1 = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert r["mrr@2"] == pytest.approx((0.5 + 0) / 2)
    assert r["ndcg@2"] == pytest.approx((q1 + 0) / 2) and r["n_queries"] == 2


def test_recommendation_metrics_by_hand():
    rec = np.array([[1, 2, 3], [4, 5, 6]])
    truth = pd.DataFrame({"user_id": [10, 11, 11], "item_id": [3, 9, 4]})
    r = m.recommendation_metrics(rec, np.array([10, 11]), truth, n_catalog=12, k=3)
    assert r["hitrate@3"] == pytest.approx(1.0)
    ndcg10 = (1 / math.log2(4)) / 1.0                                # 순위 3, 정답 1개
    ndcg11 = 1.0 / (1 + 1 / math.log2(3))                            # 순위 1, 정답 2개
    assert r["ndcg@3"] == pytest.approx((ndcg10 + ndcg11) / 2)
    assert r["recall@3"] == pytest.approx((1 + 0.5) / 2)
    assert r["coverage@3"] == pytest.approx(6 / 12)


def test_auc_matches_pair_count_and_ties():
    y, s = [1, 0, 1, 0], [0.9, 0.1, 0.4, 0.4]
    # 쌍 (0.9>0.1, 0.9>0.4, 0.4>0.1, 0.4=0.4 → 0.5) = 3.5 / 4
    assert m.auc(y, s) == pytest.approx(3.5 / 4)
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 300), rng.normal(size=300)
    pairs = np.mean([(a > b) + 0.5 * (a == b) for a in s[y == 1] for b in s[y == 0]])
    assert m.auc(y, s) == pytest.approx(pairs)


def test_check_spec():
    out = m.check_spec({"search/mrr@10": 0.6, "rec/hitrate@50": 0.1})
    assert out["search/mrr@10"]["pass"] and not out["rec/hitrate@50"]["pass"] and len(out) == 2
