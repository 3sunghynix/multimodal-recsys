"""시뮬레이터 vs 실제 구매 비교 (simulator.real_compare) — 지표 함수. DB · 카탈로그 없이 돈다."""
import numpy as np
import pandas as pd
import pytest

from simulator.real_compare import auc, gini, mean_ci, pattern_stats, profile


def test_auc_perfect_random_and_ties():
    assert auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc(np.array([1.0]), np.array([2.0, 3.0])) == 0.0
    assert auc(np.array([1.0, 1.0]), np.array([1.0, 1.0, 1.0])) == 0.5      # 모두 동점 = 0.5 (특성이 상수)
    assert auc(np.array([1.0]), np.array([0.0, 1.0])) == 0.75               # 동점 하나는 절반


def test_gini_equal_and_concentrated():
    assert gini([5, 5, 5, 5]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 10]) == pytest.approx(0.75)                      # (n − 1) / n
    assert gini([]) == 0.0


def test_pattern_stats_loyalty_repeat_and_concentration():
    df = pd.DataFrame({
        "customer": ["a", "a", "a", "b", "c"],
        "item_key": ["i1", "i1", "i2", "i3", "i4"],
        "price": [10.0, 10.0, 20.0, 30.0, 40.0],
        "leaf": ["t", "t", "u", "t", "v"],
        "brand": ["x", "x", "y", "x", "z"],
    })
    s = pattern_stats(df)
    assert s["customers"] == 3 and s["purchases"] == 5
    assert s["customers_with_2plus"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["repeat_item_rate"] == pytest.approx(0.2)                      # a가 i1을 두 번
    assert s["loyalty_top_brand_share"] == pytest.approx(2 / 3, abs=1e-4)   # 2건 이상 고객 a만: x 2 / 3
    assert s["top10_leaf_share"] == 1.0
    assert pattern_stats(df.iloc[:0]) == {"purchases": 0}


def test_profile_uses_mode_category_top_brands_and_budget_quantile():
    h = pd.DataFrame({"item_key": ["a", "b", "c", "a"], "category": ["X", "X", "Y", "X"],
                      "brand_norm": ["n", "m", "n", "n"], "price": [10.0, 20.0, 30.0, 40.0]})
    c = profile(h, "hm:1")
    assert c["preferred_category"] == "X" and c["preferred_brands"][0] == "n"
    assert c["budget"] == pytest.approx(32.5)                                # 75% 분위수
    assert c["initial_purchase_keys"] == ["a", "b", "c"]                     # 중복 제거, 순서 유지


def test_mean_ci_brackets_mean():
    r = mean_ci([0.4, 0.5, 0.6, 0.7], seed=1)
    assert r["ci95"][0] <= r["mean"] <= r["ci95"][1]
