"""시뮬레이터 보정 1단계 (simulator.calibrate) — 배정 규칙 · 가중치 추정 · price_fit. 카탈로그 없이 돈다."""
import math

import numpy as np
import pandas as pd
import pytest

from simulator.calibrate import FIT_FEATURES, assign_rules, customer_metrics, fit_weights
from simulator.engine import price_fit


def test_price_fit_peaks_at_reference_and_is_symmetric_in_log():
    assert price_fit(30.0, 30.0) == pytest.approx(1.0)
    assert price_fit(60.0, 30.0) == pytest.approx(0.5)
    assert price_fit(15.0, 30.0) == pytest.approx(0.5)                     # 절반 · 두 배가 같은 값
    assert price_fit(0, 30.0) == 0.5 and price_fit(10.0, None) == 0.5        # 정보 없으면 중립


def test_customer_metrics_repeat_brand_price_and_popularity():
    h = pd.DataFrame({"item_key": ["a", "b", "a", "c"], "category": ["T", "T", "T", "U"],
                      "brand_norm": ["x", "x", "x", "y"], "price": [10.0, 20.0, 10.0, 40.0]})
    m = customer_metrics(h, pop_pct={"a": 1.0, "b": 0.5, "c": 0.0}, cat_median={"T": 20.0, "U": 40.0})
    assert m["n"] == 4
    assert m["repeat_share"] == pytest.approx(2 / 3)                       # b(같은 소분류) · a(같은 상품)
    assert m["top_brand_share"] == 0.75 and m["brand_diversity"] == 0.5
    assert m["category_diversity"] == 0.5
    assert m["rel_price"] == pytest.approx(0.75)                            # [0.5, 1.0, 0.5, 1.0] 중앙값
    assert m["pop_pct"] == pytest.approx(0.625)


def _metrics(**cols):
    base = {"repeat_share": 0.1, "top_brand_share": 0.3, "brand_diversity": 0.5, "category_diversity": 0.5,
            "rel_price": 1.0, "pop_pct": 0.5}
    n = len(next(iter(cols.values())))
    return pd.DataFrame({k: cols.get(k, [v] * n) for k, v in base.items()})


def test_assign_rules_priority_and_fallback():
    m = _metrics(repeat_share=[0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                 top_brand_share=[0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                 rel_price=[1.0, 1.05, 0.2, 1.1, 1.15, 1.2, 1.25, 1.3],
                 pop_pct=[0.5, 0.5, 0.5, 0.95, 0.5, 0.5, 0.5, 0.5])
    p = assign_rules(m, has_brands=True)
    assert p[0] == "practical"                  # 재구매 상위 + 브랜드 집중 → 우선순위상 실용주의
    assert p[1] == "brand_loyal"
    assert p[2] == "value_seeker"
    assert p[3] == "trendsetter"
    assert set(p) <= {"practical", "brand_loyal", "value_seeker", "careful_explorer", "trendsetter"}
    assert "brand_loyal" not in set(assign_rules(m, has_brands=False))     # H&M: 브랜드 1개 → 배정 안 함


def test_fit_weights_recovers_positive_direction_and_ignores_controls():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    n = 4000
    X = rng.random((n, len(FIT_FEATURES)))
    ctrl = rng.integers(0, 2, (n, 1)).astype(float)
    logit = 4 * X[:, 0] - 3 * X[:, 5] + 2 * ctrl[:, 0] - 2.5
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    f = fit_weights(np.hstack([X, ctrl]), y)
    assert f["coefficients"]["popularity_affinity"] > 2
    assert "novelty_affinity" in f["negative_coefficients"] and "novelty_affinity" not in f["weights"]
    assert math.isclose(sum(f["weights"].values()), 1.0, abs_tol=1e-9)
    assert max(f["weights"], key=f["weights"].get) == "popularity_affinity"
    assert len(f["coefficients"]) == len(FIT_FEATURES)                     # 통제 열은 가중치 · 계수에 없음


def test_fit_weights_constant_feature_gets_zero():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    X = rng.random((500, len(FIT_FEATURES)))
    X[:, 4] = 1.0                                                          # brand 상수 (H&M)
    y = (X[:, 0] > 0.5).astype(int)
    f = fit_weights(X, y)
    assert "brand_affinity" in f["constant_features"] and f["coefficients"]["brand_affinity"] == 0.0


def test_coefficient_strength_and_persona_override():
    from simulator.calibrate_strength import coefficient_strength
    from simulator.engine import click_probability
    assert coefficient_strength({"a": 3.5, "b": 1.0, "c": -2.0}) == 4.5            # 음수 계수는 빼고 합
    cfg = {"behavior": {"click": {"base_probability": 0.04, "minimum_probability": 0.0001,
                                  "maximum_probability": 0.9, "preference_strength": 2.0}}}
    strong = {"behavior_overrides": {"click_preference_strength": 8.0}}
    assert click_probability(0.75, cfg, strong) > click_probability(0.75, cfg)       # 강도가 크면 선호 차이가 커짐
    assert click_probability(0.5, cfg, strong) == pytest.approx(0.04)               # 점수 0.5에서는 기준 확률


def test_preference_classes_assigned_by_share_and_used_for_scoring():
    from simulator.engine import assign_preference_classes, effective_preferences
    cfg = {"pilot": {"seed": 1}, "preference_classes": [
        {"id": "a", "share": 0.8, "weights": {"popularity_affinity": 1.0}, "strength": 9.0},
        {"id": "b", "share": 0.2, "weights": {"repurchase_affinity": 1.0}, "strength": 3.0}]}
    cs = assign_preference_classes([{"customer_id": f"c{i}"} for i in range(2000)], cfg)
    share_a = sum(c["preference_class"] == "a" for c in cs) / len(cs)
    assert 0.76 < share_a < 0.84
    spec = {"preference_weights": {"price_fit": 1.0}, "behavior_overrides": {"cart_probability": 0.1}}
    w, s = effective_preferences(cs[0], spec)
    assert w == cs[0]["preference_weights"] and s["behavior_overrides"]["cart_probability"] == 0.1
    assert s["behavior_overrides"]["click_preference_strength"] == cs[0]["preference_strength"]
    assert effective_preferences({"customer_id": "x"}, spec) == (spec["preference_weights"], spec)   # 기존 설정 그대로
    assert assign_preference_classes([{"customer_id": "x"}], {"pilot": {"seed": 1}}) == [{"customer_id": "x"}]


def test_largest_remainder_sums_exactly():
    from simulator.calibrate import largest_remainder
    w = {"a": 0.21, "b": 0.19, "c": 0.15, "d": 0.15, "e": 0.12, "f": 0.1, "g": 0.08}
    for total in (14, 101, 700, 10000):
        assert sum(largest_remainder(total, w).values()) == total            # round() 방식은 14 → 15, 101 → 100
