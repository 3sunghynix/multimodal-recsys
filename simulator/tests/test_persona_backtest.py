"""페르소나 역검증 (simulator.persona_backtest) — 배정 · 거리 함수. 카탈로그 없이 돈다."""
import numpy as np
import pytest

from simulator.persona_backtest import assign, item_metrics, paired_diff, shrunk_assign, wasserstein


def test_assign_picks_best_and_reports_ties():
    rng = np.random.default_rng(0)
    p, ties = assign({"a": 0.6, "b": 0.7, "c": 0.5}, rng)
    assert p == "b" and ties == ["b"]
    p, ties = assign({"a": 0.7, "b": 0.7, "c": 0.5}, rng)
    assert ties == ["a", "b"] and p in ties


def test_shrunk_assign_falls_back_to_prior_when_evidence_is_small():
    prior = {"trend": 0.75, "value": 0.55}
    aucs = {"trend": 0.60, "value": 0.70}                     # 고객 P1에서는 value가 더 좋음
    assert shrunk_assign(aucs, prior, n_pos=1, default="trend") == "trend"     # 구매 1건: 사전이 이김
    assert shrunk_assign(aucs, prior, n_pos=100, default="trend") == "value"   # 구매 많음: 고객 근거가 이김
    assert shrunk_assign({"trend": 0.5, "value": 0.5}, {"trend": 0.5, "value": 0.5}, 3, "value") == "value"


def test_wasserstein_zero_for_same_and_shift_for_offset():
    a = np.arange(100, dtype=float)
    assert wasserstein(a, a) == pytest.approx(0.0)
    assert wasserstein(a, a + 2) == pytest.approx(2.0)
    assert np.isnan(wasserstein([], a))


def test_paired_diff_interval_brackets_mean():
    r = paired_diff([0.7, 0.8, 0.6, 0.9], [0.5, 0.5, 0.6, 0.7], seed=1)
    assert r["mean"] == pytest.approx(0.175)
    assert r["ci95"][0] <= r["mean"] <= r["ci95"][1]


def test_item_metrics_against_history():
    by_key = {"h1": {"item_key": "h1", "category": "T", "brand_norm": "x", "price": 10.0, "pop_pct": 0.5},
              "n1": {"item_key": "n1", "category": "T", "brand_norm": "y", "price": 30.0, "pop_pct": 0.9}}
    c = {"preferred_category": "T", "initial_purchase_keys": ["h1"]}
    m = item_metrics(c, by_key["n1"], by_key, med_price=10.0)
    assert m == {"rel_price": 3.0, "pop_pct": 0.9, "pref_category": 1.0, "familiar_category": 1.0,
                 "repurchase": 0.0, "new_brand": 1.0}
    assert item_metrics(c, by_key["h1"], by_key, 10.0)["repurchase"] == 1.0
