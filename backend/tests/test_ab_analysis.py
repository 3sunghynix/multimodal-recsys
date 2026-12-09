"""B3 A/B 분석 계획 — 고객 단위 주 지표 · delta method · Holm/BH · SRM · 표본 수 · 판정 · /stats 연결."""
import math
import random

import pytest

from app.services.ab_analysis import UserCounts, VariantData, analyze
from app.services.stats import (benjamini_hochberg, chi2_sf, holm, mde_two_proportions, newcombe_diff_ci_95,
                                power_two_proportions, ratio_delta, ratio_delta_z, sample_size_two_proportions, srm_test)


# ── 통계 함수: 교과서 · 알려진 값 ──
def test_chi2_sf_known_values():
    assert chi2_sf(3.841, 1) == pytest.approx(0.05, abs=1e-3)
    assert chi2_sf(5.991, 2) == pytest.approx(0.05, abs=1e-3)
    assert chi2_sf(11.07, 5) == pytest.approx(0.05, abs=1e-3)
    assert chi2_sf(0.5, 3) == pytest.approx(0.9189, abs=1e-3)
    assert chi2_sf(100.0, 1) < 1e-20


def test_newcombe_matches_published_example():
    # Newcombe (1998) 표 II 예: 56/70 vs 48/80 → 차이 0.2, CI [0.0524, 0.3339] (부호는 treatment − baseline)
    lo, hi = newcombe_diff_ci_95(48, 80, 56, 70)
    assert lo == pytest.approx(0.0524, abs=1e-3) and hi == pytest.approx(0.3339, abs=1e-3)


def test_holm_and_bh():
    p = [0.01, 0.04, 0.03, 0.005]
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert benjamini_hochberg(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert holm([]) == [] and benjamini_hochberg([0.2]) == [0.2]


def test_sample_size_power_mde_are_consistent():
    n = sample_size_two_proportions(0.35, 0.385)
    assert 2900 < n < 3100                                         # G*Power 기준 약 2,980
    assert power_two_proportions(0.35, 0.385, n, n) == pytest.approx(0.8, abs=0.01)
    mde = mde_two_proportions(0.35, n, n)
    assert mde == pytest.approx(0.035, abs=0.001)
    assert sample_size_two_proportions(0.35, 0.35) is None


def test_srm_detects_broken_split():
    assert not srm_test({"A": 5030, "B": 4970}, {"A": 1, "B": 1})["mismatch"]
    bad = srm_test({"A": 5300, "B": 4700}, {"A": 1, "B": 1})
    assert bad["mismatch"] and bad["p_value"] < 1e-6
    assert not srm_test({"A": 2000, "B": 8000}, {"A": 0.2, "B": 0.8})["mismatch"]   # 가중치 반영


def test_delta_method_equals_binomial_when_one_view_per_user():
    """고객당 노출 1개면 delta 분산 ≈ 이항 분산 (design effect ≈ 1)."""
    rng = random.Random(0)
    clicks = [1 if rng.random() < 0.1 else 0 for _ in range(4000)]
    r, v = ratio_delta(clicks, [1] * 4000)
    assert v == pytest.approx(r * (1 - r) / 4000, rel=0.01)


def test_delta_method_inflates_variance_for_clustered_clicks():
    """같은 고객의 클릭이 몰려 있으면(클릭하는 고객 · 안 하는 고객) 노출 단위 Z-test 는 분산을 과소평가 → design effect > 1."""
    rng = random.Random(1)
    def arm(p_clicker):
        num, den = [], []
        for _ in range(2000):
            clicker = rng.random() < p_clicker
            num.append(sum(rng.random() < (0.4 if clicker else 0.0) for _ in range(10)))
            den.append(10)
        return num, den
    bn, bd = arm(0.25)
    tn, td = arm(0.25)
    res = ratio_delta_z(bn, bd, tn, td)
    assert res["design_effect"] > 3


# ── analyze(): 판정 흐름 ──
def _variant(name, n, p_click, p_cart=0.3, p_buy=0.5, seed=0, weight=1.0, views=10, requests=None, short=0):
    rng = random.Random(seed)
    v = VariantData(name=name, weight=weight, requests=requests if requests is not None else n * 3, short_requests=short)
    for i in range(n):
        c = UserCounts(views=views)
        if rng.random() < p_click:
            c.clicks = 1 + (rng.random() < 0.3)
            if rng.random() < p_cart:
                c.carts = 1
                if rng.random() < p_buy:
                    c.purchases = 1
        v.users[i] = c
    return v


def test_clear_win_with_enough_users():
    r = analyze([_variant("A", 5000, 0.30, seed=1), _variant("B", 5000, 0.36, seed=2)])
    assert r["decision"] == "treatment_wins"
    p = r["primary"][0]
    assert p["metric"] == "user_click_rate" and p["significant"] and p["diff_ci_95"][0] > 0
    assert {c["metric"] for c in r["secondary"]} == {"ctr", "user_cart_rate", "user_purchase_rate"}
    assert all("p_value_holm" in c and "p_value_bh" in c for c in r["secondary"])
    assert r["sample_size"]["enough"] and all(g["ok"] is not False for g in r["guardrails"])
    assert next(g for g in r["guardrails"] if g["name"] == "latency_p95")["ok"] is None   # 지연 기록이 없으면 판정 보류


def test_underpowered_is_not_called_a_win():
    r = analyze([_variant("A", 300, 0.30, seed=1), _variant("B", 300, 0.36, seed=2)])
    assert r["decision"] == "underpowered" and not r["sample_size"]["enough"]
    assert r["sample_size"]["required_baseline_users"] > 300 and r["sample_size"]["current_power"] < 0.8


def test_srm_invalidates_everything():
    r = analyze([_variant("A", 5600, 0.30, seed=1), _variant("B", 4400, 0.36, seed=2)])
    assert r["decision"] == "invalid_srm" and r["srm"]["mismatch"]


def test_purchase_guardrail_blocks_click_win():
    """클릭은 올랐지만 구매 고객 비율이 크게 떨어지면 guardrail_fail."""
    r = analyze([_variant("A", 6000, 0.30, p_cart=0.4, p_buy=0.6, seed=1),
                 _variant("B", 6000, 0.36, p_cart=0.15, p_buy=0.4, seed=2)])
    g = next(x for x in r["guardrails"] if x["name"] == "purchase_noninferiority")
    assert g["ok"] is False and r["decision"] == "guardrail_fail"


def test_short_response_guardrail():
    r = analyze([_variant("A", 5000, 0.30, seed=1, requests=15000, short=150),
                 _variant("B", 5000, 0.36, seed=2, requests=15000, short=900)])
    g = next(x for x in r["guardrails"] if x["name"] == "short_response_rate")
    assert g["ok"] is False


def test_three_variants_use_holm_on_primary():
    r = analyze([_variant("A", 4000, 0.30, seed=1), _variant("B", 4000, 0.30, seed=2), _variant("C", 4000, 0.37, seed=3)])
    assert len(r["primary"]) == 2 and all(c["p_value_holm"] >= c["p_value"] for c in r["primary"])
    assert len(r["secondary"]) == 6


def test_single_user_variance_is_json_safe():
    r = analyze([_variant("A", 1, 1.0, seed=1), _variant("B", 1, 0.0, seed=2)])
    ctr = next(c for c in r["secondary"] if c["metric"] == "ctr")
    assert ctr["diff_ci_95"] == [None, None] or all(x is None or math.isfinite(x) for x in ctr["diff_ci_95"])


def test_need_two_variants():
    assert analyze([_variant("A", 10, 0.3)])["status"] == "need_two_variants"


# ── 응답 시간 가드레일 (p95 ≤ 200ms) ──
def test_p95_nearest_rank():
    from app.services.ab_analysis import p95
    assert p95([]) is None and p95([5.0]) == 5.0
    assert p95([float(i) for i in range(1, 101)]) == 95.0        # 100개 중 95번째
    assert p95([float(i) for i in range(1, 21)]) == 19.0         # ceil(0.95 × 20) = 19


def test_latency_guardrail_blocks_slow_treatment():
    a, b = _variant("A", 5000, 0.30, seed=1), _variant("B", 5000, 0.36, seed=2)
    a.latencies_ms = [120.0] * 1000
    b.latencies_ms = [150.0] * 900 + [450.0] * 100              # 10%가 450ms → p95 450
    r = analyze([a, b])
    g = next(x for x in r["guardrails"] if x["name"] == "latency_p95")
    assert g["ok"] is False and g["value"] == 450.0 and g["baseline"] == 120.0 and g["n"] == 1000
    assert r["decision"] == "guardrail_fail"


def test_latency_guardrail_passes_fast_treatment():
    a, b = _variant("A", 5000, 0.30, seed=1), _variant("B", 5000, 0.36, seed=2)
    a.latencies_ms, b.latencies_ms = [120.0] * 100, [150.0] * 97 + [300.0] * 3   # p95 = 150 (상위 3%만 느림)
    r = analyze([a, b])
    assert next(x for x in r["guardrails"] if x["name"] == "latency_p95")["ok"] is True
    assert r["decision"] == "treatment_wins"


# ── 구매 비열등: 표본 미달이면 유의하게 나쁠 때만 실패 ──
def test_noninferiority_n_textbook():
    from app.services.ab_analysis import noninferiority_n
    assert 11_500 < noninferiority_n(0.117, 0.0117) < 12_200           # 그룹당 약 11,900 (guardrail_check와 같음)
    assert noninferiority_n(0.0, 0.01) is None


def _buyers(name, n, buyers, clickers):
    v = VariantData(name=name, weight=1.0, requests=n * 3)
    for i in range(n):
        v.users[i] = UserCounts(views=10, clicks=int(i < clickers), carts=int(i < buyers), purchases=int(i < buyers))
    return v


def test_purchase_guardrail_inconclusive_when_underpowered_and_not_significantly_worse():
    """A/A 수준 차이(11.7% vs 11.0%)에 그룹당 3,000명: 하한은 −10% 기준 밖이지만 상한 > 0 → 실패가 아니라 보류."""
    r = analyze([_buyers("A", 3000, 350, 1500), _buyers("B", 3000, 330, 1500)])
    g = next(x for x in r["guardrails"] if x["name"] == "purchase_noninferiority")
    assert g["value"] < g["threshold"] and g["upper"] > 0
    assert g["enough_n"] is False and g["required_n_per_group"] > 3000 and g["ok"] is None
    assert r["decision"] != "guardrail_fail"


def test_purchase_guardrail_fails_when_significantly_worse_even_if_underpowered():
    """서버 A/B(11-30)처럼 유의하게 낮으면 (11.7% → 9.0%, 상한 < 0) 표본이 모자라도 실패."""
    r = analyze([_buyers("A", 3000, 350, 1500), _buyers("B", 3000, 270, 1600)])
    g = next(x for x in r["guardrails"] if x["name"] == "purchase_noninferiority")
    assert g["upper"] < 0 and g["ok"] is False and r["decision"] == "guardrail_fail"
