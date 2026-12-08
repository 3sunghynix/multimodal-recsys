"""구매 비열등 가드레일 근거 검증 (simulator.guardrail_check) · 다중 비교 보정 (simulator.ab). DB 없이 돈다."""
import numpy as np
import pytest

from simulator.ab import benjamini_hochberg, compare_customers, holm
from simulator.guardrail_check import check, newcombe_lower, required_n


def test_holm_and_bh_known_values_and_none():
    ps = [0.01, 0.04, 0.03, None]
    assert holm(ps) == pytest.approx([0.03, 0.06, 0.06, None])           # 0.01×3, max(0.03×2, ·), 0.04×1 → 단조
    assert benjamini_hochberg(ps) == pytest.approx([0.03, 0.04, 0.04, None])
    assert holm([]) == [] and benjamini_hochberg([None]) == [None]


def test_newcombe_lower_matches_compare_customers():
    recs = ([{"customer_id": f"a{i}", "variant": "A", "clicked_first_session": i < 120} for i in range(1000)]
            + [{"customer_id": f"b{i}", "variant": "B", "clicked_first_session": i < 90} for i in range(1000)])
    assert newcombe_lower(120, 1000, 90, 1000) == pytest.approx(compare_customers(recs)["ci95"][0])


def test_required_n_textbook_order():
    # p = 0.117, margin 10% × p: (1.96 + 0.84)² × 2p(1 − p) / m² ≈ 11,800
    assert 11_500 < required_n(0.117, 0.0117) < 12_200
    assert required_n(0.117, 0.0234) == pytest.approx(required_n(0.117, 0.0117) / 4, rel=0.01)


def test_check_aa_false_fail_drops_with_larger_n_and_margin():
    rng = np.random.default_rng(0)
    a = (rng.random(3000) < 0.12).astype(int)
    b = (rng.random(3000) < 0.12).astype(int)
    r = check(a, b, reps=200, seed=1)
    aa = r["aa_false_fail_rate"]
    assert aa["10%"]["3000"] > aa["10%"]["12000"]                         # 표본이 클수록 A/A 오판 감소
    assert aa["5%"]["3000"] >= aa["30%"]["3000"]                          # 기준이 느슨할수록 감소
    assert set(r["required_n_per_group"]) == {"5%", "10%", "20%", "30%"}
