"""시뮬레이터 검증 리포트 (simulator.validation_report.persona_ab) — 페르소나 × A/B 고객 비율. DB · 카탈로그 없이 돈다."""
import pytest

pytest.importorskip("numpy")

from simulator.validation_report import persona_ab  # noqa: E402


class FakePB:
    def persona(self, ci):
        return "p1"


def test_persona_ab_counts_any_session_and_splits_by_variant():
    # 고객 0 ~ 99는 A, 100 ~ 199는 B. A는 짝수 고객만 클릭(50%), B는 모두 클릭 · 두 번째 세션에서만 구매
    sess, variants = {}, {}
    for ci in range(200):
        variants[ci] = "A" if ci < 100 else "B"
        sess[f"r:c{ci}:s0"] = {"view": [1], "click": [1] if (ci >= 100 or ci % 2 == 0) else []}
        sess[f"r:c{ci}:s1"] = {"purchase": [1]} if ci >= 100 else {}
    out = persona_ab(sess, variants, FakePB())
    c = out["user_click_rate"]["p1"]
    assert (c["A"], c["B"], c["n"]) == (0.5, 1.0, [100, 100]) and c["diff"] == 0.5
    b = out["user_purchase_rate"]["p1"]
    assert (b["A"], b["B"]) == (0.0, 1.0)
    assert out["user_add_to_cart_rate"]["p1"]["diff"] == 0.0
    assert "p_holm" in c and "p_bh" in c                                      # 페르소나 다중 비교 보정 (페르소나 1개면 원래 p)


def test_persona_ab_ignores_non_ab_variants():
    sess = {f"r:c{ci}:s0": {"click": [1]} for ci in range(150)}
    variants = {ci: ("A" if ci < 60 else "B" if ci < 120 else "C") for ci in range(150)}
    c = persona_ab(sess, variants, FakePB())["user_click_rate"]["p1"]
    assert c["n"] == [60, 60]
