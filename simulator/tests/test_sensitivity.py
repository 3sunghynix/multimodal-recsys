"""시뮬레이터 민감도 (simulator.sensitivity) — 가정값을 바꾸는 함수. DB · 카탈로그 없이 돈다."""
import copy
from pathlib import Path

import pytest

pytest.importorskip("recsys")

from simulator.config import load_config  # noqa: E402
from simulator.sensitivity import VARIANTS, _scale_click, _scale_weight  # noqa: E402

CFG = load_config(Path(__file__).parents[1] / "personas.yaml")


def test_scale_click_scales_base_and_persona_overrides():
    c = copy.deepcopy(CFG)
    _scale_click(c, 2.0)
    assert c["behavior"]["click"]["base_probability"] == pytest.approx(2 * CFG["behavior"]["click"]["base_probability"])
    for new, old in zip(c["personas"], CFG["personas"]):
        o = old.get("behavior_overrides", {})
        if "click_base_probability" in o:
            assert new["behavior_overrides"]["click_base_probability"] == pytest.approx(2 * o["click_base_probability"])


def test_scale_weight_renormalizes_and_zero_removes():
    c = copy.deepcopy(CFG)
    _scale_weight(c, "popularity_affinity", 0.0)
    for p in c["personas"]:
        w = p["preference_weights"]
        assert sum(w.values()) == pytest.approx(1.0)
        if "popularity_affinity" in w:
            assert w["popularity_affinity"] == 0


def test_variants_do_not_mutate_base_and_base_is_noop():
    base = copy.deepcopy(CFG)
    for _, _, change in VARIANTS:
        c = copy.deepcopy(base)
        change(c)
    assert base == CFG
    c = copy.deepcopy(CFG)
    VARIANTS[0][2](c)
    assert c == CFG
