"""시뮬레이터 보정 2단계 (simulator.calibrate_behavior) — 세션 쌍 확률 · 배정 · 검증 손실."""
import numpy as np
import pandas as pd

from simulator.calibrate_behavior import assign, logloss, pair_rates, rates


def test_pair_rates_same_session_conditionals():
    e = pd.DataFrame({"visitorid": [1, 1, 1, 1, 2], "session": [10, 10, 10, 11, 20], "itemid": [5, 5, 5, 6, 5],
                      "event": ["view", "addtocart", "transaction", "view", "view"]})
    r = rates(pair_rates(e))
    assert r["view_pairs"] == 3 and abs(r["cart_probability"] - 1 / 3) < 1e-9
    assert r["cart_pairs"] == 1 and r["purchase_probability"] == 1.0


def test_assign_priority_and_unassigned():
    v = pd.DataFrame({"views": [5, 50, 3, 4], "buys": [3, 0, 1, 0], "repeat_share": [0.7, np.nan, 0.0, np.nan],
                      "first_session_buy_share": [1.0, np.nan, 1.0, np.nan], "breadth": [0.0, np.nan, 0.0, np.nan],
                      "deliberate_share": [0.0, np.nan, 0.0, np.nan], "buy_per_view": [0.6, 0.0, 0.33, 0.0],
                      "pop_pct": [0.1, 0.2, 0.3, 0.99]})
    p = assign(v)
    assert p.iloc[0] == "practical"                    # 실용주의가 충동구매보다 우선
    assert p.iloc[1] == "window_shopper" and p.iloc[3] == "trendsetter"


def test_logloss_prefers_correct_rate():
    y = [1, 0, 0, 0]
    assert logloss(y, [0.25] * 4) < logloss(y, [0.6] * 4)


def test_shrink_pulls_small_groups_toward_prior():
    from simulator.calibrate_behavior import shrink
    group = {"small": {"view_pairs": 100, "cart_pairs": 10, "cart_probability": 0.1, "purchase_probability": 0.9},
             "big": {"view_pairs": 100000, "cart_pairs": 10000, "cart_probability": 0.1, "purchase_probability": 0.9}}
    prior = {"cart_probability": 0.04, "purchase_probability": 0.4}
    s = shrink(group, prior)
    assert prior["purchase_probability"] < s["small"]["purchase_probability"] < s["big"]["purchase_probability"] < 0.9
    assert abs(s["big"]["cart_probability"] - 0.1) < 0.001
