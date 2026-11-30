"""명세 지표 리포트 (recsys.spec_eval) — DB 없이 분할 · 상위 k · 요약만."""
import numpy as np
import pandas as pd
import pytest

from recsys.spec_eval import SPEC, split_811, summarize, top_k


def _events(n=100, users=20, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.Timestamp("2020-09-01") + pd.to_timedelta(np.sort(rng.integers(0, 30 * 24, n)), unit="h")
    return pd.DataFrame({"user_id": rng.integers(0, users, n), "item_id": rng.integers(0, 60, n), "ts": ts})


def test_split_811_is_time_based_and_8_1_1():
    ev = _events(1000, 100)
    hist, users, truth, b = split_811(ev)
    assert b["events"]["train"] + b["events"]["valid"] + b["events"]["test"] == 1000
    assert 0.78 <= b["events"]["train"] / 1000 <= 0.82 and 0.08 <= b["events"]["test"] / 1000 <= 0.12
    assert hist.ts.max() <= pd.Timestamp(b["valid_end"]) < ev[ev.ts > pd.Timestamp(b["valid_end"])].ts.min()
    assert set(users) <= set(hist.user_id) and set(truth.user_id) == set(users)


def test_split_keeps_same_timestamp_together():
    ev = _events(200, 30)
    ev.loc[175:, "ts"] = ev.ts.iloc[179]            # 경계 근처 같은 시각 묶음
    _, _, _, b = split_811(ev)
    cut = pd.Timestamp(b["valid_end"])
    assert not ((ev.ts == cut).any() and (ev.ts[ev.ts > cut] == cut).any())


def test_split_samples_users_with_seed():
    ev = _events(5000, 2000)
    _, u1, _, _ = split_811(ev, max_users=50)
    _, u2, _, _ = split_811(ev, max_users=50)
    assert len(u1) == 50 and (u1 == u2).all()


def test_top_k_orders_by_score():
    S = np.array([[0.1, 0.9, 0.5, 0.7], [1.0, 0.0, 0.2, -np.inf]])
    assert top_k(S, 3).tolist() == [[1, 3, 2], [0, 2, 1]]


def test_summarize_metrics_and_spec_flags():
    users = np.array([1, 2])
    truth = pd.DataFrame({"user_id": [1, 2], "item_id": [5, 7]})
    good = np.array([[5] + list(range(100, 399)), [7] + list(range(400, 699))])
    bad = np.array([list(range(100, 400)), list(range(400, 700))])
    out = summarize({"popularity": bad, "ume": good}, users, truth, n_items=1000)
    assert out["ume"]["hitrate@50"] == 1.0 and out["ume"]["ndcg@50"] == 1.0 and out["popularity"]["hitrate@50"] == 0.0
    assert out["ume"]["coverage@50"] == pytest.approx(100 / 1000)
    assert out["ume"]["meets_spec"]["hitrate@50"] and not out["ume"]["meets_spec"]["coverage@50"]
    assert set(out["ume"]["meets_spec"]) == set(SPEC)
    assert out["ume_vs"]["popularity"]["hitrate@50"]["diff"] == 1.0
