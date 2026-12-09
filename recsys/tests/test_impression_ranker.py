"""노출 후 비클릭 랭커 실험 (recsys.impression_ranker)의 요청별 클릭 NDCG.
서빙 DB 구조(backend/app)가 필요해 api 컨테이너에서 돈다 (test_retrain.py와 같은 방법)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("app.db")
pytest.importorskip("torch")

from recsys.impression_ranker import ndcg_per_request  # noqa: E402


def _df(rows):
    return pd.DataFrame(rows, columns=["request_id", "clicked"])


def test_ndcg_perfect_and_reversed():
    d = _df([("r1", 0), ("r1", 0), ("r1", 1)])
    assert ndcg_per_request(d, np.array([0.1, 0.2, 0.9])).tolist() == [1.0]
    assert ndcg_per_request(d, np.array([0.9, 0.8, 0.1]))[0] == pytest.approx(0.5)     # 3위 → 1 / log2(4)


def test_ndcg_skips_requests_without_click_or_single_item():
    d = _df([("a", 0), ("a", 0), ("b", 1), ("c", 1), ("c", 0)])
    out = ndcg_per_request(d, np.array([1, 2, 3, 2, 1], float))
    assert out.tolist() == [1.0]                                                         # c만 남는다


def test_ndcg_ideal_counts_all_clicks():
    d = _df([("r", 1), ("r", 0), ("r", 1)])
    got = ndcg_per_request(d, np.array([3, 2, 1], float))[0]                            # 1위 · 3위 클릭
    assert got == pytest.approx((1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3)))


def test_last_session_parsed_as_number():
    """#116 리뷰: 세션 번호를 문자열로 비교하면 s10 < s2 — 숫자로 파싱해 마지막 세션을 고른다."""
    sid = pd.Series(["r:c1:s2", "r:c1:s10", "r:c2:s0"])
    no = sid.str.rsplit(":s", n=1).str[1].astype(int)
    last = no == no.groupby(pd.Series([1, 1, 2])).transform("max")
    assert last.tolist() == [False, True, True]


def test_part_a_variant_without_clicks_has_no_auc(monkeypatch):
    """#116 리뷰: 한 그룹의 시험 노출에 클릭이 0이면 AUC · NDCG를 None으로 (roc_auc_score 예외 방지)."""
    import recsys.impression_ranker as m
    rng = np.random.default_rng(0)
    rows = []
    for u in range(40):
        for s in range(2):
            for p in range(5):
                v = "A" if u < 20 else "B"
                clicked = int(v == "A" and rng.random() < 0.3)
                rows.append((f"r{u}-{s}", u, f"run:c{u}:s{s}", p + 1, v, 1, clicked))
    imp = pd.DataFrame(rows, columns=["request_id", "user_id", "session_id", "position", "variant", "model_version_id", "clicked"])
    F = rng.normal(size=(len(imp), len(m.FEATURES))).astype(np.float32)
    S = rng.normal(size=len(imp)).astype(np.float32)
    out, _, _ = m.part_a(None, imp, F, S, None, np.random.default_rng(0))
    assert out["by_variant"]["B"]["auc"] is None and out["by_variant"]["B"]["ndcg@10"] is None
    assert out["by_variant"]["A"]["auc"] is not None
