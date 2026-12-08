"""Two-Tower 부정 예시 옵션: 배치 내(기본) · 무작위 1:4 둘 다 학습되고, 무작위 쪽도 정답 상품을 위로 올린다."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from recsys.ume import DEFAULT, build_sequences, recommend, tower_vectors, train_tower  # noqa: E402


def _data(n_items=200, n_users=150, d=16, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.array_split(np.arange(n_items - 5), 10)          # 고객은 한 묶음 안에서만 산다
    centers = rng.normal(size=(10, d))
    X = rng.normal(size=(n_items, d)).astype(np.float32)          # 묶음 = 콘텐츠 공간의 군집 (ID 없는 타워가 배울 수 있게)
    for g, rows in enumerate(groups):
        X[rows] = 0.6 * X[rows] + centers[g]
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    X[-5:] = 0                                                   # 임베딩 없는 상품 (무작위 부정 후보에서 빠져야 함)
    rows = []
    for u in range(n_users):
        g = groups[u % 10]
        for t, i in enumerate(rng.choice(g, 6, replace=False)):
            rows.append((u, int(i), pd.Timestamp("2020-01-01") + pd.Timedelta(days=t), 1.0))
    ev = pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "feedback"])
    return X, ev, groups


@pytest.mark.parametrize("extra", [{"negatives": "inbatch"}, {"negatives": "random", "n_neg": 4}])
def test_towers_learn_with_both_negative_schemes(extra):
    X, ev, groups = _data()
    p = {**DEFAULT, "epochs": 15, "batch_size": 64, "hidden": 32, "emb_dim": 16, **extra}
    seq = build_sequences(ev, p["max_hist"])
    model = train_tower(X, seq, p, "cpu", log=lambda *_: None)
    users = np.arange(150)
    U = tower_vectors(model, X, seq, users, np.arange(len(X)), p["max_hist"], "cpu")
    rec = recommend({"text": U[0]}, {"text": U[1]}, np.arange(len(X)), 10, "cpu")
    same = np.mean([np.isin(rec[u], groups[u % 10]).mean() for u in users])
    assert same > 0.5, same                                       # 무작위면 0.1


def test_unknown_negative_scheme_rejected():
    X, ev, _ = _data()
    seq = build_sequences(ev, 50)
    with pytest.raises(AssertionError):
        train_tower(X, seq, {**DEFAULT, "epochs": 1, "negatives": "hard"}, "cpu", log=lambda *_: None)
