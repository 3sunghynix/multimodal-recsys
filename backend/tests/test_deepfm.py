"""DeepFM 랭커 (app.services.deepfm) — 합성 데이터로 학습 · 저장 · 결측 처리."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from app.services.deepfm import DeepFMClassifier  # noqa: E402


def _data(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    X[rng.random(n) < 0.1, 2] = np.nan                     # 결측 (days_since_bought처럼)
    logit = 1.5 * X[:, 0] - 1.0 * X[:, 1] + 1.2 * (X[:, 0] * X[:, 3] > 0)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


def test_deepfm_learns_and_beats_chance():
    from sklearn.metrics import roc_auc_score
    X, y = _data()
    m = DeepFMClassifier(max_epochs=8, random_state=42).fit(X[:5000], y[:5000])
    p = m.predict_proba(X[5000:])
    assert p.shape == (1000, 2) and np.allclose(p.sum(1), 1)
    assert roc_auc_score(y[5000:], p[:, 1]) > 0.75
    assert m.n_iter_ >= 1 and list(m.classes_) == [0, 1]


def test_deepfm_is_deterministic_and_survives_joblib(tmp_path):
    import joblib
    X, y = _data(2000)
    a = DeepFMClassifier(max_epochs=3, random_state=7).fit(X, y)
    b = DeepFMClassifier(max_epochs=3, random_state=7).fit(X, y)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))
    joblib.dump(a, tmp_path / "m.joblib")
    c = joblib.load(tmp_path / "m.joblib")
    assert np.allclose(a.predict_proba(X[:50]), c.predict_proba(X[:50]))


def test_deepfm_handles_all_nan_and_unseen_values():
    X, y = _data(1500)
    X[:, 1] = np.nan                                        # 값이 없는 열
    m = DeepFMClassifier(max_epochs=2).fit(X, y)
    Z = X[:10].copy()
    Z[:, 0] = 1e6                                           # 학습 범위 밖 값 → 마지막 구간
    assert np.isfinite(m.predict_proba(Z)).all()
