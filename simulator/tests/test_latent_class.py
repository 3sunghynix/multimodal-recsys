"""잠재 클래스 로지스틱 (simulator.latent_class) — 합성 데이터에서 유형 비율 · 계수 복원."""
import numpy as np
import pytest

from simulator.latent_class import em, posterior


def _synthetic(rng, n=600, rows=60):
    true = (rng.random(n) < 0.3).astype(int)                       # 30%는 유형 1
    X = rng.random((n * rows, 2))
    g = np.repeat(np.arange(n), rows)
    beta = np.where(true[g] == 1, 5 * X[:, 1], 5 * X[:, 0]) - 3
    y = (rng.random(len(g)) < 1 / (1 + np.exp(-beta))).astype(float)
    return X, y, g, n, true


def test_em_recovers_two_class_shares():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    X, y, g, n, true = _synthetic(rng)
    betas, pi, resp, _ = em(X, y, g, n, 2, np.random.default_rng(1))
    minor = int(np.argmin(pi))
    assert abs(pi[minor] - 0.3) < 0.07
    assert ((resp.argmax(1) == minor) == (true == 1)).mean() > 0.85
    assert betas[minor][2] > betas[minor][1]                        # 소수 유형은 두 번째 특성 선호


def test_posterior_normalizes_and_uses_prior():
    post = posterior(np.array([[0.0, 0.0], [-1.0, -5.0]]), np.array([0.8, 0.2]))
    assert np.allclose(post.sum(1), 1) and np.isclose(post[0, 0], 0.8) and post[1, 0] > 0.95
