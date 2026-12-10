"""GRU 세션 인코더 — 단위 테스트. 작은 랜덤 데이터로 모듈이 돌아가는지만 확인."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_gru_forward_matches_output_shape_and_is_l2_normalized():
    """GRU encoder 가 (B, L, d) → (B, emb_dim) L2 정규화 벡터를 돌려준다."""
    from recsys.gru_session import DEFAULT, _gru
    p = {**DEFAULT, "hidden": 32, "emb_dim": 16, "num_layers": 1, "dropout": 0.0}
    net = _gru(d_in=8, p=p).eval()
    x = torch.randn(4, 5, 8)
    lens = torch.tensor([5, 3, 4, 1], dtype=torch.int64)
    with torch.no_grad():
        out = net(x, lens)
    assert out.shape == (4, 16)
    norms = out.norm(dim=1).numpy()
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_gru_training_reduces_loss_on_synthetic_data():
    """소형 Two-Tower: 같은 임베딩을 이력과 정답에 공유하면 GRU 가 정답을 상위로 올려야 한다 (loss ↓)."""
    import pandas as pd
    from recsys.gru_session import DEFAULT, train
    from recsys.ume import build_sequences

    rng = np.random.default_rng(0)
    n_items, d = 50, 16
    X = rng.normal(size=(n_items, d)).astype(np.float32)

    # 사용자 8명, 각자 3~5개 구매 (feedback=1, 시간 분리)
    rows = []
    for u in range(8):
        n = rng.integers(3, 6)
        for t in range(n):
            rows.append({"user_id": u, "item_id": int(rng.integers(n_items)),
                         "ts": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=10 * u + t),
                         "feedback": 1.0})
    seq = build_sequences(pd.DataFrame(rows), max_hist=10)

    p = {**DEFAULT, "epochs": 3, "hidden": 32, "emb_dim": 16, "batch_size": 8, "num_layers": 1}
    losses: list[float] = []
    net = train(X, seq, p, device="cpu", log=lambda s: losses.append(float(s.split("loss")[1].split()[0])))
    assert len(losses) == 3
    assert losses[-1] <= losses[0] + 0.01                       # 손실이 유지 또는 하락
    # 모델 두 쪽 모두 반환
    assert set(net) == {"user", "item"}


def test_pad_histories_respects_max_hist_and_lengths():
    from recsys.gru_session import _pad_histories
    flat = np.arange(20, dtype=np.int64)
    X = np.ones((20, 4), np.float32)
    # 사용자 1: hist [0,1,2] (3개), 사용자 2: hist [10..19] (10개)
    pad, lens = _pad_histories(flat, start=np.array([0, 10]), end=np.array([3, 20]), X=X, max_hist=5)
    # Lmax = 5 (max_hist 로 자름), 길이는 (3, 5)
    assert pad.shape == (2, 5, 4) and lens.tolist() == [3, 5]
    # 사용자 1: 앞 3자리 채움, 나머지 0 padding
    assert pad[0, :3].sum() > 0 and pad[0, 3:].sum() == 0
    # 사용자 2: 5자리 전부 채움 (최근 5개 = [15..19])
    assert pad[1].sum() > 0
