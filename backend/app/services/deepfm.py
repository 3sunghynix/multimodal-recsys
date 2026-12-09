"""DeepFM 랭커 (Guo et al., IJCAI 2017) — PyTorch 직접 구현 (명세 4-3 Stage 2 · 7절 "랭킹: PyTorch 직접 구현").

app.services.ranker의 특성(FEATURES, 고객 · 후보 상품 쌍)을 그대로 입력으로 쓴다. scikit-learn 분류기와 같은 인터페이스
(fit · predict_proba · classes_)라서 GBDT 자리에 그대로 들어간다 — 평가(recsys.ranker_eval) · 학습(recsys.ranker_train) ·
서빙(ranker.predict, joblib 저장)이 코드 변경 없이 같은 경로로 쓴다.

구조
  필드: 특성마다 하나. 수치 특성을 학습 데이터 분위수로 구간화한 범주 (결측은 전용 구간 0) — FM의 범주형 입력.
        (rule_rank 구간 × price_gap 구간처럼 "고객-상품 관계" 특성끼리의 2차 상호작용을 FM이 배운다)
  FM:   1차 = Σ w[구간], 2차 = ½ · Σ_k ((Σ_f v_fk)² − Σ_f v_fk²)
  Deep: [필드 임베딩 이어 붙임, 표준화한 원래 수치값] → MLP(64, 32, ReLU, dropout) → 1
  출력: σ(bias + 1차 + 2차 + Deep). 손실 = 이진 교차 엔트로피, Adam, 내부 검증 10% 로그손실로 조기 종료.

ONNX (보너스 3): export_onnx(경로)로 네트워크(구간 코드 · 표준화 값 → logit)를 내보낸다. 랭커 폴더에 model.onnx 가 있으면
services/ranker.py 가 attach_onnx 로 붙여 onnxruntime 으로 추론한다 (전처리는 numpy 그대로). 비교: recsys/ranker_onnx.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


try:
    import torch
    from torch import nn

    class _DeepFMNet(nn.Module):
        """모듈 수준 클래스 — joblib(pickle)로 저장해 서빙에서 읽을 수 있게."""

        def __init__(self, n_codes, emb_dim, n_fields, hidden, dropout):
            super().__init__()
            self.w = nn.Embedding(n_codes, 1)
            self.v = nn.Embedding(n_codes, emb_dim)
            nn.init.zeros_(self.w.weight)
            nn.init.normal_(self.v.weight, std=0.01)
            layers, d = [], n_fields * emb_dim + n_fields
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
            self.bias = nn.Parameter(torch.zeros(1))

        def forward(self, codes, dense):
            v = self.v(codes)                                            # (n, F, k)
            first = self.w(codes).sum(dim=(1, 2))
            second = 0.5 * ((v.sum(1) ** 2) - (v ** 2).sum(1)).sum(1)    # FM 2차 상호작용
            deep = self.mlp(torch.cat([v.flatten(1), dense], 1)).squeeze(1)
            return self.bias + first + second + deep
except ImportError:                                                      # torch 없는 환경 (테스트 importorskip)
    _DeepFMNet = None


ONNX_FILE = "model.onnx"


class DeepFMClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, n_bins: int = 16, emb_dim: int = 8, hidden: tuple = (64, 32), dropout: float = 0.1,
                 lr: float = 1e-3, weight_decay: float = 1e-6, batch_size: int = 1024, max_epochs: int = 30,
                 patience: int = 3, validation_fraction: float = 0.1, random_state: int = 42):
        self.n_bins, self.emb_dim, self.hidden, self.dropout = n_bins, emb_dim, hidden, dropout
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.max_epochs, self.patience, self.validation_fraction, self.random_state = max_epochs, patience, validation_fraction, random_state

    # ---- 전처리 (학습 데이터로 정하고 저장) ----
    def _fit_prep(self, X: np.ndarray) -> None:
        self.edges_, self.mean_, self.std_ = [], [], []
        for j in range(X.shape[1]):
            col = X[:, j][np.isfinite(X[:, j])]
            if col.size == 0:
                self.edges_.append(np.zeros(0)); self.mean_.append(0.0); self.std_.append(1.0)
                continue
            self.edges_.append(np.unique(np.quantile(col, np.linspace(0, 1, self.n_bins + 1)[1:-1])))
            self.mean_.append(float(col.mean())); self.std_.append(float(col.std()) or 1.0)
        sizes = [len(e) + 2 for e in self.edges_]                        # 구간 len(e)+1개 + 결측 1개
        self.offsets_ = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64)
        self.n_codes_ = int(sum(sizes))

    def _transform(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        codes = np.zeros(X.shape, np.int64)
        dense = np.zeros(X.shape, np.float32)
        for j in range(X.shape[1]):
            ok = np.isfinite(X[:, j])
            codes[ok, j] = np.searchsorted(self.edges_[j], X[ok, j], side="right") + 1
            dense[ok, j] = (X[ok, j] - self.mean_[j]) / self.std_[j]
        return codes + self.offsets_[None, :], np.clip(dense, -10, 10)

    def _net(self, n_fields: int):
        return _DeepFMNet(self.n_codes_, self.emb_dim, n_fields, tuple(self.hidden), self.dropout)

    # ---- sklearn 인터페이스 ----
    def fit(self, X, y):
        import torch
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y).astype(np.float32)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        self._fit_prep(X)
        codes, dense = self._transform(X)
        perm = rng.permutation(len(y))
        n_va = max(int(len(y) * self.validation_fraction), 1)
        va, tr = perm[:n_va], perm[n_va:]
        tc, td, ty = (torch.from_numpy(a) for a in (codes, dense, y))
        self.net_ = self._net(X.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        best, best_state, bad, self.n_iter_ = np.inf, None, 0, 0
        for epoch in range(self.max_epochs):
            self.net_.train()
            order = torch.from_numpy(rng.permutation(tr))
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net_(tc[b], td[b]), ty[b])
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                vb = torch.from_numpy(va)
                vloss = float(loss_fn(self.net_(tc[vb], td[vb]), ty[vb]))
            self.n_iter_ = epoch + 1
            if vloss < best - 1e-5:
                best, bad = vloss, 0
                best_state = {k: t.detach().clone() for k, t in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.best_val_logloss_ = best
        self.net_.eval()
        return self

    # ---- ONNX ----
    def export_onnx(self, path) -> None:
        """학습된 네트워크를 ONNX 로 (입력 codes int64 (n, F) · dense float32 (n, F), 출력 logit (n,), 행 수 가변)."""
        import torch
        n_f = self.n_features_in_
        codes = torch.zeros((2, n_f), dtype=torch.int64) + torch.from_numpy(self.offsets_)[None, :]
        dense = torch.zeros((2, n_f), dtype=torch.float32)
        self.net_.eval()
        torch.onnx.export(self.net_, (codes, dense), str(path), input_names=["codes", "dense"], output_names=["logit"],
                          dynamic_axes={"codes": {0: "n"}, "dense": {0: "n"}, "logit": {0: "n"}}, opset_version=17)

    def attach_onnx(self, path, threads: int = 1) -> None:
        """이후 추론을 onnxruntime 으로. 세션은 pickle 하지 않는다 (__getstate__)."""
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = threads
        self._ort = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def detach_onnx(self) -> None:
        self._ort = None

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_ort", None)
        return state

    def decision_function(self, X):
        codes, dense = self._transform(X)
        if getattr(self, "_ort", None) is not None:
            return self._ort.run(None, {"codes": codes, "dense": dense})[0].astype(np.float64)
        import torch
        with torch.no_grad():
            return self.net_(torch.from_numpy(codes), torch.from_numpy(dense)).numpy()

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.stack([1 - p, p], axis=1)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
