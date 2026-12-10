"""GRU 세션 인코더 — 발표 요구 사항 "세션 인코더 (GRU 또는 Transformer)" 대응.

왜 GRU 인가 (baseline = 세션 클릭 평균)
  현재 UME 는 고객 벡터 입력으로 이력 **평균** 을 쓴다 (recsys/ume.py).
  세션 클릭이 있으면 (1 − w) · 이력 평균 + w · 세션 평균 으로 섞는다 (ume.py:77).
  평균은 순서 정보 (최근 vs 과거) · 관심 변화를 날린다. GRU 는 순서를 유지하며 압축한다.

구조
  입력: (B, Lmax, d) 아이템 임베딩 시퀀스 (시간순, padding 0) + lengths (B,)
  처리: Linear d→hidden → GRU(hidden, hidden, num_layers) → 마지막 hidden state
  출력: Linear hidden→d_out → L2 정규화 — 상품 타워와 같은 공간 (내적 = 유사도)

학습
  batch in-batch negatives (recsys.ume.train_tower 와 같은 방식, temperature 0.05)
  item tower 는 UME 와 같은 MLP (recsys/ume._mlp 재사용). user 쪽만 GRU 로 교체.
  데이터: recsys.ume.build_sequences 그대로 (긍정 이벤트, 같은 시각 이력 제외)

offline 비교 (recsys.gru_session.evaluate)
  valid 분할에서 recall@50 · NDCG@50 · AUC — UME 평균 user tower vs GRU user tower 상품 타워 공유.
  AUC: 각 valid 이벤트마다 양성 상품(정답) · 음성 상품(random 100개) 점수 비교.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT = dict(hidden=256, emb_dim=128, dropout=0.1, lr=5e-4, weight_decay=0.0, temperature=0.05,
               batch_size=1024, epochs=6, max_hist=50, num_layers=1, seed=42)


def _gru(d_in: int, p: dict):
    """GRU 세션 인코더 모듈 — (B, Lmax, d_in) + lengths → (B, emb_dim) L2."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GRUEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj_in = nn.Linear(d_in, p["hidden"])
            self.gru = nn.GRU(p["hidden"], p["hidden"], num_layers=p["num_layers"],
                              batch_first=True, dropout=p["dropout"] if p["num_layers"] > 1 else 0.0)
            self.proj_out = nn.Linear(p["hidden"], p["emb_dim"])

        def forward(self, x: "torch.Tensor", lengths: "torch.Tensor") -> "torch.Tensor":
            """x: (B, Lmax, d_in) float, lengths: (B,) int64 — 1 이상."""
            z = F.relu(self.proj_in(x))                         # (B, Lmax, hidden)
            packed = nn.utils.rnn.pack_padded_sequence(z, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, h = self.gru(packed)                             # h: (num_layers, B, hidden)
            out = self.proj_out(h[-1])                          # (B, emb_dim)
            return F.normalize(out, dim=1)

    return GRUEncoder()


def _item_tower(d_in: int, p: dict):
    """UME 와 같은 상품 MLP (recsys.ume._mlp). Two-Tower 쪽 비교 공정성."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(d_in, p["hidden"]), nn.ReLU(), nn.Dropout(p["dropout"]),
                         nn.Linear(p["hidden"], p["emb_dim"]))


def _pad_histories(flat: np.ndarray, start: np.ndarray, end: np.ndarray, X: np.ndarray, max_hist: int):
    """(indices, lengths) → (B, Lmax, d) padded + (B,) lengths. 결과는 np, device 이동은 호출자."""
    lens = np.clip(end - start, 1, max_hist).astype(np.int64)
    B = len(start)
    Lmax = int(lens.max())
    d = X.shape[1]
    out = np.zeros((B, Lmax, d), np.float32)
    for i, (s, e) in enumerate(zip(start, end)):
        hist = flat[s:e][-max_hist:]                            # 최근 max_hist 개
        out[i, :len(hist)] = X[hist]
    return out, lens


def train(X: np.ndarray, seq, p: dict, device: str = "cpu", log=print, init: dict | None = None) -> dict:
    """GRU 세션 인코더 + 상품 타워 학습. 반환: {"user": GRUEncoder, "item": MLP}.
    seq: recsys.ume.build_sequences 결과. X: (n_items, d) item features."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(p["seed"])
    rng = np.random.default_rng(p["seed"])

    Xt = torch.from_numpy(X).to(device)
    sid = seq.samples()
    starts, ends = seq.start[sid], seq.end[sid]
    labels = torch.from_numpy(seq.items[sid]).to(device)
    w = torch.from_numpy(seq.weight[sid]).to(device)

    user = _gru(X.shape[1], p).to(device)
    item = _item_tower(X.shape[1], p).to(device)
    if init is not None:
        for name, net in (("user", user), ("item", item)):
            net.load_state_dict({k: torch.from_numpy(np.asarray(init[f"{name}.{k}"])) for k in net.state_dict()})
    opt = torch.optim.Adam(list(user.parameters()) + list(item.parameters()), lr=p["lr"], weight_decay=p["weight_decay"])

    n, bs = len(sid), p["batch_size"]
    for epoch in range(p["epochs"]):
        user.train(); item.train()
        order = rng.permutation(n)
        total = 0.0
        t0 = time.time()
        for s in range(0, n, bs):
            b = order[s:s + bs]
            hist_pad, lens = _pad_histories(seq.items, starts[b], ends[b], X, p["max_hist"])
            hist_t = torch.from_numpy(hist_pad).to(device)
            lens_t = torch.from_numpy(lens).to(device)
            u = user(hist_t, lens_t)
            v = F.normalize(item(Xt[labels[b]]), dim=1)
            # in-batch negatives (recsys.ume.train_tower 와 같은 구조)
            logits = u @ v.T / p["temperature"]
            same = labels[b][None, :] == labels[b][:, None]
            same.fill_diagonal_(False)
            logits = logits.masked_fill(same, -1e4)
            target = torch.arange(len(b), device=device)
            ce = F.cross_entropy(logits, target, reduction="none")
            loss = (ce * w[b]).sum() / w[b].sum()
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        log(f"  epoch {epoch + 1}/{p['epochs']}  loss {total / n:.4f}  ({time.time() - t0:.1f}s)")
    user.eval(); item.eval()
    return {"user": user, "item": item}


@dataclass
class EvalResult:
    auc: float                      # pairwise AUC (positive vs 100 random negatives)
    recall_at_50: float
    ndcg_at_50: float
    n_eval: int


def evaluate(net: dict, X: np.ndarray, eval_seq, X_test_users: list[tuple[np.ndarray, int]],
             n_items: int, device: str, k: int = 50, n_neg: int = 100, seed: int = 42) -> EvalResult:
    """offline 비교. net: train() 결과. X_test_users: [(hist_item_ids, positive_item_id), ...].
    - AUC: 양성 vs n_neg 개 random negative 점수 중 양성이 더 큰 쌍 비율 (0.5 = 무작위, 1.0 = 완벽)
    - recall@k · NDCG@k: 전체 카탈로그에서 양성이 상위 k 안에 들어오는지"""
    import torch
    from sklearn.metrics import roc_auc_score                   # 교과서 pairwise AUC
    rng = np.random.default_rng(seed)

    user, item = net["user"], net["item"]
    Xt = torch.from_numpy(X).to(device)
    V = _normalize_item_vecs(item, Xt, device)

    hits = 0
    dcgs = []
    y_true, y_score = [], []
    for hist_ids, pos_id in X_test_users:
        if len(hist_ids) == 0 or X[pos_id].sum() == 0:
            continue
        # user vector
        hist_pad = np.zeros((1, max(len(hist_ids), 1), X.shape[1]), np.float32)
        hist_pad[0, :len(hist_ids)] = X[hist_ids]
        lens = torch.tensor([max(len(hist_ids), 1)], dtype=torch.int64)
        with torch.no_grad():
            u = user(torch.from_numpy(hist_pad).to(device), lens).cpu().numpy()[0]
        scores = V @ u
        # recall @ k
        topk = np.argpartition(-scores, k)[:k]
        if pos_id in topk:
            hits += 1
            rank = int(np.sum(scores > scores[pos_id]))
            if rank < k:
                dcgs.append(1.0 / np.log2(rank + 2))
            else:
                dcgs.append(0.0)
        else:
            dcgs.append(0.0)
        # AUC: positive vs random negatives
        negs = rng.choice(n_items, size=n_neg * 2, replace=False)
        negs = [x for x in negs if x != pos_id and X[x].sum() > 0][:n_neg]
        if len(negs) < 10:
            continue
        pair_scores = [scores[pos_id]] + [scores[x] for x in negs]
        y_true.extend([1] + [0] * len(negs))
        y_score.extend(pair_scores)

    n = len(X_test_users)
    auc = float(roc_auc_score(y_true, y_score)) if y_true else float("nan")
    return EvalResult(auc=auc, recall_at_50=hits / max(n, 1), ndcg_at_50=float(np.mean(dcgs)) if dcgs else 0.0, n_eval=n)


def _normalize_item_vecs(item_net, Xt, device):
    """item tower 통과 + L2 정규화 → numpy."""
    import torch
    import torch.nn.functional as F
    chunks = []
    bs = 4096
    with torch.no_grad():
        for s in range(0, Xt.shape[0], bs):
            v = item_net(Xt[s:s + bs])
            chunks.append(F.normalize(v, dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)
