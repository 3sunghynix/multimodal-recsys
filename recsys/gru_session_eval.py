"""GRU 세션 인코더 vs 평균 baseline — 오프라인 비교 (발표 요구 사항).

baseline: recsys.ume (UME) 에서 user tower 가 입력으로 이력 평균을 받는다.
treatment: recsys.gru_session.train — user tower 를 GRU 로 교체, item tower · 손실 · 데이터는 동일.

같은 데이터 · 같은 split · 같은 item tower 구조 → 순수 "GRU vs mean" 비교.

실행 (저장소 루트, dev_subset):
    py -3.11 -m recsys.gru_session_eval --data data/dev_subset --embed data/embeddings/v2 \
        --source amazon --modality text --epochs 6

출력: GRU AUC · recall@50 · NDCG@50 vs 평균 baseline. 발표 자료 수치 1개.

데이터 규격 (dev_subset):
    events.parquet : user_id · item_id · type · ts · split (train · valid · test)
    catalog.parquet : item_id → source · row (embeddings/v2 색인 행)
    {text,image}_pca256.npy : (N, 256) PCA 256 임베딩 (서비스와 같은 공간)

주의: dev_subset 은 2k 상품으로 축소된 샘플. 전체 카탈로그 (10만) 결과는 Colab/trainer 환경에서.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def load_dev_subset(data_dir: Path, embed_dir: Path, source: str, modality: str):
    """dev_subset 데이터 → (X, train_seq, valid_users). X: (n_items, d) 임베딩."""
    from recsys.ume import build_sequences

    events = pd.read_parquet(data_dir / "events.parquet")
    events = events[events.source == source].copy()
    events["feedback"] = events.get("feedback", pd.Series(1.0, index=events.index)).fillna(1.0)

    cat = pd.read_parquet(embed_dir / "catalog.parquet")
    cat = cat[cat.source == source][["item_id", "row"]].drop_duplicates("item_id").reset_index(drop=True)
    row_by_item = dict(zip(cat.item_id.values, cat.row.values))

    mat = np.load(embed_dir / f"{modality}_pca256.npy", mmap_mode="r")
    n_items = int(events.item_id.max()) + 1
    X = np.zeros((n_items, mat.shape[1]), np.float32)
    for iid, row in row_by_item.items():
        if iid < n_items:
            X[iid] = mat[row]

    train = events[events.split == "train"].reset_index(drop=True)
    seq = build_sequences(train, max_hist=50)

    # valid 사용자 리스트 — 첫 valid 이벤트를 "정답" 으로, 그 전 train 이력을 입력으로
    valid = events[events.split == "valid"].sort_values(["user_id", "ts"]).reset_index(drop=True)
    valid_pos = valid.groupby("user_id").head(1)                 # 고객마다 첫 valid 이벤트
    train_by_user = train.sort_values("ts").groupby("user_id").item_id.apply(list).to_dict()
    eval_set: list[tuple[np.ndarray, int]] = []
    for _, r in valid_pos.iterrows():
        hist = train_by_user.get(r.user_id, [])
        if len(hist) == 0 or X[int(r.item_id)].sum() == 0:
            continue
        hist_ids = np.array([h for h in hist if X[int(h)].sum() > 0][-50:], np.int64)
        if len(hist_ids) == 0:
            continue
        eval_set.append((hist_ids, int(r.item_id)))
    return X, seq, eval_set, n_items


def train_mean_baseline(X: np.ndarray, seq, p: dict, device: str, log=print):
    """비교용 baseline = recsys.ume.train_tower (이력 평균). 같은 데이터 · 같은 하이퍼파라미터."""
    from recsys.ume import train_tower
    ume_p = {**p, "negatives": "inbatch"}                        # GRU 와 같은 손실
    return train_tower(X, seq, ume_p, device, feedback_weight=True, log=log)


def evaluate_mean(net: dict, X: np.ndarray, eval_set, device: str, k: int = 50, n_neg: int = 100, seed: int = 42):
    """평균 baseline 평가 — recsys.gru_session.evaluate 와 같은 계산, user 쪽만 평균."""
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    user, item = net["user"], net["item"]
    Xt = torch.from_numpy(X).to(device)
    with torch.no_grad():
        bs = 4096
        chunks = []
        for s in range(0, Xt.shape[0], bs):
            chunks.append(F.normalize(item(Xt[s:s + bs]), dim=1).cpu().numpy())
        V = np.concatenate(chunks, 0)

    hits, dcgs, y_true, y_score = 0, [], [], []
    for hist_ids, pos_id in eval_set:
        mean_vec = X[hist_ids].mean(0, dtype=np.float32)
        with torch.no_grad():
            u = F.normalize(user(torch.from_numpy(mean_vec).unsqueeze(0).to(device)), dim=1).cpu().numpy()[0]
        scores = V @ u
        topk = np.argpartition(-scores, k)[:k]
        if pos_id in topk:
            hits += 1
            rank = int(np.sum(scores > scores[pos_id]))
            dcgs.append(1.0 / np.log2(rank + 2) if rank < k else 0.0)
        else:
            dcgs.append(0.0)
        negs = rng.choice(X.shape[0], size=n_neg * 2, replace=False)
        negs = [x for x in negs if x != pos_id and X[x].sum() > 0][:n_neg]
        if len(negs) < 10:
            continue
        y_true.extend([1] + [0] * len(negs))
        y_score.extend([scores[pos_id]] + [scores[x] for x in negs])

    from recsys.gru_session import EvalResult
    return EvalResult(auc=float(roc_auc_score(y_true, y_score)) if y_true else float("nan"),
                      recall_at_50=hits / max(len(eval_set), 1),
                      ndcg_at_50=float(np.mean(dcgs)) if dcgs else 0.0,
                      n_eval=len(eval_set))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/dev_subset"))
    ap.add_argument("--embed", type=Path, default=Path("data/embeddings/v2"))
    ap.add_argument("--source", default="amazon")
    ap.add_argument("--modality", default="text", choices=["text", "image"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("docs/project/gru_session_eval.json"))
    args = ap.parse_args()

    from recsys.gru_session import DEFAULT, evaluate, train

    print(f"[load] source={args.source} modality={args.modality}")
    X, seq, eval_set, n_items = load_dev_subset(args.data, args.embed, args.source, args.modality)
    print(f"  items {n_items} · train samples {len(seq.samples())} · valid eval set {len(eval_set)}")

    p = {**DEFAULT, "epochs": args.epochs}

    print(f"\n[train] GRU session encoder (hidden={p['hidden']} · layers={p['num_layers']} · epochs={p['epochs']})")
    t0 = time.time()
    gru_net = train(X, seq, p, device=args.device)
    gru_train_s = time.time() - t0
    print(f"  done ({gru_train_s:.1f}s)")

    print(f"\n[train] Mean baseline (recsys.ume.train_tower, 같은 하이퍼파라미터)")
    t0 = time.time()
    mean_net = train_mean_baseline(X, seq, p, device=args.device)
    mean_train_s = time.time() - t0
    print(f"  done ({mean_train_s:.1f}s)")

    print(f"\n[eval] offline (valid split, n={len(eval_set)} users)")
    gru_r = evaluate(gru_net, X, seq, eval_set, n_items, device=args.device)
    mean_r = evaluate_mean(mean_net, X, eval_set, device=args.device)

    print(f"\n{'':20}{'mean baseline':>18}{'GRU session':>18}{'delta':>12}")
    for name, g, m in [("AUC", gru_r.auc, mean_r.auc),
                        ("recall@50", gru_r.recall_at_50, mean_r.recall_at_50),
                        ("NDCG@50", gru_r.ndcg_at_50, mean_r.ndcg_at_50)]:
        d = g - m
        print(f"{name:<20}{m:>18.4f}{g:>18.4f}{d:>+12.4f}")

    out = {"source": args.source, "modality": args.modality, "n_items": n_items, "n_eval": len(eval_set),
           "epochs": args.epochs, "hyperparams": p,
           "gru": {"auc": gru_r.auc, "recall_at_50": gru_r.recall_at_50, "ndcg_at_50": gru_r.ndcg_at_50,
                   "train_s": gru_train_s},
           "mean_baseline": {"auc": mean_r.auc, "recall_at_50": mean_r.recall_at_50, "ndcg_at_50": mean_r.ndcg_at_50,
                             "train_s": mean_train_s}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[save] {args.out}")


if __name__ == "__main__":
    main()
