"""공정 비교 변형 — item tower 공유.

문제: recsys.gru_session_eval 은 두 모델이 **각자 item tower 를 학습** 한다. dev_subset 처럼 작은 데이터
(14k 표본) 에서는 양쪽 다 상품 쪽이 과적합 → 비교가 user tower 차이 (평균 vs GRU) 만 보여주지 않는다.

이 스크립트: ① 평균 baseline 으로 둘 다 학습 → ② 상품 타워 **고정** 하고 GRU user tower 만 다시 학습
→ ③ 같은 상품 타워로 비교. "user tower 를 평균 → GRU 로 바꿨을 때" 순수 이득 측정.

실행:
    py -3.11 -m recsys.gru_session_shared --source amazon --modality text --epochs 6 --seeds 42 123 777
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from recsys.gru_session import DEFAULT, _gru, _pad_histories, evaluate
from recsys.gru_session_eval import evaluate_mean, load_dev_subset, train_mean_baseline


def train_gru_with_frozen_item(X: np.ndarray, seq, item_tower, p: dict, device: str, log=print):
    """상품 타워 고정, GRU user tower 만 학습."""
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
    item_tower.eval()                                            # frozen
    opt = torch.optim.Adam(user.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])

    # item 벡터는 학습 전에 한 번 계산해 재사용 (frozen)
    with torch.no_grad():
        V_item_all = []
        bs = 4096
        for s in range(0, Xt.shape[0], bs):
            V_item_all.append(F.normalize(item_tower(Xt[s:s + bs]), dim=1))
        V_item_all = torch.cat(V_item_all, 0)                    # (N, emb_dim) frozen

    n, bs = len(sid), p["batch_size"]
    for epoch in range(p["epochs"]):
        user.train()
        order = rng.permutation(n)
        total = 0.0
        t0 = time.time()
        for s in range(0, n, bs):
            b = order[s:s + bs]
            hist_pad, lens = _pad_histories(seq.items, starts[b], ends[b], X, p["max_hist"])
            hist_t = torch.from_numpy(hist_pad).to(device)
            lens_t = torch.from_numpy(lens).to(device)
            u = user(hist_t, lens_t)
            v = V_item_all[labels[b]]                            # frozen item vectors
            logits = u @ v.T / p["temperature"]
            same = labels[b][None, :] == labels[b][:, None]
            same.fill_diagonal_(False)
            logits = logits.masked_fill(same, -1e4)
            target = torch.arange(len(b), device=device)
            ce = torch.nn.functional.cross_entropy(logits, target, reduction="none")
            loss = (ce * w[b]).sum() / w[b].sum()
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        log(f"  epoch {epoch + 1}/{p['epochs']}  loss {total / n:.4f}  ({time.time() - t0:.1f}s)")
    user.eval()
    return {"user": user, "item": item_tower}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/dev_subset"))
    ap.add_argument("--embed", type=Path, default=Path("data/embeddings/v2"))
    ap.add_argument("--source", default="amazon")
    ap.add_argument("--modality", default="text")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42],
                    help="seed 리스트 (여러 개면 변이성 보고 — PR #127 리뷰, t 분포 CI).")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None,
                    help="결과 JSON (지정 안 하면 docs/project/gru_session_shared_{source}_{modality}_e{epochs}.json).")
    args = ap.parse_args()

    print(f"[load] source={args.source} modality={args.modality}")
    X, seq, eval_set, n_items = load_dev_subset(args.data, args.embed, args.source, args.modality)
    print(f"  items {n_items} · train samples {len(seq.samples())} · valid eval set {len(eval_set)}")

    runs = []
    for seed in args.seeds:
        p = {**DEFAULT, "epochs": args.epochs, "seed": seed}
        print(f"\n────── seed={seed} ──────")
        print(f"[train] Mean baseline (user mean · item MLP)")
        mean_net = train_mean_baseline(X, seq, p, device=args.device)
        print(f"[train] GRU (item tower 고정, user GRU 만 학습)")
        gru_net = train_gru_with_frozen_item(X, seq, mean_net["item"], p, device=args.device)

        mean_r = evaluate_mean(mean_net, X, eval_set, device=args.device, seed=seed)
        gru_r = evaluate(gru_net, X, seq, eval_set, n_items, device=args.device, seed=seed)
        print(f"  {'공유 item tower':<14}{'mean user':>12}{'GRU user':>12}{'delta':>10}")
        for name, m, g in [("AUC", mean_r.auc, gru_r.auc),
                            ("recall@50", mean_r.recall_at_50, gru_r.recall_at_50),
                            ("NDCG@50", mean_r.ndcg_at_50, gru_r.ndcg_at_50)]:
            print(f"  {name:<14}{m:>12.4f}{g:>12.4f}{g - m:>+10.4f}")
        runs.append({"seed": seed,
                     "gru": {"auc": gru_r.auc, "recall_at_50": gru_r.recall_at_50, "ndcg_at_50": gru_r.ndcg_at_50},
                     "mean_baseline": {"auc": mean_r.auc, "recall_at_50": mean_r.recall_at_50,
                                        "ndcg_at_50": mean_r.ndcg_at_50}})

    if len(args.seeds) > 1:
        import math as _math
        import statistics
        from scipy.stats import t as _t
        n = len(args.seeds)
        t_crit = _t.ppf(0.975, n - 1)                            # seed 3개면 4.303 (PR #127 리뷰 지적)
        print(f"\n{'='*20}  {n} seeds 평균 ± std  {'='*20}")
        print(f"{'':12}{'mean':>22}{'GRU':>22}{'Δ ± 95% CI (t)':>22}")
        for name in ("auc", "recall_at_50", "ndcg_at_50"):
            ms = [r["mean_baseline"][name] for r in runs]
            gs = [r["gru"][name] for r in runs]
            m_avg, m_std = statistics.mean(ms), statistics.stdev(ms) if len(ms) > 1 else 0.0
            g_avg, g_std = statistics.mean(gs), statistics.stdev(gs) if len(gs) > 1 else 0.0
            diffs = [g - m for g, m in zip(gs, ms)]
            d_avg = statistics.mean(diffs)
            d_std = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
            ci = t_crit * d_std / _math.sqrt(n) if n > 1 else 0.0  # paired 95% CI, t_{0.975, n-1} × std / √n
            print(f"{name:<12}{m_avg:>10.4f} ± {m_std:>6.4f}{g_avg:>10.4f} ± {g_std:>6.4f}  {d_avg:>+8.4f} ± {ci:>6.4f}")

    out_path = args.out or Path(f"docs/project/gru_session_shared_{args.source}_{args.modality}_e{args.epochs}.json")
    out = {"source": args.source, "modality": args.modality, "n_items": n_items, "n_eval": len(eval_set),
           "epochs": args.epochs, "seeds": args.seeds, "experiment": "shared_item_tower",
           "hyperparams": {**{k: v for k, v in DEFAULT.items() if k != "seed"}, "epochs": args.epochs},
           "runs": runs}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[save] {out_path}")


if __name__ == "__main__":
    main()
