"""Two-Tower 부정 예시 비교 (명세 "Two-Tower: 랜덤 네거티브 1:4"): 배치 내 부정(지금 서비스) vs 무작위 1:4.

같은 데이터 · 같은 분할 · 같은 하이퍼파라미터(recsys.ume.DEFAULT, 8 epoch)로 텍스트 · 이미지 타워를 **처음부터** 두 번 학습하고,
UME 점수(고객별 z(텍스트) + z(이미지))의 MAP@12 · Recall@12를 같은 고객으로 비교한다 (paired bootstrap 95% 구간).

데이터: 서비스 구매 로그(pop_eval.service_purchases), 분할 pop_eval.split ("time_week" = 마지막 7일 정답, 기본).
  학습 = 분할의 이력 구간만 → 평가 구간은 학습에 들어가지 않는다.
실행: docker compose --profile trainer run --rm trainer python -m recsys.negsample_eval --out /data/negsample_eval.json
"""
import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/app")
from app.db import SessionLocal  # noqa: E402
from app.services.catalog_index import get_index  # noqa: E402
from recsys.eval.metrics import accuracy_at_k  # noqa: E402
from recsys.eval.stats import paired_bootstrap  # noqa: E402
from recsys.pop_eval import K, service_purchases, split  # noqa: E402
from recsys.ume import DEFAULT, build_sequences, recommend, tower_vectors, train_tower  # noqa: E402

VARIANTS = {"inbatch": {"negatives": "inbatch"}, "random_1to4": {"negatives": "random", "n_neg": 4}}


def evaluate(ix, db, source: str, how: str, epochs: int, device: str) -> dict:
    rows = np.flatnonzero(ix.sources == source)
    ids, n = ix.ids[rows], len(rows)
    ev = service_purchases(db, ids)
    train, users, truth = split(ev, how)
    X = {"text": ix.text[rows], "image": ix.image[rows]}
    out = {"train_events": int(len(train)), "eval_users": int(len(users))}
    per = {}
    for name, extra in VARIANTS.items():
        p = {**DEFAULT, "epochs": epochs, **extra}
        seq = build_sequences(train, p["max_hist"])
        t = time.perf_counter()
        U, V = {}, {}
        for m in ("text", "image"):
            model = train_tower(X[m], seq, p, device, log=lambda *_: None)
            U[m], V[m] = tower_vectors(model, X[m], seq, users, np.arange(n), p["max_hist"], device)
        rec = recommend(U, V, np.arange(n), K, device)
        acc, per[name] = accuracy_at_k(rec, users, truth, ks=(K,))
        out[name] = {f"map@{K}": round(acc[f"map@{K}"], 5), f"recall@{K}": round(acc[f"recall@{K}"], 5),
                     "train_s": round(time.perf_counter() - t, 1), "train_samples": int(len(seq.samples()))}
        print(json.dumps({f"{source}/{how}/{name}": out[name]}), flush=True)
    out["random_minus_inbatch"] = {}
    for mt in (f"map@{K}", f"recall@{K}"):
        b = paired_bootstrap(per["inbatch"][mt], per["random_1to4"][mt])
        out["random_minus_inbatch"][mt] = {"diff": round(b["diff"], 5), "ci95": [round(x, 5) for x in b["ci95"]],
                                           "rel": round(b["rel"], 3) if b["rel"] is not None else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["hm/time_week", "amazon/time_week"])
    ap.add_argument("--epochs", type=int, default=DEFAULT["epochs"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    db = SessionLocal()
    ix = get_index(db)
    res = {"epochs": a.epochs, "seed": DEFAULT["seed"], "device": device}
    for key in a.which:
        src, how = key.split("/")
        res[key] = evaluate(ix, db, src, how, a.epochs, device)
        print(json.dumps({key: res[key]}, ensure_ascii=False), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
