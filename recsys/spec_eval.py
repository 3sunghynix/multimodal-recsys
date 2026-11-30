"""명세 오프라인 지표 (B3 · 멘토 질문 2): HitRate@50 · NDCG@50 · Coverage@50 · Recall@300, 기준선 대비 개선율.

실행: docker compose --profile trainer run --rm trainer python -m recsys.spec_eval [--out /data/spec_eval.json]
      (결과: docs/project/명세지표.md)

명세 8 "평가 프로토콜 및 재현성 조건"을 따른다.
- 데이터: 서비스 DB 구매 로그 (전체 카탈로그 적재 — 상품 106,825 · 고객 23만 · 이벤트 107만). 비 setup 구매, 시뮬레이터 고객 제외
  (`pop_eval.service_purchases`, 서비스 인기 통계와 같은 범위). 데이터셋(H&M · Amazon)마다 따로 — 고객 · 상품이 연결되지 않는다.
- 분할: **시간 기준 train / valid / test = 8 / 1 / 1** (구매를 시각순으로 놓고 80% · 90% 지점에서 자름. 같은 시각은 같은 쪽).
  test 평가의 이력 = train + valid (recsys.eval.protocol과 같음). 평가 고객 = test 정답이 있고 이력이 있는 고객, 최대 10,000명 (seed 42 표본).
- 시드: 42 (고객 표본 · 부트스트랩 seed 0은 recsys.eval.stats 기본값).
- 지표: 추천 k = 50 (Coverage = 평가 고객 전체에서 상위 50에 한 번이라도 나온 상품 수 / 데이터셋 상품 수), 후보 Recall@300.
  정의는 recsys/eval/metrics.py (지표정의.md). 참고로 MAP@12도 같이 낸다.
- 모델 (운영 가중치 `{source}_test_pca`, 서빙과 같은 사용자 벡터 · 인기 · 브랜드 정의 — ranker_eval.Catalog/Users):
  - popularity: 인기 z (H&M 최근 7일 · Amazon 전체) — 명세 기준선 "인기도 기반 추천"
  - two_tower:  z(text) + z(image) — 명세 기준선 "Two-Tower 단독 (Ranking 없이 후보만)"
  - ume:        운영 규칙 = two_tower + γ · 인기 z [+ β · 선호 브랜드] (γ = 1, Amazon β = 2)
  Amazon은 서비스와 같이 산 상품을 뺀다 (C3). 재정렬 · 탐색 슬롯 없음.
  학습형 랭커(H&M)는 학습 라벨이 마지막 7일이라 이 test 구간과 겹친다 → 여기서 채점하지 않는다 (ranker_eval의 중첩 분할 결과를 쓴다).
- 개선율: ume − 각 기준선, 고객 단위 짝지은 부트스트랩 1,000회 95% 구간.

주의: 운영 타워(`{source}_test_pca`)는 원본 데이터(processed)의 train + valid로 학습했다. 서비스 DB 구매 로그는 그 원본에서 온
최근 기간이라, test 구간 구매가 타워 학습에 쓰였을 수 있다 → 타워 점수는 낙관적일 수 있다 (인기 기준선은 영향 없음). 리포트에 적는다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

K_REC, K_CAND, K_MAP = 50, 300, 12
MAXU, SEED = 10_000, 42
SPEC = {"hitrate@50": 0.20, "ndcg@50": 0.08, "coverage@50": 0.20, "recall@300": 0.30}
MODELS = ("popularity", "two_tower", "ume")
COMPARE = ("hitrate@50", "ndcg@50", "recall@300", "map@12")


def split_811(ev: pd.DataFrame, max_users: int = MAXU, seed: int = SEED):
    """시간 기준 8 / 1 / 1. 반환: (이력 = train + valid, 평가 고객, 정답 DataFrame, 경계 시각 dict).
    경계는 구매 수 기준 분위 시각, 같은 시각 구매는 모두 앞쪽 구간에 둔다 (한 장바구니가 갈라지지 않게)."""
    ts = np.sort(ev.ts.values)
    if len(ts) < 10:
        raise ValueError(f"구매 {len(ts)}건 — 8/1/1 분할 불가")
    t80, t90 = ts[int(len(ts) * 0.8) - 1], ts[int(len(ts) * 0.9) - 1]
    history = ev[ev.ts <= t90]
    test = ev[ev.ts > t90]
    targets = test.groupby("user_id").item_id.apply(set)
    seen = set(history.user_id)
    users = np.array(sorted(u for u in targets.index if u in seen), np.int64)
    if len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
    truth = pd.DataFrame([(u, i) for u in users for i in targets[u]], columns=["user_id", "item_id"])
    bounds = {"train_end": str(pd.Timestamp(t80)), "valid_end": str(pd.Timestamp(t90)), "test_end": str(pd.Timestamp(ts[-1])),
              "events": {"train": int((ev.ts <= t80).sum()), "valid": int(((ev.ts > t80) & (ev.ts <= t90)).sum()),
                         "test": int(len(test))}}
    return history, users, truth, bounds


def top_k(S: np.ndarray, k: int) -> np.ndarray:
    k = min(k, S.shape[1])
    top = np.argpartition(-S, k - 1, axis=1)[:, :k]
    return np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), 1, kind="stable"), 1)


def summarize(recs: dict[str, np.ndarray], users: np.ndarray, truth: pd.DataFrame, n_items: int) -> dict:
    """모델별 명세 지표 + 기준선 대비 개선(부트스트랩). recs: 모델 → (U × 300) 추천 행렬 (점수 순)."""
    from recsys.eval.metrics import accuracy_at_k
    from recsys.eval.stats import paired_bootstrap
    out, per = {}, {}
    for name, rec in recs.items():
        acc, per[name] = accuracy_at_k(rec, users, truth, ks=(K_MAP, K_REC, K_CAND))
        m = {mt: acc[mt] for mt in ("hitrate@50", "ndcg@50", "recall@50", "recall@300", "map@12")}
        m["coverage@50"] = len(np.unique(rec[:, :K_REC])) / n_items
        m["meets_spec"] = {mt: m[mt] >= th for mt, th in SPEC.items()}
        out[name] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}
    if "ume" in recs:
        out["ume_vs"] = {}
        for base in (b for b in recs if b != "ume"):
            out["ume_vs"][base] = {}
            for mt in COMPARE:
                b = paired_bootstrap(per[base][mt], per["ume"][mt])
                out["ume_vs"][base][mt] = {"diff": round(b["diff"], 5), "ci95": [round(x, 5) for x in b["ci95"]],
                                           "rel": round(b["rel"], 3) if b["rel"] is not None else None}
    return out


def evaluate(db, ix, source: str, max_users: int = MAXU, chunk: int = 250) -> dict:
    sys.path.insert(0, "/app")
    from recsys.pop_eval import BETA, service_purchases, zrows
    from recsys.ranker_eval import EXCLUDE, GAMMA, Catalog, Users
    cat = Catalog(db, ix, source)
    ev = service_purchases(db, cat.ids)
    history, users, truth, bounds = split_811(ev, max_users)
    us = Users(cat, history, users)
    empty = (np.array([], np.int64), None)
    parts = {m: [] for m in MODELS}
    for s in range(0, len(users), chunk):
        sl = slice(s, s + chunk)
        rows = np.arange(sl.start, min(sl.stop, len(users)))
        tt = zrows(us.U["text"][sl] @ cat.V["text"].T) + zrows(us.U["image"][sl] @ cat.V["image"].T)
        rule = tt + GAMMA * us.pz[None, :]
        if source in BETA:
            rule = rule + BETA[source] * (cat.brands[None, :] == us.fav[sl, None])
        scores = {"popularity": np.broadcast_to(us.pz, tt.shape).copy(), "two_tower": tt, "ume": rule}
        for name, S in scores.items():
            if source in EXCLUDE:
                for r, u in enumerate(rows):
                    S[r, us.bought.get(u, empty)[0]] = -np.inf
            parts[name].append(top_k(S, K_CAND))
    recs = {m: np.concatenate(p) for m, p in parts.items()}
    return {"source": source, "catalog_items": int(cat.n), "purchases": int(len(ev)), "eval_users": int(len(users)),
            "truth_pairs": int(len(truth)), "split": bounds, "params": {"gamma": GAMMA, "beta": BETA.get(source),
            "exclude_bought": source in EXCLUDE, "towers": f"{source}_test_pca", "seed": SEED},
            "models": summarize(recs, users, truth, cat.n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="*", default=["hm", "amazon"])
    ap.add_argument("--max-users", type=int, default=MAXU)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    sys.path.insert(0, "/app")
    from app.db import SessionLocal
    from app.services.catalog_index import get_index
    db = SessionLocal()
    ix = get_index(db)
    res = {"spec_thresholds": SPEC, "k": {"rec": K_REC, "candidates": K_CAND}}
    for src in a.sources:
        res[src] = evaluate(db, ix, src, a.max_users)
        m = res[src]["models"]
        for name in MODELS:
            x = m[name]
            print(f"[{src}] {name:<10} HR@50 {x['hitrate@50']:.4f}  NDCG@50 {x['ndcg@50']:.4f}  "
                  f"Cov@50 {x['coverage@50']:.4f}  R@300 {x['recall@300']:.4f}  MAP@12 {x['map@12']:.4f}", flush=True)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
