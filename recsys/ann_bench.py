"""FAISS 색인(app.services.ann) 실제 카탈로그 벤치마크: 정확 방식 대비 일치율 · 지연 (명세 4-2 검색, 4-3 Stage-1 300개 · 100ms).

실행: docker compose --profile trainer run --rm trainer python -m recsys.ann_bench --out /data/ann_bench.json
      (faiss-cpu 필요: backend/requirements.txt)

질의 (인코더 없이 재현 가능하게 카탈로그 벡터로 만든 대리 질의)
  검색:    무작위 상품의 텍스트 · 이미지 벡터 + 잡음(σ = 0.05/√d) → L2. 가중치 텍스트 0.7 · 이미지 0.3,
           결합 per_source_rank(min_rel 0.7, 서비스 기본) · per_source_z. 정답 = search_core.search(전체 점수).
  Stage-1: 고객 대리 벡터 = 같은 데이터셋 무작위 상품 5개 평균(텍스트 · 이미지 각각, L2).
           규칙 점수 z(텍스트) + z(이미지) + γ · 인기 z, γ = 1, 인기 = 구매 수 log1p 표준화. 정답 = 전체 점수 상위 300.
지표: 일치율@k = |근사 상위 k ∩ 정확 상위 k| / k, 질의당 지연 p50 · p95 (ms, 단일 질의 · 단일 스레드), 색인 생성 시간.
"""
import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/app")
from sqlalchemy import func, select  # noqa: E402

from app.db import SessionLocal  # noqa: E402
from app.models import Event  # noqa: E402
from app.services import ann, search_core  # noqa: E402
from app.services.catalog_index import get_index  # noqa: E402


def _pct(x):
    return {"p50": round(float(np.percentile(x, 50)), 2), "p95": round(float(np.percentile(x, 95)), 2)}


def popularity(db, ix) -> dict:
    counts = dict(db.execute(select(Event.item_id, func.count()).where(Event.type == "purchase")
                             .group_by(Event.item_id)).all())
    out = {}
    for s in sorted(set(ix.sources.tolist())):
        rows = np.flatnonzero(ix.sources == s)
        c = np.log1p(np.array([counts.get(int(i), 0) for i in ix.ids[rows]], np.float32))
        out[s] = (c - c.mean()) / (c.std() + 1e-6)
    return out


def bench_search(ix, a: ann.AnnIndex, n_q: int, k: int, rng) -> dict:
    d = ix.text.shape[1]
    w = {"text": 0.7, "image": 0.3}
    res = {}
    for merge, min_rel in (("per_source_rank", 0.7), ("per_source_z", None)):
        hit, t_ex, t_ann = [], [], []
        for i in rng.choice(len(ix), n_q, replace=False):
            q = {m: search_core.l2(v[i:i + 1] + rng.normal(scale=0.05 / np.sqrt(d), size=(1, d)))
                 for m, v in (("text", ix.text), ("image", ix.image))}
            t0 = time.perf_counter()
            top, _ = search_core.search(q, {"text": ix.text, "image": ix.image}, w, ix.sources, k, merge, min_rel)
            t1 = time.perf_counter()
            rows, _ = a.search(q, w, k, merge, min_rel)
            t2 = time.perf_counter()
            t_ex.append((t1 - t0) * 1e3); t_ann.append((t2 - t1) * 1e3)
            hit.append(len(set(rows.tolist()) & set(top[0].tolist())) / k)
        res[merge] = {f"overlap@{k}": round(float(np.mean(hit)), 4), "exact_ms": _pct(t_ex), "ann_ms": _pct(t_ann)}
    return res


def bench_stage1(ix, a: ann.AnnIndex, pop: dict, n_q: int, n: int, gamma: float, rng) -> dict:
    res = {}
    for s in a.sources:
        rows = np.flatnonzero(ix.sources == s)
        T, I = ix.text[rows], ix.image[rows]
        hit, t_ex, t_ann = [], [], []
        for _ in range(n_q):
            pick = rng.choice(len(rows), 5, replace=False)
            u_t, u_i = search_core.l2(T[pick].mean(0)), search_core.l2(I[pick].mean(0))
            t0 = time.perf_counter()
            st, si = T @ u_t, I @ u_i
            rule = (st - st.mean()) / (st.std() + 1e-6) + (si - si.mean()) / (si.std() + 1e-6) + gamma * pop[s]
            want = rows[np.argpartition(-rule, n - 1)[:n]]
            t1 = time.perf_counter()
            got, _ = a.candidates(s, u_t, u_i, gamma, n)
            t2 = time.perf_counter()
            t_ex.append((t1 - t0) * 1e3); t_ann.append((t2 - t1) * 1e3)
            hit.append(len(set(got.tolist()) & set(want.tolist())) / n)
        res[s] = {"n_items": int(len(rows)), f"recall@{n}": round(float(np.mean(hit)), 4),
                  "exact_ms": _pct(t_ex), "ann_ms": _pct(t_ann)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="*", default=["hnsw", "ivfpq"])
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--candidates", type=int, default=300)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import faiss
    faiss.omp_set_num_threads(1)                         # 서빙 요청 1건 기준 지연
    db = SessionLocal()
    ix = get_index(db)
    pop = popularity(db, ix)
    out = {"n_items": len(ix), "dim": int(ix.text.shape[1]), "seed": a.seed, "queries": a.queries, "faiss": faiss.__version__}
    for kind in a.kinds:
        t0 = time.perf_counter()
        idx = ann.AnnIndex(ix.sources, ix.text, ix.image, kind=kind, pop=pop)
        build = time.perf_counter() - t0
        rng = np.random.default_rng(a.seed)
        out[kind] = {"build_s": round(build, 1),
                     "search": bench_search(ix, idx, a.queries, a.k, rng),
                     "stage1": bench_stage1(ix, idx, pop, a.queries, a.candidates, a.gamma, rng)}
        print(json.dumps({kind: out[kind]}, ensure_ascii=False), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
