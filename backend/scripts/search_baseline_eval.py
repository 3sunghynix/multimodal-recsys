"""검색 평가: 서비스 검색 vs BM25 텍스트 단독 기준선 (명세 4-2 MRR ≥ 0.55 · NDCG@10 ≥ 0.50, 4-8 "베이스라인: BM25").

같은 질의 40개 · 같은 정답 판정(키워드 규칙, scripts/eval_search_filter.py와 같은 세트)으로
  service : 실제 POST /search 상위 10개 (번역 · Query Understanding 필터 · FAISS 포함, 화면과 같은 경로)
  bm25    : 상품 글(제목 · 설명 · 카테고리)에 대한 BM25 (k1 = 1.2, b = 0.75). 질의는 한국어 원문 토큰 + 서비스와 같은
            사전 번역(translate_ko) 영어 토큰. 상품 글은 영어, 카테고리는 한국어라 두 언어 토큰을 함께 쓴다.
를 비교하고, 질의 단위 짝지은 부트스트랩(10,000회, seed 42)으로 차이의 95% 구간을 낸다.

정답 판정의 한계 (리포트에 같이 적는다)
  키워드 규칙은 "상품 글에 질의 단어가 있는가"라 **단어 일치로 찾는 BM25에 유리**하다. 이 판정에서 BM25와 비슷하거나
  밀리면 그 자체로 품질이 낮다는 뜻은 아니다 (이미지만 맞는 상품을 틀림으로 센다). 사람 · AI 0/1/2 판정
  (scripts/search_graded_eval.py)으로 보완하려면 --judgments-out으로 BM25 상위 10개를 같은 CSV 형식으로 내보내
  판정한 뒤 두 시스템을 같은 기준으로 비교한다 (풀링).

지연 (--latency): 명세 측정 조건 그대로 — warm-up 10회 후 100회 단건 호출의 p95 (서버 응답의 latency_ms와 클라이언트 왕복).

실행 (api 컨테이너 안, 서버가 떠 있을 때):
    docker compose exec api python -m scripts.search_baseline_eval --base http://localhost:8000 \
        --latency --out /data/search_eval.json
    # 0/1/2 판정용 BM25 상위 10개 (원본 판정 CSV의 질의 · 같은 상품 판정은 그대로 복사)
    docker compose exec api python -m scripts.search_baseline_eval --base http://localhost:8000 --skip-service \
        --graded-queries /data/search_judgments.csv --judgments-out /data/search_judgments_bm25.csv
결과 /data/search_eval.json(호스트 data/search_eval.json)은 대시보드 › 오프라인 평가 › 검색 품질 탭이 읽는다.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.eval_search_filter import QUERIES, is_relevant, mrr_at_k, precision_at_k

K = 10
SEED = 42
BOOT = 10_000
TARGETS = {"mrr@10": 0.55, "ndcg@10": 0.50}
METRICS = ("mrr@10", "ndcg@10", "p@10")
TOKEN = re.compile(r"[a-z0-9]+|[가-힣]+")
FIELDS = ("title", "description", "category")


def tokens(text: str) -> list[str]:
    return TOKEN.findall((text or "").lower())


class BM25:
    """희소 행렬(CSR, 단어 → 상품) BM25. 상품 10만 개 · 토큰 수백만 개도 numpy로 몇 초 안에 만든다."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b, self.n = k1, b, len(docs)
        vocab: dict[str, int] = {}
        term_ids, doc_ids, lengths = [], [], np.zeros(self.n, np.float64)
        for d, text in enumerate(docs):
            toks = tokens(text)
            lengths[d] = len(toks)
            for t in toks:
                term_ids.append(vocab.setdefault(t, len(vocab)))
            doc_ids.extend([d] * len(toks))
        self.vocab = vocab
        t = np.asarray(term_ids, np.int64)
        d = np.asarray(doc_ids, np.int64)
        keys, tf = np.unique(t * self.n + d, return_counts=True)       # (단어, 상품)별 빈도, 단어 순 정렬
        self.post_term, self.post_doc, self.post_tf = keys // self.n, keys % self.n, tf.astype(np.float64)
        self.ptr = np.searchsorted(self.post_term, np.arange(len(vocab) + 1))
        df = np.diff(self.ptr).astype(np.float64)
        self.idf = np.log(1.0 + (self.n - df + 0.5) / (df + 0.5))       # Lucene식 (항상 양수)
        self.norm = k1 * (1.0 - b + b * lengths / max(lengths.mean(), 1e-9))

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.n, np.float64)
        for t in dict.fromkeys(query_tokens):                          # 중복 단어는 한 번만
            j = self.vocab.get(t)
            if j is None:
                continue
            lo, hi = self.ptr[j], self.ptr[j + 1]
            tf, docs = self.post_tf[lo:hi], self.post_doc[lo:hi]
            s[docs] += self.idf[j] * tf * (self.k1 + 1.0) / (tf + self.norm[docs])
        return s

    def top(self, query_tokens: list[str], k: int = K) -> tuple[np.ndarray, np.ndarray]:
        s = self.scores(query_tokens)
        hit = np.flatnonzero(s > 0)
        if len(hit) == 0:
            return np.array([], np.int64), np.array([], np.float64)
        order = hit[np.lexsort((hit, -s[hit]))][:k]                    # 점수 내림차순, 같으면 행 순 (결정적)
        return order, s[order]


def query_tokens(q: str) -> tuple[list[str], str]:
    from app.services.translate_ko import translate_ko                # 서비스 /search와 같은 사전 번역
    en, _ = translate_ko(q)
    return tokens(q) + tokens(en), en


def ndcg_at_k(rels: list[bool], k: int, ideal: int) -> float:
    """이진 NDCG@k. IDCG는 **카탈로그 전체 정답 수** 기준 (min(ideal, k)개가 1 ~ min위에 있을 때).

    eval_search_filter.ndcg_at_k는 IDCG를 "상위 k 안 정답 수"로 잡아 1위 하나만 맞아도 1.0이 된다 (#112 리뷰)."""
    n = min(int(ideal), k)
    if n <= 0:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rels[:k]) if r)
    return dcg / sum(1.0 / math.log2(i + 2) for i in range(n))


def count_relevant(docs: list[str], rule: list[str]) -> int:
    """키워드 규칙을 만족하는 카탈로그 상품 수 (is_relevant와 같은 규칙: 패턴마다 하나 이상 매칭)."""
    hits = docs
    for pattern in rule:
        rx = re.compile(pattern, re.I)
        hits = [d for d in hits if rx.search(d)]
    return len(hits)


def metrics(rels: list[bool], n_relevant: int) -> dict:
    return {"mrr@10": mrr_at_k(rels, K), "ndcg@10": ndcg_at_k(rels, K, n_relevant), "p@10": precision_at_k(rels, K)}


def mean(rows: list[dict]) -> dict:
    return {m: round(float(np.mean([r[m] for r in rows])), 4) for m in METRICS} if rows else {}


def paired_ci(a: list[float], b: list[float], seed: int = SEED, n_boot: int = BOOT) -> dict:
    """질의 단위 짝지은 부트스트랩: mean(a − b)와 95% 구간."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def post_search(base: str, q: str, k: int = K, timeout: float = 60.0) -> tuple[dict, float]:
    body = urllib.parse.urlencode({"q": q, "k": k}).encode()
    req = urllib.request.Request(f"{base}/search", data=body,
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    return out, (time.perf_counter() - t) * 1000


def p95(xs: list[float]) -> float:
    return round(float(np.percentile(np.asarray(xs, np.float64), 95)), 1)


def latency(base: str, warmup: int = 10, n: int = 100) -> dict:
    """명세 조건: warm-up 10회 → 100회 단건 호출, p95. 질의 40개를 차례로 돌려 쓴다.

    원인을 보려고 호출마다 (서버 지연, 사용한 색인, Query Understanding 필터 여부)를 남기고 그룹별 p95도 낸다."""
    qs = [q for q, _ in QUERIES]
    for i in range(warmup):
        post_search(base, qs[i % len(qs)])
    calls = []
    for i in range(n):
        out, ms = post_search(base, qs[i % len(qs)])
        calls.append({"query": qs[i % len(qs)], "server_ms": float(out.get("latency_ms") or 0.0),
                      "client_ms": round(ms, 1), "index": out.get("index", "exact"),
                      "filtered": bool(out.get("parsed_query"))})
    server = [c["server_ms"] for c in calls]
    groups = {}
    for key, pick in (("filtered", lambda c: c["filtered"]), ("unfiltered", lambda c: not c["filtered"])):
        xs = [c["server_ms"] for c in calls if pick(c)]
        if xs:
            groups[key] = {"calls": len(xs), "p50_ms": round(float(np.median(xs)), 1), "p95_ms": p95(xs)}
    index = {}
    for c in calls:
        index[c["index"]] = index.get(c["index"], 0) + 1
    by_query = {}
    for c in calls:
        by_query.setdefault(c["query"], []).append(c["server_ms"])
    slowest = sorted(((q, round(float(np.median(v)), 1)) for q, v in by_query.items()), key=lambda x: -x[1])[:5]
    return {"warmup": warmup, "calls": n, "server_p95_ms": p95(server),
            "client_p95_ms": p95([c["client_ms"] for c in calls]),
            "server_p50_ms": round(float(np.median(server)), 1), "target_p95_ms": 200, "index_used": index,
            "by_filter": groups, "slowest_queries_median_ms": slowest,
            "condition": "single request, sequential, same machine as api"}


def load_catalog(db) -> tuple[np.ndarray, list[dict]]:
    from sqlalchemy import select

    from app.models import Item
    rows = db.execute(select(Item.id, Item.source, Item.title, Item.description, Item.category, Item.price)
                      .order_by(Item.id)).all()
    items = [{"item_id": r[0], "source": r[1], "title": r[2] or "", "description": r[3] or "",
              "category": r[4] or "", "price": r[5]} for r in rows]
    return np.asarray([r[0] for r in rows], np.int64), items


def graded_queries(path: Path) -> list[tuple[str, str]]:
    seen: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            seen.setdefault(row["query_id"], row["query"])
    return sorted(seen.items(), key=lambda kv: int(kv[0]))


def write_judgments(bm: BM25, items: list[dict], path_in: Path, path_out: Path) -> dict:
    """BM25 상위 10개를 search_graded_eval.py의 판정 CSV 형식으로. 원본 판정에 같은 (질의, 상품)이 있으면 판정을 복사한다."""
    known: dict[tuple[str, int], dict] = {}
    with path_in.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            known[(row["query_id"], int(row["item_id"]))] = row
    cols = ["query_id", "query", "rank", "item_id", "source", "title", "category", "price", "description",
            "ai_label", "human_label", "notes"]
    copied = new = 0
    path_out.parent.mkdir(parents=True, exist_ok=True)
    with path_out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for qid, q in graded_queries(path_in):
            rows, _ = bm.top(query_tokens(q)[0])
            for rank, r in enumerate(rows, 1):
                it, prev = items[r], known.get((qid, items[r]["item_id"]), {})
                copied += bool(prev)
                new += not prev
                w.writerow({"query_id": qid, "query": q, "rank": rank, "item_id": it["item_id"], "source": it["source"],
                            "title": it["title"], "category": it["category"], "price": it["price"],
                            "description": it["description"][:300], "ai_label": prev.get("ai_label", ""),
                            "human_label": prev.get("human_label", ""),
                            "notes": "bm25 (판정 복사: 서비스 결과와 같은 상품)" if prev else "bm25"})
    return {"rows_copied_from_service_judgments": copied, "rows_to_label": new, "out": str(path_out)}


def run(base: str, bm: BM25, items: list[dict], skip_service: bool) -> tuple[list[dict], dict]:
    docs = [" ".join(str(it.get(f) or "") for f in ("title", "description", "category", "name")).lower() for it in items]
    per_query, failed = [], []
    for q, rule in QUERIES:
        toks, en = query_tokens(q)
        n_rel = count_relevant(docs, rule)
        rows, _ = bm.top(toks)
        row = {"query": q, "query_en": en, "n_relevant": n_rel,
               "bm25": {**metrics([is_relevant(items[r], rule) for r in rows], n_rel), "n": int(len(rows))}}
        if not skip_service:
            try:
                out, _ = post_search(base, q)
            except Exception as e:                                       # noqa: BLE001 — 실패 질의는 기록하고 계속
                failed.append({"query": q, "error": str(e)})
                continue
            hits = out.get("items") or out.get("results") or []
            row["service"] = {**metrics([is_relevant(h, rule) for h in hits], n_rel), "n": len(hits),
                              "index": out.get("index", "exact"), "filtered": bool(out.get("parsed_query"))}
        per_query.append(row)
    return per_query, {"failed": failed}


def summarize(per_query: list[dict], skip_service: bool) -> dict:
    systems = {"bm25": mean([r["bm25"] for r in per_query])}
    out = {"systems": systems}
    if not skip_service:
        systems["service"] = mean([r["service"] for r in per_query])
        out["diff_service_minus_bm25"] = {m: paired_ci([r["service"][m] for r in per_query],
                                                       [r["bm25"][m] for r in per_query]) for m in METRICS}
        bm = systems["bm25"]
        out["relative_vs_bm25"] = {m: (round(systems["service"][m] / bm[m] - 1, 4) if bm[m] else None) for m in METRICS}
        out["meets_target"] = {m: systems["service"][m] >= t for m, t in TARGETS.items()}
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:8000", help="api base URL (컨테이너 안이면 localhost:8000)")
    ap.add_argument("--out", type=Path, default=Path("/data/search_eval.json"))
    ap.add_argument("--latency", action="store_true", help="명세 조건 지연 측정 (warm-up 10 → 100회 p95)")
    ap.add_argument("--skip-service", action="store_true", help="BM25만 (판정 CSV 내보내기용)")
    ap.add_argument("--graded-queries", type=Path, default=None, help="0/1/2 판정 CSV (질의 목록 · 기존 판정)")
    ap.add_argument("--judgments-out", type=Path, default=None, help="BM25 상위 10개 판정 CSV 출력")
    a = ap.parse_args(argv)

    from app.db import SessionLocal
    t0 = time.perf_counter()
    with SessionLocal() as db:
        ids, items = load_catalog(db)
    if not items:
        sys.exit("상품이 없습니다 — 적재 후 실행하세요")
    bm = BM25([" ".join(it[f] for f in FIELDS) for it in items])
    print(f"BM25 색인: 상품 {len(items):,}개 · 단어 {len(bm.vocab):,}개 ({time.perf_counter() - t0:.1f}초)")

    if a.judgments_out:
        if not a.graded_queries:
            sys.exit("--judgments-out에는 --graded-queries가 필요합니다")
        info = write_judgments(bm, items, a.graded_queries, a.judgments_out)
        print(f"판정 CSV: {info}")

    per_query, extra = run(a.base, bm, items, a.skip_service)
    result = {
        "kind": "search_eval_v1",
        "source": "hm+amazon",
        "split": f"keyword_rules_{len(QUERIES)}q",
        "evaluation_id": f"service_vs_bm25_{datetime.now(timezone.utc):%Y%m%d}",
        "k": K, "seed": SEED, "n_queries": len(per_query), "targets": TARGETS,
        "relevance": "keyword rules (binary): 상품 제목 · 설명 · 카테고리가 질의 규칙을 모두 만족 (scripts/eval_search_filter.QUERIES). "
                     "NDCG의 IDCG는 카탈로그 전체 정답 수 기준 (min(정답 수, 10)). 단어 일치 판정이라 BM25에 유리하고, "
                     "Query Understanding 필터가 정답 규칙과 같은 단어(색 · 종류)를 걸러 서비스 MRR · P@10을 높이는 효과도 있다.",
        "relevant_per_query": {"min": min((r["n_relevant"] for r in per_query), default=0),
                               "median": float(np.median([r["n_relevant"] for r in per_query])) if per_query else 0,
                               "under_10": sum(r["n_relevant"] < K for r in per_query)},
        **summarize(per_query, a.skip_service),
        "per_query": per_query, **extra,
        "provenance": {"command": "python -m scripts.search_baseline_eval " + " ".join(argv or sys.argv[1:]),
                       "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "catalog_items": len(items), "base_url": a.base,
                       "bm25": {"k1": bm.k1, "b": bm.b, "fields": list(FIELDS),
                                "query": "한국어 원문 토큰 + translate_ko 사전 번역 토큰", "tokenizer": TOKEN.pattern},
                       "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "query"}},
    }
    if a.latency and not a.skip_service:
        result["latency"] = latency(a.base)

    s = result["systems"]
    print(f"\n{'지표':<10}" + "".join(f"{n:>10}" for n in s) + ("     차이 (95% 구간)" if "service" in s else ""))
    for m in METRICS:
        line = f"{m:<10}" + "".join(f"{s[n][m]:>10.4f}" for n in s)
        if "service" in s:
            d = result["diff_service_minus_bm25"][m]
            line += f"   {d['diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
        print(line)
    if "service" in s:
        print("명세 목표: " + " · ".join(f"{m} ≥ {t} {'충족' if result['meets_target'][m] else '미달'}"
                                        for m, t in TARGETS.items()))
    if "latency" in result:
        L = result["latency"]
        print(f"지연 p95: 서버 {L['server_p95_ms']}ms · 왕복 {L['client_p95_ms']}ms (목표 200ms, 색인 {L['index_used']})")
        for g, v in L["by_filter"].items():
            print(f"  {g}: {v['calls']}회 · p50 {v['p50_ms']}ms · p95 {v['p95_ms']}ms")
        print(f"  가장 느린 질의(중앙값): {L['slowest_queries_median_ms']}")
    if extra["failed"]:
        print(f"실패 질의 {len(extra['failed'])}개: {extra['failed'][:3]}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {a.out}")
    return result


if __name__ == "__main__":
    main()
