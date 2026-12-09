"""scripts/search_baseline_eval: BM25 기준선 · 짝지은 부트스트랩 · 판정 CSV 내보내기 (서버 없이)."""
import collections
import csv
import math

import numpy as np

from scripts import search_baseline_eval as E

DOCS = ["Black dress short", "White t-shirt cotton", "black black boots leather", "여성 > 원피스 dress red", ""]


def _brute(docs, q, k1=1.2, b=0.75):
    toks = [E.tokens(d) for d in docs]
    n, avg = len(docs), sum(map(len, toks)) / len(docs)
    out = []
    for d in toks:
        c, s = collections.Counter(d), 0.0
        for t in dict.fromkeys(q):
            df = sum(t in x for x in toks)
            if df:
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                s += idf * c[t] * (k1 + 1) / (c[t] + k1 * (1 - b + b * len(d) / avg))
        out.append(s)
    return np.array(out)


def test_bm25_matches_textbook_formula():
    bm = E.BM25(DOCS)
    for q in ("black dress leather", "white tee", "원피스 red", "nothing here"):
        assert np.allclose(bm.scores(E.tokens(q)), _brute(DOCS, E.tokens(q)))


def test_bm25_top_is_deterministic_and_skips_zero_scores():
    bm = E.BM25(DOCS)
    rows, scores = bm.top(E.tokens("black dress"))
    assert rows[0] == 0 and 4 not in rows and np.all(np.diff(scores) <= 0)
    assert list(bm.top(["원피스"])[0]) == [3]                          # 한국어 카테고리 토큰도 색인
    assert len(bm.top(["absent"])[0]) == 0


def test_query_tokens_use_service_dictionary_translation():
    toks, en = E.query_tokens("검은색 원피스")
    assert "black" in toks and "dress" in toks and "원피스" in toks and "dress" in en


def test_paired_ci_is_seeded_and_brackets_mean():
    a, b = [1, 1, 0.5, 1, 0.2], [0.5, 1, 0.5, 0, 0.2]
    r1, r2 = E.paired_ci(a, b), E.paired_ci(a, b)
    assert r1 == r2 and r1["ci95"][0] <= r1["diff"] <= r1["ci95"][1]


def test_run_and_summarize_compare_systems(monkeypatch):
    items = [{"item_id": i, "source": "hm", "title": t, "description": "", "category": "", "price": 1.0}
             for i, t in enumerate(["black dress", "white t-shirt", "denim jacket", "ankle boots"])]
    bm = E.BM25([it["title"] for it in items])
    monkeypatch.setattr(E, "QUERIES", [("검은색 원피스", [r"dress", r"black"]), ("앵클 부츠", [r"boot"])])
    # 서비스는 첫 질의를 2위에서 맞히고 두 번째는 못 맞힌다
    fake = {"검은색 원피스": [items[1], items[0]], "앵클 부츠": [items[2]]}
    monkeypatch.setattr(E, "post_search", lambda base, q, k=10: ({"items": fake[q], "index": "faiss-hnsw"}, 5.0))
    per_query, extra = E.run("http://x", bm, items, skip_service=False)
    s = E.summarize(per_query, skip_service=False)
    assert s["systems"]["bm25"]["mrr@10"] == 1.0 and s["systems"]["service"]["mrr@10"] == 0.25
    assert per_query[0]["n_relevant"] == 1 and per_query[1]["n_relevant"] == 1
    assert abs(per_query[0]["service"]["ndcg@10"] - 1 / math.log2(3)) < 1e-9     # 정답 1개가 2위
    assert s["diff_service_minus_bm25"]["mrr@10"]["diff"] == -0.75
    assert s["meets_target"] == {"mrr@10": False, "ndcg@10": False}
    assert per_query[0]["service"]["index"] == "faiss-hnsw" and extra["failed"] == []


def test_write_judgments_copies_existing_labels(tmp_path):
    items = [{"item_id": 10 + i, "source": "hm", "title": t, "description": "d", "category": "c", "price": 2.0}
             for i, t in enumerate(["black dress", "black dress long", "red dress"])]
    bm = E.BM25([it["title"] for it in items])
    src = tmp_path / "j.csv"
    cols = ["query_id", "query", "rank", "item_id", "source", "title", "category", "price", "description",
            "ai_label", "human_label", "notes"]
    with src.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow({"query_id": "1", "query": "검은색 원피스", "rank": 1, "item_id": 11, "ai_label": 2, "human_label": 1})
    out = tmp_path / "bm25.csv"
    info = E.write_judgments(bm, items, src, out)
    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert {r["item_id"] for r in rows} == {"10", "11", "12"}
    copied = next(r for r in rows if r["item_id"] == "11")
    assert copied["ai_label"] == "2" and copied["human_label"] == "1"
    assert info["rows_copied_from_service_judgments"] == 1 and info["rows_to_label"] == 2


def test_ndcg_ideal_uses_catalog_relevant_count():
    # 1위 하나만 맞음: 정답이 카탈로그에 1개면 1.0, 5개면 1 / IDCG(5)
    assert E.ndcg_at_k([True] + [False] * 9, 10, ideal=1) == 1.0
    idcg5 = sum(1 / math.log2(i + 2) for i in range(5))
    assert abs(E.ndcg_at_k([True] + [False] * 9, 10, ideal=5) - 1 / idcg5) < 1e-12
    assert E.ndcg_at_k([True] * 10, 10, ideal=50) == 1.0                   # min(정답 수, 10)
    assert E.ndcg_at_k([False] * 10, 10, ideal=0) == 0.0


def test_count_relevant_matches_is_relevant():
    from scripts.eval_search_filter import is_relevant
    items = [{"title": t, "description": "", "category": ""} for t in ["Black Dress", "black t-shirt", "red dress", ""]]
    docs = [" ".join(str(it.get(f) or "") for f in ("title", "description", "category", "name")).lower() for it in items]
    rule = [r"dress", r"black"]
    assert E.count_relevant(docs, rule) == sum(is_relevant(it, rule) for it in items) == 1
