"""보너스 과제 1 (Query Understanding) 필터 켜기/끄기 MRR@10 · NDCG@10 비교.

리뷰 피드백 4: "평가셋으로 필터 켜기 / 끄기 MRR · NDCG@10을 한 번 비교해서 PR에 적어 주세요
(명세 목표 MRR ≥ 0.55 · NDCG@10 ≥ 0.50 유지 확인)".

평가 질의: 40개 KO (recsys/search_eval.py 와 같은 세트). 정답 판정은 키워드 규칙
(예: "검은색 원피스" → 제목+설명+카테고리 소문자 doc 에 `dress` 그리고 `black` 둘 다 있으면 정답).

실행:
    # 로컬: 백엔드 실행 중일 때
    docker compose exec api python -m scripts.eval_search_filter
    # 또는 로컬 py:
    py -3.11 -m scripts.eval_search_filter --base http://localhost:8001

출력: filter_on vs filter_off vs 차이 (q별 + 전체 평균).

한계: 키워드 판정이라 제목에 영어 단어가 그대로 들어간 상품에 유리 (MiniLM 쪽).
다만 `filter_on`/`filter_off` 는 같은 상품 집합에 같은 임베딩을 쓰므로 비교는 공정.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

try:
    import httpx
except ImportError:                     # QUERIES · 지표 함수만 쓰는 곳(scripts/search_baseline_eval.py)은 httpx 없이 import
    httpx = None

# (한국어 질의, 키워드 규칙: 각 그룹마다 하나 이상 매칭 + 모든 그룹 만족 = 정답)
# recsys/search_eval.py 와 같은 세트 (정답 판정 룰 재사용).
QUERIES: list[tuple[str, list[str]]] = [
    ("검은색 원피스", [r"dress", r"black"]),
    ("여름 꽃무늬 원피스", [r"dress", r"floral|flower"]),
    ("흰색 티셔츠", [r"t-?shirt|\btee", r"white"]),
    ("청자켓", [r"jacket", r"denim|jean"]),
    ("하이웨이스트 청바지", [r"jean|denim"]),
    ("남성 러닝화", [r"run|sneaker|trainer"]),
    ("앵클 부츠", [r"boot"]),
    ("샌들", [r"sandal"]),
    ("울 스웨터", [r"sweater|jumper|pullover|knit"]),
    ("가디건", [r"cardigan"]),
    ("후드티", [r"hood"]),
    ("겨울 코트", [r"coat|parka|puffer"]),
    ("블레이저", [r"blazer"]),
    ("린넨 셔츠", [r"shirt|blouse", r"linen"]),
    ("치마", [r"skirt"]),
    ("반바지", [r"short"]),
    ("요가 레깅스", [r"legging|tights"]),
    ("스포츠 브라", [r"bra\b|bralette"]),
    ("수영복", [r"swim|bikini"]),
    ("잠옷", [r"paja|pyja|sleep|night"]),
    ("양말", [r"sock"]),
    ("가죽 벨트", [r"belt", r"leather"]),
    ("야구 모자", [r"cap\b|hat\b|baseball"]),
    ("실크 스카프", [r"scarf|scarves"]),
    ("핸드백", [r"bag|purse|tote"]),
    ("아동 티셔츠", [r"t-?shirt|\btee|top", r"kid|child|boy|girl|baby|toddler"]),
    ("스트라이프 셔츠", [r"shirt|top|blouse", r"stripe"]),
    ("빨간 원피스", [r"dress", r"\bred\b"]),
    ("체크 셔츠", [r"shirt", r"plaid|check|flannel"]),
    ("패딩 조끼", [r"vest|gilet", r"puffer|padded|quilted|down"]),
    ("와이드 팬츠", [r"pant|trouser", r"wide"]),
    ("트렌치코트", [r"trench"]),
    ("카고 바지", [r"cargo"]),
    ("미니 원피스", [r"dress", r"mini|short"]),
    ("로퍼", [r"loafer"]),
    ("백팩", [r"backpack"]),
    ("버킷햇", [r"bucket"]),
    ("트위드 자켓", [r"jacket|blazer|coat", r"tweed"]),
    ("벨벳 원피스", [r"dress", r"velvet"]),
    ("코듀로이 바지", [r"pant|trouser", r"corduroy|\bcord"]),
]


def is_relevant(item: dict, rule_patterns: list[str]) -> bool:
    """상품이 질의 규칙을 만족하면 True. title + description + category 합친 소문자 doc 에 그룹마다 하나 이상 매칭."""
    doc = " ".join(str(item.get(f) or "") for f in ("title", "description", "category", "name")).lower()
    return all(re.search(p, doc, re.I) for p in rule_patterns)


def mrr_at_k(rels: list[bool], k: int = 10) -> float:
    """첫 번째 정답 순위의 역수. 상위 k 안에 정답 없으면 0."""
    for i, r in enumerate(rels[:k]):
        if r:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(rels: list[bool], k: int = 10) -> float:
    """DCG / IDCG. 이진 관련도 가정."""
    rels_k = [int(bool(r)) for r in rels[:k]]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels_k))
    ideal_n = min(sum(rels_k), k)
    if ideal_n == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    return dcg / idcg


def precision_at_k(rels: list[bool], k: int = 10) -> float:
    return sum(1 for r in rels[:k] if r) / k


def search_once(client: httpx.Client, base: str, q: str, k: int, disable_parse: bool) -> dict:
    """POST /search 호출. 응답의 items 리스트 반환."""
    r = client.post(f"{base}/search", data={"q": q, "k": k, "disable_parse": disable_parse}, timeout=30.0)
    r.raise_for_status()
    return r.json()


def eval_one(client, base, q, rule, k, disable_parse) -> dict:
    body = search_once(client, base, q, k, disable_parse)
    items = body.get("items", []) or body.get("results", [])
    rels = [is_relevant(it, rule) for it in items]
    return {
        "query": q,
        "mrr@10": round(mrr_at_k(rels, 10), 4),
        "ndcg@10": round(ndcg_at_k(rels, 10), 4),
        "precision@10": round(precision_at_k(rels, 10), 4),
        "parsed": body.get("parsed_query"),
        "n_items": len(items),
        "latency_ms": body.get("latency_ms"),
    }


def summary(per_q: list[dict]) -> dict:
    n = len(per_q)
    if n == 0:
        return {}
    return {m: round(sum(x[m] for x in per_q) / n, 4) for m in ("mrr@10", "ndcg@10", "precision@10")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:8001", help="FastAPI base URL")
    ap.add_argument("--k", type=int, default=20, help="search k (response 는 상위 k)")
    ap.add_argument("--out", type=Path, default=None, help="결과 JSON 저장")
    a = ap.parse_args()
    if httpx is None:
        sys.exit("httpx 가 필요합니다. pip install httpx")

    with httpx.Client() as client:
        results = {"filter_on": [], "filter_off": []}
        for mode, flag in (("filter_on", False), ("filter_off", True)):
            print(f"\n── {mode} (disable_parse={flag}) ──")
            for q, rule in QUERIES:
                try:
                    row = eval_one(client, a.base, q, rule, a.k, flag)
                except httpx.HTTPError as e:
                    print(f"  {q}: 실패 {e}")
                    continue
                results[mode].append(row)
                print(f"  {q:<20}  MRR {row['mrr@10']:.3f}  NDCG {row['ndcg@10']:.3f}  P@10 {row['precision@10']:.3f}"
                      + (f"  [parsed]" if row['parsed'] else ""))
        on, off = summary(results["filter_on"]), summary(results["filter_off"])

    print("\n================  평균 (상위 10 기준)  ================")
    print(f"{'지표':<14}{'filter_on':>12}{'filter_off':>12}{'차이':>10}")
    for m in ("mrr@10", "ndcg@10", "precision@10"):
        diff = (on.get(m, 0) - off.get(m, 0))
        sign = "+" if diff >= 0 else ""
        print(f"{m:<14}{on.get(m, 0):>12.4f}{off.get(m, 0):>12.4f}{sign+format(diff, '.4f'):>10}")
    spec = {"mrr@10": 0.55, "ndcg@10": 0.50}
    print("\n명세 목표 유지 확인:")
    for m, th in spec.items():
        print(f"  {m} ≥ {th}: on={on.get(m, 0):.3f} {'✓' if on.get(m, 0) >= th else '✗'}"
              f"  off={off.get(m, 0):.3f} {'✓' if off.get(m, 0) >= th else '✗'}")

    out = {"queries": len(QUERIES), "k": a.k,
           "filter_on_avg": on, "filter_off_avg": off,
           "per_query": results}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n→ {a.out} 저장")


if __name__ == "__main__":
    main()
