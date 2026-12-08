"""시뮬레이터 생성 결과 검증 리포트 (페르소나_v0.3.md 7절): 서버 실행 로그를 참조 통계 · 페르소나 설계와 비교한다.

1. 참조 통계 비교 — personas.yaml `retailrocket_reference` (진단용, 확률을 맞춘 것은 아님):
   세션 장바구니율 · 세션 구매율 · 재구매 고객 비율 (구매 고객 중 2개 이상 세션에서 산 고객)
2. 페르소나별 — 노출 CTR, 클릭 → 장바구니 → 구매 전환, 구매 상품 평균 가격, 선호 소분류 · 브랜드 일치율
   (설계대로 갈리는지: 예) 가성비 추구형의 구매 가격이 낮고, 브랜드충성의 브랜드 일치율이 높아야 한다)
3. 페르소나 × A/B — 실행 전체(모든 세션)에서 클릭 · 장바구니 · 구매를 한 번 이상 한 고객 비율, B − A · 95% 구간 · p
   (ab.compare_customers). 지표마다 페르소나 7개 비교에 Holm(FWER) · Benjamini–Hochberg(FDR) 보정 p를 함께 준다
   (멘토 피드백 2). 그룹은 서버 recommend_requests.variant.

실행 (api 컨테이너):
  docker compose run --rm --no-deps -v "$PWD/simulator:/app/simulator" -v "$PWD/recsys:/app/recsys:ro" api \\
    python -m simulator.validation_report --run-id ab6k-1130 --customers 6000 --out /app/simulator/runs/validation_ab6k_1130.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .ab import benjamini_hochberg, compare_customers, holm
from .config import load_config
from .persona_behavior import PersonaBehavior


def load_run(run_id: str):
    """(세션 id → 고객 순번, 세션 순번), 이벤트 [(session_id, type, item_id)], 상품 {id: (가격, 소분류, 브랜드)}."""
    from sqlalchemy import select

    from app.db import SessionLocal
    from app.models import Brand, Event, Item
    with SessionLocal() as db:
        ev = db.execute(select(Event.session_id, Event.type, Event.item_id)
                        .where(Event.session_id.like(f"{run_id}:c%"), Event.is_setup == False)).all()   # noqa: E712
        ids = {i for _, _, i in ev if i is not None}
        items = {}
        for chunk in [sorted(ids)[k:k + 5000] for k in range(0, len(ids), 5000)]:
            for i, price, cat, brand in db.execute(select(Item.id, Item.price, Item.category, Brand.name)
                                                   .outerjoin(Brand, Brand.id == Item.brand_id).where(Item.id.in_(chunk))):
                items[i] = (price, cat or "", (brand or "").lower())
    return ev, items


def load_variants(run_id: str) -> dict[int, str]:
    """{고객 순번: 서버가 배정한 그룹}."""
    from sqlalchemy import select

    from app.db import SessionLocal
    from app.models import RecommendRequest
    with SessionLocal() as db:
        rows = db.execute(select(RecommendRequest.session_id, RecommendRequest.variant)
                          .where(RecommendRequest.session_id.like(f"{run_id}:c%")).distinct()).all()
    out = {}
    for sid, v in rows:
        ci = int(sid.split(":")[1][1:])
        if out.setdefault(ci, v) != v:                                # 고객 해시 배정이므로 한 고객은 한 그룹이어야 한다
            raise ValueError(f"고객 {ci}에 그룹이 둘 이상: {out[ci]} · {v}")
    return out


def persona_ab(sess: dict, variants: dict[int, str], pb: PersonaBehavior) -> dict:
    done = defaultdict(set)                                           # 고객 → 한 번이라도 한 행동
    for sid, s in sess.items():
        done[int(sid.split(":")[1][1:])].update(t for t in ("click", "add_to_cart", "purchase") if s.get(t))
    out = {}
    for t in ("click", "add_to_cart", "purchase"):
        byp = defaultdict(list)
        for ci, v in variants.items():
            if v in ("A", "B"):
                byp[pb.persona(ci)].append({"customer_id": str(ci), "variant": v, "did_in_run": t in done[ci]})
        out[f"user_{t}_rate"] = {}
        for p, rs in sorted(byp.items()):
            c = compare_customers(rs, min_per_arm=50, outcome="did_in_run")
            out[f"user_{t}_rate"][p] = {"A": round(c["A"]["rate"], 4), "B": round(c["B"]["rate"], 4),
                                        "diff": round(c["difference_B_minus_A"], 4), "ci95": [round(x, 4) for x in c["ci95"]],
                                        "p": None if c["p_value"] is None else float(f"{c['p_value']:.3g}"),
                                        "n": [c["A"]["customers"], c["B"]["customers"]]}
        rows = out[f"user_{t}_rate"]
        names = sorted(rows)
        ps = [rows[n]["p"] for n in names]
        for n, p_h, p_b in zip(names, holm(ps), benjamini_hochberg(ps)):
            rows[n]["p_holm"] = None if p_h is None else float(f"{p_h:.3g}")
            rows[n]["p_bh"] = None if p_b is None else float(f"{p_b:.3g}")
    return out


def report(run_id: str, pb: PersonaBehavior, reference: dict) -> dict:
    ev, items = load_run(run_id)
    sess = defaultdict(lambda: defaultdict(list))                     # session → type → [item]
    for sid, t, i in ev:
        sess[sid][t].append(i)
    n_sessions = len(sess)
    cart_sessions = sum(1 for s in sess.values() if s.get("add_to_cart"))
    buy_sessions = sum(1 for s in sess.values() if s.get("purchase"))
    buy_sessions_by_customer = defaultdict(int)
    for sid, s in sess.items():
        if s.get("purchase"):
            buy_sessions_by_customer[sid.split(":")[1]] += 1
    buyers = len(buy_sessions_by_customer)
    repeat = sum(1 for v in buy_sessions_by_customer.values() if v >= 2)
    overall = {"sessions": n_sessions, "customers": len({sid.split(":")[1] for sid in sess}),
               "session_cart_rate": round(cart_sessions / n_sessions, 4) if n_sessions else None,
               "session_buy_rate": round(buy_sessions / n_sessions, 4) if n_sessions else None,
               "repeat_buyer_rate": round(repeat / buyers, 4) if buyers else None,
               "events_per_session": round(len(ev) / n_sessions, 1) if n_sessions else None}
    ref = {k: reference.get(k) for k in ("session_cart_rate", "session_buy_rate", "repeat_buyer_rate")}

    by_p = defaultdict(lambda: defaultdict(float))
    prices = defaultdict(list)
    db_to_key = {int(v): k for k, v in pb.key_to_db.items()}          # 일치 판정은 엔진(item_features)과 같은 기준:
    for sid, s in sess.items():                                       # 소분류 = category 전체 경로, 브랜드 = brand_norm
        ci = int(sid.split(":")[1][1:])
        c = pb.customers[ci]
        p = c["persona"]
        d = by_p[p]
        d["sessions"] += 1
        d["view"] += len(s.get("view", []))
        for t in ("click", "add_to_cart", "purchase"):
            d[t] += len(s.get(t, []))
        brands = set(c.get("preferred_brands", []))
        for i in s.get("click", []):
            prod = pb.products.get(db_to_key.get(i))
            if prod is None:
                d["click_unmapped"] += 1
                continue
            d["click_cat_match"] += prod["category"] == c.get("preferred_category")
            d["click_brand_match"] += prod["brand_norm"] in brands
        for i in s.get("purchase", []):
            price = items.get(i, (None,))[0]
            if price is not None:
                prices[p].append(price)
    personas = {}
    for p, d in sorted(by_p.items()):
        personas[p] = {"sessions": int(d["sessions"]), "ctr": round(d["click"] / d["view"], 4) if d["view"] else None,
                       "click_to_cart": round(d["add_to_cart"] / d["click"], 3) if d["click"] else None,
                       "cart_to_purchase": round(d["purchase"] / d["add_to_cart"], 3) if d["add_to_cart"] else None,
                       "purchases": int(d["purchase"]),
                       "mean_purchase_price": round(float(np.mean(prices[p])), 2) if prices[p] else None,
                       "click_preferred_category_share": round(d["click_cat_match"] / d["click"], 3) if d["click"] else None,
                       "click_preferred_brand_share": round(d["click_brand_match"] / d["click"], 3) if d["click"] else None,
                       "click_unmapped": int(d["click_unmapped"])}
    return {"run_id": run_id, "overall": overall, "reference_retailrocket": ref, "by_persona": personas,
            "by_persona_ab": persona_ab(sess, load_variants(run_id), pb)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--customers", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--catalog", type=Path, default=Path("/data/full_catalog"))
    ap.add_argument("--item-snapshot", type=Path, default=Path("/data/db_items.json"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pb = PersonaBehavior(a.catalog, a.item_snapshot, a.customers, seed=a.seed)
    ref = load_config(Path(__file__).with_name("personas.yaml"))["retailrocket_reference"]
    r = report(a.run_id, pb, ref)
    a.out.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
