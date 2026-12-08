"""시뮬레이터 보정 검증 — REES46 (시뮬레이터_보정계획.md 3 · 7절, 보정에 쓰지 않은 다른 쇼핑몰).

데이터: Kaggle "eCommerce behavior data from multi category store" (REES46), 2019-Oct.csv 한 달.
        조회 · 장바구니 · 구매 + 카테고리 이름 · 브랜드 · 가격. remove_from_cart는 쓰지 않는다.

판정 기준 (데이터를 보기 전에 고정, 계획 7절 "행동")
   RetailRocket 2단계(calibrate_behavior.py)와 같은 규칙 · 같은 방식으로 REES46 고객을 나누고 비교한다.
   - 기간: A1 = 10/01 ~ 10/20 (방문자 지표 · 4-2 규칙 배정), A2 = 10/21 ~ 10/31 (페르소나별 확률)
   - 확률: 장바구니 = P(같은 세션 장바구니 | 조회), 구매 = P(같은 세션 구매 | 장바구니), 세션 = 30분 공백
   - 페르소나 5개(실용주의 · 충동구매 · 신중탐색 · 트렌드세터 · 눈팅형) × 확률 2개 = 10칸마다
       통과 = REES46 값이 보정본 값의 95% 구간(RetailRocket A2 쌍 수로 계산한 Wilson 구간) 안에 있거나,
              기존 가정값(personas.yaml)보다 보정본 값에 가깝다 (|REES46 − 보정본| < |REES46 − 기존|).
   - 범위 2개: 전체 상품, 의류(category_code가 apparel로 시작). 주 결과는 **의류**(패션 시뮬레이터라서), 전체는 함께 보고.
   - 성공 = 의류에서 10칸 중 과반(6칸 이상) 통과. 못 넘으면 그대로 보고하고, 이 결과를 보고 시뮬레이터를 고치지 않는다.
   함께 보고(기준 없음): 페르소나 비율, 세션당 조회 수, 전체 평균 확률.
   탐색적(기준 없음): RetailRocket에서 배정할 수 없던 가성비 · 브랜드충성을 가격 · 브랜드로 나눠 본 값 (보정본은 구매자 평균으로 채움).

실행
   python -m simulator.validate_rees46 --csv C:/msrs_data/rees46/2019-Oct.csv \
       --calibrated simulator/runs/calibration_behavior.json --out simulator/runs/rees46_validation.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate_behavior import GAP_MS, RR_PERSONAS, assign, pair_rates, rates, session_stats, visitor_metrics
from .config import load_config

A1_END = pd.Timestamp("2019-10-21")
EVENT_MAP = {"view": "view", "cart": "addtocart", "purchase": "transaction"}


def wilson(k: float, n: float, z: float = 1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def load(csv: Path) -> pd.DataFrame:
    cols = ["event_time", "event_type", "product_id", "category_id", "category_code", "brand", "price", "user_id"]
    parts = []
    for ch in pd.read_csv(csv, usecols=cols, chunksize=5_000_000,
                          dtype={"event_type": "category", "product_id": "int64", "category_id": "int64",
                                 "category_code": "category", "brand": "category", "price": "float32", "user_id": "int64"}):
        ch = ch[ch.event_type.isin(list(EVENT_MAP))]
        parts.append(ch)
    e = pd.concat(parts, ignore_index=True)
    e["time"] = pd.to_datetime(e.event_time.str.slice(0, 19), format="%Y-%m-%d %H:%M:%S")
    e = pd.DataFrame({"visitorid": e.user_id.values, "timestamp": e.time.astype("int64").values // 1_000_000,
                      "event": e.event_type.astype(str).map(EVENT_MAP).values, "itemid": e.product_id.values,
                      "category": e.category_id.values, "category_code": e.category_code.values,
                      "brand": e.brand.values, "price": e.price.values, "time": e.time.values})   # 범주형 유지 (메모리)
    return e


def sessionize(e: pd.DataFrame) -> pd.DataFrame:
    e = e.sort_values(["visitorid", "timestamp"], kind="mergesort").reset_index(drop=True)
    new = (e.visitorid != e.visitorid.shift()) | (e.timestamp - e.timestamp.shift() > GAP_MS)
    e["session"] = new.cumsum()
    return e


def extra_groups(A1: pd.DataFrame) -> dict:
    """탐색적: 가성비(구매가 / 카테고리 중앙가의 고객 중앙값 하위 25%) · 브랜드충성(구매 3회 이상, 최다 브랜드 60% 이상)."""
    tx = A1[A1.event == "transaction"].copy()
    med = A1[A1.event == "view"].groupby("category").price.median()
    tx["rel"] = tx.price / tx.category.map(med)
    g = tx.groupby("visitorid")
    rel = g.rel.median()
    known = tx[tx.brand.notna()].assign(brand=lambda d: d.brand.astype(str))
    gb = known.groupby("visitorid")
    top = gb.brand.agg(lambda s: s.value_counts(normalize=True).iloc[0])
    return {"value_seeker": set(rel[rel <= rel.quantile(0.25)].index),
            "brand_loyal": set(top[(gb.size() >= 3) & (top >= 0.6)].index)}


def run_scope(e: pd.DataFrame, old: dict, cal: dict, cal_rates: dict) -> dict:
    A1, A2 = e[e.time < A1_END], e[e.time >= A1_END]
    pairs_a1, pairs_a2 = pair_rates(A1), pair_rates(A2)
    v = visitor_metrics(A1, pairs_a1)
    eligible = v[(v.sessions >= 2) | (v.carts > 0) | (v.buys > 0)]
    persona = assign(eligible)
    out = {"visitors_A1": int(len(v)), "eligible_A1": int(len(eligible)),
           "excluded_share": round(1 - len(eligible) / max(len(v), 1), 4),
           "assigned_share": {k: round(float(x), 4) for k, x in persona.value_counts(normalize=True).items()},
           "overall_eligible_A2": rates(pairs_a2[pairs_a2.visitorid.isin(eligible.index)]),
           "personas": {}, "passes": 0, "cells": 0}
    for p in RR_PERSONAS:
        ids = persona[persona == p].index
        r = rates(pairs_a2[pairs_a2.visitorid.isin(ids)])
        s = session_stats(A2[A2.visitorid.isin(ids)]) if len(ids) else {}
        cell = {"visitors": int(len(ids)), "sessions": s, **r}
        for step, key, n_key in (("cart", "cart_probability", "view_pairs"), ("purchase", "purchase_probability", "cart_pairs")):
            rv, cv, ov = r[key], cal[p][key], old[p][key]
            cr = cal_rates.get(p, {})
            ci = wilson(cr.get(key, 0) * cr.get(n_key, 0), cr.get(n_key, 0))
            if rv is None:
                cell[step] = {"rees46": None, "pass": None}
                continue
            inside = ci[0] is not None and ci[0] <= rv <= ci[1]
            closer = abs(rv - cv) < abs(rv - ov)
            cell[step] = {"rees46": round(rv, 4), "rees46_ci95": wilson(rv * r[n_key], r[n_key]), "calibrated": cv,
                          "calibrated_ci95": ci, "old": ov, "inside_calibrated_ci": bool(inside),
                          "closer_than_old": bool(closer), "pass": bool(inside or closer)}
            out["cells"] += 1
            out["passes"] += int(inside or closer)
        out["personas"][p] = cell
    extra = extra_groups(A1)
    out["exploratory_price_brand"] = {}
    for p, ids in extra.items():
        r = rates(pairs_a2[pairs_a2.visitorid.isin(ids)])
        out["exploratory_price_brand"][p] = {"visitors": len(ids), **r,
                                             "calibrated_filled": {k: cal[p][k] for k in ("cart_probability",
                                                                                         "purchase_probability")},
                                             "old": {k: old[p][k] for k in ("cart_probability", "purchase_probability")}}
    return out


def behavior_values(cfg: dict) -> dict:
    b = cfg["behavior"]
    return {p["id"]: {"cart_probability": p.get("behavior_overrides", {}).get("cart_probability", b["add_to_cart"]["probability"]),
                      "purchase_probability": p.get("behavior_overrides", {}).get("purchase_probability",
                                                                                  b["purchase"]["probability"])}
            for p in cfg["personas"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--old-config", type=Path, default=Path(__file__).with_name("personas.yaml"))
    ap.add_argument("--calibrated-config", type=Path, default=Path(__file__).with_name("personas_calibrated_final.yaml"))
    ap.add_argument("--calibrated", type=Path, required=True, help="calibrate_behavior.py 결과 (A2 쌍 수 → 95% 구간)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    old = behavior_values(load_config(a.old_config))
    cal = behavior_values(load_config(a.calibrated_config))
    cal_rates = json.loads(a.calibrated.read_text(encoding="utf-8"))["group_rates_A"]
    e = load(a.csv)
    print("loaded", len(e), flush=True)
    report = {"csv": a.csv.name, "events": int(len(e)), "a1_end": str(A1_END.date()), "scopes": {}}
    for scope in ("apparel", "all"):
        sub = e[e.category_code.astype(str).str.startswith("apparel")] if scope == "apparel" else e
        report["scopes"][scope] = run_scope(sessionize(sub.copy()), old, cal, cal_rates)
        r = report["scopes"][scope]
        print(scope, "passes", r["passes"], "/", r["cells"], flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    ap_ = report["scopes"]["apparel"]
    report["success"] = {"rule": "apparel passes >= 6 of 10", "passes": ap_["passes"], "cells": ap_["cells"],
                         "met": ap_["passes"] >= 6}
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(report["success"]))


if __name__ == "__main__":
    main()
