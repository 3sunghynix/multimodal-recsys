"""시뮬레이터 보정 2단계 — RetailRocket으로 페르소나별 행동 확률 (시뮬레이터_보정계획.md 4-2 · 5절).

RetailRocket은 상품 정보가 익명이라 "무엇을 좋아하나"는 추정하지 않는다. "얼마나 보고 · 담고 · 사나"만 추정한다.

기간 (1단계 P0 · P1 · P2와 같은 방식)
   A1: 2015-05-03 ~ 07-10 — 방문자 지표 · 페르소나 배정
   A2: 2015-07-11 ~ 08-10 — 배정된 방문자의 행동 확률 추정
   B : 2015-08-11 ~ 09-18 — 검증 전용
   배정과 추정 기간을 나눈 이유: 같은 기간이면 "샀다"로 배정된 그룹의 구매 확률이 정의상 부풀고 "안 샀다"로 배정된
   눈팅형은 낮아진다(선택 효과). 같은 기간으로 했을 때 그룹 확률이 B에서 전체 평균보다 나빴다(--same-period로 재현).

배정 (계획 4-2, A 기간, 30분 공백 세션)
   대상: 세션 2회 이상이거나 장바구니 · 구매 1회 이상. 조회 1회 방문자 등 제외 비율을 보고한다.
   우선순위 실용주의 → 충동구매 → 신중탐색 → 트렌드세터 → 눈팅형, 규칙에 안 맞으면 unassigned.
   가성비 · 브랜드충성은 가격 · 브랜드가 없어 배정 불가 → RetailRocket 구매자 전체 값으로 채운다.

추정 (엔진 규칙과 같은 조건부 확률)
   cart_probability     = P(같은 세션에서 장바구니 | 그 상품 조회)       — 우리 "클릭" ≈ RetailRocket "조회"
   purchase_probability = P(같은 세션에서 구매 | 그 상품 장바구니)
   세션당 조회 수 · 세션 수 · 재방문 간격도 기록한다. 클릭 기준 확률(노출 → 클릭)은 노출 기록이 없어 추정 불가.

검증 (B 기간)
   A에서 배정된 방문자의 B 기간 (조회 → 장바구니), (장바구니 → 구매) 쌍을 그룹별 A 확률과 전체 A 확률로 예측해
   로그손실을 비교한다. 그룹 확률이 이기면 페르소나 구분이 이후 행동에도 유지된다는 뜻이다.
   주의: 눈팅형은 "조회당 구매 하위"로 정의돼, A 기간 구매 확률이 정의상 낮다(선택 효과) → B 검증이 중요하다.

실행
   python -m simulator.calibrate_behavior --raw C:/msrs_data/retailrocket/raw --config simulator/personas_calibrated_strength.yaml \
       --out-config simulator/personas_calibrated_behavior.yaml --out-report simulator/runs/calibration_behavior.json
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import load_config

SPLIT1 = pd.Timestamp("2015-07-11")       # A1 끝 = 배정 기간 끝
SPLIT = pd.Timestamp("2015-08-11")        # A2 끝 = 추정 기간 끝, 이후 B = 검증
GAP_MS = 30 * 60 * 1000
TOP, BOTTOM = 0.75, 0.25
RR_PERSONAS = ("practical", "impulse_buyer", "careful_explorer", "trendsetter", "window_shopper")
UNASSIGNABLE = ("value_seeker", "brand_loyal")


def load_events(raw: Path) -> pd.DataFrame:
    e = pd.read_csv(raw / "events.csv")
    e = e.sort_values(["visitorid", "timestamp"], kind="mergesort").reset_index(drop=True)
    new = (e.visitorid != e.visitorid.shift()) | (e.timestamp - e.timestamp.shift() > GAP_MS)
    e["session"] = new.cumsum()
    cats = []
    for part in ("item_properties_part1.csv", "item_properties_part2.csv"):
        for chunk in pd.read_csv(raw / part, chunksize=2_000_000):
            cats.append(chunk[chunk.property == "categoryid"][["timestamp", "itemid", "value"]])
    cat = pd.concat(cats).sort_values("timestamp").drop_duplicates("itemid", keep="last")
    e["category"] = e.itemid.map(dict(zip(cat.itemid, cat.value.astype(int))))
    e["time"] = pd.to_datetime(e.timestamp, unit="ms")
    return e


def pair_rates(e: pd.DataFrame) -> pd.DataFrame:
    """(방문자, 세션, 상품) 쌍마다 조회 · 장바구니 · 구매 여부 (같은 세션)."""
    f = pd.DataFrame({"visitorid": e.visitorid, "session": e.session, "itemid": e.itemid,
                      "viewed": e.event == "view", "carted": e.event == "addtocart", "bought": e.event == "transaction"})
    return f.groupby(["visitorid", "session", "itemid"], sort=False)[["viewed", "carted", "bought"]].max().reset_index()


def visitor_metrics(e: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    views = e[e.event == "view"]
    item_views = views.groupby("itemid").size()
    pop_pct = item_views.rank(pct=True)
    v = pd.DataFrame({"views": views.groupby("visitorid").size(),
                      "sessions": e.groupby("visitorid").session.nunique(),
                      "carts": e[e.event == "addtocart"].groupby("visitorid").size(),
                      "buys": e[e.event == "transaction"].groupby("visitorid").size()}).fillna(0)
    vp = pairs[pairs.viewed]
    v["view_to_cart"] = vp.groupby("visitorid").carted.mean()
    cp = pairs[pairs.carted]
    v["cart_to_buy"] = cp.groupby("visitorid").bought.mean()
    v["buy_per_view"] = v.buys / v.views.replace(0, np.nan)
    tx = e[e.event == "transaction"]
    first_view = views.groupby(["visitorid", "itemid"]).agg(fv=("timestamp", "min"), fs=("session", "min"),
                                                             nviews=("timestamp", "size"))
    t = tx.merge(first_view, left_on=["visitorid", "itemid"], right_index=True, how="left")
    t["same_session"] = t.fs.isna() | (t.fs == t.session)
    t["hours"] = (t.timestamp - t.fv.fillna(t.timestamp)) / 3.6e6
    t["sessions_to_buy"] = t.session - t.fs.fillna(t.session)
    # 비교 폭: 구매 전 같은 카테고리에서 본 다른 상품 수
    vc = views[["visitorid", "itemid", "category", "timestamp"]].dropna(subset=["category"])
    m = t[["visitorid", "itemid", "category", "timestamp"]].dropna(subset=["category"]).merge(
        vc, on=["visitorid", "category"], suffixes=("", "_v"))
    m = m[(m.timestamp_v <= m.timestamp) & (m.itemid_v != m.itemid)]
    breadth = m.groupby(["visitorid", "itemid"]).itemid_v.nunique()
    t["breadth"] = [breadth.get((a, b), 0) for a, b in zip(t.visitorid, t.itemid)]
    t["pop"] = t.itemid.map(pop_pct).fillna(0)
    tv = t.groupby("visitorid")
    v["first_session_buy_share"] = tv.same_session.mean()
    t["deliberate"] = (t.sessions_to_buy >= 1) | (t.hours >= 24)
    v["deliberate_share"] = t.groupby("visitorid").deliberate.mean()
    v["breadth"] = tv.breadth.mean()
    g = tx.groupby("visitorid")                      # 벡터화 (REES46 규모): 구매 2건 이상만, 카테고리를 모르면 상품 기준
    n, ucat, uitem, known = g.size(), g.category.nunique(), g.itemid.nunique(), g.category.count()
    rep = pd.Series(np.where(known == n, 1 - ucat / n, 1 - uitem / n), index=n.index)
    v["repeat_share"] = rep.where(n >= 2)
    seen_pop = views.assign(p=views.itemid.map(pop_pct)).groupby("visitorid").p.mean()
    v["pop_pct"] = tv["pop"].mean().reindex(v.index).fillna(seen_pop)
    return v


def assign(v: pd.DataFrame) -> pd.Series:
    """계획 4-2 규칙 (분위수는 대상 방문자 안에서). 우선순위 순서로 먼저 맞는 페르소나."""
    buyers = v[v.buys > 0]
    q = lambda s, p: s.quantile(p)
    rules = {
        "practical": (v.buys >= 2) & (v.repeat_share >= 0.5),
        "impulse_buyer": (v.buys > 0) & (v.first_session_buy_share >= 0.5) & (v.breadth <= q(buyers.breadth, BOTTOM)),
        "careful_explorer": (v.buys > 0) & (v.deliberate_share >= 0.5) & (v.breadth >= q(buyers.breadth, TOP)),
        "trendsetter": v.pop_pct >= q(v.pop_pct, TOP),
        "window_shopper": (v.views >= q(v.views, TOP)) & ((v.buys == 0) | (v.buy_per_view <= q(buyers.buy_per_view, BOTTOM))),
    }
    out = pd.Series("unassigned", index=v.index)
    for p in reversed(RR_PERSONAS):
        out[rules[p].fillna(False)] = p
    return out


def rates(pairs: pd.DataFrame) -> dict:
    vp, cp = pairs[pairs.viewed], pairs[pairs.carted]
    return {"view_pairs": int(len(vp)), "cart_pairs": int(len(cp)),
            "cart_probability": float(vp.carted.mean()) if len(vp) else None,
            "purchase_probability": float(cp.bought.mean()) if len(cp) else None}


def session_stats(e: pd.DataFrame) -> dict:
    s = e[e.event == "view"].groupby("session").size()
    per_visitor = e.groupby("visitorid").session.nunique()
    starts = e.groupby("session").agg(v=("visitorid", "first"), t=("timestamp", "min")).sort_values(["v", "t"])
    gap = starts.groupby("v").t.diff().dropna() / 3.6e6
    return {"views_per_session_mean": round(float(s.mean()), 3), "views_per_session_median": float(s.median()),
            "sessions_per_visitor_mean": round(float(per_visitor.mean()), 3),
            "revisit_gap_hours_median": round(float(gap.median()), 2) if len(gap) else None}


def logloss(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


SHRINK = {"cart_probability": ("view_pairs", 1000), "purchase_probability": ("cart_pairs", 100)}


def shrink(group: dict, prior: dict, strength: dict = SHRINK) -> dict:
    """경험적 베이즈 축소 (#103 리뷰 D): (k + m · 전체 확률) / (n + m). 표본이 작은 그룹일수록 전체 평균 쪽으로 당긴다.
    m(가상 표본 수)은 장바구니 1,000 조회쌍 · 구매 100 장바구니쌍으로 고정 — B 결과로 고르지 않는다."""
    out = {}
    for p, r in group.items():
        q = dict(r)
        for key, (n_key, m) in strength.items():
            n = r[n_key]
            k = (r[key] or 0.0) * n
            q[key] = (k + m * prior[key]) / (n + m)
        q["shrunk"] = {key: m for key, (_, m) in strength.items()}
        out[p] = q
    return out


def validate(pairs_b: pd.DataFrame, persona: pd.Series, group_rates: dict, overall: dict) -> dict:
    out = {}
    pb = pairs_b[pairs_b.visitorid.isin(persona.index)].copy()
    pb["persona"] = pb.visitorid.map(persona)
    for step, cond, target in (("cart", "viewed", "carted"), ("purchase", "carted", "bought")):
        d = pb[pb[cond]]
        key = f"{step}_probability"
        grp = d.persona.map(lambda p: group_rates.get(p, {}).get(key) or overall[key])
        out[step] = {"pairs": int(len(d)), "logloss_group": round(logloss(d[target], grp), 5),
                     "logloss_pooled": round(logloss(d[target], np.full(len(d), overall[key])), 5),
                     "by_persona_B": {p: {"pairs": int((d.persona == p).sum()),
                                          "B_rate": round(float(d[d.persona == p][target].mean()), 4)
                                          if (d.persona == p).any() else None,
                                          "A_rate": round(group_rates.get(p, {}).get(key) or float("nan"), 4)}
                                      for p in sorted(d.persona.unique())}}
    return out


def build_config(cfg: dict, group: dict, overall_buyers: dict, sessions: dict, shares: dict, meta: dict) -> dict:
    c = copy.deepcopy(cfg)
    c["status"] = "calibrated_stage2_behavior_rates"
    c["behavior"]["status"] = "calibrated_retailrocket_conditional_rates; click base not estimable"
    c["calibration"]["stage2_behavior"] = {**meta, "retailrocket_assigned_share": shares, "sessions": sessions}
    for p in c["personas"]:
        r = group.get(p["id"])
        src = r if r and r["cart_pairs"] >= 30 else overall_buyers
        o = p.setdefault("behavior_overrides", {})
        o["cart_probability"] = round(src["cart_probability"], 4)
        o["purchase_probability"] = round(src["purchase_probability"], 4)
        p["behavior_calibration"] = {"estimated": src is r, "filled_with": None if src is r else "retailrocket_buyers_mean",
                                     "view_pairs": src["view_pairs"], "cart_pairs": src["cart_pairs"],
                                     "shrinkage_pseudo_counts": src.get("shrunk"),
                                     "click_base_probability": "unchanged (not estimable: no impression log)"}
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-config", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    ap.add_argument("--same-period", action="store_true", help="배정 · 추정을 같은 A 기간으로 (선택 효과 비교용)")
    a = ap.parse_args()
    e = load_events(a.raw)
    cut = SPLIT if a.same_period else SPLIT1
    A1, A, B = e[e.time < cut], e[(e.time >= (pd.Timestamp(0) if a.same_period else SPLIT1)) & (e.time < SPLIT)], e[e.time >= SPLIT]
    pairs_a1 = pair_rates(A1)
    pairs_a, pairs_b = (pairs_a1 if a.same_period else pair_rates(A)), pair_rates(B)
    v = visitor_metrics(A1, pairs_a1)
    eligible = v[(v.sessions >= 2) | (v.carts > 0) | (v.buys > 0)]
    persona = assign(eligible)
    group = {p: rates(pairs_a[pairs_a.visitorid.isin(persona[persona == p].index)]) for p in sorted(persona.unique())}
    buyers = eligible[eligible.buys > 0].index
    overall_buyers = rates(pairs_a[pairs_a.visitorid.isin(buyers)])
    overall_eligible = rates(pairs_a[pairs_a.visitorid.isin(eligible.index)])
    sessions = {p: session_stats(A[A.visitorid.isin(persona[persona == p].index)]) for p in sorted(persona.unique())}
    shares = {k: round(float(x), 4) for k, x in persona.value_counts(normalize=True).items()}
    report = {"same_period": a.same_period, "assign_end": str(cut.date()), "estimate_end": str(SPLIT.date()),
              "visitors_A1": int(len(v)), "eligible_A1": int(len(eligible)),
              "excluded_share": round(1 - len(eligible) / len(v), 4), "assigned_share": shares,
              "group_rates_A": group, "overall_buyers_A": overall_buyers, "overall_eligible_A": overall_eligible,
              "all_visitors_A": rates(pairs_a), "sessions_A": sessions,
              "validation_B": validate(pairs_b, persona, group, overall_eligible),
              "group_rates_A_shrunk": (shrunk := shrink(group, overall_eligible)),
              "validation_B_shrunk": validate(pairs_b, persona, shrunk, overall_eligible),
              "shrink_sensitivity_B": {f"cart{mc}_purchase{mp}": {
                  st: v["logloss_group"] for st, v in validate(
                      pairs_b, persona, shrink(group, overall_eligible, {"cart_probability": ("view_pairs", mc),
                                                                        "purchase_probability": ("cart_pairs", mp)}),
                      overall_eligible).items()} for mc, mp in ((0, 0), (300, 30), (1000, 100), (3000, 300))}}
    cfg = build_config(load_config(a.config), shrunk, overall_buyers, sessions, shares,
                       {"source": "RetailRocket events.csv (Kaggle, CC-BY-NC-SA-4.0)", "assign_end": str(cut.date()),
                        "estimate_end": str(SPLIT.date()), "same_period": a.same_period,
                        "rule": "시뮬레이터_보정계획.md 4-2"})
    a.out_config.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    load_config(a.out_config)
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("eligible_A1", "excluded_share", "assigned_share", "group_rates_A",
                                             "overall_buyers_A", "validation_B", "validation_B_shrunk",
                                             "shrink_sensitivity_B")}, ensure_ascii=False, indent=1,
                     default=float))


if __name__ == "__main__":
    main()
