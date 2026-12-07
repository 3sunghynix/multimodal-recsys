"""시뮬레이터 보정 1단계 — H&M · Amazon 구매로 페르소나 7개의 선호 가중치를 추정하고, 추정에 안 쓴 기간으로 검증한다.

계획: docs/project/시뮬레이터_보정계획.md (4-1 배정 기준 · 5절 추정 · 7절 검증). 기간은 출처별 3분할이다
(persona_backtest와 같음). P0 = 배정 · 프로필, P1 = 가중치 추정, P2 = 검증 전용.

1. 배정 (`assign_rules`, P0 구매 3건 이상 고객). 임계값은 출처 안 분위수. 우선순위는
   실용주의 → 브랜드충성 → 가성비 → 신중탐색 → 트렌드세터이고, 어느 기준에도 안 맞으면 정의 지표의
   표준화 점수가 가장 큰 페르소나로 보낸다. 충동구매 · 눈팅형은 조회 기록이 없어 배정하지 않는다.
2. 추정 (`fit_weights`): 페르소나 그룹마다 P1 실제 구매(양성) vs 같은 출처 균등 무작위 상품 50개(음성)로
   로지스틱 회귀(표본 음성의 conditional logit 근사)를 맞춘다. 특성은 P0 프로필로 계산한
   popularity · familiarity · category · repurchase · brand · novelty · price_fit (price_fit이 price_affinity를 대체).
   가중치 = max(계수, 0) / 합 (0 ~ 1 점수 형식 유지). 음수 계수는 0으로 두고 기록한다.
   배정 불가 페르소나(충동구매 · 눈팅형)는 전체 고객으로 맞춘 값으로 채우고 estimated: false로 표시한다.
3. 설정 (`build_config`): personas.yaml을 복사해 preference_weights · required_features만 바꾸고 출처를 남긴다.
   행동 확률 · 비율은 2단계(RetailRocket)에서 바꾼다 — 지금은 기존 값 그대로, 배정 비율은 기록만 한다.
4. 검증 (`evaluate`, P2): 같은 고객 · 같은 음성 표본에서 기존 설정과 보정본을 비교한다.
   - 이후 구매 AUC: 배정 페르소나의 기존 가중치 / 보정 가중치 / 지금 방식(비율대로 무작위 페르소나, 기존 가중치)
   - 행동 분포: 인기 비례 200개 후보에서 click_probability 비례로 실제 구매 수만큼 고른 모의 구매 vs 실제

실행 (로컬 python, DB 불필요):
  python -m simulator.calibrate --catalog C:/msrs_data/full_catalog \\
    --out-config simulator/personas_calibrated.yaml --out-report simulator/runs/calibration_report.json
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import load_config
from .engine import item_features
from .persona_backtest import (METRICS, NEGATIVES, POOL, _catalog, _source_data, item_metrics, paired_diff,
                               sim_pick, wasserstein)
from .real_compare import auc, mean_ci

FIT_FEATURES = ("popularity_affinity", "familiarity_affinity", "category_affinity", "repurchase_affinity",
                "brand_affinity", "novelty_affinity", "price_fit", "price_affinity")
# price_affinity(예산 대비 쌀수록 1)는 가성비의 가격 민감도를 표현할 유일한 특성이라 다시 넣는다 (#103 리뷰 2)
PRIORITY = ("practical", "brand_loyal", "value_seeker", "careful_explorer", "trendsetter")
UNIDENTIFIABLE = ("impulse_buyer", "window_shopper")          # 구매 기록만으로 배정 불가
TOP, BOTTOM = 0.75, 0.25
BRAND_SHARE = 0.6
MIN_P0 = 3


# ---------------------------------------------------------------- 1. 배정

def customer_metrics(hist: pd.DataFrame, pop_pct: dict, cat_median: dict) -> dict:
    """P0 구매 이력(category · brand_norm · price · item_key, 시간순) → 배정 지표."""
    n = len(hist)
    seen_cat, seen_item, repeat = set(), set(), 0
    for k, c in zip(hist.item_key, hist.category):
        repeat += (k in seen_item) or (c in seen_cat)
        seen_cat.add(c)
        seen_item.add(k)
    rel = (hist.price / hist.category.map(cat_median)).replace([np.inf, -np.inf], np.nan)
    brands = hist.brand_norm.value_counts()
    return {"n": n,
            "repeat_share": repeat / max(n - 1, 1),
            "top_brand_share": float(brands.iloc[0] / n),
            "brand_diversity": float(len(brands) / n),
            "category_diversity": float(hist.category.nunique() / n),
            "rel_price": float(rel.median()) if rel.notna().any() else np.nan,
            "pop_pct": float(np.mean([pop_pct.get(k, 0.5) for k in hist.item_key]))}


def _top(s: pd.Series) -> pd.Series:
    """상위 25% (분위수가 최솟값과 같으면 최솟값 초과만 — 동점 0이 대거 뽑히지 않게)."""
    q = s.quantile(TOP)
    return (s >= q) & (s > s.min()) if q == s.min() else s >= q


def _bottom(s: pd.Series) -> pd.Series:
    """하위 25% (분위수가 최댓값과 같으면 최댓값 미만만)."""
    q = s.quantile(BOTTOM)
    return (s <= q) & (s < s.max()) if q == s.max() else s <= q


def assign_rules(m: pd.DataFrame, has_brands: bool) -> pd.Series:
    """고객 × 지표 표 → 페르소나 (우선순위 규칙, 나머지는 정의 지표 표준화 점수 최대)."""
    rules = {
        "practical": _top(m.repeat_share),
        "brand_loyal": (m.top_brand_share >= BRAND_SHARE) if has_brands else pd.Series(False, index=m.index),
        "value_seeker": _bottom(m.rel_price),
        "careful_explorer": (_top(m.category_diversity) & _top(m.brand_diversity)) if has_brands
        else _top(m.category_diversity),
        "trendsetter": _top(m.pop_pct),
    }
    out = pd.Series(None, index=m.index, dtype=object)
    for p in PRIORITY:
        out[out.isna() & rules[p].fillna(False)] = p

    def z(s):
        sd = s.std()
        return (s - s.mean()) / sd if sd and np.isfinite(sd) else s * 0
    score = pd.DataFrame({"practical": z(m.repeat_share), "value_seeker": -z(m.rel_price.fillna(m.rel_price.median())),
                          "careful_explorer": z(m.category_diversity), "trendsetter": z(m.pop_pct)})
    if has_brands:
        score["brand_loyal"] = z(m.top_brand_share)
    rest = out.isna()
    out[rest] = score[rest].idxmax(axis=1)
    return out


# ---------------------------------------------------------------- 2. 추정

def fit_weights(X: np.ndarray, y: np.ndarray, names=FIT_FEATURES) -> dict:
    """로지스틱 회귀 계수 → 0 이상으로 자르고 합 1로 정규화한 가중치 + 원 계수. 상수 특성은 0.
    X의 len(names)열 뒤에 붙은 열(출처 구분 등)은 함께 맞추되 가중치에는 넣지 않는다 — H&M은 브랜드가 1개라
    brand · novelty가 출처 표시처럼 움직여, 출처를 통제하지 않으면 두 출처를 합친 계수가 왜곡된다."""
    from sklearn.linear_model import LogisticRegression
    var = X.std(axis=0) > 1e-9                               # 앞 len(names)열 = 특성, 그 뒤 = 통제 열(출처 구분)
    coef = np.zeros(X.shape[1])
    if var[:len(names)].any() and len(set(y)) == 2:
        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(X[:, var], y)
        coef[var] = lr.coef_[0]
    coef, var = coef[:len(names)], var[:len(names)]
    pos = np.clip(coef, 0, None)
    w = pos / pos.sum() if pos.sum() > 0 else np.full(len(names), 1 / len(names))
    w = np.round(w, 4)
    w[np.argmax(w)] += round(1 - w.sum(), 4)                 # 반올림 후 합 정확히 1
    return {"weights": {n: round(float(v), 4) for n, v in zip(names, w) if v > 0},
            "coefficients": {n: round(float(c), 4) for n, c in zip(names, coef)},
            "negative_coefficients": [n for n, c in zip(names, coef) if c < 0],
            "constant_features": [n for n, v in zip(names, var) if not v]}


def _feature_rows(c, keys, by_key, controls=()):
    return [[item_features(c, by_key[k], by_key)[f] for f in FIT_FEATURES] + list(controls) for k in keys]


def profile(history: pd.DataFrame, cid: str, budget_quantile: float = 0.75) -> dict:
    """실제 이력 → 시뮬레이터 고객 dict (real_compare.profile + reference_price = 중앙 구매 가격)."""
    return {"customer_id": cid, "preferred_category": history.category.mode().iloc[0],
            "preferred_brands": history.brand_norm.value_counts().index[:3].tolist(),
            "budget": float(history.price.quantile(budget_quantile)),
            "reference_price": float(history.price.median()),
            "initial_purchase_keys": history.item_key.drop_duplicates().tolist()[-50:]}


# ---------------------------------------------------------------- 실제 고객 이력으로 가상 고객 (pilot.customer_source: real_profiles)

def largest_remainder(total: int, weights: dict) -> dict:
    """비율대로 정수 배분, 합이 정확히 total (engine.make_customers와 같은 최대 나머지 방식). #103 리뷰 3: round()는 14 → 15명."""
    wsum = sum(weights.values())
    counts = {p: int(total * w / wsum) for p, w in weights.items()}
    for p in sorted(counts, key=lambda p: (-(total * weights[p] / wsum - counts[p]), p))[:total - sum(counts.values())]:
        counts[p] += 1
    return counts


def make_real_customers(data, config, count=None):
    """train 구매 3건 이상 실제 고객을 4-1 규칙으로 배정하고, 페르소나마다 sampling_weight 비율만큼 표본을 뽑아
    engine.make_customers와 같은 모양의 고객을 만든다. 충동구매 · 눈팅형은 구매 기록으로 배정할 수 없어 전체 고객에서 뽑는다.
    이력 · 선호 소분류 · 브랜드 · 예산 · 기준 가격은 그 고객의 실제 구매에서 온다 (공개 익명 데이터)."""
    from .data import derived_seed
    pilot = config["pilot"]
    seed = pilot["seed"]
    specs = {p["id"]: p for p in config["personas"]}
    active = pilot["active_personas"]
    total = pilot.get("planned_customers", 700)
    counts = ({p: count for p in active} if count is not None
              else largest_remainder(total, {p: specs[p]["sampling_weight"] for p in active}))
    items = data.items.set_index("item_key", drop=False)
    pos = data.positive.merge(items[["category", "brand_norm", "price"]], left_on="item_key", right_index=True)
    pos = pos.sort_values("ts")
    pos["cid"] = pos.source + ":" + pos.user_id.astype(str)
    n = pos.groupby("cid").size()
    pool_ids = sorted(n[n >= MIN_P0].index)
    groups = dict(tuple(pos[pos.cid.isin(pool_ids)].groupby("cid")))
    assigned = {}
    for src in sorted(pos.source.unique()) if not config.get("preference_classes") else []:
        ids = [c for c in pool_ids if c.startswith(src + ":")]
        if not ids:
            continue
        prod = items[items.source == src]
        cat_median = prod.groupby("category").price.median().to_dict()
        # 인기 = train 구매 수 백분위 — 보정 때 배정(prepare_source → persona_backtest._catalog)과 같은 정의
        pop = dict(zip(prod.item_key, prod.positive_train_count.rank(pct=True)))
        m = pd.DataFrame({c: customer_metrics(groups[c], pop, cat_median) for c in ids}).T.astype(float)
        assigned.update(assign_rules(m, has_brands=prod.brand_norm.nunique() > 1).to_dict())
    customers, skipped = [], []
    rng = np.random.default_rng(derived_seed(seed, "real_profiles", "sample"))
    for persona in active:
        # 선호 클래스 구조(preference_classes)에서는 페르소나가 행동량만 정하므로 전체 고객에서 뽑는다 (보정결과 9절 제안 1)
        whole = persona in UNIDENTIFIABLE or bool(config.get("preference_classes"))
        cands = sorted(pool_ids) if whole else sorted(c for c, p in assigned.items() if p == persona)
        k = min(counts[persona], len(cands))
        if k < counts[persona]:
            skipped.append({"persona": persona, "requested": counts[persona], "available": len(cands),
                            "reason": "not_enough_assigned_real_customers"})
        for i, cid in enumerate(sorted(rng.choice(cands, k, replace=False).tolist()) if k else []):
            h = groups[cid]
            q = float(specs[persona].get("budget_quantile", 0.5))
            customers.append({"customer_id": f"real-{persona}-{i:04d}", "source": "sim", "persona": persona,
                              "preferred_category": h.category.mode().iloc[0],
                              "category_sampling_probability": None, "category_sampling_rule": {},
                              "preferred_brands": h.brand_norm.value_counts().index[:3].tolist(),
                              "budget": float(h.price.quantile(q)), "budget_quantile": q,
                              "reference_price": float(h.price.median()),
                              "initial_purchase_keys": h.item_key.drop_duplicates().tolist()[-50:],
                              "setup_seed": derived_seed(seed, "customer", cid), "setup_kind": "real_profile_train_only",
                              "real_customer": cid, "assigned_by_rules": assigned.get(cid)})
    return customers, skipped


# ---------------------------------------------------------------- 공통 준비

def prepare_source(items, events, src):
    ev, t1, t2 = _source_data(items[items.source == src], events, src)
    _, prod1, by1 = _catalog(items[items.source == src], ev[ev.ts < t1])
    _, prod2, by2 = _catalog(items[items.source == src], ev[ev.ts < t2])
    ev = ev[ev.item_key.isin(by2)].merge(prod2[["category", "brand_norm", "price"]], left_on="item_key",
                                         right_index=True)
    p0, p1, p2 = ev[ev.ts < t1], ev[(ev.ts >= t1) & (ev.ts < t2)], ev[ev.ts >= t2]
    n0 = p0.groupby("user_id").size()
    base = sorted(n0[n0 >= MIN_P0].index)
    g0 = dict(tuple(p0[p0.user_id.isin(base)].sort_values("ts").groupby("user_id")))
    cat_median = prod1.groupby("category").price.median().to_dict()
    pop1 = dict(zip(prod1.index, prod1.pop_pct))
    m = pd.DataFrame({u: customer_metrics(g0[u], pop1, cat_median) for u in base}).T
    m = m.astype(float)
    persona = assign_rules(m, has_brands=prod2.brand_norm.nunique() > 1)
    return {"source": src, "t1": t1, "t2": t2, "prod1": prod1, "by1": by1, "prod2": prod2, "by2": by2, "p0": p0, "p1": p1,
            "p2": p2, "g0": g0, "metrics": m, "persona": persona}


def fit_source(S, max_customers, rng):
    """P1 구매로 페르소나별 학습 행 (X, y) 수집."""
    g1 = dict(tuple(S["p1"].groupby("user_id")))
    users = [u for u in S["persona"].index if u in g1]
    if len(users) > max_customers:
        users = sorted(rng.choice(users, max_customers, replace=False).tolist())
    keys1 = S["prod1"].index.to_numpy()
    rows = defaultdict(lambda: ([], []))
    for u in users:
        pos = sorted(set(g1[u].item_key) & set(S["by1"]))
        neg = [k for k in rng.choice(keys1, NEGATIVES * 2, replace=False) if k not in set(pos)][:NEGATIVES]
        c = profile(S["g0"][u], str(u))
        X, y = rows[S["persona"][u]]
        ctrl = (float(S["source"] == "hm"),)
        X += _feature_rows(c, pos, S["by1"], ctrl) + _feature_rows(c, neg, S["by1"], ctrl)
        y += [1] * len(pos) + [0] * len(neg)
    return rows, len(users)


# ---------------------------------------------------------------- 3. 설정

def build_config(base: dict, fitted: dict, overall: dict, shares: dict, meta: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["status"] = "calibrated_stage1_preferences_only"
    cfg["pilot"]["customer_source"] = "real_profiles"           # 실제 고객 이력 표본 (make_real_customers)
    cfg["calibration"] = {**meta, "plan": "docs/project/시뮬레이터_보정계획.md",
                          "stage": "1 — preference weights from H&M · Amazon P1 purchases; behavior and shares unchanged",
                          "assigned_share_hm_amazon": shares}
    cfg["features"]["price_fit"] = {"definition": "exp(-|log(item.price / customer.reference_price)|)",
                                    "reference": "customer's median purchase price (synthetic: preferred-category median)"}
    for p in cfg["personas"]:
        f = fitted.get(p["id"])
        src = f if f else overall
        p["preference_weights"] = dict(src["weights"])
        p["required_features"] = sorted(src["weights"])
        p["preference_calibration"] = {"estimated": bool(f), "filled_with": None if f else "overall_fit",
                                       "coefficients": src["coefficients"],
                                       "negative_coefficients": src["negative_coefficients"],
                                       "rows": src.get("rows"), "customers": src.get("customers")}
    return cfg


# ---------------------------------------------------------------- 4. 검증

def evaluate(S, src, old_cfg, new_cfg, max_customers, rng) -> dict:
    old = {p["id"]: p for p in old_cfg["personas"]}
    new = {p["id"]: p for p in new_cfg["personas"]}
    pids = sorted(old)
    share = np.array([old[p]["sampling_weight"] for p in pids], float)
    share /= share.sum()
    g1, g2 = dict(tuple(S["p1"].groupby("user_id"))), dict(tuple(S["p2"].groupby("user_id")))
    users = [u for u in S["persona"].index if u in g1 and u in g2]
    eligible = len(users)
    if len(users) > max_customers:
        users = sorted(rng.choice(users, max_customers, replace=False).tolist())
    by2, prod2 = S["by2"], S["prod2"]
    keys2 = prod2.index.to_numpy()
    pop2 = prod2.positive_train_count.to_numpy(float) + 1.0
    pop2 /= pop2.sum()
    res = {k: defaultdict(list) for k in ("uniform", "popular")}
    by_src = new_cfg["calibration"].get("by_source", {}).get(src)

    def variants(p, r):
        """(라벨, 가중치를 가진 페르소나 dict). by_source = 이 출처만으로 맞춘 값 (#103 리뷰 1),
        overall = 페르소나 구분 없이 이 출처 전체로 맞춘 값 (리뷰 2 — 페르소나별 가중치가 실제로 돕는지 보는 기준선)."""
        out = [("old_random", old[r]), ("old_assigned", old[p]), ("calibrated_assigned", new[p])]
        if by_src:
            w = by_src["personas"].get(p) or by_src["overall"]
            out += [("calibrated_by_source", {**new[p], "preference_weights": w["weights"]}),
                    ("overall_by_source", {**new[p], "preference_weights": by_src["overall"]["weights"]})]
        return out
    groups = []
    real_m, sim_m = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for u in users:
        p = S["persona"][u]
        r = pids[int(rng.choice(len(pids), p=share))]
        hist = pd.concat([S["g0"][u], g1[u]]).sort_values("ts")
        pos = sorted(set(g2[u].item_key))
        groups.append(p)

        def scores(persona, keys):
            c = profile(hist, f"{src}:{u}", persona["budget_quantile"])
            w = persona["preference_weights"]
            return np.array([sum(wt * item_features(c, by2[k], by2)[n] for n, wt in w.items()) for k in keys])
        for kind, prob in (("uniform", None), ("popular", pop2)):
            neg = [k for k in rng.choice(keys2, NEGATIVES * 2, replace=False, p=prob) if k not in set(pos)][:NEGATIVES]
            for label, persona in variants(p, r):
                res[kind][label].append(auc(scores(persona, pos), scores(persona, neg)))
        med = float(hist.price.median())
        base_c = profile(hist, f"{src}:{u}")
        for k in pos:
            for mname, v in item_metrics(base_c, by2[k], by2, med).items():
                real_m[mname].append(v)
        pool = list(rng.choice(keys2, POOL, replace=False, p=pop2))
        for label, persona in variants(p, r):
            c = profile(hist, f"{src}:{u}", persona["budget_quantile"])
            for k in sim_pick(c, persona, pool, len(pos), by2, new_cfg, rng):
                for mname, v in item_metrics(base_c, by2[k], by2, med).items():
                    sim_m[label][mname].append(v)

    def mean(v):
        v = np.asarray([x for x in v if np.isfinite(x)], float)
        return round(float(v.mean()), 4) if len(v) else None
    pred = {}
    for kind, r in res.items():
        pred[kind] = {**{k: mean_ci(v) for k, v in r.items()},
                      "calibrated_minus_old_assigned": paired_diff(r["calibrated_assigned"], r["old_assigned"]),
                      "calibrated_minus_old_random": paired_diff(r["calibrated_assigned"], r["old_random"]),
                      **({"by_source_minus_overall_by_source": paired_diff(r["calibrated_by_source"], r["overall_by_source"]),
                          "by_source_minus_old_assigned": paired_diff(r["calibrated_by_source"], r["old_assigned"])}
                         if by_src else {}),
                      "by_persona": {p: {"customers": groups.count(p),
                                         "old": mean([a for a, g in zip(r["old_assigned"], groups) if g == p]),
                                         **({"by_source": mean([a for a, g in zip(r["calibrated_by_source"], groups) if g == p]),
                                             "overall_by_source": mean([a for a, g in zip(r["overall_by_source"], groups)
                                                                         if g == p])} if by_src else {}),
                                         "calibrated": mean([a for a, g in zip(r["calibrated_assigned"], groups)
                                                             if g == p])} for p in sorted(set(groups))}}
    dist = {}
    for mname in METRICS:
        real = [x for x in real_m[mname] if np.isfinite(x)]
        e = {"real": mean(real)}
        for label in sim_m:
            s = [x for x in sim_m[label][mname] if np.isfinite(x)]
            e[label] = mean(s)
            e[f"abs_gap_{label}"] = round(abs(mean(s) - mean(real)), 4) if s and real else None
            e[f"wasserstein_{label}"] = round(wasserstein(real, s), 4) if s and real else None
        dist[mname] = e
    return {"eligible_customers": eligible, "customers": len(users), "prediction": pred, "distribution": dist}


# ---------------------------------------------------------------- 실행

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=Path("/data/full_catalog"))
    ap.add_argument("--base-config", type=Path, default=Path(__file__).with_name("personas.yaml"))
    ap.add_argument("--fit-customers", type=int, default=5000, help="출처별 가중치 추정 고객 수 상한")
    ap.add_argument("--eval-customers", type=int, default=3000, help="출처별 P2 검증 고객 수 상한")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-config", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    a = ap.parse_args()
    items = pd.read_parquet(a.catalog / "items.parquet")
    events = pd.read_parquet(a.catalog / "events.parquet")
    base = load_config(a.base_config)
    rng = np.random.default_rng(a.seed)

    prepared, rows, report = {}, defaultdict(lambda: ([], [])), {"sources": {}}
    per_source = {}
    for src in ("hm", "amazon"):
        S = prepare_source(items, events, src)
        prepared[src] = S
        r, n = fit_source(S, a.fit_customers, rng)
        per_source[src] = r
        for p, (X, y) in r.items():
            rows[p][0].extend(X)
            rows[p][1].extend(y)
        report["sources"][src] = {"p1_start": S["t1"].isoformat(), "p2_start": S["t2"].isoformat(),
                                  "assigned_customers": int(len(S["persona"])), "fit_customers": n,
                                  "assigned_share": {k: round(float(v), 4) for k, v in
                                                     S["persona"].value_counts(normalize=True).items()}}
    fitted = {}
    for p, (X, y) in rows.items():
        f = fit_weights(np.asarray(X, float), np.asarray(y))
        f["rows"], f["customers"] = len(y), int(sum(prepared[s]["persona"].eq(p).sum() for s in prepared))
        fitted[p] = f
    allX = np.asarray([x for X, _ in rows.values() for x in X], float)
    ally = np.asarray([v for _, y in rows.values() for v in y])
    overall = fit_weights(allX, ally)
    overall["rows"] = len(ally)
    # 출처별로 따로 (#103 리뷰 1: 합치면 Amazon이 H&M 재구매 성향을 물려받는다). 표본 300행 미만 페르소나는 출처 전체 값
    by_source = {}
    for src, r in per_source.items():
        sx = np.asarray([x for X, _ in r.values() for x in X], float)
        sy = np.asarray([v for _, y in r.values() for v in y])
        ov = fit_weights(sx, sy)
        ov["rows"] = len(sy)
        ps = {}
        for p, (X, y) in r.items():
            if len(y) >= 300 and sum(y) >= 30:
                ps[p] = fit_weights(np.asarray(X, float), np.asarray(y))
                ps[p]["rows"] = len(y)
        by_source[src] = {"overall": ov, "personas": ps}
    shares = {s: report["sources"][s]["assigned_share"] for s in prepared}
    new_cfg = build_config(base, fitted, overall, shares, {"seed": a.seed, "fit_customers_per_source": a.fit_customers,
                                                           "negatives": NEGATIVES, "by_source": by_source})
    for p in new_cfg["personas"]:
        p["preference_weights_by_source"] = {src: (b["personas"].get(p["id"]) or b["overall"])["weights"]
                                             for src, b in by_source.items()}
    a.out_config.write_text(yaml.safe_dump(new_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    load_config(a.out_config)                                                  # 형식 검증
    report["fitted"] = fitted
    report["overall"] = overall
    report["by_source"] = by_source
    report["evaluation"] = {src: evaluate(S, src, base, new_cfg, a.eval_customers, rng)
                            for src, S in prepared.items()}
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "evaluation"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
