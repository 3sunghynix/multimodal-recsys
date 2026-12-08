"""페르소나 역검증 — 실제 고객을 7개 페르소나로 나누고, 나누는 데 쓰지 않은 이후 기간으로 비교한다.

기간을 셋으로 나눈다 (출처별, 카탈로그 train 구매).
  P0 (과거)  : 고객 프로필(선호 소분류 · 브랜드 · 예산 · 이력)을 만든다.
  P1 (배정)  : P0 프로필로 7개 페르소나의 선호 점수(engine.item_features × 가중치, 예산은 페르소나의 budget_quantile)를
               매겨, P1에 실제로 산 상품을 가장 잘 맞힌(AUC 최대) 페르소나를 배정한다. 동점이면 seed 고정 무작위.
  P2 (평가)  : P0 + P1 프로필로 다시 매겨, 배정에 쓰지 않은 P2 구매로 비교한다.

비교
  1. 예측력 (P2 AUC, 실제 구매 vs 같은 출처 상품 50개): 배정한 페르소나 vs
     - 단일 페르소나: P1 평균 AUC가 가장 높은 페르소나 하나를 모두에게 (P1로 골라 P2에서 잼 — 공정한 기준선)
     - 지금 시뮬레이터 방식: personas.yaml sampling_weight 비율로 무작위 배정
     - 상한: 고객마다 P2에서 가장 좋은 페르소나 (실제로는 알 수 없음)
     고객 단위 짝 차이의 부트스트랩 95% 구간.
  2. 안정성: P1에서 배정한 페르소나가 P2에서도 최고(동점 포함)인 비율 vs 무작위 배정의 같은 비율.
  3. 페르소나 비율: 실제 배정 비율(동점은 나눠 셈) vs personas.yaml sampling_weight 비율.
  4. 행동 분포 (P2): 페르소나 그룹마다 실제 P2 구매와 "시뮬레이터가 그 고객 대신 고른 구매"를 같은 지표로 잰다.
     시뮬레이터 구매: 고객마다 같은 출처 상품 200개(P2 직전 인기 비례 — 노출 근사)에서 실제 P2 구매 수만큼,
     engine.click_probability(페르소나 점수, 페르소나 행동값) 비례로 비복원 추출. 배정 페르소나 · 무작위 페르소나 두 가지.
     지표: 상대 가격(가격 / 고객 P0+P1 중앙 가격), 인기 백분위, 선호 소분류 비율, 산 적 있는 소분류 비율,
           재구매 비율, 처음 보는 브랜드 비율. 거리 = 평균 차이와 1차원 Wasserstein (연속 지표).

실행 (로컬 python, DB 불필요, 약 10 ~ 20분):
  python -m simulator.persona_backtest --catalog C:/msrs_data/full_catalog --out simulator/runs/persona_backtest.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import item_key, prepare
from .engine import click_probability, item_features
from .real_compare import auc, mean_ci, profile

PERIOD_DAYS = {"hm": (7, 7), "amazon": (14, 14)}     # (P1 길이, P2 길이). P0 = 그 이전 train 전체
NEGATIVES = 50
POOL = 200
PSEUDO = 5.0          # 배정 사전 강도: 구매 5건 분량. 미리 정한 값 (P2를 보고 고르지 않음)
METRICS = ("rel_price", "pop_pct", "pref_category", "familiar_category", "repurchase", "new_brand")
CONTINUOUS = ("rel_price", "pop_pct")


def assign(aucs: dict[str, float], rng) -> tuple[str, list[str]]:
    """페르소나별 AUC → (배정, 동점 최고 목록). 동점은 rng로 고른다."""
    best = max(aucs.values())
    ties = sorted(p for p, v in aucs.items() if np.isclose(v, best))
    return ties[int(rng.integers(len(ties)))], ties


def shrunk_assign(aucs: dict[str, float], prior: dict[str, float], n_pos: int, default: str,
                  pseudo: float = PSEUDO) -> str:
    """경험적 베이즈 배정: 고객 P1 AUC를 전체 평균(prior)으로 당긴 값 (n·AUC + pseudo·prior) / (n + pseudo)의 최대.
    P1 구매가 적은 고객은 전체 최고 페르소나(default) 쪽으로 간다. 동점이면 default, 그다음 이름순."""
    s = {p: (n_pos * aucs[p] + pseudo * prior[p]) / (n_pos + pseudo) for p in aucs}
    best = max(s.values())
    ties = [p for p in sorted(s) if np.isclose(s[p], best)]
    return default if default in ties else ties[0]


def wasserstein(a, b) -> float:
    """1차원 Wasserstein-1 (경험분포, 분위수 격자 근사)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    if not len(a) or not len(b):
        return float("nan")
    q = np.linspace(0, 1, 201)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def paired_diff(x, y, seed=0, n_boot=1000) -> dict:
    d = np.asarray(x, float) - np.asarray(y, float)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(boots, .025)), 4),
                                                        round(float(np.quantile(boots, .975)), 4)]}


def score(weights: dict, feats: dict) -> float:
    return sum(w * feats[n] for n, w in weights.items())


def item_metrics(c: dict, it: dict, by_key: dict, med_price: float) -> dict:
    hist = c["initial_purchase_keys"]
    return {"rel_price": it["price"] / med_price if med_price > 0 else np.nan,
            "pop_pct": it["pop_pct"],
            "pref_category": float(it["category"] == c["preferred_category"]),
            "familiar_category": float(it["category"] in {by_key[k]["category"] for k in hist}),
            "repurchase": float(it["item_key"] in hist),
            "new_brand": float(it["brand_norm"] not in {by_key[k]["brand_norm"] for k in hist})}


def sim_pick(c, persona, pool, k, by_key, config, rng) -> list[str]:
    p = np.array([click_probability(min(1.0, max(0.0, score(persona["preference_weights"],
                                                            item_features(c, by_key[x], by_key)))), config, persona)
                  for x in pool])
    return list(rng.choice(pool, size=min(k, len(pool)), replace=False, p=p / p.sum()))


def _source_data(items, events, src):
    ev = events[(events.source == src) & (events.split == "train") & (events.type == "purchase")].copy()
    ev["ts"] = pd.to_datetime(ev.ts, utc=True)
    end = ev.ts.max().normalize() + pd.Timedelta(days=1)
    d1, d2 = PERIOD_DAYS[src]
    t2 = end - pd.Timedelta(days=d2)            # P2 시작
    t1 = t2 - pd.Timedelta(days=d1)             # P1 시작
    ev["item_key"] = [item_key(s, i) for s, i in zip(ev.source, ev.item_id)]
    return ev, t1, t2


def _catalog(items, ev_before):
    data = prepare(items, ev_before)
    prod = data.items.set_index("item_key", drop=False)
    prod["pop_pct"] = prod.positive_train_count.rank(pct=True, method="average")
    return data, prod, {k: r for k, r in zip(prod.index, prod.to_dict("records"))}


def run_source(items, events, config, src, max_customers=3000, seed=42) -> dict:
    personas = {p["id"]: p for p in config["personas"]}
    pids = sorted(personas)
    ev, t1, t2 = _source_data(items[items.source == src], events, src)
    _, prod1, by1 = _catalog(items[items.source == src], ev[ev.ts < t1])      # P1 배정용 (인기 = P1 직전 7일)
    _, prod2, by2 = _catalog(items[items.source == src], ev[ev.ts < t2])      # P2 평가용 (인기 = P2 직전 7일)
    attrs = prod2[["category", "brand_norm", "price"]]
    ev = ev[ev.item_key.isin(by2)].merge(attrs, left_on="item_key", right_index=True)
    p0, p1, p2 = ev[ev.ts < t1], ev[(ev.ts >= t1) & (ev.ts < t2)], ev[ev.ts >= t2]
    n0 = p0.groupby("user_id").size()
    users = sorted(set(n0[n0 >= 3].index) & set(p1[p1.item_key.isin(by1)].user_id) & set(p2.user_id))
    rng = np.random.default_rng(seed)
    eligible = len(users)
    if len(users) > max_customers:
        users = sorted(rng.choice(users, max_customers, replace=False).tolist())
    g0, g1, g2 = (dict(tuple(x.sort_values("ts").groupby("user_id"))) for x in (p0, p1, p2))
    keys1, keys2 = prod1.index.to_numpy(), prod2.index.to_numpy()
    pop2 = prod2.positive_train_count.to_numpy(float) + 1.0
    pop2 /= pop2.sum()
    share_w = np.array([personas[p]["sampling_weight"] for p in pids], float)
    share_w /= share_w.sum()

    # ---- 1차: P1 AUC (P0 프로필)
    first = []
    for u in users:
        pos1 = sorted(set(g1[u].item_key) & set(by1))
        neg1 = [k for k in rng.choice(keys1, NEGATIVES * 2, replace=False) if k not in set(pos1)][:NEGATIVES]
        a1 = {}
        for pid in pids:
            c = profile(g0[u], f"{src}:{u}", personas[pid]["budget_quantile"])
            w = personas[pid]["preference_weights"]
            a1[pid] = auc(np.array([score(w, item_features(c, by1[k], by1)) for k in pos1]),
                          np.array([score(w, item_features(c, by1[k], by1)) for k in neg1]))
        first.append((u, len(pos1), a1))
    prior = {p: float(np.mean([a1[p] for _, _, a1 in first])) for p in pids}     # 전체 고객 P1 평균
    best_fixed = max(pids, key=prior.get)

    rows = []
    real_m, sim_m = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for u, n1, a1 in first:
        assigned_raw, ties1 = assign(a1, rng)
        assigned = shrunk_assign(a1, prior, n1, best_fixed)
        random_p = pids[int(rng.choice(len(pids), p=share_w))]
        # ---- P2 평가 (P0 + P1 프로필)
        hist = pd.concat([g0[u], g1[u]])
        pos2 = sorted(set(g2[u].item_key))
        res = {}
        for kind, p in (("uniform", None), ("popular", pop2)):
            neg2 = [k for k in rng.choice(keys2, NEGATIVES * 2, replace=False, p=p) if k not in set(pos2)][:NEGATIVES]
            a2 = {}
            for pid in pids:
                c = profile(hist, f"{src}:{u}", personas[pid]["budget_quantile"])
                w = personas[pid]["preference_weights"]
                a2[pid] = auc(np.array([score(w, item_features(c, by2[k], by2)) for k in pos2]),
                              np.array([score(w, item_features(c, by2[k], by2)) for k in neg2]))
            res[kind] = a2
        rows.append({"user": u, "assigned": assigned, "assigned_raw": assigned_raw, "ties1": ties1,
                     "random": random_p, "a1": a1, "a2": res})
        # ---- P2 행동 분포: 실제 vs 시뮬레이터 (배정 · 단일 · 무작위 페르소나)
        med = float(hist.price.median())
        base_c = profile(hist, f"{src}:{u}")
        for k in pos2:
            for m, v in item_metrics(base_c, by2[k], by2, med).items():
                real_m[assigned][m].append(v)
        pool = list(rng.choice(keys2, POOL, replace=False, p=pop2))
        for label, pid in (("assigned", assigned), ("single", best_fixed), ("random", random_p)):
            c = profile(hist, f"{src}:{u}", personas[pid]["budget_quantile"])
            for k in sim_pick(c, personas[pid], pool, len(pos2), by2, config, rng):
                for m, v in item_metrics(base_c, by2[k], by2, med).items():
                    sim_m[(label, assigned)][m].append(v)

    # ---- 집계
    pred = {}
    for kind in ("uniform", "popular"):
        a_ass = [r["a2"][kind][r["assigned"]] for r in rows]
        a_raw = [r["a2"][kind][r["assigned_raw"]] for r in rows]
        a_fix = [r["a2"][kind][best_fixed] for r in rows]
        a_rnd = [r["a2"][kind][r["random"]] for r in rows]
        a_orc = [max(r["a2"][kind].values()) for r in rows]
        pred[kind] = {"assigned": mean_ci(a_ass), "assigned_raw_argmax": mean_ci(a_raw), "single_best_persona": mean_ci(a_fix),
                      "random_by_sampling_weight": mean_ci(a_rnd), "oracle_upper_bound": mean_ci(a_orc),
                      "assigned_minus_single": paired_diff(a_ass, a_fix, seed),
                      "assigned_minus_random": paired_diff(a_ass, a_rnd, seed),
                      "raw_minus_single": paired_diff(a_raw, a_fix, seed),
                      "by_persona": {p: {"customers": int(sum(r["assigned"] == p for r in rows)),
                                         "assigned_auc": round(float(np.mean([r["a2"][kind][p] for r in rows
                                                                              if r["assigned"] == p])), 4)
                                         if any(r["assigned"] == p for r in rows) else None}
                                     for p in pids}}

    def top2(r, kind="uniform"):
        best = max(r["a2"][kind].values())
        return {p for p, v in r["a2"][kind].items() if np.isclose(v, best)}
    stab = {"assigned_best_in_p2": round(float(np.mean([r["assigned"] in top2(r) for r in rows])), 4),
            "random_best_in_p2": round(float(np.mean([r["random"] in top2(r) for r in rows])), 4),
            "single_best_in_p2": round(float(np.mean([best_fixed in top2(r) for r in rows])), 4)}
    frac = Counter()
    for r in rows:
        for p in r["ties1"]:
            frac[p] += 1 / len(r["ties1"])
    shares = {p: {"real_share": round(frac[p] / len(rows), 4), "real_share_tiebreak": round(
        sum(r["assigned"] == p for r in rows) / len(rows), 4), "simulator_share": round(float(share_w[i]), 4)}
        for i, p in enumerate(pids)}

    def summarize(vals):
        v = np.asarray([x for x in vals if np.isfinite(x)], float)
        return {"n": int(len(v)), "mean": round(float(v.mean()), 4) if len(v) else None}
    dist = {}
    for p in pids + ["_all"]:
        groups = pids if p == "_all" else [p]
        out = {}
        for m in METRICS:
            real = [x for g in groups for x in real_m[g][m]]
            sa = [x for g in groups for x in sim_m[("assigned", g)][m]]
            ss = [x for g in groups for x in sim_m[("single", g)][m]]
            sr = [x for g in groups for x in sim_m[("random", g)][m]]
            e = {"real": summarize(real), "sim_assigned": summarize(sa), "sim_single_persona": summarize(ss),
                 "sim_random_persona": summarize(sr)}
            if m in CONTINUOUS:
                fr = [x for x in real if np.isfinite(x)]
                e["wasserstein_assigned"] = round(wasserstein(fr, [x for x in sa if np.isfinite(x)]), 4)
                e["wasserstein_single"] = round(wasserstein(fr, [x for x in ss if np.isfinite(x)]), 4)
                e["wasserstein_random"] = round(wasserstein(fr, [x for x in sr if np.isfinite(x)]), 4)
            out[m] = e
        dist[p] = out
    return {"periods": {"p1_start": t1.isoformat(), "p2_start": t2.isoformat(), "p1_days": PERIOD_DAYS[src][0],
                        "p2_days": PERIOD_DAYS[src][1]},
            "eligible_customers": eligible, "customers": len(rows),
            "unique_best_in_p1": round(float(np.mean([len(r["ties1"]) == 1 for r in rows])), 4),
            "mean_ties_in_p1": round(float(np.mean([len(r["ties1"]) for r in rows])), 3),
            "single_best_persona": best_fixed, "p1_prior_auc": {p: round(v, 4) for p, v in prior.items()},
            "assigned_share": {p: round(sum(r["assigned"] == p for r in rows) / len(rows), 4) for p in pids},
            "prediction": pred, "stability": stab, "shares": shares,
            "distribution": dist}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=Path("/data/full_catalog"))
    ap.add_argument("--max-customers", type=int, default=3000)
    ap.add_argument("--sources", default="hm,amazon")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = pd.read_parquet(a.catalog / "items.parquet")
    events = pd.read_parquet(a.catalog / "events.parquet")
    config = load_config(Path(__file__).with_name("personas.yaml"))
    res = {src: run_source(items, events, config, src, a.max_customers) for src in a.sources.split(",")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({s: {k: v for k, v in r.items() if k != "distribution"} for s, r in res.items()},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
