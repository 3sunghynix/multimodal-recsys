"""시뮬레이터 보정 1단계 보충 — 선호 강도(preference_strength) 보정 (탐색적).

1단계 결과(docs/project/시뮬레이터_보정결과.md 4절)에서 가중치 방향은 맞지만 "산 적 있는 소분류" 비율이
실제보다 낮았다. 점수 → 클릭 확률 변환 강도 preference_strength(2.0)가 가정값이기 때문으로 보고, 이를
1단계 로지스틱 계수에서 정한다. 분포 결과를 본 뒤 정한 작업이라 **탐색적 결과**로 따로 보고한다.

근거
   로지스틱 회귀: logit P(구매) = Σ β_j x_j. 보정 점수 = Σ w_j x_j, w_j = β_j⁺ / S, S = Σ β_j⁺.
   → logit ≈ S · 점수 (음수 계수 무시). 클릭 확률 log p = log base + strength · (점수 − 0.5)는 p가 작을 때
   logit과 같으므로 strength = S가 추정값과 맞는 강도다. 페르소나마다 S가 달라
   behavior_overrides.click_preference_strength로 넣는다.

검증
   calibrate.py와 같은 기간 · 같은 P2 고객 · 같은 후보(인기 비례 200개)에서 모의 구매 분포를 비교한다.
   - old: 배정 페르소나 · 기존 가중치 · 강도 2.0
   - calibrated_s2: 보정 가중치 · 강도 2.0 (1단계 결과)
   - calibrated_coef: 보정 가중치 · 페르소나별 강도 S
   - 민감도: 보정 가중치 · 전체 강도 {1, 4, 6, 9, 12}
   --pool uniform: 후보를 균등 추출 (가중치 추정의 음성과 같은 조건 → 인기 이중 반영 확인)
   점수는 강도와 무관해 한 번만 계산한다. AUC는 강도에 따라 바뀌지 않는다(단조 변환).

실행
   python -m simulator.calibrate_strength --catalog <full_catalog> --config simulator/personas_calibrated.yaml \
       --report simulator/runs/calibration_report.json --out-config simulator/personas_calibrated_strength.yaml \
       --out-report simulator/runs/calibration_strength.json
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

from .calibrate import prepare_source, profile
from .config import load_config
from .engine import click_probability, item_features
from .persona_backtest import METRICS, POOL, item_metrics, wasserstein

GRID = (1.0, 4.0, 6.0, 9.0, 12.0)


def coefficient_strength(coefficients: dict) -> float:
    """양수 계수 합 S — 보정 점수 1단위가 바꾸는 로그 오즈."""
    return round(float(sum(v for v in coefficients.values() if v > 0)), 2)


def with_strength(config: dict, strengths: dict) -> dict:
    cfg = copy.deepcopy(config)
    cfg["status"] = "calibrated_stage1_preferences_and_strength_exploratory"
    for p in cfg["personas"]:
        p.setdefault("behavior_overrides", {})["click_preference_strength"] = strengths[p["id"]]
    cfg["calibration"]["preference_strength"] = {
        "rule": "sum of positive logistic coefficients per persona (score unit = log-odds S)",
        "exploratory": True, "reason": "chosen after stage-1 distribution check (시뮬레이터_보정결과.md 4절)",
        "values": strengths}
    return cfg


def _pick(probs: np.ndarray, pool: list, k: int, rng) -> list:
    return list(rng.choice(pool, size=min(k, len(pool)), replace=False, p=probs / probs.sum()))


def evaluate(S, src, old_cfg, new_cfg, strengths, max_customers, rng, pool_kind="popular") -> dict:
    old = {p["id"]: p for p in old_cfg["personas"]}
    new = {p["id"]: p for p in new_cfg["personas"]}
    g1, g2 = dict(tuple(S["p1"].groupby("user_id"))), dict(tuple(S["p2"].groupby("user_id")))
    users = [u for u in S["persona"].index if u in g1 and u in g2]
    if len(users) > max_customers:
        users = sorted(rng.choice(users, max_customers, replace=False).tolist())
    by2, prod2 = S["by2"], S["prod2"]
    keys2 = prod2.index.to_numpy()
    pop2 = prod2.positive_train_count.to_numpy(float) + 1.0
    pop2 /= pop2.sum()
    variants = ["old", "calibrated_s2", "calibrated_coef"] + [f"calibrated_global_{g:g}" for g in GRID]
    real_m, sim_m = defaultdict(list), {v: defaultdict(list) for v in variants}
    saturated = defaultdict(list)
    for u in users:
        p = S["persona"][u]
        hist = pd.concat([S["g0"][u], g1[u]]).sort_values("ts")
        k = len(set(g2[u].item_key))
        med = float(hist.price.median())
        base_c = profile(hist, f"{src}:{u}")
        for key in set(g2[u].item_key):
            for m, v in item_metrics(base_c, by2[key], by2, med).items():
                real_m[m].append(v)
        pool = list(rng.choice(keys2, POOL, replace=False, p=pop2 if pool_kind == "popular" else None))

        def scores(persona):
            c = profile(hist, f"{src}:{u}", persona["budget_quantile"])
            w = persona["preference_weights"]
            return np.clip([sum(wt * item_features(c, by2[x], by2)[n] for n, wt in w.items()) for x in pool], 0, 1)
        s_old, s_new = scores(old[p]), scores(new[p])
        runs = {"old": (s_old, old[p], None), "calibrated_s2": (s_new, new[p], 2.0),
                "calibrated_coef": (s_new, new[p], strengths[p]),
                **{f"calibrated_global_{g:g}": (s_new, new[p], g) for g in GRID}}
        for v, (sc, persona, strength) in runs.items():
            spec = copy.deepcopy(persona)
            if strength is not None:
                spec.setdefault("behavior_overrides", {})["click_preference_strength"] = strength
            cfg = old_cfg if v == "old" else new_cfg
            probs = np.array([click_probability(float(x), cfg, spec) for x in sc])
            c = cfg["behavior"]["click"]
            saturated[v].append(float(np.mean((probs <= c["minimum_probability"]) | (probs >= c["maximum_probability"]))))
            for key in _pick(probs, pool, k, rng):
                for m, val in item_metrics(base_c, by2[key], by2, med).items():
                    sim_m[v][m].append(val)

    def clean(v):
        return [x for x in v if np.isfinite(x)]
    dist = {}
    for m in METRICS:
        real = clean(real_m[m])
        e = {"real": round(float(np.mean(real)), 4) if real else None}
        for v in variants:
            s = clean(sim_m[v][m])
            e[v] = round(float(np.mean(s)), 4) if s else None
            e[f"wasserstein_{v}"] = round(wasserstein(real, s), 4) if s and real else None
        dist[m] = e
    closer = {v: sum(1 for m in METRICS if dist[m][f"wasserstein_{v}"] is not None
                     and dist[m][f"wasserstein_{v}"] < dist[m]["wasserstein_old"]) for v in variants if v != "old"}
    return {"customers": len(users), "distribution": dist, "metrics_closer_than_old": closer,
            "clip_saturated_share": {v: round(float(np.mean(x)), 4) for v, x in saturated.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=Path("/data/full_catalog"))
    ap.add_argument("--base-config", type=Path, default=Path(__file__).with_name("personas.yaml"))
    ap.add_argument("--config", type=Path, required=True, help="1단계 보정 설정 (personas_calibrated.yaml)")
    ap.add_argument("--eval-customers", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool", choices=("popular", "uniform"), default="popular",
                    help="모의 구매 후보 200개 추출: 인기 비례(1단계와 같음) 또는 균등 (추정 음성과 같은 조건)")
    ap.add_argument("--out-config", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    a = ap.parse_args()
    items = pd.read_parquet(a.catalog / "items.parquet")
    events = pd.read_parquet(a.catalog / "events.parquet")
    old_cfg, new_cfg = load_config(a.base_config), load_config(a.config)
    strengths = {p["id"]: coefficient_strength(p["preference_calibration"]["coefficients"]) for p in new_cfg["personas"]}
    out_cfg = with_strength(new_cfg, strengths)
    a.out_config.write_text(yaml.safe_dump(out_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    load_config(a.out_config)
    rng = np.random.default_rng(a.seed)
    report = {"strengths": strengths, "grid": list(GRID), "pool": a.pool, "exploratory": True, "sources": {}}
    for src in ("hm", "amazon"):
        S = prepare_source(items, events, src)
        report["sources"][src] = evaluate(S, src, old_cfg, new_cfg, strengths, a.eval_customers, rng, a.pool)
        print(src, json.dumps(report["sources"][src]["metrics_closer_than_old"]), flush=True)
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
