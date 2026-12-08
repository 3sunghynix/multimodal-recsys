"""결론 재현 (시뮬레이터_보정결과.md 6절 4번 · 계획 7절 "결론 영향"): 시뮬레이터가 고른 승자가 실제 승자와 같은가.

질문
   같은 실제 고객 · 같은 추천 목록에서, 시뮬레이터(기존 · 보정본)로 잰 모델 순위가 실제 P2 구매로 잰 순위와 같은가.

누수 차단
   운영 타워는 H&M ~09-15 · Amazon ~03-27까지 학습해 P2(H&M 09-02 ~ 08, Amazon 02-22 ~ 03-07)를 이미 봤다.
   → P2 시작 전 구매만으로 텍스트 · 이미지 타워를 새로 학습한다 (spec_eval.train_split_towers, 운영과 같은 구조 · seed).

절차 (데이터셋마다)
   1. 서비스 DB 적재 구매(pop_eval.service_purchases)를 P2 시작(1단계 보정과 같은 규칙: 마지막 날 + 1일 − 7 · 14일)으로 나눈다.
   2. 평가 고객 = P2 구매와 이전 이력이 있는 고객, 최대 3,000명 (seed 42).
   3. 모델 = popularity · two_tower · ume (spec_eval과 같은 정의, Amazon은 산 상품 제외). 상위 10개 = 한 세션 노출.
   4. 실제: 상위 10 · 50개 안의 P2 구매 (HitRate · 맞힌 수).
   5. 시뮬레이터: 같은 상위 10개에 대해 고객당 기대 구매 수 E = Σ_상품 P(클릭) · P(장바구니) · P(구매).
      고객 프로필 = 그 고객의 P2 이전 실제 이력. 페르소나(행동량) · 선호 클래스는 설정 비율로 섞은 기댓값 (추첨 잡음 없음).
      - old:   simulator/personas.yaml (페르소나 비율 · 가정 가중치 · 가정 행동 확률)
      - final: simulator/personas_calibrated_final.yaml (잠재 클래스 선호 + RetailRocket 행동 확률)
   6. 짝지은 차이(고객 단위 부트스트랩 1,000회)로 모델 쌍마다 승자를 정하고 실제 승자와 비교한다.
      판정: 95% 구간이 0을 넘으면 승, 0을 포함하면 무승부.

주의
   - 시뮬레이터 상품 특성은 DB 색인 값으로 만든다 (category = 색인 카테고리, popularity_affinity = P2 이전 구매 수 백분위).
   - 실제 구매는 추천을 보고 산 것이 아니다 (오프라인 로그). "추천했다면 샀을 상품을 맞혔나"의 대리 지표다.

실행
   docker compose --profile trainer run --rm -v ./simulator:/app/simulator:ro trainer \
       python -m recsys.decision_repro --out /data/decision_repro.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("popularity", "two_tower", "ume")
PAIRS = (("ume", "popularity"), ("two_tower", "popularity"), ("ume", "two_tower"))
PERIOD_DAYS = {"hm": 7, "amazon": 14}          # P2 길이 (simulator.persona_backtest.PERIOD_DAYS의 두 번째 값)
SHOW, K_REAL, MAXU, SEED = 10, 50, 3000, 42


def p2_start(ts: pd.Series, source: str) -> pd.Timestamp:
    end = pd.Timestamp(ts.max()).normalize() + pd.Timedelta(days=1)
    return end - pd.Timedelta(days=PERIOD_DAYS[source])


def verdict(b: dict) -> str:
    lo, hi = b["ci95"]
    return "A" if lo > 0 else "B" if hi < 0 else "tie"


def mixture(config: dict):
    """[(가중치, 페르소나 spec, 선호 가중치, click spec)] — 페르소나 비율 × 선호 클래스 비율 (클래스 없으면 페르소나 가중치)."""
    from simulator.engine import effective_preferences
    active = config["pilot"]["active_personas"]
    specs = {p["id"]: p for p in config["personas"]}
    tot = sum(specs[p]["sampling_weight"] for p in active)
    classes = config.get("preference_classes") or [None]
    csum = sum(c["share"] for c in classes) if classes[0] else 1.0
    out = []
    for pid in active:
        spec = specs[pid]
        for c in classes:
            cust = {} if c is None else {"preference_weights": c["weights"], "preference_strength": c["strength"]}
            w, click_spec = effective_preferences(cust, spec)
            share = spec["sampling_weight"] / tot * (1.0 if c is None else c["share"] / csum)
            out.append((share, spec, w, click_spec))
    return out


def expected_purchases(cust_hist: pd.DataFrame, shown: np.ndarray, items: dict, config: dict, mix) -> dict:
    """고객 한 명 · 노출 목록 하나의 기댓값 (페르소나 × 선호 유형 비율로 섞음).
    purchases = 기대 구매 수, clicks = 기대 클릭 수, any_click = P(클릭 1회 이상, A/B 주 지표 '클릭 고객 비율'),
    clipped = 클릭 확률이 하한 · 상한에 걸린 노출 비율 (#103 리뷰 C)."""
    from simulator.calibrate import profile
    from simulator.engine import click_probability, item_features
    b, c = config["behavior"], config["behavior"]["click"]
    out = {"purchases": 0.0, "clicks": 0.0, "any_click": 0.0, "clipped": 0.0}
    feats_by_q = {}
    for share, spec, weights, click_spec in mix:
        q = float(spec.get("budget_quantile", 0.75))
        if q not in feats_by_q:
            cust = profile(cust_hist, "u", q)
            feats_by_q[q] = [item_features(cust, items[str(j)], items) for j in shown]
        o = spec.get("behavior_overrides", {})
        cart = o.get("cart_probability", b["add_to_cart"]["probability"])
        buy = o.get("purchase_probability", b["purchase"]["probability"])
        ps = np.array([click_probability(min(1.0, max(0.0, sum(w * f[n] for n, w in weights.items()))), config, click_spec)
                       for f in feats_by_q[q]])
        out["purchases"] += share * float(ps.sum()) * cart * buy
        out["clicks"] += share * float(ps.sum())
        out["any_click"] += share * float(1 - np.prod(1 - ps))
        out["clipped"] += share * float(np.mean((ps <= c["minimum_probability"] + 1e-12) | (ps >= c["maximum_probability"] - 1e-12)))
    return out


def evaluate(db, ix, source: str, configs: dict, max_users: int, tower_root: Path) -> dict:
    from recsys.eval.stats import paired_bootstrap
    from recsys.pop_eval import BETA, service_purchases, zrows
    from recsys.ranker_eval import EXCLUDE, GAMMA, Catalog, Users
    from recsys.spec_eval import top_k, train_split_towers
    from app.models import Item
    from sqlalchemy import select
    rows = np.flatnonzero(ix.sources == source)
    ev = service_purchases(db, ix.ids[rows])
    t2 = p2_start(ev.ts, source)
    history, p2 = ev[ev.ts < t2], ev[ev.ts >= t2]
    targets = p2.groupby("user_id").item_id.apply(set)
    users = np.array(sorted(set(targets.index) & set(history.user_id)), np.int64)
    if len(users) > max_users:
        users = np.sort(np.random.default_rng(SEED).choice(users, max_users, replace=False))
    tower_dir = train_split_towers(ix, source, history, tower_root / source)
    cat = Catalog(db, ix, source, tower_dir=tower_dir)
    us = Users(cat, history, users)
    empty = (np.array([], np.int64), None)
    parts = {m: [] for m in MODELS}
    for s0 in range(0, len(users), 250):                                  # 고객 × 상품 점수는 덩어리로 (Amazon 8.7만 상품)
        sl = slice(s0, min(s0 + 250, len(users)))
        tt = zrows(us.U["text"][sl] @ cat.V["text"].T) + zrows(us.U["image"][sl] @ cat.V["image"].T)
        rule = tt + GAMMA * us.pz[None, :]
        if source in BETA:
            rule = rule + BETA[source] * (cat.brands[None, :] == us.fav[sl, None])
        for name, S in {"popularity": np.broadcast_to(us.pz, tt.shape).copy(), "two_tower": tt, "ume": rule}.items():
            if source in EXCLUDE:
                for r, u in enumerate(users[sl]):
                    S[r, us.bought.get(u, empty)[0]] = -np.inf
            parts[name].append(top_k(S, K_REAL))
    recs = {m: np.concatenate(p) for m, p in parts.items()}
    # 시뮬레이터 상품 · 고객 (DB 색인 값)
    price = dict(db.execute(select(Item.id, Item.price).where(Item.source == source)).all())
    counts = np.bincount(history.item_id.values, minlength=cat.n)
    pop = pd.Series(counts).rank(pct=True).to_numpy()
    items = {str(j): {"item_key": str(j), "brand_norm": str(cat.brands[j]), "category": str(cat.cats[j]),
                      "price": float(price.get(int(cat.ids[j])) or 0.0), "popularity_affinity": float(pop[j])}
             for j in range(cat.n)}
    hist_by_user = dict(tuple(history.groupby("user_id")))
    mixes = {k: mixture(c) for k, c in configs.items()}
    per = {"real_hits@10": {}, "real_hit@50": {}, **{f"sim_{k}": {} for k in configs}}
    ops = {k: {} for k in configs}                                      # 운영 지표 (#103 리뷰 C)
    for name, rec in recs.items():
        hits10, hit50 = [], []
        sims = {k: [] for k in configs}
        for r, u in enumerate(users):
            t = targets[u]
            hits10.append(float(sum(int(j) in t for j in rec[r, :SHOW])))
            hit50.append(float(any(int(j) in t for j in rec[r, :K_REAL])))
            h = hist_by_user[u].sort_values("ts")
            hd = pd.DataFrame({"item_key": h.item_id.astype(str).values,
                               "category": [items[str(j)]["category"] for j in h.item_id],
                               "brand_norm": [items[str(j)]["brand_norm"] for j in h.item_id],
                               "price": [items[str(j)]["price"] for j in h.item_id]})
            for k, cfg in configs.items():
                sims[k].append(expected_purchases(hd, rec[r, :SHOW], items, cfg, mixes[k]))
        per["real_hits@10"][name], per["real_hit@50"][name] = np.array(hits10), np.array(hit50)
        for k in configs:
            per[f"sim_{k}"][name] = np.array([x["purchases"] for x in sims[k]])
            ops[k][name] = {"ctr_per_impression": round(float(np.mean([x["clicks"] for x in sims[k]])) / SHOW, 5),
                            "purchases_per_impression": round(float(np.mean([x["purchases"] for x in sims[k]])) / SHOW, 6),
                            "click_customer_rate": round(float(np.mean([x["any_click"] for x in sims[k]])), 5),
                            "clipped_impression_share": round(float(np.mean([x["clipped"] for x in sims[k]])), 4)}
    out = {"source": source, "p2_start": str(t2), "history_end": str(history.ts.max()), "eval_users": int(len(users)),
           "towers_trained_until": str(history.ts.max()), "leak_free": True, "means": {}, "pairs": {}}
    for metric, d in per.items():
        out["means"][metric] = {m: round(float(v.mean()), 6) for m, v in d.items()}
        out["pairs"][metric] = {}
        for a, b in PAIRS:
            bt = paired_bootstrap(d[b], d[a])                               # diff = a − b
            out["pairs"][metric][f"{a}_vs_{b}"] = {"diff": round(bt["diff"], 6), "ci95": [round(x, 6) for x in bt["ci95"]],
                                                   "rel": round(bt["rel"], 3) if bt["rel"] is not None else None,
                                                   "winner": {"A": a, "B": b, "tie": "tie"}[verdict(bt)]}
    # A/B 필요 고객 수 (AB_분석계획.md 4절: 주 지표 = 클릭 고객 비율, 상대 MDE 10%, 검정력 80%, 양측 α 0.05)
    from app.services.stats import sample_size_two_proportions
    for k in configs:
        p1 = ops[k]["popularity"]["click_customer_rate"]
        p_ume = ops[k]["ume"]["click_customer_rate"]
        ops[k]["required_per_group_mde10"] = sample_size_two_proportions(p1, p1 * 1.1)
        ops[k]["required_per_group_observed_ume_vs_popularity"] = (sample_size_two_proportions(p1, p_ume)
                                                                   if abs(p_ume - p1) > 1e-9 else None)
    out["operations"] = ops
    real = "real_hits@10"
    out["agreement"] = {k: {pair: out["pairs"][f"sim_{k}"][pair]["winner"] == out["pairs"][real][pair]["winner"]
                            for pair in out["pairs"][real]} for k in configs}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="*", default=["hm", "amazon"])
    ap.add_argument("--old-config", type=Path, default=Path("/app/simulator/personas.yaml"))
    ap.add_argument("--final-config", type=Path, default=Path("/app/simulator/personas_calibrated_final.yaml"))
    ap.add_argument("--max-users", type=int, default=MAXU)
    ap.add_argument("--tower-root", type=Path, default=Path("/data/models/decision_repro"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    sys.path.insert(0, "/app")
    from app.db import SessionLocal
    from app.services.catalog_index import get_index
    from simulator.config import load_config
    configs = {"old": load_config(a.old_config), "final": load_config(a.final_config)}
    db = SessionLocal()
    ix = get_index(db)
    res = {"show": SHOW, "k_real": K_REAL, "seed": SEED}
    for src in a.sources:
        res[src] = evaluate(db, ix, src, configs, a.max_users, a.tower_root)
        print(src, json.dumps({"means": res[src]["means"], "agreement": res[src]["agreement"],
                               "operations": res[src]["operations"]}, ensure_ascii=False), flush=True)
        if a.out:
            a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
