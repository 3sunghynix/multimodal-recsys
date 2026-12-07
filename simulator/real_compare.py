"""시뮬레이터 vs 실제 구매 기록 (멘토 피드백 1: 실제 구매 패턴 비교 · 역검증).

1. 패턴 비교 (`patterns`) — 서버 실행(server_run, 페르소나 행동)의 모의 구매와 카탈로그의 실제 구매(H&M · Amazon train)를
   같은 지표로 잰다. 상품 특성은 둘 다 카탈로그(items.parquet) 값을 쓴다.
   - 고객당 구매 수 · 2건 이상 구매 고객 비율 (관측 기간이 달라 절대값보다 모양을 본다)
   - 구매 가격: 분위수, 소분류 중앙값 대비 상대 가격 (카탈로그 구성 차이를 덜어 낸 값)
   - 소분류 집중도: 상위 10개 소분류 비중, 정규화 엔트로피
   - 고객 충성도 (구매 2건 이상 고객): 가장 많이 산 브랜드 · 소분류 비중 평균
   - 같은 상품 재구매 비율, 인기 집중도 (상위 1% 상품 비중, Gini)
2. 역검증 (`backtest`) — 실제 고객의 기준 시점 T 이전 이력으로 시뮬레이터 고객 프로필(선호 소분류 · 브랜드 · 예산 ·
   초기 이력)을 만들고, 시뮬레이터의 선호 점수(engine.item_features × 페르소나 가중치)가 T 이후 실제로 산 상품을
   무작위 상품보다 높게 매기는지 본다. 인기 특성은 T 이전 7일로만 계산한다 (data.prepare에 T 이전 이력만 넘김).
   - 고객별 AUC (실제 구매 상품 vs 같은 출처 무작위 상품 50개, 동점은 평균 순위) 평균과 95% 부트스트랩 구간
   - 특성 하나씩 (가정 하나하나가 실제 행동 방향과 맞는지), 페르소나 가중치별, 인기 기준선
   - 음성 표본 두 가지: 균등 무작위 / T 이전 인기 비례 (인기만으로 맞히는 효과를 덜어 냄)
   클릭 확률은 선호 점수의 단조 함수(engine.click_probability)라 AUC는 점수로 계산한 것과 같다.

실행 (api 컨테이너 — 패턴 비교의 모의 쪽은 서버 DB 이벤트를 읽는다):
  docker compose run --rm --no-deps -v "$PWD/simulator:/app/simulator" -v "$PWD/recsys:/app/recsys:ro" api \\
    python -m simulator.real_compare --run-id ab6k-1130 --out /app/simulator/runs/real_compare_ab6k_1130.json
  역검증만 (DB 불필요): python -m simulator.real_compare --backtest-only --out ...
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import item_key, prepare
from .engine import item_features

FEATURES = ("brand_affinity", "category_affinity", "familiarity_affinity", "price_affinity",
            "novelty_affinity", "repurchase_affinity", "popularity_affinity")
BACKTEST_DAYS = {"hm": 7, "amazon": 14}           # 기준 시점 T = 출처별 마지막 날 − 이 기간
NEGATIVES = 50


# ---------------------------------------------------------------- 패턴 비교

def gini(counts) -> float:
    x = np.sort(np.asarray(counts, float))
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def pattern_stats(purchases: pd.DataFrame) -> dict:
    """purchases: customer · item_key · price · leaf · brand (한 출처). 지표 dict."""
    if purchases.empty:
        return {"purchases": 0}
    per_c = purchases.groupby("customer").size()
    leaf_med = purchases.groupby("leaf").price.transform("median")
    leaf_share = purchases.leaf.value_counts(normalize=True)
    p = leaf_share.values
    entropy = float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
    multi = purchases[purchases.customer.isin(per_c[per_c >= 2].index)]
    top_brand = multi.groupby("customer").brand.agg(lambda s: s.value_counts(normalize=True).iloc[0])
    top_leaf = multi.groupby("customer").leaf.agg(lambda s: s.value_counts(normalize=True).iloc[0])
    repeat = purchases.duplicated(["customer", "item_key"]).mean()
    item_counts = purchases.item_key.value_counts()
    top1 = item_counts.iloc[:max(1, int(np.ceil(len(item_counts) * 0.01)))].sum() / len(purchases)
    q = purchases.price.quantile([0.25, 0.5, 0.75])
    return {"customers": int(len(per_c)), "purchases": int(len(purchases)),
            "purchases_per_customer": round(float(per_c.mean()), 2),
            "customers_with_2plus": round(float((per_c >= 2).mean()), 4),
            "price_p25_p50_p75": [round(float(v), 2) for v in q],
            "relative_price_median": round(float((purchases.price / leaf_med).median()), 3),
            "top10_leaf_share": round(float(leaf_share.iloc[:10].sum()), 4),
            "leaf_entropy_normalized": round(entropy, 4),
            "loyalty_top_brand_share": round(float(top_brand.mean()), 4) if len(top_brand) else None,
            "loyalty_top_leaf_share": round(float(top_leaf.mean()), 4) if len(top_leaf) else None,
            "repeat_item_rate": round(float(repeat), 4),
            "top1pct_item_share": round(float(top1), 4),
            "item_gini": round(gini(item_counts.values), 4)}


def catalog_frame(items: pd.DataFrame) -> pd.DataFrame:
    f = items[["source", "item_id", "source_item_id", "brand_norm", "price", "category_l3"]].copy()
    f["item_key"] = [item_key(s, i) for s, i in zip(f.source, f.item_id)]
    f["leaf"] = f.category_l3.fillna("").astype(str)
    f["brand"] = f.brand_norm.fillna("").astype(str)
    return f[(f.price > 0) & f.leaf.ne("") & f.brand.ne("")]


def real_purchases(items: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    cat = catalog_frame(items)
    e = events[(events.type == "purchase") & (events.split == "train")].copy()
    e["item_key"] = [item_key(s, i) for s, i in zip(e.source, e.item_id)]
    e["customer"] = e.source + ":" + e.user_id.astype(str)
    return e[["customer", "item_key"]].merge(cat, on="item_key")


def sim_purchases(run_id: str, items: pd.DataFrame) -> pd.DataFrame:
    """서버 DB의 모의 구매 (session_id = {run_id}:c{고객}:s{세션}, 초기 이력 is_setup 제외) → 카탈로그 특성."""
    from sqlalchemy import select

    from app.db import SessionLocal
    from app.models import Event, Item
    with SessionLocal() as db:
        rows = db.execute(select(Event.session_id, Item.source, Item.source_item_id)
                          .join(Item, Item.id == Event.item_id)
                          .where(Event.session_id.like(f"{run_id}:c%"), Event.type == "purchase",
                                 Event.is_setup == False)).all()   # noqa: E712
    df = pd.DataFrame(rows, columns=["session_id", "source", "source_item_id"])
    df["customer"] = df.session_id.str.split(":").str[1]
    cat = catalog_frame(items)
    cat["source_item_id"] = cat.source_item_id.astype(str)
    df["source_item_id"] = df.source_item_id.astype(str)
    return df[["customer", "source", "source_item_id"]].merge(cat, on=["source", "source_item_id"])


def patterns(items, events, run_id) -> dict:
    real, sim = real_purchases(items, events), sim_purchases(run_id, items)
    return {src: {"real": pattern_stats(real[real.source == src]), "sim": pattern_stats(sim[sim.source == src])}
            for src in ("hm", "amazon")}


# ---------------------------------------------------------------- 역검증

def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC, 동점은 0.5."""
    s = np.concatenate([pos, neg])
    ranks = pd.Series(s).rank(method="average").values
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def mean_ci(values, seed=0, n_boot=1000) -> dict:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return {"mean": round(float(v.mean()), 4), "ci95": [round(float(np.percentile(boots, 2.5)), 4),
                                                        round(float(np.percentile(boots, 97.5)), 4)]}


def profile(history: pd.DataFrame, cid: str, budget_quantile: float = 0.75) -> dict:
    """T 이전 실제 이력 → engine.make_customers와 같은 모양의 고객 dict. 예산 = 구매 가격의 budget_quantile 분위수."""
    return {"customer_id": cid, "preferred_category": history.category.mode().iloc[0],
            "preferred_brands": history.brand_norm.value_counts().index[:3].tolist(),
            "budget": float(history.price.quantile(budget_quantile)),
            "initial_purchase_keys": history.item_key.drop_duplicates().tolist()[-50:]}


def backtest(items, events, config, max_customers=3000, seed=42) -> dict:
    weights = {p["id"]: p["preference_weights"] for p in config["personas"]}
    out = {}
    for src, days in BACKTEST_DAYS.items():
        ev = events[(events.source == src) & (events.split == "train") & (events.type == "purchase")].copy()
        ev["ts"] = pd.to_datetime(ev.ts, utc=True)
        cut = ev.ts.max().normalize() + pd.Timedelta(days=1) - pd.Timedelta(days=days)
        data = prepare(items[items.source == src], ev[ev.ts < cut])      # 인기 특성 = T 이전 7일
        prod = data.items.set_index("item_key", drop=False)
        by_key = {k: r for k, r in zip(prod.index, prod.to_dict("records"))}
        pre = data.positive[["user_id", "item_key", "ts"]].merge(prod[["category", "brand_norm", "price"]],
                                                                 left_on="item_key", right_index=True)
        ev["item_key"] = [item_key(s, i) for s, i in zip(ev.source, ev.item_id)]
        post = ev[(ev.ts >= cut) & ev.item_key.isin(by_key)]
        pre_n = pre.groupby("user_id").size()
        users = sorted(set(pre_n[pre_n >= 3].index) & set(post.user_id))
        rng = np.random.default_rng(seed)
        if len(users) > max_customers:
            users = sorted(rng.choice(users, max_customers, replace=False).tolist())
        keys = prod.index.to_numpy()
        pop = prod.positive_train_count.to_numpy(float) + 1.0
        pop_p = pop / pop.sum()
        pre_g, post_g = dict(tuple(pre.groupby("user_id"))), post.groupby("user_id").item_key.agg(lambda s: sorted(set(s)))
        res = {kind: defaultdict(list) for kind in ("uniform", "popular")}
        for u in users:
            c = profile(pre_g[u].sort_values("ts"), f"{src}:{u}")
            pos = post_g[u]
            for kind, p in (("uniform", None), ("popular", pop_p)):
                neg = [k for k in rng.choice(keys, NEGATIVES * 2, replace=False, p=p) if k not in set(pos)][:NEGATIVES]
                fp = [item_features(c, by_key[k], by_key) for k in pos]
                fn = [item_features(c, by_key[k], by_key) for k in neg]
                for f in FEATURES:
                    res[kind][f"feature:{f}"].append(auc(np.array([x[f] for x in fp]), np.array([x[f] for x in fn])))
                for pid, w in weights.items():
                    sp = np.array([sum(wt * x[n] for n, wt in w.items()) for x in fp])
                    sn = np.array([sum(wt * x[n] for n, wt in w.items()) for x in fn])
                    res[kind][f"persona:{pid}"].append(auc(sp, sn))
        n_pos = post_g.loc[users].map(len)
        out[src] = {"cut_inclusive": cut.isoformat(), "test_days": days, "customers": len(users),
                    "positives_per_customer": round(float(n_pos.mean()), 2),
                    "repurchase_share_of_positives": round(float(np.mean(
                        [len(set(post_g[u]) & set(pre_g[u].item_key)) / len(post_g[u]) for u in users])), 4),
                    **{kind: {k: mean_ci(v) for k, v in sorted(r.items())} for kind, r in res.items()}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=Path("/data/full_catalog"))
    ap.add_argument("--run-id", default="ab6k-1130")
    ap.add_argument("--backtest-only", action="store_true")
    ap.add_argument("--max-customers", type=int, default=3000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = pd.read_parquet(a.catalog / "items.parquet")
    events = pd.read_parquet(a.catalog / "events.parquet")
    config = load_config(Path(__file__).with_name("personas.yaml"))
    res = {"backtest": backtest(items, events, config, a.max_customers)}
    if not a.backtest_only:
        res = {"patterns": patterns(items, events, a.run_id), **res}
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
