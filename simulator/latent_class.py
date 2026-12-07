"""페르소나 비율 추정 재설계 — 잠재 클래스 로지스틱 (시뮬레이터_보정결과.md 5절 · 6절 2번).

문제
   1단계 배정 규칙은 분위수(상위 · 하위 25%) 기준이라, 배정 비율은 임계값이 만든 값이고 실제 고객 구성이 아니다.

방법
   고객마다 P1 구매(양성) vs 무작위 음성 50개 행이 있다(calibrate.py와 같은 특성 · 출처 통제 열).
   고객이 K개 유형 중 하나에 속하고, 유형마다 로지스틱 계수가 다르다고 두고 EM으로 추정한다.
     E: 고객 c가 유형 k일 사후확률 ∝ π_k · Π_rows Bernoulli(y | σ(β_k · x))
     M: 유형마다 사후확률을 행 가중치로 로지스틱 회귀, π_k = 사후확률 평균
   → 유형별 선호 계수와 비율 π_k를 데이터에서 함께 얻는다. 시작값 3개 중 P1 로그우도가 가장 큰 것을 쓴다.

유형 수 K 선택 (사전 고정)
   P2(추정에 안 쓴 기간) 예측으로 정한다. 검증 고객의 유형 사후확률은 그 고객의 P1 행으로 계산하고,
   P2 구매 vs 음성을 사후확률 가중 점수로 맞히는 고객 평균 AUC · 행 로그손실을 본다.
   K = 1(유형 없음) ~ 5 중 P2 로그손실이 가장 작은 K. 비교 기준으로 1단계 규칙 배정 페르소나별 모형도 같은 방식으로 잰다.
   K = 1이 이기면 "구매 선호는 공통이고, 페르소나 차이는 행동량(2단계)에서 나온다"로 계획을 바꾼다.

실행
   python -m simulator.latent_class --catalog <full_catalog> --out simulator/runs/latent_class.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import FIT_FEATURES, NEGATIVES, _feature_rows, prepare_source, profile
from .real_compare import auc

KS = (1, 2, 3, 4, 5)
RESTARTS = 3
EM_ITERS = 40


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def _fit_lr(X, y, w):
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(X, y, sample_weight=w)
    return np.r_[lr.intercept_, lr.coef_[0]]


def _row_ll(X, y, beta):
    p = np.clip(_sigmoid(beta[0] + X @ beta[1:]), 1e-9, 1 - 1e-9)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def customer_ll(X, y, group, n_groups, betas) -> np.ndarray:
    """(고객 수, K) — 유형별 고객 로그우도."""
    return np.stack([np.bincount(group, weights=_row_ll(X, y, b), minlength=n_groups) for b in betas], axis=1)


def posterior(ll: np.ndarray, pi: np.ndarray) -> np.ndarray:
    a = ll + np.log(np.clip(pi, 1e-12, None))
    a -= a.max(axis=1, keepdims=True)
    r = np.exp(a)
    return r / r.sum(axis=1, keepdims=True)


def em(X, y, group, n_groups, k, rng, iters=EM_ITERS, tol=1e-4):
    """잠재 클래스 로지스틱. 반환: (betas, pi, 고객 사후확률, 총 로그우도)."""
    resp = rng.dirichlet(np.ones(k), n_groups) if k > 1 else np.ones((n_groups, 1))
    prev = -np.inf
    for _ in range(iters):
        betas = [_fit_lr(X, y, resp[group, j] + 1e-6) for j in range(k)]
        pi = resp.mean(axis=0)
        ll = customer_ll(X, y, group, n_groups, betas)
        a = ll + np.log(np.clip(pi, 1e-12, None))
        total = float((a.max(axis=1) + np.log(np.exp(a - a.max(axis=1, keepdims=True)).sum(axis=1))).sum())
        resp = posterior(ll, pi)
        if k == 1 or total - prev < tol * abs(total):
            break
        prev = total
    return betas, resp.mean(axis=0), resp, total


def _rows(S, users, history_of, by_key, rng, positives_of):
    """users의 (X, y, 고객 번호) — 양성 = positives_of(u), 음성 = 같은 출처 균등 무작위 NEGATIVES개."""
    keys = np.array(sorted(by_key))
    ctrl = (float(S["source"] == "hm"),)
    X, y, g = [], [], []
    for i, u in enumerate(users):
        pos = sorted(set(positives_of(u)) & set(by_key))
        neg = [k for k in rng.choice(keys, NEGATIVES * 2, replace=False) if k not in set(pos)][:NEGATIVES]
        c = profile(history_of(u), str(u))
        X += _feature_rows(c, pos, by_key, ctrl) + _feature_rows(c, neg, by_key, ctrl)
        y += [1] * len(pos) + [0] * len(neg)
        g += [i] * (len(pos) + len(neg))
    return np.asarray(X, float), np.asarray(y, float), np.asarray(g, int)


def collect(S, fit_n, eval_n, rng):
    g1, g2 = dict(tuple(S["p1"].groupby("user_id"))), dict(tuple(S["p2"].groupby("user_id")))
    in1 = [u for u in S["persona"].index if u in g1]
    ev = [u for u in in1 if u in g2]
    ev = sorted(rng.choice(ev, min(eval_n, len(ev)), replace=False).tolist())
    rest = sorted(set(in1) - set(ev))
    fit = sorted(rng.choice(rest, min(fit_n, len(rest)), replace=False).tolist())
    p0 = lambda u: S["g0"][u]
    p01 = lambda u: pd.concat([S["g0"][u], g1[u]]).sort_values("ts")
    fit_rows = _rows(S, fit, p0, S["by1"], rng, lambda u: g1[u].item_key)
    ev_p1 = _rows(S, ev, p0, S["by1"], rng, lambda u: g1[u].item_key)            # 사후확률용
    ev_p2 = _rows(S, ev, p01, S["by2"], rng, lambda u: g2[u].item_key)           # 검증
    rule = lambda us: [S["persona"][u] for u in us]
    return {"fit": fit_rows, "fit_rule": rule(fit), "ev_p1": ev_p1, "ev_p2": ev_p2, "ev_rule": rule(ev), "n_ev": len(ev)}


def predictive(betas, pi_or_post, ev_p1, ev_p2, n, use_posterior=True):
    """P1 행으로 사후확률 → P2 사후확률 가중 확률 → 고객 평균 AUC · 행 로그손실."""
    X2, y2, g2 = ev_p2
    if use_posterior:
        X1, y1, g1 = ev_p1
        post = posterior(customer_ll(X1, y1, g1, n, betas), pi_or_post)
    else:
        post = pi_or_post
    p = sum(post[g2, j] * _sigmoid(betas[j][0] + X2 @ betas[j][1:]) for j in range(len(betas)))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    rowll = -(y2 * np.log(p) + (1 - y2) * np.log(1 - p))
    logloss = float(rowll.mean())
    per_customer = np.bincount(g2, weights=rowll, minlength=n) / np.maximum(np.bincount(g2, minlength=n), 1)
    aucs = [auc(p[(g2 == i) & (y2 == 1)], p[(g2 == i) & (y2 == 0)]) for i in range(n)]
    aucs = [a for a in aucs if np.isfinite(a)]
    return {"logloss": round(logloss, 5), "auc": round(float(np.mean(aucs)), 4), "_per_customer": per_customer}


def describe(beta) -> dict:
    return {n: round(float(c), 3) for n, c in zip(("intercept",) + FIT_FEATURES + ("control_hm",), beta)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=Path("/data/full_catalog"))
    ap.add_argument("--fit-customers", type=int, default=3000, help="출처별")
    ap.add_argument("--eval-customers", type=int, default=2000, help="출처별")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pooled", action="store_true", help="두 출처를 합쳐 한 번에 (출처 통제 열만 — 이전 방식)")
    a = ap.parse_args()
    items = pd.read_parquet(a.catalog / "items.parquet")
    events = pd.read_parquet(a.catalog / "events.parquet")
    rng = np.random.default_rng(a.seed)
    parts = {s: collect(prepare_source(items, events, s), a.fit_customers, a.eval_customers, rng) for s in ("hm", "amazon")}
    # 출처별로 따로 추정한다 (#103 리뷰 1 — 합치면 Amazon이 H&M 재구매 성향을 물려받는다). --pooled는 이전 방식(출처 통제 열).
    groups = {"pooled": list(parts)} if a.pooled else {s: [s] for s in parts}
    report = {"seed": a.seed, "pooled": a.pooled, "by_source": {}}
    for name, srcs in groups.items():
        report["by_source"][name] = fit_group([parts[s] for s in srcs], a.seed, name,
                                              lambda: (a.out.parent.mkdir(parents=True, exist_ok=True),
                                                       a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                                        encoding="utf-8")))
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def fit_group(parts, seed, name, save) -> dict:
    def stack(key):
        Xs, ys, gs, off = [], [], [], 0
        for p in parts:
            X, y, g = p[key]
            Xs.append(X), ys.append(y), gs.append(g + off)
            off += g.max() + 1
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs), off
    Xf, yf, gf, nf = stack("fit")
    X1, y1, g1, ne = stack("ev_p1")
    X2, y2, g2, _ = stack("ev_p2")
    fit_rule = sum((p["fit_rule"] for p in parts), [])
    ev_rule = sum((p["ev_rule"] for p in parts), [])
    print(f"[{name}] fit customers {nf}, rows {len(yf)}; eval customers {ne}", flush=True)
    report = {"fit_customers": int(nf), "eval_customers": int(ne), "fit_rows": int(len(yf)), "models": {}}
    n_params = len(FIT_FEATURES) + 2
    for k in KS:
        best = None
        for r in range(RESTARTS if k > 1 else 1):
            out = em(Xf, yf, gf, nf, k, np.random.default_rng(seed + 100 * k + r))
            if best is None or out[3] > best[3]:
                best = out
        betas, pi, resp, ll = best
        hard = resp.argmax(axis=1)
        cross = pd.crosstab(pd.Series(fit_rule, name="rule"), pd.Series(hard, name="class"), normalize="index")
        report["models"][f"K{k}"] = {
            "p1_loglik": round(ll, 1), "bic": round(-2 * ll + (k * n_params + k - 1) * np.log(nf), 1),
            "shares": [round(float(x), 4) for x in pi],
            "mean_max_posterior": round(float(resp.max(axis=1).mean()), 4),
            "coefficients": [describe(b) for b in betas],
            "p2": predictive(betas, pi, (X1, y1, g1), (X2, y2, g2), ne),
            "rule_by_class": {r: {int(c): round(float(v), 3) for c, v in row.items()} for r, row in cross.iterrows()}}
        print(name, k, {a: b for a, b in report["models"][f"K{k}"]["p2"].items() if a != "_per_customer"},
              report["models"][f"K{k}"]["shares"], flush=True)
    # 비교 기준: 1단계 규칙 배정 페르소나별 모형 (검증 고객은 자기 규칙 페르소나 모형으로 예측)
    personas = sorted(set(fit_rule))
    rows_p = np.asarray(fit_rule)[gf]
    betas_r = [_fit_lr(Xf[rows_p == p], yf[rows_p == p], np.ones((rows_p == p).sum())) for p in personas]
    onehot = np.zeros((ne, len(personas)))
    for i, p in enumerate(ev_rule):
        onehot[i, personas.index(p)] = 1
    report["rule_personas"] = {"personas": personas, "shares": dict(Counter(fit_rule)),
                               "p2": predictive(betas_r, onehot, None, (X2, y2, g2), ne, use_posterior=False)}
    # 1-SE 규칙 (#103 리뷰 B): 고객 단위 로그손실의 표준오차 안이면 가장 단순한 K. 짝지은 부트스트랩으로 K − K1 구간도 낸다.
    per = {k: report["models"][f"K{k}"]["p2"].pop("_per_customer") for k in KS}
    per_rule = report["rule_personas"]["p2"].pop("_per_customer")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per[1]), (1000, len(per[1])))
    for k in KS:
        m = report["models"][f"K{k}"]["p2"]
        m["customer_logloss"] = round(float(per[k].mean()), 5)
        m["customer_logloss_se"] = round(float(per[k].std(ddof=1) / np.sqrt(len(per[k]))), 5)
        d = per[k] - per[1]
        boot = d[idx].mean(axis=1)
        m["minus_K1"] = {"mean": round(float(d.mean()), 6), "ci95": [round(float(x), 6) for x in np.percentile(boot, [2.5, 97.5])]}
    d = per_rule - per[1]
    boot = d[idx].mean(axis=1)
    report["rule_personas"]["p2"]["minus_K1"] = {"mean": round(float(d.mean()), 6),
                                                 "ci95": [round(float(x), 6) for x in np.percentile(boot, [2.5, 97.5])]}
    best = min(KS, key=lambda k: per[k].mean())
    se_best = per[best].std(ddof=1) / np.sqrt(len(per[best]))
    report["selected_K_1se"] = min(k for k in KS if per[k].mean() <= per[best].mean() + se_best)
    report["selected_K_by_p2_logloss"] = min(KS, key=lambda k: report["models"][f"K{k}"]["p2"]["logloss"])
    report["selected_K_by_bic"] = min(KS, key=lambda k: report["models"][f"K{k}"]["bic"])
    print(name, "rule", json.dumps(report["rule_personas"]["p2"]), "selected", report["selected_K_by_p2_logloss"],
          "1se", report["selected_K_1se"], flush=True)
    return report


if __name__ == "__main__":
    main()
