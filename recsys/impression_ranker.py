"""명세 4-8 "Ranking: 노출 후 비클릭을 음성으로": 시뮬레이터 노출 로그로 H&M 랭커를 학습하면 무엇이 달라지나 (오프라인).

지금 랭커(v1-g1-rk, recsys.ranker_train)는 적재 구매 로그로 학습한다 — 양성 = 마지막 7일 구매, 음성 = 규칙 상위 300개 후보 중
무작위 50개 (사지 않은 후보). "보여 줬는데 누르지 않음"이라는 진짜 음성은 없다.
여기서는 시뮬레이터가 실제 API에 남긴 노출 로그(scripts.export_ranker_impressions: recommend_requests.item_ids × 같은 request_id의 클릭)로
양성 = 클릭, 음성 = 노출 · 비클릭인 랭커를 학습하고 두 가지를 잰다.

  A. 노출 로그 클릭 예측 — 고객마다 마지막 세션을 시험으로 떼고(나머지 세션으로 학습), 요청 안의 H&M 노출을 각 점수로 다시 정렬:
       served(실제 노출 순서) · rule(규칙 점수) · purchase_ranker(지금 랭커 파일) · impression(노출 학습).
     지표: AUC (노출 전체), 요청별 클릭 NDCG@10 (클릭 1개 이상 · H&M 노출 2개 이상인 요청), 요청 단위 paired bootstrap.
  B. 실제 H&M 구매로의 전이 — ranker_eval과 같은 평가 (서비스 구매 마지막 7일 정답, 같은 후보 300개):
       rule · purchase(중첩 분할로 다시 학습한 구매 랭커) · impression · mixed(구매 행 + 노출 행).

특성은 서빙과 같은 app.services.ranker.candidate_features (FEATURES 11개). 노출 상품의 rule_rank는 카탈로그 전체 규칙 순위
(후보 300개 안이면 서빙 값과 같다). 고객 이력 = 그 실행 첫 추천 전의 H&M 구매(setup 포함) — 실행 중 실시간 구매는 넣지 않는다.
인기 · 기준 시각은 서빙처럼 서비스 구매(pop_eval.service_purchases) 기준.

실행 (api 이미지, 읽기 전용 · DB를 바꾸지 않는다):
  docker compose run --rm --no-deps -v "$PWD/recsys:/app/recsys" -v "$PWD/data:/data" api \
    python -m recsys.impression_ranker --run-id ab6k-1130 --out /data/impression_ranker.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/app")
from app.db import SessionLocal  # noqa: E402
from app.services.catalog_index import get_index  # noqa: E402
from app.services.ranker import FEATURES, candidate_features, predict, ranker_problem  # noqa: E402
from recsys.eval.stats import paired_bootstrap  # noqa: E402
from recsys.pop_eval import BETA, POP_DAYS, pop_z, service_purchases, split, zrows  # noqa: E402
from recsys.ranker_eval import CHUNK, GAMMA, SEED, Catalog, Users, build_training, fit  # noqa: E402
from recsys.ranker_train import _ranked  # noqa: E402
from recsys.retrain import load_events  # noqa: E402

NDCG_K = 10


def load_impressions(db, run_ids: list[str], path: Path | None) -> pd.DataFrame:
    if path is not None:
        return pd.read_parquet(path)
    sys.path.insert(0, "/app/scripts")
    from scripts.export_ranker_impressions import impressions
    return impressions(db, run_ids)


def impression_features(db, cat: Catalog, imp: pd.DataFrame, service_ev: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """노출 행마다 (FEATURES, 규칙 점수). imp.item_id는 cat 순번이어야 한다."""
    users = np.unique(imp.user_id.values)
    first = imp.groupby("user_id").created_at.min()
    ev = load_events(db, 2**31 - 1)
    ev = ev[(ev.type == "purchase") & ev.user_id.isin(users) & ev.item_id.isin(cat.ids)].copy()
    ev = ev[ev.ts.values < first.reindex(ev.user_id.values).values]          # 첫 추천 전 이력만
    ev["item_id"] = np.searchsorted(cat.ids, ev.item_id.values)
    us = Users(cat, ev, users)
    us.pz = pop_z(service_ev, cat.n, POP_DAYS[cat.source])                   # 서빙: 서비스 구매 인기 · 기준 시각
    us.t_ref = service_ev.ts.max()
    row_of = pd.Series(np.arange(len(users)), index=users)
    F = np.zeros((len(imp), len(FEATURES)), np.float32)
    S = np.zeros(len(imp), np.float32)
    empty = (np.array([], np.int64), np.array([], "datetime64[ns]"))
    urow = row_of[imp.user_id.values].values
    for s in range(0, len(users), CHUNK):
        sl = slice(s, s + CHUNK)
        st = zrows(us.U["text"][sl] @ cat.V["text"].T)
        si = zrows(us.U["image"][sl] @ cat.V["image"].T)
        rule = st + si + GAMMA * us.pz[None, :]
        if cat.source in BETA:
            rule = rule + BETA[cat.source] * (cat.brands[None, :] == us.fav[sl, None])
        rank = np.empty_like(rule, dtype=np.int64)
        order = np.argsort(-rule, 1, kind="stable")
        np.put_along_axis(rank, order, np.arange(cat.n)[None, :].repeat(len(rule), 0), 1)
        for r, u in enumerate(range(sl.start, min(sl.stop, len(users)))):
            idx = np.flatnonzero(urow == u)
            if not len(idx):
                continue
            cand = imp.item_id.values[idx]
            f = candidate_features(cand, st[r], si[r], us.pz, cat.brands, cat.cats, cat.variants, cat.log_price,
                                   *us.bought.get(u, empty), us.t_ref, int(us.hist_len[u]))
            f[:, 2] = rank[r, cand]                                           # 카탈로그 전체 규칙 순위
            F[idx], S[idx] = f, rule[r, cand]
    return F, S


def ndcg_per_request(test: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    """요청별 클릭 NDCG@10 (점수 내림차순으로 다시 정렬). 클릭 1개 이상 · 노출 2개 이상인 요청만, 요청 id 순."""
    d = pd.DataFrame({"r": test.request_id.values, "y": test.clicked.values, "s": score})
    out = []
    disc = 1.0 / np.log2(np.arange(2, NDCG_K + 2))
    for _, g in d.groupby("r", sort=True):
        y = g.y.values
        if y.sum() == 0 or len(y) < 2:
            continue
        ys = y[np.argsort(-g.s.values, kind="stable")][:NDCG_K]
        ideal = disc[:min(int(y.sum()), NDCG_K)].sum()
        out.append(float((ys * disc[:len(ys)]).sum() / ideal))
    return np.array(out)


def part_a(cat, imp, F, S, purchase_path: str | None, rng) -> tuple[dict, object, list]:
    from sklearn.metrics import roc_auc_score
    sess_no = imp.session_id.str.rsplit(":s", n=1).str[1].astype(int)       # session_id "{run}:c{고객}:s{세션}" — 숫자로 (s10 > s2)
    test = (sess_no == sess_no.groupby(imp.user_id).transform("max")).values
    model, keep, used, val_auc, _ = fit(F[~test], imp.clicked.values[~test], rng)
    te = imp[test]
    scores = {"served": -te.position.values.astype(float), "rule": S[test],
              "impression": model.predict_proba(F[test][:, keep])[:, 1]}
    if purchase_path and ranker_problem(purchase_path) is None:
        scores["purchase_ranker"] = predict(purchase_path, F[test])
    y = te.clicked.values
    out = {"train_impressions": int((~test).sum()), "train_clicks": int(imp.clicked.values[~test].sum()),
           "test_impressions": int(test.sum()), "test_clicks": int(y.sum()), "val_auc": round(val_auc, 4),
           "features": used, "auc": {}, "ndcg@10": {}}
    per = {}
    for name, s in scores.items():
        out["auc"][name] = round(float(roc_auc_score(y, s)), 4)
        per[name] = ndcg_per_request(te, s)
        out["ndcg@10"][name] = round(float(per[name].mean()), 4)
    out["test_requests_with_click"] = int(len(per["served"]))
    # 실험 실행이면 served(실제 노출 순서)가 그룹마다 다른 모델 순서다 — 그룹별로도 본다
    if te.variant.notna().any():
        out["by_variant"] = {}
        for v in sorted(te.variant.dropna().unique()):
            m = (te.variant == v).values
            g = te[m]
            out["by_variant"][str(v)] = {
                "model_version_id": int(g.model_version_id.mode().iloc[0]) if g.model_version_id.notna().any() else None,
                "test_impressions": int(m.sum()), "test_clicks": int(g.clicked.sum()),
                "auc": ({n: round(float(roc_auc_score(g.clicked.values, sc[m])), 4) for n, sc in scores.items()}
                        if 0 < g.clicked.sum() < len(g) else None),             # 한 그룹이 클릭 0 (또는 전부)이면 AUC 정의 안 됨
                "ndcg@10": ({n: round(float(ndcg_per_request(g, sc[m]).mean()), 4) for n, sc in scores.items()}
                            if g.clicked.sum() > 0 else None)}
    ref = "purchase_ranker" if "purchase_ranker" in per else "rule"
    out["impression_minus"] = {}
    for base in ("served", "rule", ref):
        b = paired_bootstrap(per[base], per["impression"], seed=SEED)
        out["impression_minus"][base] = {"diff": round(b["diff"], 4), "ci95": [round(x, 4) for x in b["ci95"]]}
    return out, model, keep


def part_b(db, cat, service_ev, F_imp, y_imp, rng) -> dict:
    """실제 구매 평가 구간 MAP@12. 노출 행은 평가 구간 정보를 담지 않으므로 그대로 섞을 수 있다."""
    train_ev, users, truth = split(service_ev, "time_week")
    Xp, yp, _, n_users = build_training(cat, train_ev, "time_week", rng)
    models = {}
    for name, (X, y) in {"purchase": (Xp, yp), "impression": (F_imp, y_imp),
                         "mixed": (np.concatenate([Xp, F_imp]), np.concatenate([yp, y_imp]))}.items():
        m, keep, _, auc, _ = fit(X, y, np.random.default_rng(SEED))
        models[name] = (m, keep, auc)
    scorers = {"rule": None, **{n: (lambda f, m=m, k=k: m.predict_proba(f[:, k])[:, 1]) for n, (m, k, _) in models.items()}}
    maps = _ranked(cat, Users(cat, train_ev, users), users, truth, scorers)
    return {"eval_users": int(len(users)), "purchase_train_rows": int(len(yp)), "impression_rows": int(len(y_imp)),
            "val_auc": {n: round(a, 4) for n, (_, _, a) in models.items()}, "map@12": maps}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", action="append", default=None, help="시뮬레이터 실행 id (export_ranker_impressions와 같음)")
    ap.add_argument("--impressions", type=Path, default=None, help="내보낸 노출 parquet (주면 DB에서 다시 펼치지 않는다)")
    ap.add_argument("--source", default="hm")
    ap.add_argument("--purchase-ranker", default="/data/models/ranker/hm", help="지금 서빙 랭커 폴더 (A 비교용)")
    ap.add_argument("--skip-transfer", action="store_true", help="B(실제 구매 전이) 생략")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    with SessionLocal() as db:
        ix = get_index(db)
        cat = Catalog(db, ix, a.source)
        imp = load_impressions(db, a.run_id, a.impressions)
        n_all = len(imp)
        imp = imp[imp.item_id.isin(cat.ids)].reset_index(drop=True)
        imp["item_id"] = np.searchsorted(cat.ids, imp.item_id.values)
        service_ev = service_purchases(db, cat.ids)
        F, S = impression_features(db, cat, imp, service_ev)
        res = {"run_ids": a.run_id, "source": a.source, "impressions_all": int(n_all), "impressions_source": int(len(imp)),
               "clicks_source": int(imp.clicked.sum()), "users": int(imp.user_id.nunique()),
               "ctr_by_variant": {str(k): round(float(v), 4) for k, v in imp.groupby(imp.variant.fillna("-")).clicked.mean().items()}}
        res["A_click_prediction"], _, _ = part_a(cat, imp, F, S, a.purchase_ranker, rng)
        print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
        if not a.skip_transfer:
            res["B_purchase_transfer"] = part_b(db, cat, service_ev, F, imp.clicked.values.astype(int), rng)
            print(json.dumps(res["B_purchase_transfer"], ensure_ascii=False, indent=1), flush=True)
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
