"""랭커 학습용 노출 로그: 추천 목록에 "노출됐지만 클릭 안 됨"(implicit negative) · 클릭(양성) 쌍 (명세 4-8 "Ranking: 노출 후 비클릭").

노출 = recommend_requests.item_ids (응답 순서 그대로, position = 순번 + 1). 이벤트연결규약대로 상품 단위 노출은 따로 저장하지
않으므로 요청 기록에서 펼친다. 같은 request_id로 들어온 click · add_to_cart · purchase 이벤트(is_setup 제외)로 라벨을 붙인다.

출력 한 행 = 노출 1건:
  request_id, user_id, session_id, position, item_id, model_version_id, experiment_id, variant, created_at,
  clicked (0/1, 라벨), carted, purchased
  → implicit negative = clicked == 0. 양성까지 같이 내보내야 랭커가 쓸 수 있다 (--negatives-only로 음성만도 가능).

범위: --run-id(여러 개 가능)를 주면 그 시뮬레이터 실행의 세션(session_id "{run_id}:c…")만. 없으면 전체 추천 요청.
주의: 탐색 슬롯(MAB) 여부는 요청 기록에 없어서 구분하지 않는다 — 탐색 슬롯도 노출로 센다.

실행 (api 컨테이너, 읽기 전용 · DB를 바꾸지 않는다):
    docker compose exec api python -m scripts.export_ranker_impressions --run-id log1m \
        --out /data/processed/ranker_impressions_log1m.parquet
결과 파일은 data/processed/ (git 제외)에 둔다 — 커밋하지 않는다. 요약은 같은 이름의 .json.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import or_, select

from app.models import Event, RecommendRequest

LABEL_TYPES = {"click": "clicked", "add_to_cart": "carted", "purchase": "purchased"}
COLUMNS = ["request_id", "user_id", "session_id", "position", "item_id", "model_version_id", "experiment_id",
           "variant", "created_at", "clicked", "carted", "purchased"]


def _session_filter(column, run_ids: list[str] | None):
    return or_(*[column.like(f"{r}:%") for r in run_ids]) if run_ids else None


def labels(db, run_ids: list[str] | None) -> dict[str, set[tuple[str, int]]]:
    """{"clicked": {(request_id, item_id)}, ...}. is_setup 이벤트 · request_id 없는 이벤트는 제외."""
    q = select(Event.type, Event.request_id, Event.item_id).where(
        Event.type.in_(list(LABEL_TYPES)), Event.request_id.is_not(None), Event.item_id.is_not(None),
        Event.is_setup == False)                                                          # noqa: E712
    cond = _session_filter(Event.session_id, run_ids)
    if cond is not None:
        q = q.where(cond)
    out: dict[str, set] = {v: set() for v in LABEL_TYPES.values()}
    for t, rid, iid in db.execute(q):
        out[LABEL_TYPES[t]].add((str(rid), int(iid)))
    return out


def impressions(db, run_ids: list[str] | None = None, negatives_only: bool = False) -> pd.DataFrame:
    lab = labels(db, run_ids)
    q = select(RecommendRequest).order_by(RecommendRequest.created_at, RecommendRequest.request_id)
    cond = _session_filter(RecommendRequest.session_id, run_ids)
    if cond is not None:
        q = q.where(cond)
    rows = []
    for req in db.scalars(q).yield_per(2000):
        rid = str(req.request_id)
        for pos, iid in enumerate(req.item_ids or [], 1):
            key = (rid, int(iid))
            clicked = int(key in lab["clicked"])
            if negatives_only and clicked:
                continue
            rows.append((rid, req.user_id, req.session_id, pos, int(iid), req.model_version_id, req.experiment_id,
                         req.variant, req.created_at, clicked, int(key in lab["carted"]), int(key in lab["purchased"])))
    return pd.DataFrame(rows, columns=COLUMNS)


def summary(df: pd.DataFrame, run_ids, out: Path) -> dict:
    n = len(df)
    return {"kind": "ranker_impressions_v1", "out": str(out), "run_ids": run_ids or "all",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "impressions": n, "requests": int(df.request_id.nunique()) if n else 0,
            "users": int(df.user_id.nunique()) if n else 0,
            "clicked": int(df.clicked.sum()) if n else 0, "negatives": int((df.clicked == 0).sum()) if n else 0,
            "ctr": round(float(df.clicked.mean()), 5) if n else None,
            "carted": int(df.carted.sum()) if n else 0, "purchased": int(df.purchased.sum()) if n else 0,
            "by_position_ctr": ({int(p): round(float(c), 5) for p, c in df.groupby("position").clicked.mean().items()}
                                if n else {}),
            "note": "노출 = recommend_requests.item_ids, 라벨 = 같은 request_id의 click · add_to_cart · purchase (is_setup 제외). "
                    "탐색 슬롯 구분 없음."}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", action="append", default=None, help="시뮬레이터 실행 id (여러 번 가능). 없으면 전체")
    ap.add_argument("--out", type=Path, default=Path("/data/processed/ranker_impressions.parquet"))
    ap.add_argument("--negatives-only", action="store_true", help="클릭 안 된 노출만")
    a = ap.parse_args(argv)
    from app.db import SessionLocal
    with SessionLocal() as db:
        df = impressions(db, a.run_id, a.negatives_only)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.suffix == ".csv":
        df.to_csv(a.out, index=False)
    else:
        df.to_parquet(a.out, index=False)
    info = summary(df, a.run_id, a.out)
    a.out.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "by_position_ctr"}, ensure_ascii=False, indent=2))
    return info


if __name__ == "__main__":
    main()
