"""시뮬레이터 가정값 민감도 (멘토 질문 1): 행동 가정값을 바꿔도 서버 A/B 결론이 유지되나.

서버 실행(server_run --catalog, 페르소나 행동)의 **첫 세션 추천 목록**(서버 DB recommend_requests, 세션 id
`{run_id}:c{고객}:s0`)을 그대로 두고, 행동 가정값만 바꿔 같은 고객 · 같은 목록에 행동을 다시 추첨한다.
첫 세션 목록은 그 전 행동과 무관하므로(초기 이력만 반영) 가정값을 바꿔도 목록은 같다 — 두 번째 세션부터는
앞 세션 클릭이 추천을 바꾸므로 쓰지 않는다. 행동 난수는 (seed, 고객, 세션, 순위, 행동)으로만 정해져서
가정값 사이에도 공통 난수가 유지된다 (차이는 가정값에서만).

지표: 첫 세션 클릭 고객 비율 (파일럿 · ab.compare_customers와 같은 정의), B − A 차이 · 95% 구간 · p, 페르소나별 방향.

실행 (api 컨테이너, 서버 실행이 끝난 뒤):
  docker compose run --rm --no-deps -v "$PWD/simulator:/app/simulator" api python -m simulator.sensitivity \\
    --run-id ab6k-1130 --customers 6000 --catalog /data/full_catalog --item-snapshot /data/db_items.json \\
    --out /app/simulator/runs/sensitivity_ab6k_1130.json
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

from .ab import compare_customers
from .persona_behavior import PersonaBehavior

# (이름, 설명, 설정을 바꾸는 함수). 기본값: click base 0.04 · preference_strength 2.0 · 장바구니 0.1 · 구매 0.3
VARIANTS = [
    ("base", "기본 가정값", lambda c: None),
    ("click_x0.5", "기본 클릭 확률 절반 (페르소나별 기본 클릭 확률도 절반)", lambda c: _scale_click(c, 0.5)),
    ("click_x2", "기본 클릭 확률 두 배", lambda c: _scale_click(c, 2.0)),
    ("pref_1", "선호 점수 영향 약하게 (preference_strength 2 → 1)", lambda c: c["behavior"]["click"].update(preference_strength=1.0)),
    ("pref_4", "선호 점수 영향 강하게 (preference_strength 2 → 4)", lambda c: c["behavior"]["click"].update(preference_strength=4.0)),
    ("pop_w0", "인기 선호 가중치 0 (페르소나 선호 점수에서 인기 항목 제거 후 다시 정규화)", lambda c: _scale_weight(c, "popularity_affinity", 0.0)),
    ("pop_w2", "인기 선호 가중치 두 배 (다시 정규화)", lambda c: _scale_weight(c, "popularity_affinity", 2.0)),
    ("brand_w2", "브랜드 선호 가중치 두 배 (다시 정규화)", lambda c: _scale_weight(c, "brand_affinity", 2.0)),
]


def _scale_click(c, f):
    c["behavior"]["click"]["base_probability"] *= f
    for p in c["personas"]:
        o = p.get("behavior_overrides", {})
        if "click_base_probability" in o:
            o["click_base_probability"] *= f


def _scale_weight(c, name, f):
    for p in c["personas"]:
        w = p["preference_weights"]
        if name in w:
            w[name] *= f
            total = sum(w.values())
            if total > 0:
                for k in w:
                    w[k] /= total


def first_session_lists(run_id: str, snapshot: dict) -> dict[int, tuple[str, list]]:
    """{고객 순번: (그룹, [(순위, source, source_item_id)])} — 서버 DB의 첫 세션 추천 목록."""
    from sqlalchemy import select

    from app.db import SessionLocal
    from app.models import Event, RecommendRequest
    ext = {int(r["id"]): (r["source"], str(r["source_item_id"])) for r in snapshot["items"]}
    out = {}
    with SessionLocal() as db:
        rows = db.execute(select(RecommendRequest.session_id, RecommendRequest.variant, RecommendRequest.item_ids)
                          .where(RecommendRequest.session_id.like(f"{run_id}:c%:s0"))).all()
        clicked = {sid for (sid,) in db.execute(select(Event.session_id).where(
            Event.session_id.like(f"{run_id}:c%:s0"), Event.type == "click").distinct()).all()}
    for sid, variant, item_ids in rows:
        ci = int(sid.split(":")[-2][1:])
        out[ci] = (variant, [(pos + 1, *ext[int(i)]) for pos, i in enumerate(item_ids or []) if int(i) in ext], sid in clicked)
    return out


def evaluate(pb: PersonaBehavior, lists: dict, base_config: dict, name: str, change) -> dict:
    cfg = copy.deepcopy(base_config)
    change(cfg)
    pb.config, pb.personas = cfg, {p["id"]: p for p in cfg["personas"]}
    records, by_persona = [], defaultdict(list)
    agree = 0
    for ci, (variant, recs, server_clicked) in sorted(lists.items()):
        if variant not in ("A", "B"):
            continue
        acts = pb.actions(ci, 0, recs)
        r = {"customer_id": pb.customers[ci]["customer_id"], "variant": variant,
             "clicked_first_session": any("click" in a for a in acts.values())}
        records.append(r)
        by_persona[pb.persona(ci)].append(r)
        agree += r["clicked_first_session"] == server_clicked
    overall = compare_customers(records)
    personas = {}
    for p, rs in sorted(by_persona.items()):
        cmp = compare_customers(rs, min_per_arm=50)
        personas[p] = {"A": round(cmp["A"]["rate"], 4), "B": round(cmp["B"]["rate"], 4),
                       "diff": round(cmp["difference_B_minus_A"], 4), "p": cmp["p_value"]}
    return {"variant": name, "A": round(overall["A"]["rate"], 4), "B": round(overall["B"]["rate"], 4),
            "diff": round(overall["difference_B_minus_A"], 4), "ci95": [round(x, 4) for x in overall["ci95"]],
            "p": overall["p_value"], "n": [overall["A"]["customers"], overall["B"]["customers"]], "by_persona": personas,
            "same_as_server_log": round(agree / max(len(records), 1), 4)}   # base는 1.0이어야 한다 (서버 실행 행동 재현 확인)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--customers", type=int, required=True, help="server_run과 같은 값 (고객 순번 · 페르소나 재현)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--catalog", type=Path, default=Path("/data/full_catalog"))
    ap.add_argument("--item-snapshot", type=Path, default=Path("/data/db_items.json"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pb = PersonaBehavior(a.catalog, a.item_snapshot, a.customers, seed=a.seed)
    lists = first_session_lists(a.run_id, json.loads(a.item_snapshot.read_text(encoding="utf-8")))
    base = copy.deepcopy(pb.config)
    res = {"run_id": a.run_id, "customers_with_first_session": len(lists),
           "variants": [{"desc": d, **evaluate(pb, lists, base, n, f)} for n, d, f in VARIANTS]}
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for v in res["variants"]:
        p = "n/a" if v["p"] is None else f"{v['p']:.3g}"
        print(f"{v['variant']:11s} A {v['A']:.4f} B {v['B']:.4f} diff {v['diff']:+.4f} {v['ci95']} p={p} same={v['same_as_server_log']}  "
              + " ".join(f"{p[:6]}{x['diff']:+.3f}" for p, x in v["by_persona"].items()))


if __name__ == "__main__":
    main()
