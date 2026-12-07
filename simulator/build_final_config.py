"""보정 최종 설정 — 시뮬레이터_보정결과.md 9절 제안 1 (팀 결정 2026-12-07).

선호: 잠재 클래스 로지스틱(latent_class.py) 선택 K의 유형별 가중치 · 강도 · 비율 → preference_classes.
      고객마다 비율대로 유형을 뽑는다 (engine.assign_preference_classes). 가중치 = 양수 계수 / 합, 강도 = 양수 계수 합 (7절).
행동: 페르소나별 장바구니 · 구매 확률 (calibrate_behavior.py, RetailRocket 8절). 페르소나 비율은 추정 불가 → 기존 값 유지.

실행: python -m simulator.build_final_config --behavior-config simulator/personas_calibrated_behavior.yaml \
          --latent simulator/runs/latent_class.json --out simulator/personas_calibrated_final.yaml
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

from .calibrate import FIT_FEATURES
from .config import load_config


def preference_classes(model: dict, source: str | None = None) -> list[dict]:
    out = []
    for i, (coef, share) in enumerate(zip(model["coefficients"], model["shares"])):
        pos = {f: max(0.0, float(coef[f])) for f in FIT_FEATURES}
        total = sum(pos.values())
        w = {f: round(v / total, 4) for f, v in pos.items() if v > 0}
        top = max(w, key=w.get)
        w[top] = round(w[top] + 1 - sum(w.values()), 4)                    # 반올림 후 합 1
        out.append({"id": f"{source}_class_{i}" if source else f"class_{i}", **({"source": source} if source else {}),
                    "share": round(float(share), 4), "weights": w, "strength": round(total, 3),
                    "coefficients": {f: coef[f] for f in FIT_FEATURES}})
    return out


def build(cfg: dict, latent: dict, k: int | None = None) -> dict:
    """latent: latent_class.py 결과. by_source가 출처별이면 출처마다 클래스를 따로 넣는다 (#103 리뷰 1)."""
    groups = latent.get("by_source") or {"pooled": latent}
    c = copy.deepcopy(cfg)
    c["status"] = "calibrated_final_latent_preferences_retailrocket_behavior"
    c["preference_classes"], chosen = [], {}
    for src, g in groups.items():
        kk = k or g.get("selected_K_1se") or g["selected_K_by_p2_logloss"]     # 1-SE 규칙 우선 (#103 리뷰 B)
        chosen[src] = kk
        c["preference_classes"] += preference_classes(g["models"][f"K{kk}"], None if src == "pooled" else src)
    c["calibration"]["structure"] = {
        "decision": "시뮬레이터_보정결과.md 9절 제안 1 — 선호는 잠재 클래스, 행동량은 페르소나 (2026-12-07)",
        "preference": f"latent class logit per source K={chosen} (1-SE rule on customer P2 log loss; changed from plain minimum after review B)",
        "behavior": "persona behavior_overrides from RetailRocket (A1 assign / A2 estimate)",
        "persona_shares": "not estimable; existing sampling_weight kept (estimated: false)",
        "independence_assumption": "preference class sampled independently of persona"}
    for p in c["personas"]:
        p.setdefault("preference_calibration", {})["used"] = False         # 고객 선호는 preference_classes에서 온다
        p["sampling_weight_calibration"] = {"estimated": False}
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--behavior-config", type=Path, required=True)
    ap.add_argument("--latent", type=Path, required=True)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = build(load_config(a.behavior_config), json.loads(a.latent.read_text(encoding="utf-8")), a.k)
    a.out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    load_config(a.out)
    print(json.dumps([{k: v for k, v in x.items() if k != "coefficients"} for x in cfg["preference_classes"]],
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
