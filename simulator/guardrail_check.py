"""구매 비열등 가드레일 기준의 근거 교차 검증 (멘토 피드백 2: 성능 하락 판정 기준의 근거를 여러 번 교차 검증).

B3 가드레일: 구매 고객 비율 차이(B − A)의 Newcombe 95% 구간 하한 ≥ −margin × 기준률 (기본 margin 10%).
서버 실행(server_run) 결과로 이 기준이 그 실험 규모에서 의미가 있는지 세 가지로 본다.

1. A/A 오판율 — 같은 모델(A 그룹) 고객만으로 가짜 두 그룹을 복원 추출해(그룹당 n명) 가드레일이 실패하는 비율.
   차이가 없는데도 실패하면 기준이 표본에 비해 너무 빡빡한 것. margin 5 · 10 · 20 · 30%, n = 실험 규모 · 2배 · 4배.
2. 실제 B의 판정 안정성 — A · B 고객을 각각 복원 추출(부트스트랩)해 B − A 구간 하한이 각 기준을 넘는 비율.
   판정이 재표집마다 뒤집히면 결론이 우연에 기대고 있는 것.
3. 필요 표본 — 참 차이가 0일 때 비열등을 보이는 데 필요한 그룹당 고객 수 (단측 α = 0.025 = 95% 구간 하한, 검정력 80%).

실행 (api 컨테이너, 서버 실행이 끝난 뒤):
  docker compose run --rm --no-deps -v "$PWD/simulator:/app/simulator" -v "$PWD/recsys:/app/recsys:ro" api \\
    python -m simulator.guardrail_check --run-id ab6k-1130 --out /app/simulator/runs/guardrail_check_ab6k_1130.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .ab import wilson

MARGINS = (0.05, 0.10, 0.20, 0.30)
Z_ALPHA, Z_BETA = 1.959964, 0.841621          # 단측 0.025 (95% 구간 하한), 검정력 80%


def newcombe_lower(s1: int, n1: int, s2: int, n2: int) -> float:
    """p2 − p1 의 Newcombe(hybrid score) 95% 구간 하한 (ab.compare_customers 와 같은 식)."""
    p1, p2 = s1 / n1, s2 / n2
    l1, u1 = wilson(s1, n1)
    l2, _ = wilson(s2, n2)
    return (p2 - p1) - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)


def required_n(p: float, margin_abs: float) -> int:
    """비열등 (참 차이 0) 그룹당 고객 수."""
    return math.ceil((Z_ALPHA + Z_BETA) ** 2 * 2 * p * (1 - p) / margin_abs ** 2)


def aa_fail_rate(flags: np.ndarray, n: int, margin_rel: float, reps: int, rng) -> float:
    fails = 0
    for _ in range(reps):
        a = rng.choice(flags, n, replace=True).sum()
        b = rng.choice(flags, n, replace=True).sum()
        base = a / n
        fails += newcombe_lower(int(a), n, int(b), n) < -margin_rel * base
    return fails / reps


def check(a_flags: np.ndarray, b_flags: np.ndarray, reps: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n_a, n_b = len(a_flags), len(b_flags)
    p_a = float(a_flags.mean())
    observed = newcombe_lower(int(a_flags.sum()), n_a, int(b_flags.sum()), n_b)
    sizes = [n_a, 2 * n_a, 4 * n_a]
    aa = {f"{m:.0%}": {str(n): round(aa_fail_rate(a_flags, n, m, reps, rng), 3) for n in sizes} for m in MARGINS}
    boot_lower = []
    for _ in range(reps):
        a = rng.choice(a_flags, n_a, replace=True).sum()
        b = rng.choice(b_flags, n_b, replace=True).sum()
        boot_lower.append((newcombe_lower(int(a), n_a, int(b), n_b), a / n_a))
    stability = {f"{m:.0%}": round(float(np.mean([lo < -m * base for lo, base in boot_lower])), 3) for m in MARGINS}
    return {"baseline_rate": round(p_a, 4), "treatment_rate": round(float(b_flags.mean()), 4), "n": [n_a, n_b],
            "observed_diff": round(float(b_flags.mean()) - p_a, 4), "observed_ci_lower": round(observed, 4),
            "observed_fail": {f"{m:.0%}": observed < -m * p_a for m in MARGINS},
            "aa_false_fail_rate": aa, "treatment_fail_rate_bootstrap": stability,
            "required_n_per_group": {f"{m:.0%}": required_n(p_a, m * p_a) for m in MARGINS}, "reps": reps}


def purchase_flags(run_id: str) -> tuple[np.ndarray, np.ndarray]:
    """서버 실행의 고객별 (그룹, 실행 전체에서 한 번이라도 구매) → A · B 배열."""
    from .validation_report import load_run, load_variants
    ev, _ = load_run(run_id)
    bought = {int(sid.split(":")[1][1:]) for sid, t, _ in ev if t == "purchase"}
    variants = load_variants(run_id)
    a = np.array([ci in bought for ci, v in variants.items() if v == "A"], dtype=int)
    b = np.array([ci in bought for ci, v in variants.items() if v == "B"], dtype=int)
    return a, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {"run_id": a.run_id, **check(*purchase_flags(a.run_id), reps=a.reps)}
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
