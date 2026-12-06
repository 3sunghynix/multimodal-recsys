"""A/B 분석 계획 (B3) — 주 지표 · 보조 지표 · 가드레일 · 표본 수를 한 함수에서 계산한다.

설계 (docs/project/AB_분석계획.md)
  배정 단위 = 고객. 같은 고객의 노출은 서로 독립이 아니므로, 판정은 고객 단위 지표로 한다.
  · 주 지표 (사전 지정, 1개): 노출받은 고객 중 한 번 이상 클릭한 고객 비율 (user_click_rate).
      두 비율 Z-test + Newcombe 95% CI. treatment 가 여럿이면 Holm 보정.
  · 보조 지표: CTR(클릭/노출, 고객 단위 delta method) · 장바구니 고객 비율 · 구매 고객 비율.
      p 는 Holm(FWER) · BH(FDR) 보정 값을 함께 준다. 보조 지표만으로 "이겼다"고 하지 않는다.
  · 가드레일 (나빠지면 안 되는 것): SRM(배정 비율, p < 0.001이면 실패) · 구매 고객 비율 비열등성
      (차이 CI 하한 ≥ −margin × 기준률) · 빈 슬롯 비율(추천이 k개보다 적게 나간 요청) 악화 ≤ 1%p ·
      응답 시간 p95 ≤ 200ms (명세, recommend_requests.latency_ms — 값이 없으면 판정 보류 None).
  · 표본 수: 주 지표 기준률에서 상대 MDE(기본 10%)를 검출하는 그룹별 고객 수, 현재 검정력 · 현재 MDE.
기존 /stats 의 노출 단위 CTR · CVR Z-test(명세 4.5)는 그대로 두고, 이 결과를 옆에 붙인다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

from app.services.stats import (benjamini_hochberg, holm, mde_two_proportions, newcombe_diff_ci_95,
                                power_two_proportions, ratio_delta_z, sample_size_two_proportions, srm_test,
                                two_proportion_z)

ALPHA = 0.05


@dataclass
class UserCounts:
    views: int = 0
    clicks: int = 0
    carts: int = 0
    purchases: int = 0


@dataclass
class VariantData:
    name: str
    weight: float
    users: dict[int, UserCounts] = field(default_factory=dict)     # 비 setup 이벤트가 있는 고객
    requests: int = 0
    short_requests: int = 0                                         # len(item_ids) < k
    latencies_ms: list[float] = field(default_factory=list)         # 요청별 처리 시간 (latency_ms 가 있는 요청)

    @property
    def exposed(self) -> list[UserCounts]:
        return [u for u in self.users.values() if u.views > 0]


def _rate(x: int, n: int) -> float:
    return x / n if n else 0.0


def noninferiority_n(p: float, margin_abs: float, alpha: float = ALPHA, power: float = 0.8) -> int | None:
    """참 차이 0일 때 비열등(차이의 (1 − α) 구간 하한 ≥ −margin)을 보이는 그룹당 고객 수."""
    if not 0 < p < 1 or margin_abs <= 0:
        return None
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return math.ceil(z * z * 2 * p * (1 - p) / margin_abs ** 2)


def p95(values: list[float]) -> float | None:
    """nearest-rank 95번째 백분위수 (명세 측정과 같은 방식). 값이 없으면 None."""
    if not values:
        return None
    s = sorted(values)
    return float(s[max(math.ceil(0.95 * len(s)) - 1, 0)])


def _binary(metric: str, b: VariantData, t: VariantData, attr: str) -> dict:
    bx = [u for u in b.exposed]
    tx = [u for u in t.exposed]
    bs = sum(1 for u in bx if getattr(u, attr) > 0)
    ts = sum(1 for u in tx if getattr(u, attr) > 0)
    res = two_proportion_z(bs, len(bx), ts, len(tx))
    return {"metric": metric, "unit": "user", "baseline": b.name, "treatment": t.name,
            "baseline_n": len(bx), "treatment_n": len(tx),
            "baseline_rate": _rate(bs, len(bx)), "treatment_rate": _rate(ts, len(tx)),
            "diff": res["diff"], "lift": res["lift"], "p_value": res["p_value"],
            "diff_ci_95": newcombe_diff_ci_95(bs, len(bx), ts, len(tx)),
            "ci_method": "newcombe", "test": "two_proportion_z"}


def _ctr_delta(b: VariantData, t: VariantData) -> dict:
    bx, tx = b.exposed, t.exposed
    res = ratio_delta_z([u.clicks for u in bx], [u.views for u in bx], [u.clicks for u in tx], [u.views for u in tx])
    return {"metric": "ctr", "unit": "impression_clustered_by_user", "baseline": b.name, "treatment": t.name,
            "baseline_n": len(bx), "treatment_n": len(tx), **{k: res[k] for k in
            ("baseline_rate", "treatment_rate", "diff", "lift", "p_value", "diff_ci_95", "design_effect")},
            "ci_method": "delta_wald", "test": "delta_method_z"}


def analyze(variants: list[VariantData], *, alpha: float = ALPHA, power: float = 0.8, mde_rel: float = 0.10,
            purchase_margin_rel: float = 0.10, short_margin: float = 0.01, latency_p95_ms: float = 200.0) -> dict:
    """variants[0] = baseline (알파벳 순 첫 그룹 — 기존 /stats 와 같음)."""
    if len(variants) < 2:
        return {"status": "need_two_variants"}
    base, *rest = variants

    primary = [_binary("user_click_rate", base, t, "clicks") for t in rest]
    for c, p in zip(primary, holm([c["p_value"] for c in primary])):
        c["p_value_holm"] = p
        c["significant"] = p < alpha

    secondary = []
    for t in rest:
        secondary += [_ctr_delta(base, t), _binary("user_cart_rate", base, t, "carts"),
                      _binary("user_purchase_rate", base, t, "purchases")]
    ps = [c["p_value"] for c in secondary]
    for c, ph, pb in zip(secondary, holm(ps), benjamini_hochberg(ps)):
        c.update(p_value_holm=ph, p_value_bh=pb, significant_holm=ph < alpha)

    srm = srm_test({v.name: len(v.exposed) for v in variants}, {v.name: v.weight for v in variants})
    guardrails = [{"name": "srm", "rule": "배정 비율 카이제곱 p ≥ 0.001", "value": srm["p_value"], "ok": not srm["mismatch"]}]
    for t in rest:
        pur = next(c for c in secondary if c["metric"] == "user_purchase_rate" and c["treatment"] == t.name)
        margin = purchase_margin_rel * pur["baseline_rate"]
        lo, hi = pur["diff_ci_95"]
        need = noninferiority_n(pur["baseline_rate"], margin, alpha, power)
        enough = need is not None and min(pur["baseline_n"], pur["treatment_n"]) >= need
        # 통과: 하한 ≥ −margin. 실패: 유의하게 나쁨(상한 < 0) 또는 표본이 충분한데 하한 < −margin.
        # 표본이 모자라고 유의하게 나쁘지도 않으면 판정 보류(None) — 그룹당 3,000명에서 −10% 기준은 A/A(참 차이 0)도
        # 71%가 실패했다 (docs/project/서버AB_결과.md 2-1, simulator/guardrail_check.py).
        if pur["baseline_n"] == 0 or lo is None:
            ok = None
        elif lo >= -margin:
            ok = True
        elif hi < 0 or enough:
            ok = False
        else:
            ok = None
        guardrails.append({"name": "purchase_noninferiority", "treatment": t.name,
                           "rule": f"구매 고객 비율 차이 CI 하한 ≥ −{purchase_margin_rel:.0%} × 기준률 "
                                   f"(표본 미달이면 유의하게 나쁠 때만 실패)",
                           "value": lo, "upper": hi, "threshold": -margin,
                           "required_n_per_group": need, "enough_n": enough, "ok": ok})
        bs, ts = _rate(base.short_requests, base.requests), _rate(t.short_requests, t.requests)
        guardrails.append({"name": "short_response_rate", "treatment": t.name,
                           "rule": f"추천이 k개보다 적게 나간 요청 비율 악화 ≤ {short_margin:.0%}p",
                           "baseline": bs, "value": ts, "ok": None if not t.requests else ts - bs <= short_margin})
        lb, lt = p95(base.latencies_ms), p95(t.latencies_ms)
        guardrails.append({"name": "latency_p95", "treatment": t.name,
                           "rule": f"요청 처리 시간 p95 ≤ {latency_p95_ms:.0f}ms (명세)", "baseline": lb, "value": lt,
                           "threshold": latency_p95_ms, "n": len(t.latencies_ms),
                           "ok": None if lt is None else lt <= latency_p95_ms})

    p1 = primary[0]["baseline_rate"]
    n1, n2 = primary[0]["baseline_n"], primary[0]["treatment_n"]
    target = p1 * (1 + mde_rel) if p1 > 0 else None
    ratio = (rest[0].weight / base.weight) if base.weight else 1.0
    need = sample_size_two_proportions(p1, target, alpha, power, ratio) if target and target < 1 else None
    plan = {"metric": "user_click_rate", "alpha": alpha, "power_target": power, "mde_relative": mde_rel,
            "baseline_rate": p1, "required_baseline_users": need,
            "required_treatment_users": None if need is None else int(round(need * ratio)),
            "current_users": [n1, n2],
            "current_power": power_two_proportions(p1, target, n1, n2, alpha) if target and target < 1 else None,
            "current_mde_absolute": mde_two_proportions(p1, n1, n2, alpha, power)}
    plan["enough"] = bool(need) and n1 >= need and n2 >= plan["required_treatment_users"]

    if srm["mismatch"]:
        decision = "invalid_srm"
    elif not plan["enough"]:
        decision = "underpowered"
    elif any(g["ok"] is False for g in guardrails):
        decision = "guardrail_fail"
    elif all(c["significant"] and c["diff"] > 0 for c in primary):
        decision = "treatment_wins"
    elif any(c["significant"] and c["diff"] < 0 for c in primary):
        decision = "treatment_loses"
    else:
        decision = "no_significant_difference"
    return _finite({"status": "ok", "decision": decision, "primary": primary, "secondary": secondary,
                    "guardrails": guardrails, "srm": srm, "sample_size": plan})


def _finite(x):
    """JSON 은 inf · nan 을 못 담는다 → None (고객 1명 이하 등 분산 계산 불가)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x
