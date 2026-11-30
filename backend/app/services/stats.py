"""A/B 테스트 유의성 검정 — 두 비율 비교 (CTR · CVR 등).

명세 4.5 "통계적 유의성 검정 (Chi-square 또는 Z-test)" 을 두 비율 Z-test 로 구현한다.
2변량 Chi-square 와 수학적으로 동치지만(z^2 = χ²), API 응답에 CI 가 포함돼야 해서 Z-test 가 자연스럽다.

외부 의존성 없이 math 표준 라이브러리만 쓴다 (scipy 추가 피함).
"""
import math

Z_95 = 1.959964                             # 양측 95% 임계값 (= scipy.stats.norm.ppf(0.975))


def norm_sf_two_sided(z: float) -> float:
    """표준정규분포 양측 생존함수. P(|Z| > |z|) = 2 * (1 - Φ(|z|))."""
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))


def wilson_ci_95(successes: int, trials: int) -> tuple[float, float]:
    """Wilson score 95% 신뢰구간 — 표본이 작거나 비율이 0/1 에 가까울 때 Normal approx 보다 정확.
    trials=0 이면 (0, 1) 로 폴백 (아는 게 없음)."""
    if trials <= 0:
        return (0.0, 1.0)
    z = Z_95
    p = successes / trials
    denom = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def two_proportion_z(baseline_success: int, baseline_n: int,
                     treatment_success: int, treatment_n: int) -> dict:
    """두 비율 비교 Z-test. baseline 과 treatment 의 성공 수 · 시행 수를 받아
    diff(treatment-baseline), lift, p-value, 차이의 Wald 95% CI 를 돌려준다.

    p-value 는 양측 검정, pooled standard error 를 쓴다 (교재 표준).
    CI 는 unpooled Wald interval (각 비율 분산을 더함) — 소표본에서 overcoverage 가능하나
    Z-test 와 분리된 질문(차이의 범위) 이라 흔히 쓰는 조합.

    표본이 0 이거나 성공/실패가 전부 없는 경우: p_value=1.0, diff=0, CI=(0,0).
    """
    if baseline_n <= 0 or treatment_n <= 0:
        return {"diff": 0.0, "lift": None, "z": 0.0, "p_value": 1.0, "diff_ci_95": (0.0, 0.0)}
    p1 = baseline_success / baseline_n
    p2 = treatment_success / treatment_n
    diff = p2 - p1

    # 유의성 검정 — pooled SE
    p_pool = (baseline_success + treatment_success) / (baseline_n + treatment_n)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / baseline_n + 1.0 / treatment_n))
    if se_pool == 0.0:
        p_value, z = 1.0, 0.0
    else:
        z = diff / se_pool
        p_value = norm_sf_two_sided(z)

    # 차이의 CI — unpooled Wald interval
    se_wald = math.sqrt(p1 * (1.0 - p1) / baseline_n + p2 * (1.0 - p2) / treatment_n)
    half = Z_95 * se_wald
    ci = (diff - half, diff + half)

    lift = (diff / p1) if p1 > 0 else None
    return {"diff": diff, "lift": lift, "z": z, "p_value": p_value, "diff_ci_95": ci}


# ───── B3: 고객 단위 주 지표 · 비율 지표 delta method · 다중 비교 보정 · SRM · 표본 수 ─────
# 모두 표준 라이브러리만 (statistics.NormalDist · math). scipy 를 넣지 않는다.
from statistics import NormalDist

_N = NormalDist()


def _z(q: float) -> float:
    return _N.inv_cdf(q)


def newcombe_diff_ci_95(b_success: int, b_n: int, t_success: int, t_n: int) -> tuple[float, float]:
    """두 비율 차이(treatment − baseline)의 Newcombe hybrid score 95% CI (Newcombe 1998, method 10).
    Wald 보다 소표본 · 0/1 근처에서 정확하다. simulator/ab.py 파일럿과 같은 방식."""
    if b_n <= 0 or t_n <= 0:
        return (0.0, 0.0)
    p1, p2 = b_success / b_n, t_success / t_n
    l1, u1 = wilson_ci_95(b_success, b_n)
    l2, u2 = wilson_ci_95(t_success, t_n)
    d = p2 - p1
    lo = d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    hi = d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return (lo, hi)


def ratio_delta(num: list[float], den: list[float]) -> tuple[float, float]:
    """고객별 (분자, 분모) → 비율 R = Σnum / Σden 과 delta method 분산 Var(R).
    CTR = 클릭 합 / 노출 합처럼 분석 단위(노출)와 배정 단위(고객)가 다를 때, 같은 고객의 노출끼리 상관된
    것을 반영한다 (Deng et al. 2018). 고객 1명 이하면 분산 계산 불가 → (R, inf)."""
    n = len(num)
    sd = sum(den)
    if n == 0 or sd == 0:
        return (0.0, math.inf)
    r = sum(num) / sd
    if n < 2:
        return (r, math.inf)
    mn, md = sum(num) / n, sd / n
    s_nn = sum((x - mn) ** 2 for x in num) / (n - 1)
    s_dd = sum((y - md) ** 2 for y in den) / (n - 1)
    s_nd = sum((x - mn) * (y - md) for x, y in zip(num, den)) / (n - 1)
    var = (s_nn - 2 * r * s_nd + r * r * s_dd) / (n * md * md)
    return (r, max(var, 0.0))


def ratio_delta_z(b_num, b_den, t_num, t_den) -> dict:
    """고객 단위로 묶은 비율 지표(예: CTR) 비교. 반환: diff · lift · z · p · Wald CI(delta 분산) ·
    design_effect = delta 분산 / 노출을 독립으로 본 이항 분산 (1 보다 크면 노출 단위 Z-test 가 p 를 과소평가)."""
    rb, vb = ratio_delta(b_num, b_den)
    rt, vt = ratio_delta(t_num, t_den)
    diff = rt - rb
    se = math.sqrt(vb + vt) if math.isfinite(vb + vt) else math.inf
    if se == 0 or not math.isfinite(se):
        z, p, ci = 0.0, 1.0, (-math.inf, math.inf) if not math.isfinite(se) else (diff, diff)
    else:
        z = diff / se
        p = norm_sf_two_sided(z)
        ci = (diff - Z_95 * se, diff + Z_95 * se)
    nb, nt = sum(b_den), sum(t_den)
    naive = (rb * (1 - rb) / nb if nb else 0.0) + (rt * (1 - rt) / nt if nt else 0.0)
    deff = (vb + vt) / naive if naive > 0 and math.isfinite(vb + vt) else None
    return {"baseline_rate": rb, "treatment_rate": rt, "diff": diff, "lift": diff / rb if rb > 0 else None,
            "z": z, "p_value": p, "diff_ci_95": ci, "design_effect": deff}


def holm(pvalues: list[float]) -> list[float]:
    """Holm–Bonferroni 보정 p (FWER). 입력 순서대로 돌려준다."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    out, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        out[i] = running
    return out


def benjamini_hochberg(pvalues: list[float]) -> list[float]:
    """Benjamini–Hochberg 보정 p (FDR). 입력 순서대로."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i], reverse=True)
    out, running = [0.0] * m, 1.0
    for k, i in enumerate(order):
        rank = m - k
        running = min(running, pvalues[i] * m / rank)
        out[i] = min(1.0, running)
    return out


def _gammaincc(a: float, x: float) -> float:
    """정규화 상한 불완전 감마 Q(a, x) — 카이제곱 생존함수용 (Numerical Recipes 6.2)."""
    if x <= 0:
        return 1.0
    if x < a + 1:                                   # 급수
        term = total = 1.0 / a
        ap = a
        for _ in range(500):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    b = x + 1 - a                                   # 연분수 (Lentz)
    c, d = 1e300, 1 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h)


def chi2_sf(x: float, df: int) -> float:
    return _gammaincc(df / 2.0, x / 2.0)


def srm_test(observed: dict[str, int], weights: dict[str, float]) -> dict:
    """Sample Ratio Mismatch: 그룹별 고객 수가 배정 비율과 맞는지 카이제곱 적합도 검정.
    p < 0.001 이면 배정 · 로깅이 깨졌을 가능성 → 효과 해석 보류 (Fabijan et al. 2019 관례)."""
    names = list(weights)
    total = sum(observed.get(v, 0) for v in names)
    wsum = sum(weights[v] for v in names)
    if total == 0 or len(names) < 2:
        return {"observed": {v: observed.get(v, 0) for v in names}, "expected": {}, "chi2": 0.0, "p_value": 1.0, "mismatch": False}
    expected = {v: total * weights[v] / wsum for v in names}
    chi2 = sum((observed.get(v, 0) - e) ** 2 / e for v, e in expected.items())
    p = chi2_sf(chi2, len(names) - 1)
    return {"observed": {v: observed.get(v, 0) for v in names}, "expected": {v: round(e, 1) for v, e in expected.items()},
            "chi2": chi2, "p_value": p, "mismatch": p < 0.001}


def sample_size_two_proportions(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0) -> int | None:
    """두 비율 차이를 검출하는 그룹별 표본 수 (baseline 그룹 n1, treatment n2 = ratio·n1). 정규 근사 · 양측.
    n1 = (z_{1-α/2}·√(p̄q̄(1+1/r)) + z_{1-β}·√(p1q1 + p2q2/r))² / Δ²"""
    d = abs(p2 - p1)
    if d == 0 or not (0 < p1 < 1) or not (0 < p2 < 1):
        return None
    pbar = (p1 + ratio * p2) / (1 + ratio)
    za, zb = _z(1 - alpha / 2), _z(power)
    n = (za * math.sqrt(pbar * (1 - pbar) * (1 + 1 / ratio)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio)) ** 2 / d ** 2
    return math.ceil(n)


def power_two_proportions(p1: float, p2: float, n1: int, n2: int, alpha: float = 0.05) -> float:
    """현재 표본으로 p1 → p2 차이를 검출할 검정력 (정규 근사, 양측)."""
    if n1 <= 0 or n2 <= 0 or p1 == p2:
        return 0.0 if p1 != p2 else alpha
    pbar = (n1 * p1 + n2 * p2) / (n1 + n2)
    se0 = math.sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n2))
    se1 = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    if se1 == 0:
        return 1.0
    za = _z(1 - alpha / 2)
    d = abs(p2 - p1)
    return _N.cdf((d - za * se0) / se1) + _N.cdf((-d - za * se0) / se1)


def mde_two_proportions(p1: float, n1: int, n2: int, alpha: float = 0.05, power: float = 0.8) -> float | None:
    """현재 표본에서 검정력 power 로 검출 가능한 최소 절대 차이 (증가 방향, 이분 탐색)."""
    if n1 <= 0 or n2 <= 0 or not (0 < p1 < 1):
        return None
    lo, hi = 0.0, 1.0 - p1
    if power_two_proportions(p1, p1 + hi * 0.999999, n1, n2, alpha) < power:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if power_two_proportions(p1, p1 + mid, n1, n2, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi
