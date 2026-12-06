# A/B 분석 계획 (B3)

담당: 김광석 · 구현: `backend/app/services/ab_analysis.py`, `backend/app/services/stats.py` · API: `GET /experiments/{id}/stats` 의 `analysis` · 대시보드: A/B 테스트 → 서버 A/B (라이브)

실험 결과를 보기 **전에** 정해 두는 규칙이다. 결과를 보고 지표나 기준을 바꾸면 "유의한 것을 찾을 때까지 고르는" 문제가 생긴다 (멘토 피드백: 가드레일 · 표본 수 · 다중 비교 보정).

## 1. 배정 단위와 분석 단위

서버는 **고객** 단위로 그룹을 배정한다 (`assign_variant(user_id)`). 그런데 기존 `/stats`의 CTR Z-test는 **노출** 하나하나를 독립 표본으로 본다. 같은 고객의 노출 10개는 독립이 아니다. 잘 누르는 고객은 10개 중 여러 개를 누르고, 안 누르는 고객은 하나도 안 누른다. 그래서 노출 단위 검정은 분산을 과소평가하고, p-value가 실제보다 작게 나온다.

- 극단적인 예 (`test_stats_analysis_one_user_per_arm_is_underpowered`): 고객 1명이 노출 100번 중 20번 클릭, 다른 고객 1명이 100번 중 40번 클릭. 노출 단위 Z-test는 "유의함(p < 0.01)"이라고 한다. 실제로는 고객 1명 대 1명이라 아무것도 말할 수 없다.
- 그래서 **판정은 고객 단위 지표로 한다.** 노출 단위 비교(`comparisons`)는 명세 4.5 출력용으로 그대로 두고 참고로만 쓴다.

## 2. 지표

| 구분 | 지표 | 정의 | 검정 · 신뢰구간 |
|---|---|---|---|
| **주 지표** (1개) | `user_click_rate` | 실험 기간에 노출을 1번 이상 받은 고객 중 클릭을 1번 이상 한 고객 비율 | 두 비율 Z-test, 차이의 Newcombe 95% CI. 실험 그룹이 둘 이상이면 Holm 보정 |
| 보조 | `ctr` | 클릭 합 / 노출 합 | 고객 단위 **delta method** 분산으로 Z-test (Deng et al. 2018). `design_effect` = delta 분산 / 노출 독립 가정 분산 |
| 보조 | `user_cart_rate` | 노출 고객 중 장바구니 1번 이상 | 두 비율 Z-test, Newcombe CI |
| 보조 | `user_purchase_rate` | 노출 고객 중 구매 1번 이상 | 두 비율 Z-test, Newcombe CI |

- 주 지표를 클릭 고객 비율로 정한 이유: 실제 카탈로그 파일럿과 같은 기준이고 (`simulator/ab.py`, 첫 세션 클릭 고객 비율), 구매는 너무 드물어(노출 대비 0.3% 안팎) 주 지표로 쓰면 필요한 고객 수가 수십만이 된다.
- 보조 지표의 p는 **Holm(FWER)** · **Benjamini–Hochberg(FDR)** 보정 값을 함께 준다. 보조 지표만으로 "이겼다"고 하지 않는다. 보조 지표는 "왜 그런 결과가 나왔는지" 설명용이다.
- `is_setup=True`(초기 이력)는 모두 제외한다.

## 3. 가드레일 (나빠지면 안 되는 것)

| 가드레일 | 규칙 | 실패하면 |
|---|---|---|
| **SRM** (Sample Ratio Mismatch) | 그룹별 노출 고객 수가 배정 비율(`weight`)과 맞는지 카이제곱 적합도 검정, **p ≥ 0.001** | 배정 · 로깅이 깨졌다는 뜻 → 다른 결과를 해석하지 않는다 (`invalid_srm`) |
| 구매 비열등성 | 구매 고객 비율 차이의 95% CI 하한 ≥ **−10% × 기준률**. 비열등에 필요한 표본(참 차이 0, 검정력 80%)에 못 미치면 **유의하게 나쁠 때(CI 상한 < 0)만 실패**, 아니면 판정 보류(`null`) | 클릭이 올라도 구매를 깎는 모델은 채택 보류 (`guardrail_fail`). 그룹당 3,000명에서 −10% 기준은 A/A도 71%가 실패해(필요 표본 그룹당 약 11,900명, [서버AB_결과.md](서버AB_결과.md) 2-1) 표본 미달 규칙을 넣었다 |
| 빈 슬롯 | 추천이 k개보다 적게 나간 요청 비율이 기준 대비 **1%p 넘게** 늘지 않음 (`recommend_requests.item_ids`) | 후보 부족 · 필터 버그 신호 → 보류 |
| 응답 시간 | 실험 그룹의 요청 처리 시간 **p95 ≤ 200ms** (명세, `recommend_requests.latency_ms`, nearest-rank) | 느린 모델은 정확도가 좋아도 보류. 값이 없는 실험(0008 이전)은 판정 보류(`null`) |

응답 시간은 요청 시작부터 `recommend_requests` 행을 넣기 직전까지(모델 · 재정렬 · 세션 조회 포함, insert · commit 제외)다. 서버가 실험 중에 그대로 기록하므로 별도 부하 측정 없이 실제 트래픽의 p95를 본다. 단, 시뮬레이터처럼 여러 고객을 동시에 보내면 대기 시간이 섞여 혼자 잰 값(warm-up 10회 후 100회)보다 커질 수 있다 — 기준 그룹 p95를 함께 보여 줘서 모델 차이인지 부하 차이인지 구분한다.

## 4. 표본 수 (검정력 분석)

주 지표 기준률 p₁에서 상대 MDE(기본 10%)를 검정력 80% · 양측 α = 0.05로 검출하는 그룹별 고객 수:

n₁ = ( z₀.₉₇₅ · √(p̄q̄ (1 + 1/r)) + z₀.₈ · √(p₁q₁ + p₂q₂ / r) )² / (p₂ − p₁)²,  p₂ = p₁(1 + MDE), r = n₂/n₁ (배정 비율)

API는 필요한 고객 수, 현재 고객 수에서의 검정력, 현재 고객 수로 검출 가능한 최소 차이(MDE)를 함께 준다 (`?mde=0.1&power=0.8`로 바꿀 수 있다).

**예: 실제 카탈로그 파일럿 다시 보기** (인기 34.6% vs UME 36.2%, 그룹당 5,000명, p = 0.086)

| 질문 | 값 |
|---|---|
| 그룹당 5,000명으로 검출 가능한 최소 차이 (검정력 80%) | **+2.7%p** |
| 실제 관측 차이 +1.6%p를 검출할 검정력 | **39%** |
| +1.6%p를 검정력 80%로 검출하려면 | 그룹당 **14,022명** |
| 상대 10%(+3.5%p)를 검출하려면 | 그룹당 3,032명 |

즉 그 파일럿의 "유의하지 않음"은 "차이가 없다"가 아니라 **"이 표본으로는 1.6%p 차이를 가릴 수 없었다"**는 뜻이다. 최종 보고서에서는 이렇게 쓴다.

## 5. 판정 순서

위에서부터 처음 해당하는 것 하나:

1. SRM 실패 → `invalid_srm` (해석 불가)
2. 표본 부족 (현재 고객 < 필요 고객) → `underpowered` (판정 보류, 계속 수집)
3. 가드레일 하나라도 실패 → `guardrail_fail` (채택 보류)
4. 주 지표가 모든 실험 그룹에서 유의하게 높음 (Holm 보정 후) → `treatment_wins`
5. 주 지표가 어느 실험 그룹에서 유의하게 낮음 → `treatment_loses`
6. 그 외 → `no_significant_difference`

- **중간에 여러 번 들여다보고 멈추지 않는다** (peeking). 대시보드는 실시간으로 보여 주지만, 판정은 2번(표본 충분)을 넘긴 시점의 값 하나로 한다. 순차 검정(alpha spending)은 범위 밖.
- 모델 교체(운영 반영)는 여전히 사람이 한다. 이 판정은 근거를 정리할 뿐 자동으로 교체하지 않는다.

## 6. 검증

- `backend/tests/test_ab_analysis.py`
  - 카이제곱 생존함수 · Newcombe CI(Newcombe 1998 표 예제) · Holm/BH · 표본 수(G*Power 값과 비교)
  - delta method가 고객당 노출 1개일 때 이항 분산과 같고, 클릭이 고객별로 몰려 있으면 design effect > 3
  - 판정 흐름: 뚜렷한 우세 · 표본 부족 · SRM · 구매 가드레일 · 빈 슬롯 가드레일 · 3그룹 Holm · 고객 1명(분산 계산 불가 → `null`)
- `backend/tests/test_ab_stats.py`: `/stats` 응답에 `analysis` 포함, 고객 1명 대 1명 예제, `/recommend` 요청으로 빈 슬롯 집계

## 참고

- Deng, Knoblich, Lu (2018). Applying the Delta Method in Metric Analytics.
- Fabijan et al. (2019). Diagnosing Sample Ratio Mismatch in Online Controlled Experiments.
- Newcombe (1998). Interval estimation for the difference between independent proportions.
- Kohavi, Tang, Xu (2020). Trustworthy Online Controlled Experiments — 가드레일 · 주 지표(OEC) · peeking.
