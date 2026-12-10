# 이력 시퀀스 GRU 인코더 — 구현 · 오프라인 비교 (발표 요구 사항)

> 코드: [recsys/gru_session.py](../../recsys/gru_session.py) · [recsys/gru_session_eval.py](../../recsys/gru_session_eval.py) · [recsys/gru_session_shared.py](../../recsys/gru_session_shared.py)
> 결과: [gru_session_eval_amazon_text_e4.json](gru_session_eval_amazon_text_e4.json) · [gru_session_eval_amazon_image_e4.json](gru_session_eval_amazon_image_e4.json) · [gru_session_eval_hm_text_e4.json](gru_session_eval_hm_text_e4.json) · [gru_session_eval_amazon_text_e12.json](gru_session_eval_amazon_text_e12.json) · [gru_session_shared_amazon_text_e6.json](gru_session_shared_amazon_text_e6.json)
> 일자: 2026-12-10 (김형우, PR #127 리뷰 후속 — t 분포 CI 교정)

## 범위 명확화 (PR #127 #5)

이 모델은 **"현재 세션 클릭"** 인코더가 아니라 **"학습 기간 이력 순서"** 를 받는 시퀀스 모델이다 (recsys.ume 의 build_sequences 로 긍정 이벤트를 시간순 배열, 최대 50개). 명세의 "세션 인코더 + 장기 선호 결합" 과는 범위가 다르다. 운영의 세션 신호는 별도 두 경로:

- **UME `session_weight`** ([ume.py:77](../../backend/app/recommenders/ume.py#L77)): 현재 30분 안 세션 클릭 평균 → `(1 − w) · 이력 평균 + w · 세션 클릭 평균`
- **cold_start 세션 소분류** ([#119](https://github.com/3sunghynix/multimodal-recsys/pull/119)): 현재 세션 클릭 → 관심 소분류 인기 상품 앞자리

이 PR 은 그중 "장기 선호 (이력 50개)" 쪽을 평균 → GRU 로 교체했을 때 이득이 있는지만 측정한 것이다.

## 결론 (요약)

CI 는 seed 3 개 (42 · 123 · 777) 로 측정한 paired 차이에 **t 분포** (t_{0.975, df=2} = 4.303) 를 적용한 95% 구간. 1.96 (정규 근사) 아님 — PR #127 리뷰 지적 반영.

| 변형 | Δ AUC ± 95% CI (t) | Δ R@50 ± CI | Δ NDCG@50 ± CI | 유의성 |
|------|---------------------|-------------|----------------|-------|
| amazon/text  (e=4)       | −0.052 ± 0.104 | +0.009 ± 0.019 | +0.002 ± 0.006 | 모두 0 포함 |
| amazon/image (e=4)       | **−0.065 ± 0.064** ★ | −0.001 ± 0.033 | −0.002 ± 0.010 | AUC 만 0 제외 (경계) |
| hm/text      (e=4)       | +0.003 ± 0.065 | −0.008 ± 0.049 | +0.006 ± 0.043 | 모두 0 포함 |
| amazon/text  (e=12)      | −0.036 ± 0.052 | −0.001 ± 0.015 | +0.001 ± 0.008 | 모두 0 포함 |
| amazon/text  (공유 e=6)  | −0.015 ± 0.041 | +0.001 ± 0.019 | +0.002 ± 0.009 | 모두 0 포함 |

**해석 (PR #127 반영)**:
- amazon/image AUC **하나만** CI 가 0 을 아슬아슬하게 제외 (경계). 나머지 네 변형은 모두 0 포함 → **"GRU 이득 없음" 이 아니라 "이 데이터에서는 차이를 확인할 수 없음"**.
- 다만 **Amazon 3 변형 (text e=4 · image e=4 · text e=12) 에서 seed 9 번 모두 GRU AUC 가 평균 baseline 보다 낮았다** (ΔAUC 가 전부 음수). CI 로는 유의하지 않지만 방향성은 일관 (경향).
- recall@50 · NDCG@50 는 모든 변형에서 CI 가 0 포함 → AUC 경향과 함께 봐도 추천 품질이 떨어진다고 단정하기 어려움. 운영은 평균 유지.

### "과적합" 표현 정정

PR #127 리뷰: e=12 에서 GRU 가 나빠지는 걸 "과적합" 으로 쓴 건 **GRU 만 나빠진 게 아님**. 평균 baseline 도 같이 떨어진다:

| 변형 | mean baseline AUC |
|------|-------------------|
| amazon/text e=4 | 0.669 ± 0.011 |
| amazon/text e=12 | **0.652 ± 0.021** (↓) |

→ "두 모델 모두 오래 학습하면 나빠짐" — e=12 는 학습 횟수 자체가 너무 많아 둘 다 손해. GRU 전용 과적합 아님.

## 왜 측정

현재 UME 는 고객 벡터 입력으로 **이력 50개의 평균** 을 쓴다. 평균은 순서 (최근 vs 과거) · 관심 변화를 날린다. GRU 는 시퀀스를 압축해 그 정보를 유지한다는 가설. 발표 요구사항 표의 "세션 인코더 (GRU 또는 Transformer)" 대응.

## 설계

**모델** ([gru_session.py](../../recsys/gru_session.py)):
```
입력 (B, Lmax, d=256) + lengths  ← 시간순 아이템 임베딩
  → Linear d→256 → ReLU
  → GRU(256, 256, num_layers=1)
  → 마지막 hidden state
  → Linear 256→128 → L2
출력 (B, 128)                     ← 상품 타워와 같은 공간
```

**학습 공정성** — recsys.ume.train_tower 와 동일 구조 (in-batch negatives, temperature 0.05, Adam lr 5e-4) 로 user tower 만 평균 → GRU 교체. **데이터 · 상품 타워 · 손실 · 하이퍼파라미터 전부 동일** → 순수 "평균 vs GRU" 비교.

**평가** — valid 분할 (amazon 426 · amazon image 434 · hm 206 명):
- 각 사용자: train 이력 최대 50개 (시간순) → 첫 valid 구매 상품이 정답
- AUC: 정답 vs random 100개 음성 pairwise
- recall@50 · NDCG@50: 전체 카탈로그 상위 50개

**변이성 측정** (PR #127): seed 42 · 123 · 777 **3개** 로 재학습/재평가 → 평균 ± std → paired 차이의 95% CI. seed 수가 작으므로 **t 분포** 적용 (`scipy.stats.t.ppf(0.975, n-1) × std / √n`, n=3 이면 t=4.303). 1.96 (정규 근사) 를 쓰면 CI 가 ½ 수준으로 과소추정 — PR #127 리뷰 지적 반영. 평가 고객 수 200~430 명이라 단일 seed 결과는 noise 가능.

## 실험 결과 (dev_subset)

### 1. 기본 (각자 item tower 학습, e=4)

```bash
py -3.11 -m recsys.gru_session_eval --source {source} --modality {m} --epochs 4 --seeds 42 123 777
```

| source | modality | n_eval | mean AUC | GRU AUC | Δ AUC ± CI (t) |
|--------|----------|--------|----------|---------|-----------------|
| amazon | text   | 426 | 0.669 ± 0.011 | 0.617 ± 0.032 | −0.052 ± 0.104 |
| amazon | image  | 434 | 0.678 ± 0.001 | 0.613 ± 0.025 | **−0.065 ± 0.064** ★ |
| hm     | text   | 206 | 0.608 ± 0.025 | 0.610 ± 0.022 | +0.003 ± 0.065 |

★ = CI 가 0 을 포함하지 않음 (경계 — [−0.129, −0.002]). 나머지는 유의한 차이 없음.

**recall@50**: 세 변형 모두 Δ CI 가 0 포함 (amazon/text +0.009 ± 0.019, amazon/image −0.001 ± 0.033, hm/text −0.008 ± 0.049). AUC 가 떨어진 변형 (amazon/image) 에서도 recall 은 유의하게 안 떨어짐.

**9-seed 경향**: Amazon 변형 (text e=4 + image e=4 + text e=12 를 합쳐 9 run) 에서 ΔAUC 가 **9번 모두 음수**. CI 로는 경계 1개만 유의하지만 방향은 일관.

### 2. 더 긴 학습 (e=12) — 두 모델 모두 나빠짐

```bash
py -3.11 -m recsys.gru_session_eval --source amazon --modality text --epochs 12 --seeds 42 123 777
```

| | mean AUC | GRU AUC | Δ AUC ± CI (t) |
|-|---------|---------|-----------------|
| e=4  | 0.669 ± 0.011 | 0.617 ± 0.032 | −0.052 ± 0.104 |
| e=12 | **0.652 ± 0.021** ↓ | **0.617 ± 0.009** | −0.036 ± 0.052 |

e=4 → e=12: 평균 AUC 0.669 → 0.652, GRU AUC 0.617 → 0.617. **둘 다 떨어지거나 제자리** (PR #127 지적 반영). GRU 전용 과적합이 아니라 "너무 오래 학습하면 둘 다 손해". t 분포 CI 로 다시 계산하면 e=12 ΔAUC 는 0 포함 — e=4 와 함께 "차이 확인 불가" 범주.

### 3. 상품 타워 공유 (user tower 만 교체, e=6)

```bash
py -3.11 -m recsys.gru_session_shared --source amazon --modality text --epochs 6 --seeds 42 123 777
```

평균 baseline 으로 둘 다 학습 → 상품 타워 **고정** → GRU user tower 만 다시 학습. "user tower 를 평균 → GRU 로 바꿨을 때" 순수 이득:

| 지표 | mean user | GRU user | Δ ± 95% CI (t) |
|------|-----------|----------|-----------------|
| AUC  | 0.646 ± 0.007 | 0.632 ± 0.019 | −0.015 ± 0.041 |
| recall@50 | 0.050 ± 0.005 | 0.051 ± 0.011 | +0.001 ± 0.019 |
| NDCG@50 | 0.016 ± 0.001 | 0.018 ± 0.003 | +0.002 ± 0.009 |

모두 CI 가 0 포함 → 유의한 차이 없음. 상품 타워 공유해도 "순수 user tower 교체" 이득 확인 안 됨.

## 왜 차이가 안 보이나 (dev_subset 특성)

1. **짧은 세션 · 짧은 이력**: 사용자당 median 4 events. GRU 는 긴 시퀀스에서 반복 순서 패턴이 있어야 이득. 4 events 는 평균과 큰 차이 없음.
2. **적은 학습 데이터**: 14k 표본 (전체 카탈로그 재학습이면 ~100만). 둘 다 과소적합 가능.
3. **적은 평가 고객**: 206~434 명 · seed 1개면 AUC 표준오차 ±0.02 수준. 측정 noise 가 Δ 와 비슷하거나 더 큼 → **"차이 없음"보다 "확인 불가"** 가 맞음.
4. **PCA 256 임베딩이 이미 강함**: 아이템 임베딩이 콘텐츠 정보를 잘 담아서, 평균만으로도 신호 충분할 수 있음.

## 결정 · 후속

**결정**:
- 서빙 통합 **안 함** (dev_subset 에서 명확한 이득 확인 안 됨, 서빙 복잡도만 ↑)
- 현 운영 유지: 세션 신호는 두 경로로 반영 (범위 명확화 §1)
  - UME `session_weight`: 현재 세션 클릭 평균 혼합
  - cold_start 세션 소분류: 신규 고객 세션 관심 소분류 앞자리

**후속** (여유 시간 · 전체 카탈로그 환경):
- 전체 카탈로그 (10만 상품, 100만 이벤트, 평가 고객 ≥ 10k) 재측정 — 측정 noise ↓ 되면 차이 보일 수 있음
- Transformer (self-attention) 로 교체 비교
- 현재 세션 클릭 (30분 안) 을 입력으로 받는 세션 인코더 — 이 PR 범위 밖

## 발표 리포트 요구사항 표 상태 (PR #127 반영)

> **세션 인코더**: **부분** — 이력 시퀀스 GRU 구현 · dev_subset 오프라인 비교 (평균 대비 차이 확인 안 됨). 운영은 세션 클릭 평균 혼합(UME `session_weight`) + 신규 고객 세션 소분류 반영(cold_start). 전체 카탈로그 재측정은 후속 과제.

## 재현 명령

```bash
# 네 변형 (기본 — 각자 item tower 학습, 3 seed CI)
py -3.11 -m recsys.gru_session_eval --source amazon --modality text  --epochs 4  --seeds 42 123 777
py -3.11 -m recsys.gru_session_eval --source amazon --modality image --epochs 4  --seeds 42 123 777
py -3.11 -m recsys.gru_session_eval --source hm     --modality text  --epochs 4  --seeds 42 123 777
py -3.11 -m recsys.gru_session_eval --source amazon --modality text  --epochs 12 --seeds 42 123 777

# 상품 타워 공유 비교 (e=6)
py -3.11 -m recsys.gru_session_shared --source amazon --modality text --epochs 6 --seeds 42 123 777

# 단위 테스트
py -3.11 -m pytest recsys/tests/test_gru_session.py -v    # 3 passed
```

결과 JSON 은 변형마다 `docs/project/gru_session_{eval,shared}_{source}_{modality}_e{epochs}.json` 로 분리 저장 (덮어쓰기 방지 — PR #127 반영).

의존성: `torch` · `scikit-learn` · `scipy` (t 분포 CI) · `pandas` · `pyarrow` (recsys requirements).
