# GRU 세션 인코더 — 구현 · 오프라인 비교 (발표 요구 사항)

> 코드: [recsys/gru_session.py](../../recsys/gru_session.py) · [recsys/gru_session_eval.py](../../recsys/gru_session_eval.py) · [recsys/gru_session_shared.py](../../recsys/gru_session_shared.py)
> 결과: [gru_session_eval.json](gru_session_eval.json) · [gru_session_eval_e12.json](gru_session_eval_e12.json) · [gru_session_shared.json](gru_session_shared.json)
> 일자: 2026-12-09 (김형우)

## 결론 (요약)

| 지표 | 평균 baseline | GRU | 결정 |
|------|--------------|-----|------|
| AUC | 0.633 ~ 0.678 | 0.608 ~ 0.641 | **평균 유지** |
| recall@50 | 0.031 ~ 0.155 | 0.024 ~ 0.126 | 혼재 |
| NDCG@50 | 0.009 ~ 0.055 | 0.007 ~ 0.046 | 혼재 |

**dev_subset (2k 상품 샘플, 사용자당 median 4 events) 에서 GRU 가 평균 baseline 대비 일관된 이득 없음.** 서빙 통합 안 함, 평균 방식 (UME `session_weight` 혼합 + cold_start 소분류) 유지.

## 왜 GRU 를 시도했나

현재 UME ([recsys/ume.py:77](../../recsys/ume.py#L77)) 는 고객 벡터 입력으로 이력 **평균** 을 쓴다:
```python
user_vec = (1 − w) · mean(history) + w · mean(session_clicks)
```
평균은 순서 정보 (최근 vs 과거) · 관심 변화를 날린다. GRU 는 시퀀스를 압축해 그 정보를 유지한다는 가설.

발표 요구 사항 표의 "세션 인코더 (GRU 또는 Transformer)" 대응.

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

**학습** — recsys.ume.train_tower 와 동일한 구조 (in-batch negatives, temperature 0.05, Adam lr 5e-4) 로 user 쪽만 평균 → GRU 교체. **데이터 · 상품 타워 · 손실 모두 동일** → 순수 "평균 vs GRU" 비교.

**평가** — valid 분할의 각 사용자:
- 입력: train 이력 최대 50개 (시간순)
- 정답: 첫 valid 구매 상품
- AUC: 정답 vs random 100개 음성 pairwise
- recall@50 · NDCG@50: 전체 카탈로그 상위 50개

## 실험 결과 (dev_subset)

### 1. 기본 설정 (각자 item tower 학습)

```bash
py -3.11 -m recsys.gru_session_eval --source {source} --modality {m} --epochs 4
```

| source | modality | n_eval | mean AUC | GRU AUC | Δ AUC | mean R@50 | GRU R@50 | Δ R@50 |
|--------|----------|--------|----------|---------|-------|-----------|----------|--------|
| amazon | text   | 426 | 0.6583 | 0.6523 | **−0.006** | 0.0610 | 0.0610 | 0.000 |
| amazon | image  | 434 | 0.6779 | 0.6398 | **−0.038** | 0.0346 | 0.0438 | +0.009 |
| hm     | text   | 206 | 0.5831 | 0.5913 | +0.008 | 0.1553 | 0.1262 | **−0.029** |

AUC 는 대체로 평균이 ≥ GRU. recall@50 · NDCG@50 은 혼재.

### 2. 더 긴 학습 (12 epochs)

```bash
py -3.11 -m recsys.gru_session_eval --source amazon --modality text --epochs 12
```
- GRU loss: 6.93 → 5.88 (학습 데이터에는 fit)
- GRU AUC: 0.6084 (평균 0.6332, Δ **−0.025**)
- **과적합** — 14k 학습 표본에서 GRU 파라미터 (약 400k) 가 평균 (약 160k) 대비 많음

### 3. 상품 타워 공유 (user tower 만 교체)

```bash
py -3.11 -m recsys.gru_session_shared --source amazon --modality text --epochs 6
```
평균 baseline 으로 둘 다 학습 → 상품 타워 **고정** → GRU user tower 만 다시 학습. "user tower 를 평균 → GRU 로 바꿨을 때" 순수 이득.

| 지표 | mean user | GRU user | Δ |
|------|-----------|----------|---|
| AUC  | 0.6409 | 0.6111 | **−0.030** |
| recall@50 | 0.0540 | 0.0516 | −0.002 |
| NDCG@50 | 0.0158 | 0.0206 | **+0.005** |

여전히 AUC 에서 GRU 가 평균 밑. NDCG 약간 ↑ 지만 데이터 분산 수준.

## 왜 GRU 가 평균을 못 이기는가 (dev_subset 특성)

1. **짧은 세션**: 사용자당 median 4 events. GRU 는 긴 시퀀스에서 순서 패턴이 반복돼야 이득. 4 events 는 평균과 큰 차이 없음.
2. **적은 학습 데이터**: 14k 표본 (전체 카탈로그 재학습이면 ~100만). GRU 는 파라미터 많아 작은 데이터에서 과적합.
3. **PCA 256 임베딩이 이미 강함**: 아이템 임베딩이 콘텐츠 정보를 잘 담아서, 그 평균만 해도 사용자 취향 신호가 충분.
4. **운영 환경 특성과 일치**: 패션 쇼핑은 세션당 몇 번 클릭이 흔함 — "순서" 보다 "관심 상품 종류" 가 더 중요.

이 결과는 운영 설계에 부합: 평균 혼합 (UME `session_weight`) + 신규 고객 소분류 반영 (cold_start) 조합이 합리적.

## 결정 · 후속

**결정**:
- 서빙 통합 **안 함** (dev_subset 에서 명확한 이득 없음, 서빙 복잡도만 ↑)
- 현 운영 유지: 세션 신호는 **두 경로** 로 반영
  - UME: `(1−w) · 이력 평균 + w · 세션 클릭 평균` ([ume.py:77](../../backend/app/recommenders/ume.py#L77))
  - cold_start: 세션 클릭 소분류 인기 상품 앞자리 ([#119](https://github.com/3sunghynix/multimodal-recsys/pull/119))

**후속** (여유 시간 · 전체 카탈로그 환경에서):
- 전체 카탈로그 (10만 상품, 100만 이벤트) 로 재측정 — GRU 가 더 긴 세션 · 더 많은 데이터에서 이길 가능성
- Transformer (self-attention) 로 교체 비교
- Session-aware re-ranking (상위 K 안에서 세션 소분류 상품 가중)

## 발표 리포트 용 문구 제안

> **세션 인코더 (GRU)**: 구현 · dev_subset 오프라인 비교 완료. 짧은 세션 (median 4 events) · 작은 샘플 특성에서 GRU 가 평균 baseline 대비 일관된 이득을 보이지 않음 (AUC −0.03 ~ +0.01 범위). 운영은 평균 혼합 (UME `session_weight`) + 신규 고객 소분류 반영 (cold_start) 유지. 전체 카탈로그 재측정은 후속 과제.

## 재현 명령

```bash
# 네 가지 변형
py -3.11 -m recsys.gru_session_eval --source amazon --modality text --epochs 4
py -3.11 -m recsys.gru_session_eval --source amazon --modality image --epochs 4
py -3.11 -m recsys.gru_session_eval --source hm --modality text --epochs 4

# 상품 타워 공유 비교
py -3.11 -m recsys.gru_session_shared --source amazon --modality text --epochs 6

# 결과 JSON: docs/project/gru_session_eval{,_e12,_shared}.json
```

의존성: `torch` · `scikit-learn` · `pandas` · `pyarrow` (recsys requirements).
