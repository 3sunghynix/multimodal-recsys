## 작업 내용

**발표 요구사항 "세션 인코더 (GRU 또는 Transformer)"** 대응. 광석님 분류상 **"부분"** — 이력 시퀀스 GRU 구현 + dev_subset 오프라인 비교 (seed 3개 ± 95% CI, t 분포), 서빙 미통합. 유환님 PR #127 리뷰 (1·2·3·4·5 + CI t 분포 교정) 전부 반영한 상태.

> **5 변형 t 분포 95% CI 재계산: amazon/image AUC 1 개만 0 제외 (경계), 나머지 Δ 는 모두 0 포함 → "차이를 확인할 수 없음".** 다만 Amazon 3 변형 (text e=4 · image e=4 · text e=12) 에서는 seed 9 번 모두 GRU AUC 가 평균 baseline 보다 낮았다 (경향). 운영은 세션 클릭 평균 혼합(UME) + 신규 고객 소분류(cold_start) 유지.

## 범위 명확화 (PR #127 #5)

이 모델은 **"현재 세션 클릭"** 인코더가 아니라 **"학습 기간 이력 순서"** 를 받는 시퀀스 모델입니다. 명세의 "세션 인코더 + 장기 선호 결합" 과는 범위가 다릅니다. 운영의 세션 신호는 별도 두 경로:

- **UME `session_weight`** ([ume.py:77](backend/app/recommenders/ume.py#L77)): 현재 30분 안 세션 클릭 평균 혼합
- **cold_start 세션 소분류** ([#119](https://github.com/3sunghynix/multimodal-recsys/pull/119)): 신규 고객 현재 세션 관심 소분류 앞자리

이 PR 은 그중 "장기 선호 (이력 50개)" 쪽을 평균 → GRU 로 교체했을 때 이득 있는지 측정.

## 측정 결과 (dev_subset, seed 3개 · t 분포 95% CI)

```bash
--seeds 42 123 777  # PR #127 #1 — AUC 표준오차 ±0.02라 seed 1개로는 noise 가능
# PR #127 CI 교정 — seed 3개면 1.96 이 아니라 t_{0.975, df=2} = 4.303 사용
```

| 변형 | n_eval | Δ AUC ± 95% CI (t) | Δ R@50 ± CI | Δ NDCG@50 ± CI | 유의성 |
|------|-------|---------------------|-------------|----------------|-------|
| amazon/text  (e=4)       | 426 | −0.052 ± 0.104 | +0.009 ± 0.019 | +0.002 ± 0.006 | 모두 0 포함 |
| amazon/image (e=4)       | 434 | **−0.065 ± 0.064** ★ | −0.001 ± 0.033 | −0.002 ± 0.010 | AUC 만 0 제외 (경계) |
| hm/text      (e=4)       | 206 | +0.003 ± 0.065 | −0.008 ± 0.049 | +0.006 ± 0.043 | 모두 0 포함 |
| amazon/text  (e=12)      | 426 | −0.036 ± 0.052 | −0.001 ± 0.015 | +0.001 ± 0.008 | 모두 0 포함 |
| amazon/text  (공유 e=6)  | 426 | −0.015 ± 0.041 | +0.001 ± 0.019 | +0.002 ± 0.009 | 모두 0 포함 |

★ = CI 가 0 포함 안 함. **amazon/image AUC 하나만 경계**, 나머지 네 변형은 모두 0 포함 → "이 데이터에서는 차이를 확인할 수 없음". 다만 **Amazon 3 변형 (text e=4 · image e=4 · text e=12) 에서 seed 9 번 모두 GRU AUC 가 평균보다 낮았다 (경향)** — CI 로는 유의하지 않지만 방향성은 일관.

## e=12 는 "두 모델 모두 나빠짐" (PR #127 #2)

| 변형 | mean AUC | GRU AUC |
|------|----------|---------|
| amazon/text e=4  | 0.669 ± 0.011 | 0.617 ± 0.032 |
| amazon/text e=12 | **0.652 ± 0.021** ↓ | **0.617 ± 0.009** |

평균 baseline 도 같이 떨어짐 → "GRU 과적합" 이 아니라 **"너무 오래 학습하면 둘 다 손해"**. 문서 · 코멘트 전부 정정.

## 구현

| 파일 | 역할 |
|------|------|
| [recsys/gru_session.py](recsys/gru_session.py) | GRU 모듈 (d → Linear → GRU → Linear → L2), 학습 (in-batch negatives · temperature 0.05), 평가 (AUC · recall@50 · NDCG@50) |
| [recsys/gru_session_eval.py](recsys/gru_session_eval.py) | GRU vs 평균 baseline 공정 비교 CLI, --seeds 로 변이성 보고 |
| [recsys/gru_session_shared.py](recsys/gru_session_shared.py) | 변형: 상품 타워 공유 (user tower 만 순수 교체) |
| [recsys/tests/test_gru_session.py](recsys/tests/test_gru_session.py) | 3 unit tests (전부 통과) |

**학습 공정성** — recsys.ume.train_tower 와 완전 동일한 구조 (in-batch negatives · temperature 0.05 · Adam lr 5e-4) 로 user tower 만 평균 → GRU 교체. **데이터 · 상품 타워 · 손실 · 하이퍼파라미터 전부 동일** → 순수 "평균 vs GRU" 비교.

## JSON 결과 (PR #127 #3 — 변형마다 분리)

이전 PR 에서는 `--out` 기본값이 고정이라 마지막 실행이 덮어썼습니다. 지금은 변형마다 별도 파일:

- [gru_session_eval_amazon_text_e4.json](docs/project/gru_session_eval_amazon_text_e4.json)
- [gru_session_eval_amazon_image_e4.json](docs/project/gru_session_eval_amazon_image_e4.json)
- [gru_session_eval_hm_text_e4.json](docs/project/gru_session_eval_hm_text_e4.json)
- [gru_session_eval_amazon_text_e12.json](docs/project/gru_session_eval_amazon_text_e12.json)
- [gru_session_shared_amazon_text_e6.json](docs/project/gru_session_shared_amazon_text_e6.json)

각 파일에 3 seed 별 결과 + runs 리스트 포함.

## 왜 차이가 안 보이나 (PR #127 반영)

1. **평가 고객 적음**: 206~434 명. AUC 표준오차 대략 ±0.02 → 측정 noise 가 Δ 와 비슷
2. **짧은 세션**: 사용자당 median 4 events. GRU 가 빛나려면 긴 시퀀스 필요
3. **적은 학습 데이터**: 14k 표본. 둘 다 과소적합 가능
4. **PCA 256 임베딩이 이미 강함**: 평균만으로도 신호 충분

→ **"GRU 이득 없음" 이 아니라 "이 데이터에서는 차이를 확인할 수 없음"** (PR #127 #1 톤 교정).

## 결정 · 후속

**결정**:
- 서빙 통합 **안 함** (dev_subset 에서 명확한 이득 확인 안 됨)
- 현 운영 유지: UME `session_weight` + cold_start 세션 소분류 (범위 명확화 §1)
- 코드는 재측정용으로 남김

**후속**:
- 전체 카탈로그 (10만 상품, 100만 이벤트, 평가 고객 ≥ 10k) 재측정 — noise ↓ 되면 차이 보일 수 있음
- Transformer (self-attention) 교체 비교
- 현재 세션 클릭 (30분 안) 을 입력으로 받는 세션 인코더 — 이 PR 범위 밖

## 발표 리포트 요구사항 표 상태

> **세션 인코더**: **부분** — 이력 시퀀스 GRU 구현 · dev_subset 오프라인 비교 (평균 대비 차이 확인 안 됨). 운영은 세션 클릭 평균 혼합(UME `session_weight`) + 신규 고객 세션 소분류 반영(cold_start). 전체 카탈로그 재측정은 후속 과제.

## 변경 파일 요약

| 파일 | 변화 | 역할 |
|------|------|------|
| [recsys/gru_session.py](recsys/gru_session.py) | 신규 180 LoC | GRU 모듈 · 학습 · 평가 |
| [recsys/gru_session_eval.py](recsys/gru_session_eval.py) | 신규 170 LoC | 공정 비교 CLI (seed 여러 개, 95% CI) |
| [recsys/gru_session_shared.py](recsys/gru_session_shared.py) | 신규 130 LoC | 상품 타워 공유 변형 (seed 여러 개) |
| [recsys/tests/test_gru_session.py](recsys/tests/test_gru_session.py) | 신규 3 tests | forward · L2 · 손실 감소 · padding |
| [docs/project/GRU_세션인코더.md](docs/project/GRU_세션인코더.md) | 신규 | 범위 명확화 + 결과 + 원인 + 결정 종합 |
| docs/project/gru_session_*.json | 신규 5개 | 변형마다 별도 결과 (덮어쓰기 방지) |

## 테스트

```
recsys/tests/test_gru_session.py  3 passed
  ├─ test_gru_forward_matches_output_shape_and_is_l2_normalized
  ├─ test_gru_training_reduces_loss_on_synthetic_data
  └─ test_pad_histories_respects_max_hist_and_lengths
```

전체 regression 영향 없음 — `recsys/` 모듈만 추가, 백엔드 서빙 · 다른 테스트 미변경.

## PR #127 리뷰 반영 매트릭스

| # | 지적 | 수정 |
|---|------|------|
| 1 | 평가 고객 206~434 · seed 1개 → "차이 없음" 단정 못함 | seed 3개 재측정, paired Δ ± 95% CI 보고 |
| 2 | e=12 "과적합" 은 평균도 같이 떨어짐 | 문서/커밋에서 "두 모델 모두 오래 학습하면 나빠짐" 으로 교정 |
| 3 | gru_session_eval.json 덮어쓰기 · 5개 결과가 1개만 남음 | 변형마다 별도 파일 (source/modality/epochs 로 자동 명명) |
| 4 | amazon/image "GRU R@50 +0.044" 는 값 자체 (차이 +0.009), hm/text recall 하락 결론에 없음 | 결과 표를 Δ ± CI 형식으로 재작성, recall/NDCG 유의성 모두 포함 |
| 5 | 범위가 "현재 세션 클릭" 아니라 "이력 시퀀스" | 문서 §범위 명확화 신설, 발표 문구 "이력 시퀀스 GRU" 로 교체 |
| 후속 | seed 3개 CI 는 1.96 이 아니라 t_{0.975, df=2} = 4.303 | 코드 (eval · shared) 를 `scipy.stats.t.ppf(0.975, n-1)` 로 교정, 문서 표도 t 분포 값으로 재계산. amazon/image AUC 만 경계. 9/9 Amazon seed 는 GRU AUC 낮음 (경향) 한 줄 추가. |

## 변경 유형

- [x] feat — 이력 시퀀스 GRU 인코더 구현
- [x] test — +3
- [x] docs — GRU_세션인코더.md + 결과 JSON 5개

## 영향 범위

- [ ] 검색 · 실시간 추천 — 서빙 코드 변경 없음
- [x] 오프라인 평가 — 새 비교 스크립트 추가 (recsys/)
- [ ] 실험 · 운영 · 프론트엔드

## 하위호환

- 서빙 코드 변경 없음 → 운영 영향 0
- `recsys/` 모듈만 추가 → import 하지 않으면 영향 0
- 의존성 (torch · scikit-learn) 은 이미 `recsys/requirements.txt` 에 포함

## 재현 명령

```bash
# 네 변형 (seed 3개로 각자 ± 95% CI, t 분포)
py -3.11 -m recsys.gru_session_eval --source amazon --modality text  --epochs 4  --seeds 42 123 777
py -3.11 -m recsys.gru_session_eval --source amazon --modality image --epochs 4  --seeds 42 123 777
py -3.11 -m recsys.gru_session_eval --source hm     --modality text  --epochs 4  --seeds 42 123 777
py -3.11 -m recsys.gru_session_eval --source amazon --modality text  --epochs 12 --seeds 42 123 777

# 상품 타워 공유 비교
py -3.11 -m recsys.gru_session_shared --source amazon --modality text --epochs 6 --seeds 42 123 777

# 단위 테스트
py -3.11 -m pytest recsys/tests/test_gru_session.py -v    # 3 passed
```

결과 JSON 은 변형마다 `docs/project/gru_session_{eval,shared}_{source}_{modality}_e{epochs}.json` 로 자동 저장.
