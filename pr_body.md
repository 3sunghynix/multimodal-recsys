## PR #보너스4 리뷰 반영 — Thompson Sampling prior · 문서 · 비교 범위

리뷰 두 코멘트 모두 반영. 기본 prior 를 운영 CTR 규모에 맞추고, 검증 안 된 수치 · 잘못된 설정 경로 삭제, MAB_탐색.md 갱신.

---

### 1. 기본 prior Beta(1, 1) → Beta(1, 19) (운영 CTR 규모와 일치)

**문제** (리뷰 피드백): Beta(1, 1) 은 "미노출 상품의 CTR 평균이 50%" 라는 균등 prior. 실제 운영 CTR 은 5% 안팎이라, 노출 200 · 클릭 10 (CTR 5%) 상품과 미노출 상품을 붙이면:
- Beta(1, 1): 미노출이 **94.5%** 확률로 이김 → 탐색이 사실상 "미노출 중 랜덤"
- Beta(1, 19): 미노출이 **36%** 확률로 이김 → 탐색 · 활용이 실제로 갈림

UCB1 원형 c=1 대신 c=0.3 쓴 것과 같은 조정.

**수정** ([explore.py:37-41](backend/app/services/explore.py#L37-L41)):
```python
DEFAULT = {
    "algorithm": "ucb",
    "c": 0.3,
    "epsilon": 0.1,
    "ts_alpha": 1.0,           # Thompson Sampling Beta(α, β) prior α (success).
    "ts_beta": 19.0,           # TS prior β (failure). Beta(1,19) 평균 5% — 운영 CTR 규모에 맞춤.
                               # Beta(1,1) 균등 prior 는 미노출 상품을 50% 로 봐서 탐색이 "미노출 중 랜덤"
                               # 이 됨 (노출 200 · 클릭 10 상품을 미노출 상품이 95% 확률로 이김). Beta(1,19)
                               # 는 같은 비교에서 64% 로 떨어져 탐색 · 활용이 실제로 나뉨.
    ...
}
```

**검증** (`test_choose_thompson_default_prior_matches_ctr_scale`):
```python
stats = {1: (200, 10), 2: (0, 0)}                                   # 1: CTR 5%, 2: 미노출
# Beta(1,1): 노출 팔 승 <20/200 → 미노출 지배. Beta(1,19): 노출 팔 승 >100/200 → 반반에 가까움.
```

---

### 2. 보너스 과제 "비교" 범위 명시

**문제** (리뷰 피드백): docstring 이 `MAB_탐색.md "알고리즘 비교"` 를 가리키는데 그 절이 없음. 과제 요구는 "비교". MAB 담당이 비교 시뮬레이션을 후속 PR 로 올릴 예정.

**수정**:
- `explore.py` docstring: `"Regret 비교: docs/project/MAB_탐색.md '알고리즘 비교'"` → `"알고리즘 비교 (regret · 누적 CTR) 는 후속 PR 에서 추가."`
- `MAB_탐색.md` 알고리즘 표 (46행) 에 `thompson` 추가 + `ts_alpha`/`ts_beta` 기본값과 prior 선택 이유.
- `MAB_탐색.md` 한계 (132행) 의 "Thompson Sampling 은 보너스 과제로 남겨 둔다" → "`algorithm: 'thompson'` 으로 켤 수 있다. 기본 prior Beta(1, 19). Regret · 누적 CTR · 최적 팔 선택 비율 비교는 후속 PR."
- `MAB_탐색.md` §10 "알고리즘 비교" 절 추가 (플레이스홀더) — 후속 PR 재사용 명령 (`--explore-config '{"algorithm":"thompson"}'`) 포함.

**검증 안 된 수치 삭제** (explore.py 주석):
- 삭제: "결정론이 약해 (랜덤 샘플) 수렴이 더 매끄럽다"
- 삭제: "regret 15~20% 낮음" (Chapelle & Li 인용 — 정확한 출처 · 측정 전)
- 유지: 사실만 — "noise-aware · seed 고정 시 재현 · prior 가 0에 가까우면 자동 튜닝"

---

### 3. PR body — 설정 경로 수정 · 검증 안 된 수치 제거

**설정 경로** (리뷰 피드백: 기존 본문이 "`config.py` 의 explore 섹션" 으로 잘못 적음):

Thompson Sampling 은 `config.py` 가 아니라 **`model_versions.params["explore"]`** 로 켠다 ([`MAB_탐색.md §2`](docs/project/MAB_탐색.md#2-켜는-법) 와 동일):
```json
{"explore": {"algorithm": "thompson"}}
{"explore": {"algorithm": "thompson", "ts_alpha": 1.0, "ts_beta": 19.0, "slots": 2}}
```

**프론트엔드 영향**: 없음. `is_exploration=True`, `reason="mab_exploration"`, `score_kind="rank"` 그대로.

### 4. 비교 (후속 PR)

보너스 요구 "비교" 범위 — 기존 파일럿 재사용:
```bash
docker compose run --rm --no-deps -v "$PWD/simulator:/app/simulator" -v "$PWD/recsys:/app/recsys:ro" \
  api python -m simulator.catalog_pilot \
    --customers 10000 --seed 42 --arms ABC --batches 10 --new-items 200 \
    --out /app/simulator/runs/catalog_pilot_thompson \
    --explore-config '{"algorithm":"thompson"}'
```

[`MAB_탐색.md §6`](docs/project/MAB_탐색.md#6-10000명-결과-2026-11-12-catalog_pilot_abc_10k) 의 UCB 결과 (C_vs_B −2.2%p · 신규 199/200 노출 · 추천 다양성 2배) 와 바로 비교. §10 에 결과 표 추가 — **MAB 담당이 이어서 작업**.

리뷰어가 지적한 추가 비교 포인트:
- Beta(1, 1) 균등 prior 와 Beta(1, 19) 기본 prior 둘 다 측정해 영향 확인 (내 가정 근거 강화)
- 샘플이 연속값이라 동점은 거의 안 나옴 → new_ids 우선 tie-break 는 있어도 없어도 같음 (TS 에서는 의미 약함 — 그러나 UCB/ε-greedy 와 코드 통일 목적으로는 유지)
- 신규 노출은 슬롯 분리 (new_slots=1) 가 보장 — TS 알고리즘 레벨에서 재보장 불필요

---

### 수정 파일 요약

| 파일 | 변화 | 역할 |
|------|------|------|
| [backend/app/services/explore.py](backend/app/services/explore.py) | +9 −6 | prior 기본값 변경, docstring 정리 |
| [backend/tests/test_explore.py](backend/tests/test_explore.py) | +17 −9 | prior 기본값 테스트, 균등/5% prior 비교 |
| [docs/project/MAB_탐색.md](docs/project/MAB_탐색.md) | +7 −2 | 알고리즘 표, 한계 절, §10 비교 플레이스홀더 |

### 테스트

- `backend/tests/test_explore.py` — **24 passed**
  - `test_choose_thompson_default_prior_matches_ctr_scale` 신규: Beta(1,1) vs Beta(1,19) 미노출 팔 승률 차이 확인
  - 기존 `test_choose_thompson_still_explores_unseen_arms_via_prior` 는 `ts_alpha=1, ts_beta=1` 명시 override — "탐색 가능성" 자체를 보이기 위한 세팅
- 기존 UCB · ε-greedy 테스트 변화 없음

### 체크리스트

리뷰 반영:
- [x] 기본 prior Beta(1,1) → Beta(1,19) (운영 CTR 규모와 일치)
- [x] docstring "알고리즘 비교" 참조 → "후속 PR" 로 변경
- [x] MAB_탐색.md 알고리즘 표 + 한계 절 + §10 비교 플레이스홀더
- [x] 검증 안 된 수치 삭제 ("수렴 매끄럽다", "regret 15~20% 낮음")
- [x] 설정 경로 정정 (`config.py` → `model_versions.params["explore"]`)

### 하위호환

- `DEFAULT["algorithm"]` 기본값 `"ucb"` 유지. Thompson 켜려면 명시적으로 `{"algorithm": "thompson"}` 필요
- `ts_alpha` / `ts_beta` 기본값 변경은 Thompson 분기 안에서만 영향 (다른 알고리즘은 무시)
- `choose()` return type · signature 동일

### 후속 (별도 PR)

- **MAB 담당 광석**: §10 결과 표 (Thompson vs UCB vs ε-greedy 10,000명 파일럿) 추가
- **선택**: contextual bandit (LinTS) 로 확장 — 범위 넓어서 과제 넘어감
