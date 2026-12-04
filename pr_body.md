## PR #보너스1 2차 리뷰 반영

**1차 리뷰 반영 승인 전 추가 지적 3가지 + 사소한 것 1가지** 모두 수정.

---

### 1. 가격만 있는 질의의 전체 카탈로그 조회 제거 (p95 성능)

**문제** (리뷰 피드백): `"10만원 이하"` 처럼 색 · 카테고리가 없으면 `text_filters` 가 비어 있어도 전체 카탈로그 `title · description · category` 를 가져와 regex 돌림. p95 2초 넘김.

**측정** (리뷰 공유):

| 지표 | 필터 켬 (수정 전) | 필터 끔 |
|------|---------|---------|
| p50 응답 | 1,013ms | 139ms |
| p95 응답 | 2,214ms | 166ms |

**수정** ([search.py](backend/app/routers/search.py#L121-L163)):
```python
has_text = bool(parsed["colors"] or parsed["categories"])
if not has_text:
    # 가격 전용 — id 만 가져오면 됨 (title/description 조회 생략)
    allowed = set(db.scalars(select(Item.id).where(*price_filters)).all())
else:
    # 색/카테고리 있을 때만 Python `\b` 재검증 (ILIKE pre-filter → rows → regex)
    rows = db.execute(select(Item.id, Item.title, Item.description, Item.category)
                      .where(*price_filters, *text_filters)).all()
    allowed = {iid for iid, title, desc, cat in rows if item_matches_filters(parsed, title, desc, cat)}
```

---

### 2. 카테고리를 description 에서 찾지 않음 (품질 + 성능)

**문제** (리뷰 피드백): 카테고리를 description 에서도 찾아서 청바지 15,208개 / 원피스 19,307개 통과. "pair with jeans" · "dress up" 같은 무관 문장이 매칭됨. 가장 느린 질의 (아동 티셔츠 3.1s, 울 스웨터 2.4s) · MRR 떨어진 질의 (청자켓 · 앵클 부츠 · 벨벳 원피스) 모두 연관.

**수정**:
- SQL ([search.py](backend/app/routers/search.py#L142-L148)): 카테고리는 `Item.title.ilike` + `Item.category.ilike` 만. `Item.description` 제외.
- Python 재검증 ([query_parser.py `item_matches_filters`](backend/app/services/query_parser.py#L152-L172)): 카테고리 매칭은 title · category 만. 색은 title + description 유지 (H&M 데이터 패턴).

**검증**:
```python
def test_item_matches_filters_category_ignores_description():
    parsed = parse("청바지")
    # 설명에만 'pair with jeans' 있는 벨트는 통과 안 됨
    assert not item_matches_filters(parsed, "Red belt with buckle", "Pair with jeans and a tee", "Belt")
```

품질 영향 (측정 후 재확인): description 오탐 제거로 청자켓 · 앵클 부츠 · 벨벳 원피스 등의 MRR 회복 예상.

---

### 3. "하이힐" 오탐 방지가 지나쳐 "하이힐" 자체가 안 걸리는 문제

**문제** (리뷰 피드백): `"힐"` 이 1글자 경계 규칙에 걸려 `"하이힐"` 질의에서 아무것도 매칭 안 됨. 1차 리뷰에서 `"진주 귀걸이"` 오탐을 막은 게 과하게 적용됨.

**수정** ([translate_ko.py GLOSSARY](backend/app/services/translate_ko.py#L47-L49)):
```python
"힐": "heels", "하이힐": "heels",      # 1글자 경계 규칙 때문에 "하이힐" 명시 필요
```

- 2글자 이상 키는 substring 매칭이므로 "하이힐" 이 등록되면 `"검정 하이힐"` 질의에서 **"하이힐" → heels** 를 먼저 소비함 (longest-match 우선, 그 뒤 1글자 "힐" 은 지워진 문자열에 없으니 재매칭 시도 없음).

**검증**:
```python
def test_high_heel_compound_matched():
    r = parse("검정 하이힐")
    assert "heels" in r["categories"]
    assert r["colors"] == ["black"]
```

---

### 4. 평가 결과 (리뷰 공유 측정 기반) + 판정 한계 표기

**측정 세팅** (리뷰 공유): 로컬 전체 카탈로그 106,825 상품, 40 KO 질의, 워밍업 10회 후 3번 평균.

| 지표 | 필터 켬 | 필터 끔 | 차이 |
|------|---------|---------|------|
| **MRR@10** | 0.896 | 0.921 | −0.025 |
| **NDCG@10** | 0.937 | 0.934 | +0.003 |
| **P@10** | 0.885 | 0.858 | +0.027 |
| p50 / p95 응답 | 1,013ms / 2,214ms | 139ms / 166ms | (2차 수정 후 재측정 예정) |

**명세 목표 (MRR ≥ 0.55 · NDCG@10 ≥ 0.50)** — 필터 끔 기준으로도 넘고, 켜도 같이 넘음. 보고서 수치는 **필터 끔 기준이 안전** (안정적 기준선).

**판정 방식의 한계 (중요)**: 평가 스크립트의 "정답" 은 _상품 title · description · category 소문자 doc 에 질의 키워드(예: `dress` + `black`) 가 들어있는지_ 로 판정. 필터도 **같은 단어로 상품을 남기므로 filter_on 이 구조적으로 유리**. 따라서 이 비교는:
- ✅ **"필터가 의도대로 동작한다" 는 근거로는 적절** (P@10 +0.027 · 색 질의 "빨간 원피스" 같은 데서 개별 P@10 0.2 → 0.5).
- ❌ **"검색 품질이 X% 올랐다" 로는 과장** (판정 기준이 필터와 상관있어서 편향).

구조적 편향을 제거한 사람 라벨 평가셋이 있으면 더 공정한 측정 가능 (후속 과제).

**질의별 색 정밀도** (리뷰에서 공유): `빨간 원피스 P@10 0.2 → 0.5` (+150%), 색 명시 질의에서 정밀도 상승 효과 확인.

**2차 수정 (위 1~3) 반영 후**: description 오탐 제거 + price-only fast-path 로 p95 크게 떨어질 것 (수치 재측정 예정). MRR 도 청자켓 · 앵클 부츠 · 벨벳 원피스 등에서 회복 예상.

---

### 수정 파일 요약

| 파일 | 변화 | 역할 |
|------|------|------|
| [backend/app/routers/search.py](backend/app/routers/search.py) | +15 −10 | price-only fast-path, 카테고리 ILIKE 에서 description 제거 |
| [backend/app/services/query_parser.py](backend/app/services/query_parser.py) | +3 −3 | item_matches_filters 에서 카테고리 description 체크 제거 |
| [backend/app/services/translate_ko.py](backend/app/services/translate_ko.py) | +1 | 하이힐 → heels |
| [backend/tests/test_query_parser.py](backend/tests/test_query_parser.py) | +23 | 3개 테스트 추가 |

### 테스트 결과

- `backend/tests/test_query_parser.py` — **60 passed** (+3 new)
- `backend/tests/test_api_spec.py` — **11 passed**
- 검색 regression 전체 — **71/71 passed**

### 체크리스트 (1차 + 2차)

1차 리뷰:
- [x] 1글자 키 경계 체크 (진·탑·티·힐 오탐 방지)
- [x] CATEGORY_SYNONYMS (knit sweater → jumper/pullover 등)
- [x] 색: title + description 양쪽 매칭
- [x] 단어 경계 재검증 (`\b` 정규식, lru_cache)
- [x] Graceful fallback (<k 결과 → 색/카테고리 완화, 가격 유지)
- [x] UI relax 안내 (warning 스타일)
- [x] "A~B만원" 범위 패턴 (docstring 과 일치)
- [x] `disable_parse` Form — A/B 평가 토글
- [x] 평가 스크립트 (`eval_search_filter.py`)

2차 리뷰:
- [x] 가격 전용 질의 fast-path (p95 완화)
- [x] 카테고리는 title · category 만 (description 제외)
- [x] 하이힐 GLOSSARY 명시
- [x] 평가 결과 + 판정 방식 한계 PR body 명시

### 하위호환

- `parsed_query.relaxed`, `disable_parse` 모두 optional — 기존 클라이언트는 무시 가능
- `get_category_terms` · `item_matches_filters` · `term_matches` 외부 공개
