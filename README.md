# MSRS — 멀티모달 패션 검색 · 추천 서비스

3성하이닉스 캡스톤. 상품의 **이미지와 텍스트를 함께** 써서 여러 브랜드(Amazon 의류 · 신발 · 주얼리 + H&M, 상품 106,825개)의 패션 상품을 검색하고 개인화 추천한다. 페르소나 시뮬레이터로 A/B 테스트하고, 쌓인 로그로 재학습한다.

- 논문: [docs/논문_최종본.pdf](docs/논문_최종본.pdf) · 가설 대응표: [docs/가설대응표.md](docs/가설대응표.md)
- 진행 상황 · 남은 일: [docs/project/다음작업.md](docs/project/다음작업.md)
- 명세 요구사항별 충족 · 대체 · 설명과 근거: [docs/project/명세충족표.md](docs/project/명세충족표.md)

## 주요 결과 (2026-12-09)

| 영역 | 결과 | 문서 |
|---|---|---|
| 검색 | 명세 평가 MRR@10 **0.958** · NDCG@10 **0.912** (목표 0.55 · 0.50 충족. 키워드 정답 판정이라 BM25가 NDCG는 더 높음), 질의 이해(색 · 종류 · 가격) 필터 포함 응답 p95 **167ms** (명세 조건 단건 100회, 상품 10만 개, 목표 ≤ 200ms, #115) | [검색.md](docs/project/검색.md) 5 · 7절 |
| 추천 명세 지표 (시간 기준 8 / 1 / 1, seed 42) | H&M HitRate@50 **0.274** · NDCG@50 **0.084** · Coverage@50 **0.712** · Recall@300 **0.317** — 목표 4개 모두 충족 (인기 대비 HitRate +64%, Two-Tower 단독 대비 +41%). Amazon 0.067 · 0.015 · **0.325** · 0.109 — Coverage만 충족 (상품당 구매가 적은 희소 데이터, 인기 대비 HitRate ×2.3). 타워는 분할의 학습 기간으로 다시 학습해 시험 기간 누수 없음 | [명세지표.md](docs/project/명세지표.md) |
| 추천 (오프라인) | 서비스 모델(UME + 인기 + 브랜드)이 인기 추천 대비 H&M MAP@12 **2.7배**, Amazon Recall@12 +46% · 브랜드 일치도 0.2% → 10.7% | [오프라인결과.md](docs/project/오프라인결과.md) |
| 추천 (서비스 로그 재평가) | 인기 가중치 γ 2 → 1, Amazon 산 상품 제외(MAP +22 ~ 24%), H&M 최근성 λ = 0.9(MAP +7% · +4%). 같은 조건 비교에서 UME가 ItemKNN보다 네 칸 모두 정확 | [추천모델설계.md](docs/project/추천모델설계.md) |
| 학습형 랭커 (H&M) | 규칙 상위 300개를 GBDT로 재정렬: MAP@12 **+36% · +18%** (두 분할 유의). `v1-g1-rk`로 등록했지만 **운영은 랭커 없는 규칙 `v1-g1`** — 서빙 지연이 늘고(p95 92 → 130ms) 온라인 효과 근거가 없어서 (#118) | [추천모델설계.md](docs/project/추천모델설계.md) "학습형 랭커" |
| DeepFM 랭커 (H&M) | PyTorch 직접 구현, 같은 특성 · 후보: MAP@12 **+40% · +19%** (GBDT와 같은 수준), 검증 AUC **0.768** (GBDT 0.769, 목표 ≥ 0.70) | [추천모델설계.md](docs/project/추천모델설계.md) "DeepFM 랭커" |
| FAISS 색인 | 데이터셋별 HNSW · IVF-PQ. 정확 방식 대비 검색 일치율@10 **0.996**(HNSW), Stage-1 300개 재현율 **0.99**(IVF-PQ), p95 6ms 이하 | [검색.md](docs/project/검색.md) "FAISS 색인" |
| Stage-1 FAISS 서빙 | 추천 후보 400개를 상품 타워 벡터 IVF-PQ 색인에서 추출 (정확 방식과 같은 규칙 · 테스트로 확인). 추천 API p50 **43 ~ 55ms**, 후보 단계 12 ~ 17ms | [추천모델설계.md](docs/project/추천모델설계.md) "Stage-1 FAISS 후보 서빙" |
| ONNX (보너스 3) | DeepFM ONNX 변환: 출력 차이 6e-8, 후보 300개 추론 PyTorch 0.38ms · ONNX 0.44ms (작은 모델이라 이점 없음 → 서빙은 PyTorch) | [추천모델설계.md](docs/project/추천모델설계.md) "ONNX 변환" |
| 신규 고객 | 이력 5건 미만 → 인기 + 트렌딩(데이터셋별 마지막 날 기준 증가량), 세션 클릭이 있으면 그 소분류 인기 상품을 앞 절반에. 응답 약 **70ms** (집계 캐시 전 1.3초, #110 · #119 · #124) | [신규사용자규칙.md](docs/project/신규사용자규칙.md) |
| 추천 (서빙) | 세션 반영 · 소분류 다양성 재정렬(추천 상품 종류 +19%) · MAB 탐색 슬롯 · 색상 변형 묶기, 응답 p95 **46 ~ 59ms** (랭커 버전 H&M p95 111ms) | [추천모델설계.md](docs/project/추천모델설계.md), [MAB_탐색.md](docs/project/MAB_탐색.md) |
| 시뮬레이터 (페르소나 7종) | 실제 API로 행동 로그 **1,128,675건** (고객 10,000명 × 10세션, view · click · cart · purchase, 오류 0, seed 42). 페르소나별 CTR 1.7%(실용주의자) ~ 14.6%(충동구매). 공통 난수(고객 · 세션 · 순위 · 행동별 고정)로 두 모델이 같은 고객 행동에서 비교되고, 병렬 실행도 순차와 결과가 같다. `docker compose up`의 실시간 시뮬레이터가 search 이벤트까지 계속 만든다 (#111 · #117) | [시뮬레이터_100만로그.md](docs/project/시뮬레이터_100만로그.md), [시뮬레이터 README](simulator/README.md) |
| A/B (실제 API, 페르소나 고객 6,000명 × 5세션) | 클릭 고객 비율 UME **+2.4%p** (p = 0.023) 유의, 그러나 구매 고객 −2.7%p로 구매 비열등 가드레일 실패 → 판정 `guardrail_fail`. 페르소나별로 브랜드충성 +15.1%p · 실용주의자 +10.4%p, 트렌드세터 구매 −13.9%p (가정한 선호 가중치에 따른 조건부 결과) | [서버AB_결과.md](docs/project/서버AB_결과.md), 파일럿 [실제카탈로그_AB_파일럿.md](docs/project/실제카탈로그_AB_파일럿.md) |
| 랭커 음성 (노출 후 비클릭) | 시뮬레이터 노출 로그로 랭커 학습: 클릭 예측 AUC 0.48 ~ 0.52(신호 없음), 실구매 MAP@12는 구매 학습 0.0506 > 노출만 0.0042 → 랭커 버전(후보)은 구매 학습 유지 (ab6k · log1m 같은 결론) | [추천모델설계.md](docs/project/추천모델설계.md) "랭커 음성" |
| 지속 학습 | 서버 지표 → runner → trainer → 후보 등록 자동 연결(CT 루프), 기존 모델과 MAP@12 · Recall@20 비교 (교체는 관리자). 12-09 한 바퀴: H&M 채택 · Amazon 기준 유지 → 후보 → 교체 · 되돌리기 확인 (파이프라인 확인, #123) | [재학습.md](docs/project/재학습.md) |

## 아키텍처

```mermaid
flowchart LR
    subgraph Client["사용자 · 운영자"]
        FE["쇼핑 화면<br/>(backend/frontend)"]
        DASH["관리자 대시보드<br/>(Streamlit)"]
        SIM["페르소나 시뮬레이터<br/>(7종, A/B · 로그 생성)"]
    end

    subgraph API["FastAPI (backend/app)"]
        direction TB
        SEARCH["/search<br/>질의 파싱 · 한→영 사전<br/>MiniLM(ONNX) · Marqo-FashionSigLIP<br/>→ PCA 256 → 데이터셋별 z 결합"]
        ANN["FAISS 색인<br/>HNSW · IVF-PQ<br/>(services/ann.py)"]
        REC["/recommend<br/>Stage 1: UME 규칙 점수<br/>z(텍스트)+z(이미지)+γ·인기 → 300개<br/>Stage 2: 랭커 GBDT · DeepFM<br/>→ 다양성 재정렬 · MAB 탐색 슬롯"]
        EVT["/events · 세션"]
        REG["모델 레지스트리 · A/B 배정"]
    end

    subgraph Store["저장소"]
        PG[("PostgreSQL + pgvector<br/>상품 · 임베딩 · 이벤트 · 모델")]
        RD[("Redis<br/>Feature Store")]
        FS[("data/<br/>임베딩 · 타워 · 랭커")]
    end

    subgraph Offline["오프라인 (trainer 컨테이너)"]
        TRAIN["UME 타워 학습 · 재학습<br/>(recsys/retrain.py)"]
        RANK["랭커 학습<br/>(recsys/ranker_train.py)"]
        MON["monitoring runner<br/>지표 감시 → 재학습 요청"]
    end

    FE --> SEARCH & REC & EVT
    SIM --> SEARCH & REC & EVT
    DASH --> REG
    SEARCH --> ANN
    SEARCH --> PG
    REC --> PG & RD & FS
    EVT --> PG & RD
    REG --> PG
    PG --> MON --> TRAIN --> FS
    PG --> RANK --> FS
    TRAIN -->|후보 등록| REG
```

## 구조

| 폴더 | 내용 | 담당 |
|---|---|---|
| `backend/` | FastAPI 서비스: 검색 · 추천 · 이벤트 · 모델 레지스트리 · A/B · 지표 API, Alembic 마이그레이션, 사용자 쇼핑 화면(`frontend/`) | 김형우 |
| `recsys/` | 오프라인 학습 · 평가: UME 학습(`ume.py`), 재학습 잡(`retrain.py`), 검색 점수(`search.py`), 평가 지표(`eval/`) | 김유환 |
| `simulator/` | 페르소나 7종 고객 행동 시뮬레이터, 검색어 생성기, 실제 카탈로그 A/B 파일럿 | 김광석 |
| `dashboard/` | 관리자 대시보드 (Streamlit): A/B 테스트 · 시뮬레이터 · 모니터링 | 김광석 |
| `monitoring/` | 지표 창 감시 · 알림 · 재학습 요청 기록 (runner) | 김광석 |
| `data/` | 데이터셋 안내 (원본 · 가공본 · 임베딩은 git 제외) | 김유환 |
| `paper/` | 논문 실험 파이프라인 (사전등록 1 ~ 10차) | 김유환 |
| `docs/project/` | 설계 · 결과 문서 (아래 "문서" 참고) | 전원 |

## 실행

필요: Docker Desktop (RAM 16GB · CPU 4코어 권장). 코드가 이미지에 들어가므로 **main을 갱신하면 다시 빌드**한다.

### 1. 처음 한 번

```bash
cp .env.example .env
docker compose up -d --build            # db · redis · api · dashboard (처음 빌드는 인터넷 필요, 백신 HTTPS 검사는 잠시 끄기)
```

- DB 스키마는 api가 시작할 때 Alembic으로 자동으로 최신이 된다 (`docker compose down -v` 필요 없음).
- 검색 모델(약 900MB)은 첫 실행 때 내려받는다. **받지 못하면 api가 종료된다** (`docker compose ps -a`에서 `Exited (3)`, 로그에 `SSLError`) → 백신 HTTPS 검사를 끄고 `docker compose up -d api`. 받은 뒤 `.env`의 `HF_HUB_OFFLINE=1`로 바꾸면 인터넷 확인을 건너뛴다 (`0`이면 캐시가 있어도 확인하다 실패할 수 있다).
- 관리자 키: `.env`의 `ADMIN_API_KEY`를 길고 무작위한 값으로 채우면 모델 등록 · 교체 · 실험 API(`POST /models` · `/models/{id}/activate` · `/experiments`)가 `X-Admin-Key` 헤더를 요구한다. 대시보드는 같은 값을 받아 자동으로 붙인다. 비워 두면 로컬 개발용으로 통과(시작 로그에 WARN).
- Windows Git Bash에서는 `/data/...` 경로가 `C:/Program Files/Git/data/...`로 바뀐다 → 명령 앞에 `MSYS_NO_PATHCONV=1`을 붙이거나 PowerShell에서 실행.

### 2. 데이터 넣기 (둘 중 하나)

| 규모 | 방법 |
|---|---|
| **개발용** (상품 1,990 · 고객 6,000) | 드라이브 `msrs_project/dev_subset/` → `data/dev_subset/`, `embeddings/v2/` → `data/embeddings/v2/` 후<br>`docker compose exec api python -m scripts.load_dev_subset --data /data/dev_subset --embeddings /data/embeddings/v2 --reset` |
| **전체 카탈로그** (상품 106,825 · 이벤트 107만) | [로컬실행.md 4절](docs/project/로컬실행.md): zip을 **OneDrive 밖**(예: `C:\msrs_data\full_catalog`)에 풀고 `docker-compose.override.yml`로 연결한 뒤 적재 |

UME 가중치: 드라이브 `msrs_project/results/ume/`의 `hm_test_pca/` · `amazon_test_pca/` → `data/models/ume/` (없으면 등록이 거절되고 인기 모델로 대체된다).

```bash
docker compose restart api                                          # 검색 PCA 파일은 api 시작 때 읽는다 (데이터를 넣은 뒤 한 번)
docker compose exec api python -m scripts.register_ume --version v1-g1 --activate   # UME 모델 등록 · 운영 지정 (γ = 1)
```

H&M 학습형 랭커 (선택, 전체 카탈로그에서 약 2분) — 랭커를 켠 버전을 **후보로** 등록하고 대시보드에서 비교 · 교체한다:

```bash
docker compose --profile trainer run --rm trainer python -m recsys.ranker_train                  # → data/models/ranker/hm/
docker compose exec api python -m scripts.register_ume --version v1-g1-rk --ranker-root /data/models/ranker
```

데모 데이터만 필요하면 `docker compose exec api python -m scripts.seed_sample` (브랜드 3 · 상품 30 · 고객 10).

**실시간 시뮬레이터** (`simulator` 서비스, `docker compose up`에 포함): api에 운영 모델이 등록되면 가상 고객이 30초마다 추천 세션 · 검색을 돌려 search · view · click · add_to_cart · purchase 로그를 계속 만든다 (`docker compose logs -f simulator`). 대량(고객 1만 · 로그 100만)은 [simulator/README.md](simulator/README.md)의 `server_run`.

- **고객:** 같은 고객 20명을 20라운드(`SIM_POOL_ROUNDS`) 동안 다시 쓰고 새 고객으로 바꾼다. 새 고객은 신규 사용자 규칙(인기 + 트렌딩)을 받고, 이력이 5건을 넘으면 개인화 추천(UME · 세션 반영)을 받는다. 응답의 `applied_rule`로 어느 쪽인지 보인다.
- **행동:** 기본은 고정 확률(클릭 10% · 구매 2%)이다. `.env`에 `SIM_CATALOG` · `SIM_ITEM_SNAPSHOT`(예: `/data/full_catalog` · `/data/db_items.json`)을 주면 페르소나 행동(초기 구매 이력 · 선호 반영)으로 바뀐다.
- **실험:** 실험(A/B)이 running이면 자동으로 쉰다. 가상 고객이 실험에 배정되지 않게 하기 위해서다. 계속 돌리려면 `SIM_DURING_EXPERIMENT=1`.
- **끄기 (`.env`의 `SIM_LIVE=0`):**
  - 검색 · 추천 **응답 시간을 잴 때** — 30초마다 검색 20번이 함께 돌아 지연이 부풀 수 있다.
  - **재학습 기준을 볼 때** — 실시간 로그도 '새 로그 1만 건'에 들어가 몇 시간마다 재학습 조건을 채운다. 고정 확률 로그는 학습 신호가 없다.
  - **대시보드 실시간 CTR을 볼 때** — 고정 10% 클릭이 섞인다.

### 3. 화면

| 화면 | 주소 |
|---|---|
| 사용자 쇼핑 화면 (검색 · 추천 · 상품 상세) | http://localhost:8000/app/ |
| 관리자 대시보드 | http://localhost:8501 (시뮬레이터 CLI 안내의 API 주소는 `HOST_API_URL`, 기본 `http://localhost:8000`) |
| API 문서 | http://localhost:8000/docs |

### 4. 재학습 (지속 학습)

```bash
docker compose run --rm trainer                                                     # 새 로그 1만 건 이상이면 학습 · 후보 등록
docker compose run --rm trainer python -m recsys.retrain --min-new-logs 0 --no-register   # 조건 무시 · 평가만
curl -X POST localhost:8000/models/<id>/activate -H "X-Admin-Key: $ADMIN_API_KEY"   # 후보를 운영 모델로 (관리자 결정, 키를 비워 뒀으면 헤더 생략)
```

랭커 재학습은 trainer(CT 루프)가 후보로 만든다 (#82): 기준 버전에 랭커가 있으면 타워를 이어 학습한 뒤 그 타워로 랭커도 다시 학습 · 비교해 새 폴더(`retrain_<시각>/ranker/hm`)로 후보 버전에 넣는다. 수동 `ranker_train`은 **처음 한 번만** — 운영 중인 랭커 폴더를 덮어쓰면 버전 id는 그대로인데 서빙 모델이 바뀌어 A/B · 지표 구분이 깨진다.

채택 규칙 · 모니터링 runner 연결: [재학습.md](docs/project/재학습.md)

### 5. 테스트

명세 지표(검색 MRR · NDCG@10, 추천 HitRate · NDCG · Coverage@50, Recall@300, AUC)의 정의와 계산: `src/evaluation/metrics.py` (`python -m src.evaluation.metrics`로 예시 실행).

```bash
# 백엔드 (api 컨테이너. 대부분 SQLite로 돌고, 일부는 db 컨테이너가 떠 있어야 한다)
docker compose run --rm -e REDIS_URL= api pytest -q
# 학습 · 평가 (trainer 컨테이너). backend 원본과 recsys 사본이 같은지 보는 테스트 1개는 컨테이너에 원본이 없어 제외
docker compose --profile trainer run --rm --no-deps trainer python -m pytest -q recsys/tests \
  --deselect recsys/tests/test_search.py::test_backend_copies_match
```

Docker 없이 백엔드만: `cd backend && pip install -r requirements-dev.txt && uvicorn app.main:app --reload` (기본 SQLite).

## API

| 메서드 · 경로 | 기능 |
|---|---|
| `POST /api/search` · `GET /api/recommend?user_id=&top_n=` | **명세 경로** (2. 최종 결과물): 아래 두 API와 같은 결과. 검색은 JSON(`{"query", "image": base64, "top_k"}`) · multipart 모두, 기본 K = 10. 추천 user_id는 문자열(외부 id 또는 "U1234"), 기본 N = 10 |
| `POST /search` | 통합 검색: 텍스트(한국어 · 영어) · 이미지 업로드 · 혼합, 데이터셋별 순위 결합, 미번역 단어 알림 |
| `GET /search?q=` · `POST /search/image` | 텍스트 · 이미지 단독 검색 |
| `GET /recommend/{user_id}?k=&session_id=` | 개인화 추천 (A/B 실험 중이면 그룹 모델, 아니면 운영 모델). 응답에 `request_id` · `position` · `impression_id` · 추천 사유 · 탐색 여부 · 단계별 응답 시간 |
| `POST /events` · `POST /events/batch` | 행동 로그 (view · click · add_to_cart · purchase · search), 최대 1,000건 일괄. `event_id` 멱등, `request_id`로 모델 정보 자동 채움 |
| `POST /users` | 고객 생성 (`source` · `source_user_id` 멱등) |
| `GET /items` · `GET /items/{id}` · `GET /items/version` | 상품 조회 · 상세 · 카탈로그 버전 |
| `GET/POST /models`, `POST /models/{id}/activate` | 모델 레지스트리, 모델 교체 |
| `POST /experiments`, `GET /experiments/{id}/metrics` · `/stats` | A/B 실험, 그룹별 지표 · 통계 검정(Wilson 구간 · 두 비율 Z 검정) |
| `GET /metrics/window` · `/metrics/log-delta`, `GET/POST /metrics/snapshots` | 지속 학습용 지표 창(노출 기준 CTR) · 새 로그 수 · 모델별 지표 기록 |
| `GET /features/latency` | Feature Store(Redis) 조회 시간 |

연결 규약(추천 → 노출 → 클릭): [이벤트연결규약.md](docs/project/이벤트연결규약.md). 새 추천 모델은 `backend/app/recommenders/`에 `Recommender`를 상속해 `@register`로 등록하면 위 API에서 바로 쓸 수 있다.

## 문서

| 주제 | 문서 |
|---|---|
| 데이터 | [data/README.md](data/README.md), [데이터스키마.md](docs/project/데이터스키마.md), [카테고리분류.md](docs/project/카테고리분류.md) |
| 검색 | [검색.md](docs/project/검색.md) |
| 추천 | [추천모델설계.md](docs/project/추천모델설계.md), [오프라인기준선.md](docs/project/오프라인기준선.md), [오프라인결과.md](docs/project/오프라인결과.md), [MAB_탐색.md](docs/project/MAB_탐색.md), [재학습.md](docs/project/재학습.md) |
| 평가 · 시뮬레이터 | [지표정의.md](docs/project/지표정의.md), [페르소나_v0.3.md](docs/project/페르소나_v0.3.md), [시뮬레이터_실행기.md](docs/project/시뮬레이터_실행기.md), [시뮬레이터_API_연결.md](docs/project/시뮬레이터_API_연결.md), [실제카탈로그_AB_파일럿.md](docs/project/실제카탈로그_AB_파일럿.md) |
| 운영 · 대시보드 | [로컬실행.md](docs/project/로컬실행.md), [이벤트연결규약.md](docs/project/이벤트연결규약.md), [대시보드_실행기.md](docs/project/대시보드_실행기.md), [관리자API현황.md](docs/project/관리자API현황.md) |

## 협업 규칙

- main에 직접 push하지 않는다. 기능 브랜치 → PR(팀 템플릿) → 리뷰 담당자 1명 승인 후 병합. 본인 PR은 본인이 병합하지 않는다.
- API 키 · 계정 정보 · `.env` · 대용량 데이터 · 모델 가중치는 커밋하지 않는다.
- 결정 사항은 문서(`docs/project/`)와 위키에 남긴다.
