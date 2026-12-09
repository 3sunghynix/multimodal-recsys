"""환경 설정. 값은 환경 변수 또는 .env에서 읽는다 (루트 .env.example 참고)."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 로컬 개발 기본값은 SQLite. docker-compose에서는 PostgreSQL 주소로 덮어쓴다
    database_url: str = "sqlite:///./local.db"
    default_k: int = 20

    # 이미지 임베딩. Marqo-FashionSigLIP(open_clip) → L2 → PCA 256 → L2.
    # 상품(items.image_embedding)은 drive의 embeddings/v2가 같은 파이프라인으로 생성됐다.
    # 모델을 바꾸면 embedding_dim과 pca_image_path를 함께 조정한다.
    image_encoder_model: str = "hf-hub:Marqo/marqo-fashionSigLIP"
    embedding_dim: int = 256
    # 쿼리를 상품과 같은 공간으로 맞추기 위한 PCA 행렬 (mean · components). npz 포맷.
    # 드라이브: embeddings/v2/pca_image.npz. docker-compose의 ./data:/data 마운트로 접근.
    # 파일이 없으면 encoder는 로드되지만 /search/image는 503(PCA 미설치)으로 응답.
    pca_image_path: str = "/data/embeddings/v2/pca_image.npz"
    # 서버 시작 시 모델을 미리 로드할지. 테스트에서는 False(기본은 True in docker)
    load_image_encoder: bool = True
    # /search/image 업로드 크기 상한 (bytes). 기본 10MB
    max_image_bytes: int = 10 * 1024 * 1024

    # 데모용 상품 이미지 디렉토리 (/images/{source}/{item_id}.jpg 로 서빙).
    # load_dev_subset이 images.zip을 압축 해제해 둔 경로를 그대로 노출한다.
    images_root: str = "/data/dev_subset/images"
    # 데모 프론트엔드 (/app 경로로 서빙). HTML/JS/CSS 한 페이지.
    frontend_root: str = "/app/frontend"

    # 텍스트 검색 (POST /search). 상품 text_embedding과 같은 MiniLM → L2 → PCA 256 → L2.
    text_encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    pca_text_path: str = "/data/embeddings/v2/pca_text.npz"
    load_text_encoder: bool = True
    # 검색어 인코딩(MiniLM · SigLIP 텍스트)의 torch 스레드 수. 기본(코어 수 8)이면 가끔 수백 ms씩 튄다
    # (실측 SigLIP p95: 8스레드 480ms → 4스레드 76ms, p50은 비슷). 0이면 torch 기본값.
    torch_threads: int = 4
    # 보너스 과제 3 — ONNX 텍스트 인코더. 경로가 있고 파일이 존재하면 PyTorch 대신 ONNX Runtime 로 뜬다
    # (API 동일, 수치 동등성 abs diff < 1e-3). CPU 2~3x 가속. 파일 없거나 로드 실패면 PyTorch 폴백.
    # 변환: docker compose exec api python -m scripts.export_text_onnx --out /data/models/minilm.onnx
    text_encoder_onnx_path: str = ""

    # Feature Store (명세 4.4). docker-compose 에서 "redis://redis:6379/0" 로 덮어쓴다.
    # 비어 있으면 feature_store 가 전체 no-op 로 돌아 서버는 계속 뜸 (로컬 pytest 등).
    redis_url: str | None = None

    # 서비스 인기 통계(인기 추천 · UME 인기 점수)에 시뮬레이터 고객(users.source="sim") 이벤트를 넣을지.
    # 기본 False: 가상 행동이 서비스 인기 · H&M 최근 7일 창을 덮지 않게 (services/event_scope.py)
    popularity_include_sim: bool = False

    # 관리자 API 인증 (B4). 모델 등록 · 교체 · 실험 생성 · 중지는 이 키가 설정되어 있으면
    # X-Admin-Key 헤더가 일치해야 함. 비어 있으면 (로컬 개발 · 테스트) 통과시킨다 —
    # 서버 시작 시 WARN 1회. 운영에서는 반드시 .env 또는 docker-compose에서 설정.
    admin_api_key: str = ""

    # 검색 색인 (명세 4-2 FAISS). exact = 전체 상품 점수(numpy), hnsw · ivfpq = FAISS 근사 색인 (services/ann.py).
    # 필터 · global 결합 · faiss 미설치 · 색인 생성 중에는 exact로 대체한다. docker-compose 에서 SEARCH_INDEX 로 덮어쓴다.
    search_index: str = "exact"
    # 추천 Stage-1 후보 색인 (명세 4-3): exact(전체 점수) · hnsw · ivfpq · flat. 모델 params["candidate_index"] 가 우선 (recommenders/ume.py)
    candidate_index: str = "exact"
    # 인기 집계 캐시 초 (recommenders/popularity.py). 0이면 요청마다 집계 (테스트 기본). docker-compose 30
    popularity_cache_s: float = 0.0


settings = Settings()
