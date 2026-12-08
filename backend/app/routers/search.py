"""검색.

POST /search        텍스트(한 · 영) · 이미지 업로드를 함께 받는 통합 검색 (화면은 이것만 쓰면 된다)
GET  /search        키워드 포함 검색 (ILIKE, 인코더 없이 동작하는 단순 경로)
POST /search/image  이미지 → pgvector 코사인 상위 k (데이터셋 결합 없음)

통합 검색 점수 (실험 근거: docs/project/검색.md)
  텍스트 질의 → 한국어면 패션 용어 사전으로 영어 → 두 신호를 반씩
      text       : MiniLM 질의 → 상품 text_embedding
      text_image : Marqo 텍스트 질의 → 상품 image_embedding
  이미지 업로드 → image : Marqo 이미지 질의 → 상품 image_embedding
  텍스트 · 이미지를 둘 다 주면 text_weight : (1 − text_weight) 로 섞는다 (화면의 우선순위 슬라이더)
  데이터셋 결합 per_source_rank: 데이터셋 안의 순위 백분위 → 상위 k가 카탈로그 비율대로 섞인다.
      단 최고 상품의 원래 코사인이 그 질의 최고값의 min_rel(기본 0.7) 미만인 데이터셋은 후순위 — 비율 칸을 받지 못하고
      다른 데이터셋 상품을 다 쓴 뒤에만 채워진다 (제외가 아님, 결과는 항상 k개)
"""
import time

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..models import Brand, Item
from ..schemas import ItemOut, SearchHit, SearchOut, SearchResultOut
from ..services import ann, search_core
from ..services.badges import badges_for
from ..services.catalog_index import get_index
from ..services.query_parser import (
    get_category_terms, has_filters, item_matches_filters, parse as parse_query,
)
from ..services.translate_ko import HANGUL, translate_ko

router = APIRouter(prefix="/search", tags=["search"])

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}


async def _read_image(file: UploadFile) -> bytes:
    """클라이언트 측 오류를 먼저: 형식(415) → 크기(413) → 빈 파일(400)."""
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(415, f"허용되지 않는 이미지 형식: {file.content_type}")
    # 상한+1까지만 읽어 큰 파일이 메모리에 통째로 올라오지 않게 한다
    data = await file.read(settings.max_image_bytes + 1)
    if len(data) > settings.max_image_bytes:
        raise HTTPException(413, f"파일이 너무 큽니다 (최대 {settings.max_image_bytes // (1024 * 1024)}MB)")
    if len(data) == 0:
        raise HTTPException(400, "빈 파일")
    return data


def _ready(request: Request, name: str, what: str):
    enc = getattr(request.app.state, name, None)
    if enc is None:
        raise HTTPException(503, f"{what} 인코더가 비활성 상태")
    if not enc.pca_ready:
        raise HTTPException(503, f"{what} PCA 파일 미설치")
    return enc


@router.post("", response_model=SearchOut)
async def search(
    request: Request,
    q: str | None = Form(None, description="검색어 (한국어 · 영어)"),
    file: UploadFile | None = File(None, description="검색 이미지 (jpeg · png · webp)"),
    text_weight: float = Form(0.5, ge=0, le=1, description="텍스트와 이미지를 함께 줄 때 텍스트 비중"),
    k: int = Form(20, ge=1, le=100),
    merge: str = Form("per_source_rank", description="per_source_rank · per_source_z · global"),
    min_rel: float = Form(0.7, ge=0, le=1, description="per_source_rank: 최고 상품이 이 비율(질의 최고 코사인 대비) 미만인 데이터셋은 후순위 (0이면 끔)"),
    source: str | None = Form(None, description="데이터셋 한정 (amazon · hm)"),
    brand_id: int | None = Form(None),
    disable_parse: bool = Form(False, description="보너스 1 Query Understanding 필터를 끔 (A/B 평가용)"),
    db: Session = Depends(get_db),
):
    t_start = time.perf_counter()
    data = await _read_image(file) if file is not None else None
    return run_search(request, db, q, data, text_weight=text_weight, k=k, merge=merge, min_rel=min_rel,
                      source=source, brand_id=brand_id, disable_parse=disable_parse, t_start=t_start)


def run_search(request: Request, db: Session, q: str | None, data: bytes | None, *, text_weight: float = 0.5,
               k: int = 20, merge: str = "per_source_rank", min_rel: float = 0.7, source: str | None = None,
               brand_id: int | None = None, disable_parse: bool = False, t_start: float | None = None) -> SearchOut:
    """통합 검색 본문. POST /search (multipart) 와 명세 경로 POST /api/search (multipart · JSON, routers/api.py) 가 같이 쓴다.
    data = 검증된 이미지 바이트 (없으면 None). t_start = 요청 시작 시각 (latency_ms 기준, 없으면 지금)."""
    t_start = t_start if t_start is not None else time.perf_counter()
    q = (q or "").strip() or None
    if q is None and data is None:
        raise HTTPException(422, "검색어 q 또는 이미지 file 중 하나는 필요합니다")
    if merge not in search_core.MERGES:
        raise HTTPException(422, f"merge는 {search_core.MERGES} 중 하나")
    search_type = "hybrid" if (q is not None and data is not None) else ("image" if data is not None else "text")

    # 질의 인코딩
    query_en, untranslated, queries = q, [], {}
    w_text = text_weight if data is not None else 1.0
    w_img = 1.0 - text_weight if q is not None else 1.0
    weights = {}
    if q is not None:
        if HANGUL.search(q):
            query_en, untranslated = translate_ko(q)
        queries["text"] = _ready(request, "text_encoder", "텍스트").encode([query_en])
        weights["text"] = w_text
        img_enc = getattr(request.app.state, "image_encoder", None)
        if img_enc is not None and img_enc.pca_ready:          # 이미지 인코더가 없으면 MiniLM만
            queries["text_image"] = img_enc.encode_texts([query_en])
            weights = {"text": w_text / 2, "text_image": w_text / 2}
    if data is not None:
        enc = _ready(request, "image_encoder", "이미지")
        try:
            queries["image"] = enc.encode_image_bytes(data)[None, :]
        except Exception as e:
            raise HTTPException(400, f"이미지 처리 실패: {e}")
        weights["image"] = w_img
    weights = {m: round(w, 4) for m, w in weights.items() if w > 0}
    if not weights:
        raise HTTPException(422, "가중치가 모두 0입니다 (text_weight 확인)")

    # 보너스 1 — Query Understanding: 질의에서 가격 · 색상 · 카테고리 자동 추출 → SQL ILIKE 로 사전 필터.
    # 원본 질의는 수정하지 않음 (translate_ko 가 이미 색/카테고리까지 번역해 임베딩이 잘 맞음) — 필터만 추가.
    parsed = parse_query(q) if q and not disable_parse else None
    # 점수 계산 (메모리 색인, 필터 적용 후 그 안에서 결합)
    ix = get_index(db)
    keep = np.ones(len(ix), bool)
    if source is not None:
        keep &= ix.sources == source
    if brand_id is not None:
        keep &= ix.brands == brand_id
    if parsed and has_filters(parsed):
        # 1) 가격은 숫자 비교라 그대로 SQL. 2) 색/카테고리는 ILIKE substring 으로 coarse 사전 추림 후
        #    Python `\b단어\b` 로 재검증 (red vs shredded 등).  3) **가격만** 있는 질의 (예: "10만원 이하")
        #    는 Python 재검증 불필요 → 단일 컬럼 SELECT 로 빠르게 (리뷰 피드백: 전체 카탈로그 title/description
        #    매번 가져오면 p95 2s 넘어감).
        price_filters = []
        if "max_usd" in parsed["price"]:
            price_filters.append(Item.price <= parsed["price"]["max_usd"])
        if "min_usd" in parsed["price"]:
            price_filters.append(Item.price >= parsed["price"]["min_usd"])
        has_text = bool(parsed["colors"] or parsed["categories"])
        if not has_text:
            # 가격 전용 — id 만 가져오면 됨 (무거운 title/description 조회 생략).
            allowed = set(db.scalars(select(Item.id).where(*price_filters)).all())
        else:
            text_filters = []
            if parsed["colors"]:                                # 색: title 또는 description (H&M 은 제목에 색 없는 경우 많음)
                text_filters.append(or_(*(
                    [Item.title.ilike(f"%{c}%") for c in parsed["colors"]]
                    + [Item.description.ilike(f"%{c}%") for c in parsed["colors"]]
                )))
            if parsed["categories"]:                            # 카테고리: title · category 만 (description 은 "pair with jeans" 등 오탐 많음)
                opts = []
                for cat_en in parsed["categories"]:
                    for term in get_category_terms(cat_en):
                        opts.append(Item.title.ilike(f"%{term}%"))
                        opts.append(Item.category.ilike(f"%{term}%"))
                text_filters.append(or_(*opts))
            rows = db.execute(
                select(Item.id, Item.title, Item.description, Item.category)
                .where(*price_filters, *text_filters)
            ).all()
            allowed = {iid for iid, title, desc, cat in rows if item_matches_filters(parsed, title, desc, cat)}
        # Graceful fallback: 색/카테고리 때문에 결과가 k 보다 적어지면 완화 (가격만 유지) — 안내는 parsed_query.relaxed 로.
        relaxed = False
        if has_text and len(allowed) < k:
            if price_filters:
                allowed = set(db.scalars(select(Item.id).where(*price_filters)).all())
            else:
                allowed = None                                   # 가격도 없으면 완전히 풀어 전체 검색
            relaxed = True
        if relaxed:
            parsed["relaxed"] = True
        if allowed is not None:
            keep &= np.isin(ix.ids, np.fromiter(allowed, dtype=np.int64, count=len(allowed)))
    hits = []
    index_used = "exact"
    a = (ann.get(ix, settings.search_index) if settings.search_index != "exact" and keep.all() and merge != "global"
         else None)                                     # FAISS 색인 (필터 · global 결합 · 색인 생성 중이면 정확 방식)
    if a is not None and len(ix):
        rows, sc = a.search({m: queries[m] for m in weights}, weights, k, merge, min_rel or None)
        ids, row_scores = ix.ids[rows].tolist(), sc.tolist()
        index_used = f"faiss-{settings.search_index}"
    elif keep.any():
        # 필터가 없으면 색인 행렬을 그대로 쓴다 (복사하면 상품 10만 × 256 × 3개 ≈ 330MB, 약 20ms)
        sel = slice(None) if keep.all() else np.flatnonzero(keep)
        item_mats = {"text": ix.text[sel], "text_image": ix.image[sel], "image": ix.image[sel]}
        top, scores = search_core.search({m: queries[m] for m in weights}, {m: item_mats[m] for m in weights},
                                         weights, ix.sources[sel], k, merge, min_rel or None)
        ids, row_scores = ix.ids[sel][top[0]].tolist(), scores[0].tolist()
    if index_used != "exact" or keep.any():
        # Brand LEFT JOIN 으로 brand_name 을 함께 가져온다 (프론트가 "BRAND #10" 대신 실제 이름을 쓴다).
        rows = db.execute(select(Item, Brand.name).outerjoin(Brand, Item.brand_id == Brand.id)
                          .where(Item.id.in_(ids))).all()
        by_id = {item.id: (item, brand_name) for item, brand_name in rows}
        badges = badges_for(db, list(by_id))
        hits = []
        for i, s in zip(ids, row_scores):
            if i not in by_id:
                continue
            item, brand_name = by_id[i]
            hits.append(SearchHit(
                id=item.id, source=item.source, brand_id=item.brand_id, brand_name=brand_name,
                title=item.title, category=item.category, price=item.price,
                image_path=item.image_path, score=float(s), badges=badges.get(i, []),
            ))

    # 명세 2-5 필수 필드: results[] (product_id · name · score · price), latency_ms, total_count, search_type.
    results = [SearchResultOut(product_id=str(h.id), name=h.title, score=h.score, price=h.price) for h in hits]
    latency_ms = round((time.perf_counter() - t_start) * 1000, 3)
    return SearchOut(
        search_type=search_type, results=results, latency_ms=latency_ms, total_count=len(results),
        query=q, query_en=query_en, untranslated=untranslated, weights=weights, merge=merge, index=index_used, items=hits,
        parsed_query=parsed if parsed and has_filters(parsed) else None,
    )


@router.get("", response_model=list[ItemOut])
def search_text(q: str = Query(min_length=1), brand_id: int | None = None, k: int = 20, db: Session = Depends(get_db)):
    words = [w for w in q.split() if w]
    stmt = select(Item).where(*[or_(Item.title.ilike(f"%{w}%"), Item.description.ilike(f"%{w}%")) for w in words])
    if brand_id is not None:
        stmt = stmt.where(Item.brand_id == brand_id)
    return db.scalars(stmt.order_by(Item.id).limit(k)).all()


@router.post("/image", response_model=list[ItemOut])
async def search_image(
    request: Request,
    file: UploadFile = File(...),
    k: int = 20,
    brand_id: int | None = None,
    db: Session = Depends(get_db),
):
    data = await _read_image(file)

    # 서비스 상태 오류: 인코더·PCA·DB 중 하나라도 준비 안 됐으면 503
    encoder = getattr(request.app.state, "image_encoder", None)
    if encoder is None:
        raise HTTPException(503, "이미지 인코더가 비활성 상태 (settings.load_image_encoder=False)")
    if not encoder.pca_ready:
        raise HTTPException(503, f"PCA 파일 미설치 (settings.pca_image_path={settings.pca_image_path})")
    if db.bind.dialect.name != "postgresql":
        raise HTTPException(503, "벡터 검색은 PostgreSQL + pgvector 환경에서만 동작한다")

    try:
        query_vec = encoder.encode_image_bytes(data)
    except Exception as e:
        raise HTTPException(400, f"이미지 처리 실패: {e}")

    stmt = (select(Item)
            .where(Item.image_embedding.is_not(None))
            .order_by(Item.image_embedding.cosine_distance(query_vec.tolist()))
            .limit(k))
    if brand_id is not None:
        stmt = stmt.where(Item.brand_id == brand_id)
    return db.scalars(stmt).all()
