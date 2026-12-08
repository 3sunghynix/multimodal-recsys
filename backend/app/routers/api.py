"""명세(2. 최종 결과물) 경로: POST /api/search · GET /api/recommend?user_id=&top_n=.

내부 경로(POST /search · GET /recommend/{user_id})와 **같은 함수**를 부르는 얇은 별칭이다. 다른 점은 입력 형식뿐:
- /api/search: multipart(폼)와 JSON 둘 다 받는다. 이미지는 multipart 파일 또는 JSON base64 문자열(data URL 가능).
  검색어 이름은 query · q · text, 개수는 top_k · k (기본 10 = 명세 K), 이미지는 image · file.
- /api/recommend: user_id 는 문자열 (명세 예 "U1234"). 고객의 외부 id(source_user_id)와 같으면 그 고객,
  아니면 숫자 부분을 내부 id 로 본다 ("U1234" · "1234" → 1234). top_n 기본 10. 응답 user_id 도 문자열.
"""
import base64
import binascii
import re
import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..models import User
from ..schemas import ApiRecommendOut, SearchOut
from . import recommend as recommend_router
from .search import ALLOWED_IMAGE_TYPES, run_search

router = APIRouter(prefix="/api", tags=["spec"])

SPEC_K = 10                                                    # 명세 기본값 K = N = 10
_USER_ID = re.compile(r"^[A-Za-z]*0*(\d+)$")


def _sniff(data: bytes) -> bool:
    """base64 이미지는 content-type 이 없으니 앞 바이트로 jpeg · png · webp 만 허용."""
    return data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")


def _check_bytes(data: bytes) -> bytes:
    if len(data) > settings.max_image_bytes:
        raise HTTPException(413, f"파일이 너무 큽니다 (최대 {settings.max_image_bytes // (1024 * 1024)}MB)")
    if len(data) == 0:
        raise HTTPException(400, "빈 파일")
    return data


def _decode_b64(s: str) -> bytes:
    if s.startswith("data:"):
        s = s.split(",", 1)[-1]
    if len(s) > settings.max_image_bytes * 4 // 3 + 8:
        raise HTTPException(413, f"파일이 너무 큽니다 (최대 {settings.max_image_bytes // (1024 * 1024)}MB)")
    try:
        data = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(422, "image 는 base64 문자열이어야 합니다")
    _check_bytes(data)
    if not _sniff(data):
        raise HTTPException(415, "허용되지 않는 이미지 형식 (jpeg · png · webp)")
    return data


def _pick(d, *names):
    for n in names:
        v = d.get(n)
        if v not in (None, ""):
            return v
    return None


def _num(v, cast, name, lo=None, hi=None):
    if v is None:
        return None
    try:
        x = cast(v)
    except (TypeError, ValueError):
        raise HTTPException(422, f"{name} 형식 오류: {v!r}")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise HTTPException(422, f"{name} 범위 오류 ({lo} ~ {hi}): {x}")
    return x


@router.post("/search", response_model=SearchOut)
async def api_search(request: Request, db: Session = Depends(get_db)):
    """명세 검색 API. 예: `{"query": "black knit", "top_k": 10}` · `{"image": "<base64>"}` · 둘 다 (hybrid).
    선택: text_weight(0 ~ 1, 기본 0.5), merge, source. multipart 로 보내면 같은 이름의 폼 필드 + 파일(image · file)."""
    t_start = time.perf_counter()
    data = None
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(422, "JSON 본문을 읽을 수 없습니다")
        if not isinstance(body, dict):
            raise HTTPException(422, "JSON 본문은 객체여야 합니다")
        img = _pick(body, "image", "image_base64", "file")
        if img is not None:
            if not isinstance(img, str):
                raise HTTPException(422, "image 는 base64 문자열이어야 합니다")
            data = _decode_b64(img)
    else:
        body = await request.form()
        f = _pick(body, "image", "file")
        if f is not None and not isinstance(f, str):              # 업로드 파일
            if f.content_type not in ALLOWED_IMAGE_TYPES:
                raise HTTPException(415, f"허용되지 않는 이미지 형식: {f.content_type}")
            data = _check_bytes(await f.read(settings.max_image_bytes + 1))
        elif isinstance(f, str):                                 # 폼에 base64 문자열
            data = _decode_b64(f)
    q = _pick(body, "query", "q", "text")
    if q is not None and not isinstance(q, str):
        raise HTTPException(422, "query 는 문자열이어야 합니다")
    k = _num(_pick(body, "top_k", "k"), int, "top_k", 1, 100) or SPEC_K
    text_weight = _num(_pick(body, "text_weight"), float, "text_weight", 0, 1)
    return run_search(request, db, q, data, text_weight=0.5 if text_weight is None else text_weight, k=k,
                      merge=_pick(body, "merge") or "per_source_rank", source=_pick(body, "source"), t_start=t_start)


def resolve_user(db: Session, user_id: str) -> int:
    """명세 user_id(문자열) → 내부 고객 id. 외부 id(source_user_id) 일치 우선, 아니면 숫자 부분."""
    uid = db.scalars(select(User.id).where(User.source_user_id == user_id).limit(1)).first()
    if uid is not None:
        return uid
    m = _USER_ID.match(user_id.strip())
    if m is None:
        raise HTTPException(404, f"고객 없음: {user_id}")
    return int(m.group(1))


@router.get("/recommend", response_model=ApiRecommendOut)
def api_recommend(user_id: str = Query(..., min_length=1, max_length=64, description='고객 id (예 "U1234" · "1234")'),
                  top_n: int = Query(SPEC_K, ge=1, le=100),
                  session_id: str | None = Query(None, max_length=64),
                  db: Session = Depends(get_db)):
    """명세 추천 API. GET /recommend/{id}?k= 와 같은 결과 (A/B 배정 · 탐색 슬롯 · 단계별 시간 포함)."""
    out = recommend_router.recommend(resolve_user(db, user_id), k=top_n, session_id=session_id, db=db)
    return ApiRecommendOut(**{**out.model_dump(), "user_id": user_id})
