"""Query Understanding (보너스 과제 1): 한국어/영어 자연어 검색어에서 가격 · 색상 · 카테고리 자동 추출.

예: "10만원 이하 검정 니트" → {price_max: 100000, colors: [black], categories: [knit sweater]}

설계 원칙:
  · 규칙 기반 (LLM 불필요) — 재현 가능, 빠름, 비용 0
  · translate_ko.GLOSSARY 를 재사용 (색상/카테고리 어휘 중복 금지)
  · 추출된 필터는 라우터에서 SQL 로 사전 필터링 (coarse) → Python 측 단어 경계 재검증 (precise).
    의미 검색은 원본 질의 그대로 — 임베딩 품질 유지 (translate_ko 가 이미 색/카테고리 번역함).
  · 실패 모드: 추출 못 해도 기본 검색은 계속 됨. 필터 결과가 너무 적으면 라우터에서 색/카테고리 완화 (가격만 유지).

리뷰 반영 (PR #보너스1 피드백):
  1. 한 글자 키(진·탑·티·힐)는 **단어 경계** 체크 — "진주 귀걸이"/"사진 찍기" 에 jeans 안 걸리게.
  2. 카테고리 동의어 — "knit sweater" → [knit sweater · knit · sweater · jumper · pullover] 등
     상품 제목 표기 다양성 대응. get_category_terms() 참조.
"""
from __future__ import annotations

import re
from functools import lru_cache

from .translate_ko import GLOSSARY

# ── 색상 ──────────────────────────────────────────────────────────────
# GLOSSARY 의 색 섹션 영어 값. 단어 경계 매칭 (Item.title + description).
# 공개 이름: services/filter_index.py 가 이 어휘 전체로 상품 마스크를 미리 만든다 (COLOR_TERMS · CATEGORY_TERMS · term_re).
COLOR_TERMS = {
    "black", "white", "red", "blue", "navy", "gray", "beige", "brown", "green",
    "yellow", "pink", "purple", "khaki", "ivory", "orange", "gold", "silver",
    "light blue",
}
COLOR_MAP: dict[str, str] = {ko: en for ko, en in GLOSSARY.items() if en in COLOR_TERMS}

# ── 카테고리 (상품 종류) ──────────────────────────────────────────────
CATEGORY_TERMS = {
    # 상의
    "dress", "t-shirt", "shirt", "blouse", "knit sweater", "sweater", "cardigan",
    "hoodie", "sweatshirt", "polo", "top", "tank top", "crop top",
    # 아우터
    "jacket", "denim jacket", "leather jacket", "coat", "trench coat", "puffer",
    "long puffer coat", "vest", "blazer", "windbreaker", "parka", "suit",
    # 하의
    "pants", "jeans", "slacks trousers", "shorts", "leggings", "jogger pants",
    "skirt", "tracksuit",
    # 수영 · 이너
    "swimsuit", "bikini", "rash guard", "pajamas", "underwear", "bra", "socks", "tights",
    # 신발
    "shoes", "sneakers", "running shoes", "dress shoes", "loafers", "boots",
    "sandals", "slippers", "heels", "flats", "slip-on",
}
CATEGORY_MAP: dict[str, str] = {ko: en for ko, en in GLOSSARY.items() if en in CATEGORY_TERMS}

# ── 카테고리 동의어 ──────────────────────────────────────────────────
# 상품 제목 표기 다양성 대응. GLOSSARY 는 번역용(한 → 영 1:1) 이라 "슬랙스 → slacks trousers"
# 같은 영어 구문이 들어가지만, 실제 상품 제목에는 "slacks" 또는 "trousers" 단독이 많다.
# 리뷰 피드백 2: "카테고리마다 동의어 목록을 두고 OR 로 걸면 좋겠다"
CATEGORY_SYNONYMS: dict[str, list[str]] = {
    "knit sweater":  ["knit sweater", "knit", "sweater", "jumper", "pullover"],
    "slacks trousers": ["slacks", "trousers", "dress pants"],
    "long puffer coat": ["puffer coat", "puffer", "down coat", "padded coat"],
    "jogger pants":   ["jogger pants", "joggers", "jogger"],
    "denim jacket":   ["denim jacket", "jean jacket"],
    "leather jacket": ["leather jacket", "biker jacket"],
    "trench coat":    ["trench coat", "trench"],
    "dress shoes":    ["dress shoes", "oxford", "derby"],
    "running shoes":  ["running shoes", "trainers", "runners"],
    "tank top":       ["tank top", "tank", "tanktop", "camisole"],
    "crop top":       ["crop top", "cropped top"],
    "rash guard":     ["rash guard", "rashguard", "swim shirt"],
    "slip-on":        ["slip-on", "slip on"],
    "t-shirt":        ["t-shirt", "tshirt", "tee"],
    "sweater":        ["sweater", "jumper", "knit"],
    "hoodie":         ["hoodie", "hooded sweatshirt"],
    "puffer":         ["puffer", "puffer jacket", "padded jacket"],
    "parka":          ["parka", "anorak"],
    "boots":          ["boots", "boot", "booties"],
    "sneakers":       ["sneakers", "trainers", "athletic shoes"],
}


def get_category_terms(cat_en: str) -> list[str]:
    """영어 카테고리 값 → SQL/정규식 검색 term 목록. 미등록 카테고리는 그 값 자체만 반환."""
    return CATEGORY_SYNONYMS.get(cat_en, [cat_en])


# ── 가격 ──────────────────────────────────────────────────────────────
# "10만원 이하", "5만 원 이상", "50,000원 이하", "under $50", "5~10만원" 등을 인식.
# Note: Item.price 는 USD. 프론트가 ×1,300 으로 KRW 표시 → 여기서도 KRW 입력을 /1300 변환.
_PRICE_PATTERNS = [
    # 범위: "5~10만원" / "5만~10만원" / "5만원~10만원"
    (re.compile(r"(\d+)\s*만?\s*원?\s*[~\-−]\s*(\d+)\s*만\s*원?"),
     lambda m: ("price_range_krw", int(m.group(1)) * 10000, int(m.group(2)) * 10000)),
    # "10만원 이하" / "10만 원 이하" / "10만원대 이하"
    (re.compile(r"(\d+)\s*만\s*원?\s*(?:대)?\s*(?:이하|미만|아래)"),
     lambda m: ("price_max_krw", int(m.group(1)) * 10000)),
    # "5만원 이상" / "5만 원 이상"
    (re.compile(r"(\d+)\s*만\s*원?\s*(?:대)?\s*(?:이상|초과|위)"),
     lambda m: ("price_min_krw", int(m.group(1)) * 10000)),
    # "50,000원 이하" (쉼표 포함 숫자 또는 그냥 숫자)
    (re.compile(r"(\d{1,3}(?:,\d{3})+|\d{5,})\s*원\s*(?:이하|미만)"),
     lambda m: ("price_max_krw", int(m.group(1).replace(",", "")))),
    (re.compile(r"(\d{1,3}(?:,\d{3})+|\d{5,})\s*원\s*(?:이상|초과)"),
     lambda m: ("price_min_krw", int(m.group(1).replace(",", "")))),
    # 영어: "under $50" / "$50 이하"
    (re.compile(r"under\s*\$\s*(\d+)", re.I),
     lambda m: ("price_max_usd", float(m.group(1)))),
    (re.compile(r"\$\s*(\d+)\s*(?:이하|미만)"),
     lambda m: ("price_max_usd", float(m.group(1)))),
]

KRW_PER_USD = 1300.0                       # 프론트 표시 환산율과 같음 (index.html price KRW)


# ── 한국어 단어 경계 매칭 ────────────────────────────────────────────
# 1글자 키(진·탑·티·힐) 가 "진주"·"사진"·"탑승" 같은 합성어 안에 걸리는 걸 방지.
# 2글자 이상은 그냥 substring — 합성 위험이 훨씬 낮고, 자연 질의가 "검정색 셔츠" 처럼 공백 없는 조합을 잘 씀.
@lru_cache(maxsize=256)
def _ko_search(key: str) -> re.Pattern:
    """1글자면 좌우 비한글 경계, 2글자+ 면 그대로 substring 정규식."""
    if len(key) == 1:
        return re.compile(rf"(?<![가-힣]){re.escape(key)}(?![가-힣])")
    return re.compile(re.escape(key))


def _find_ko(key: str, text: str) -> bool:
    return bool(_ko_search(key).search(text))


def _consume_ko(key: str, text: str) -> str:
    """매칭된 키를 공백으로 치환 — 짧은 키의 중복 매칭 방지."""
    return _ko_search(key).sub(" ", text)


def parse(query: str) -> dict:
    """자연어 검색어 → {price, colors, categories, labels}.

    원본 질의는 수정하지 않는다 (의미 검색은 full query 가 더 정확).
    SQL 필터는 추출된 값으로만 걸고, 임베딩은 원본 그대로 쓴다.
    """
    if not query:
        return {"colors": [], "categories": [], "price": {}, "labels": {"colors": [], "categories": []}}
    out: dict = {"colors": [], "categories": [], "price": {}}
    # 가격 — 여러 조건을 OR 로 쌓음 (예: "10만원 이하 5만원 이상")
    for pat, extract in _PRICE_PATTERNS:
        for m in pat.finditer(query):
            result = extract(m)
            key = result[0]
            if key == "price_range_krw":
                lo, hi = result[1], result[2]
                out["price"].setdefault("min_usd", lo / KRW_PER_USD)
                out["price"].setdefault("min_krw", lo)
                out["price"].setdefault("max_usd", hi / KRW_PER_USD)
                out["price"].setdefault("max_krw", hi)
            elif key == "price_max_krw":
                value = result[1]
                out["price"].setdefault("max_usd", value / KRW_PER_USD)
                out["price"].setdefault("max_krw", value)
            elif key == "price_min_krw":
                value = result[1]
                out["price"].setdefault("min_usd", value / KRW_PER_USD)
                out["price"].setdefault("min_krw", value)
            elif key == "price_max_usd":
                value = result[1]
                out["price"].setdefault("max_usd", value)
                out["price"].setdefault("max_krw", round(value * KRW_PER_USD))
    # 색 · 카테고리 — 가장 긴 키부터 매칭하고 **매칭된 부분을 질의에서 제거** 하여 짧은 키가 중복 매칭되지 않게.
    # 예: "청바지" → "jeans" 1개 (shorter "바지" → pants 가 덧붙지 않음). "가죽자켓" → "leather jacket" 1개.
    # 1글자 키는 단어 경계 검사 (위 _ko_search).
    remaining = query
    for ko in sorted(COLOR_MAP, key=len, reverse=True):
        if _find_ko(ko, remaining) and COLOR_MAP[ko] not in out["colors"]:
            out["colors"].append(COLOR_MAP[ko])
            out[f"__ko_color_{COLOR_MAP[ko]}"] = ko             # 내부 추적 (아래 ko_labels 생성용)
            remaining = _consume_ko(ko, remaining)
    for ko in sorted(CATEGORY_MAP, key=len, reverse=True):
        if _find_ko(ko, remaining) and CATEGORY_MAP[ko] not in out["categories"]:
            out["categories"].append(CATEGORY_MAP[ko])
            out[f"__ko_cat_{CATEGORY_MAP[ko]}"] = ko
            remaining = _consume_ko(ko, remaining)
    # 사람이 읽을 라벨: 매칭에 쓴 한국어 그대로 (프론트 안내용)
    out["labels"] = {
        "colors": [out.pop(f"__ko_color_{c}", c) for c in out["colors"]],
        "categories": [out.pop(f"__ko_cat_{c}", c) for c in out["categories"]],
    }
    return out


def has_filters(parsed: dict) -> bool:
    """SQL 필터로 쓸 만한 추출이 하나라도 있는지."""
    return bool(parsed.get("colors") or parsed.get("categories") or parsed.get("price", {}))


# ── 단어 경계 판정 (services/filter_index.py 마스크가 이 규칙을 그대로 쓴다) ──────
# 부분 문자열 "red" 는 "shredded"·"Fred" 도 잡는다. 부분 문자열은 빠른 사전 거름으로만 쓰고,
# 실제 포함 판정은 Python `\b` 정규식으로 한다.
@lru_cache(maxsize=1024)
def term_re(term: str) -> re.Pattern:
    r"""\bterm\b, 대소문자 무시, 캐시. 하이픈 포함 어휘(t-shirt, slip-on)도 안전."""
    # `\b` 는 word-char(\w) 경계. "t-shirt" 는 `\bt-shirt\b` 로 OK.
    return re.compile(rf"\b{re.escape(term)}\b", re.I)


def term_matches(text: str | None, term: str) -> bool:
    """`text` 에 `term` 이 단어 경계로 나오면 True. None/빈 문자열 → False."""
    return bool(text and term_re(term).search(text))


def item_matches_filters(parsed: dict, title: str | None,
                         description: str | None = None, category: str | None = None) -> bool:
    """추출된 color/category 가 단어 경계로 하나라도 맞으면 True.

    - 색: title + description (H&M 은 설명에만 색 표기 많음)
    - 카테고리: title + category 만 (description 은 "pair with jeans"·"dress up" 등 상품 종류와
      무관한 문맥으로 false positive 많음 — 리뷰 피드백 반영).

    가격은 라우터에서 이미 SQL `Item.price <=` 로 걸렀다 — 여기선 체크 불필요.
    """
    if parsed.get("colors"):
        if not any(term_matches(title, c) or term_matches(description, c) for c in parsed["colors"]):
            return False
    if parsed.get("categories"):
        for cat_en in parsed["categories"]:
            for term in get_category_terms(cat_en):
                if term_matches(title, term) or term_matches(category, term):
                    break
            else:
                continue           # 이 카테고리의 어떤 동의어도 못 맞음 → 다음 카테고리 확인
            return True            # 하나의 카테고리 매칭 OK → 통과 (복수 카테고리는 OR)
        return False
    return True
