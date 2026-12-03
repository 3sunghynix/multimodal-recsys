"""Query Understanding (보너스 과제 1): 한국어/영어 자연어 검색어에서 가격 · 색상 · 카테고리 자동 추출.

예: "10만원 이하 검정 니트" → {price_max: 100000, colors: [black], categories: [knit sweater]}

설계 원칙:
  · 규칙 기반 (LLM 불필요) — 재현 가능, 빠름, 비용 0
  · translate_ko.GLOSSARY 를 재사용 (색상/카테고리 어휘 중복 금지)
  · 추출된 필터는 SQL 로 사전 필터링 (Item.title / Item.category ILIKE), 의미 검색은 원본 질의 그대로
  · 실패 모드: 추출 못 해도 기본 검색은 계속 됨 (화면은 빈 parsed 로 안내만 생략)

통합 지점: routers/search.py 가 q 파싱 → allowed_ids 로 catalog_index 마스킹.
"""
from __future__ import annotations

import re

from .translate_ko import GLOSSARY

# ── 색상 ──────────────────────────────────────────────────────────────
# GLOSSARY 의 색 섹션 영어 값. 소문자로 Item.title ILIKE 매칭.
_COLOR_EN = {
    "black", "white", "red", "blue", "navy", "gray", "beige", "brown", "green",
    "yellow", "pink", "purple", "khaki", "ivory", "orange", "gold", "silver",
    "light blue",
}
COLOR_MAP: dict[str, str] = {ko: en for ko, en in GLOSSARY.items() if en in _COLOR_EN}

# ── 카테고리 (상품 종류) ──────────────────────────────────────────────
# 카테고리/상품 종류 영어 값. Item.title 이나 Item.category 에 ILIKE 매칭.
_CATEGORY_EN = {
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
CATEGORY_MAP: dict[str, str] = {ko: en for ko, en in GLOSSARY.items() if en in _CATEGORY_EN}

# ── 가격 ──────────────────────────────────────────────────────────────
# "10만원 이하", "5만 원 이상", "50,000원 이하", "under $50" 등을 인식.
# 큰 단위부터: "~만원 이하" → price_max, "~만원 이상" → price_min, 범위 "A~B만원".
# Note: Item.price 는 USD (dev_subset 기준). 프론트가 ×1,300 으로 KRW 표시 → 여기서도 KRW 입력을 /1300 변환.
_PRICE_PATTERNS = [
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


def parse(query: str) -> dict:
    """자연어 검색어 → {price_max, price_min, colors, categories}. 값은 USD (서버 Item.price 단위).

    사람이 읽는 라벨은 기호로:
      {"price": {"max": 100000, "max_krw": 100000}, "colors": ["검정"], "categories": ["니트"]}

    원본 질의는 수정하지 않는다 (의미 검색은 full query 가 더 정확 — translate_ko 가 색/카테고리까지 번역).
    SQL 필터는 추출된 값으로만 걸고, 임베딩은 원본 그대로 쓴다.
    """
    if not query:
        return {"colors": [], "categories": [], "price": {}}
    out: dict = {"colors": [], "categories": [], "price": {}}
    # 가격 — 여러 조건을 OR 로 쌓음 (예: "10만원 이하 5만원 이상")
    for pat, extract in _PRICE_PATTERNS:
        for m in pat.finditer(query):
            key, value = extract(m)
            if key == "price_max_krw":
                out["price"]["max_usd"] = value / KRW_PER_USD
                out["price"]["max_krw"] = value
            elif key == "price_min_krw":
                out["price"]["min_usd"] = value / KRW_PER_USD
                out["price"]["min_krw"] = value
            elif key == "price_max_usd":
                out["price"].setdefault("max_usd", value)
                out["price"].setdefault("max_krw", round(value * KRW_PER_USD))
    # 색 · 카테고리 — 가장 긴 키부터 매칭하고 **매칭된 부분을 질의에서 제거** 하여 짧은 키가 중복 매칭되지 않게.
    # 예: "청바지" → "jeans" 1개 (shorter "바지" → pants 가 덧붙지 않음). "가죽자켓" → "leather jacket" 1개.
    remaining = query
    for ko in sorted(COLOR_MAP, key=len, reverse=True):
        if ko in remaining and COLOR_MAP[ko] not in out["colors"]:
            out["colors"].append(COLOR_MAP[ko])
            out[f"__ko_color_{COLOR_MAP[ko]}"] = ko             # 내부 추적 (아래 ko_labels 생성용)
            remaining = remaining.replace(ko, " ")
    for ko in sorted(CATEGORY_MAP, key=len, reverse=True):
        if ko in remaining and CATEGORY_MAP[ko] not in out["categories"]:
            out["categories"].append(CATEGORY_MAP[ko])
            out[f"__ko_cat_{CATEGORY_MAP[ko]}"] = ko
            remaining = remaining.replace(ko, " ")
    # 사람이 읽을 라벨: 매칭에 쓴 한국어 그대로 (프론트 안내용)
    out["labels"] = {
        "colors": [out.pop(f"__ko_color_{c}", c) for c in out["colors"]],
        "categories": [out.pop(f"__ko_cat_{c}", c) for c in out["categories"]],
    }
    return out


def has_filters(parsed: dict) -> bool:
    """SQL 필터로 쓸 만한 추출이 하나라도 있는지."""
    return bool(parsed.get("colors") or parsed.get("categories") or parsed.get("price", {}))
