"""검색 Query Understanding 필터(색 · 카테고리 · 가격)의 메모리 마스크.

예전에는 필터가 있는 질의마다 SQL ILIKE로 상품 10만 개의 제목 · 설명(약 95MB)을 훑고 Python 정규식으로 다시 확인했다.
그 SQL 한 번이 약 290ms라 필터 질의 p95가 694ms(명세 200ms)까지 올라갔다.

색 · 카테고리 어휘는 query_parser에 고정되어 있으므로 단어마다 "이 상품에 단어 경계로 나오는가" 마스크를
카탈로그 색인(CatalogIndex) 순서대로 한 번만 만들어 두고, 질의 때는 numpy 논리 연산만 한다.
판정 규칙은 query_parser.item_matches_filters와 같다.
  색:       제목 또는 설명에 단어 경계로 나옴
  카테고리: 제목 또는 category에 나옴 (동의어 중 하나라도)
  가격:     SQL 비교와 같음 (가격 없는 상품은 가격 조건에 걸리지 않음)

마스크는 색인 객체에 붙어 있어서 카탈로그가 바뀌어 색인을 다시 만들면 함께 다시 만들어진다.
규모: 단어 약 90개 × 상품 10만 × 1바이트 ≈ 10MB. 만드는 데 수 초 — 서버 시작 때 색인과 함께 미리 만든다.
"""
import threading

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Item
from .catalog_index import CatalogIndex
from .query_parser import _CATEGORY_EN, _COLOR_EN, _term_re, get_category_terms

_lock = threading.Lock()


class FilterMasks:
    def __init__(self, n: int):
        self.n = n
        self.price = np.full(n, np.nan)          # 가격 없으면 NaN → 어떤 비교에도 False (SQL NULL과 같음)
        self.color: dict[str, np.ndarray] = {}   # 색 단어 → 제목 · 설명에 나오는 상품
        self.cat: dict[str, np.ndarray] = {}     # 카테고리 단어(동의어 포함) → 제목 · category에 나오는 상품

    def text_mask(self, parsed: dict) -> np.ndarray:
        """색 조건(하나라도) AND 카테고리 조건(하나라도). 없으면 전부 True."""
        m = np.ones(self.n, bool)
        if parsed.get("colors"):
            m &= np.logical_or.reduce([self.color[c] for c in parsed["colors"]])
        if parsed.get("categories"):
            m &= np.logical_or.reduce([self.cat[t] for c in parsed["categories"] for t in get_category_terms(c)])
        return m

    def price_mask(self, parsed: dict) -> np.ndarray:
        m = np.ones(self.n, bool)
        p = parsed.get("price") or {}
        with np.errstate(invalid="ignore"):
            if "max_usd" in p:
                m &= self.price <= p["max_usd"]
            if "min_usd" in p:
                m &= self.price >= p["min_usd"]
        return m


def _hits(texts: list[str], term: str) -> np.ndarray:
    """소문자 텍스트 목록에서 term이 단어 경계로 나오는 위치. 부분 문자열 검사(C 속도)로 먼저 거르고 정규식은 후보에만."""
    t, rx = term.lower(), _term_re(term)
    return np.fromiter((t in s and rx.search(s) is not None for s in texts), bool, count=len(texts))


def _scan(db: Session, ix: CatalogIndex, fm: FilterMasks, colors, cat_terms, with_price: bool) -> None:
    """상품 텍스트를 한 번 읽어 주어진 단어들의 마스크를 채운다. 색인에 없는 상품(임베딩 없음)은 건너뛴다."""
    pos_of = {int(i): p for p, i in enumerate(ix.ids.tolist())}
    pos, color_txt, cat_txt, prices = [], [], [], []
    stmt = select(Item.id, Item.title, Item.description, Item.category, Item.price)
    for iid, title, desc, cat, price in db.execute(stmt.execution_options(yield_per=5000)):
        p = pos_of.get(iid)
        if p is None:
            continue
        pos.append(p)
        title = (title or "").lower()
        if colors:
            color_txt.append(f"{title}\n{(desc or '').lower()}")    # 줄바꿈으로 이어 붙여 두 필드에 걸친 오탐을 막는다
        if cat_terms:
            cat_txt.append(f"{title}\n{(cat or '').lower()}")
        prices.append(np.nan if price is None else float(price))
    pos = np.asarray(pos, np.int64)
    if with_price:
        fm.price[pos] = prices
    for c in colors:
        m = np.zeros(fm.n, bool)
        m[pos] = _hits(color_txt, c)
        fm.color[c] = m
    for t in cat_terms:
        m = np.zeros(fm.n, bool)
        m[pos] = _hits(cat_txt, t)
        fm.cat[t] = m


def get_masks(db: Session, ix: CatalogIndex, parsed: dict | None = None) -> FilterMasks:
    """색인의 필터 마스크. 처음이면 고정 어휘 전체를 만들고, 어휘 밖 단어가 오면 그 단어만 더 만든다."""
    with _lock:
        fm = ix._filters
        if fm is None:
            fm = FilterMasks(len(ix))
            cat_terms = sorted({t for c in _CATEGORY_EN for t in get_category_terms(c)})
            _scan(db, ix, fm, sorted(_COLOR_EN), cat_terms, with_price=True)
            ix._filters = fm
        if parsed:
            colors = [c for c in parsed.get("colors", []) if c not in fm.color]
            terms = sorted({t for c in parsed.get("categories", []) for t in get_category_terms(c)} - fm.cat.keys())
            if colors or terms:
                _scan(db, ix, fm, colors, terms, with_price=False)
        return fm
