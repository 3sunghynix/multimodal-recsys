"""Query Understanding (보너스 과제 1): 자연어 검색어 → 가격 · 색 · 카테고리 자동 추출.

규칙 기반이라 재현 100% — LLM · 외부 호출 없음. 미매칭은 조용히 빈 리스트로 (파싱 실패가 검색을 막지 않음).
"""
import pytest

from app.services.query_parser import (
    get_category_terms, has_filters, item_matches_filters, parse, term_matches,
)


def test_empty_or_none_returns_empty_result():
    for q in ("", None):
        r = parse(q)
        assert r["colors"] == [] and r["categories"] == [] and r["price"] == {}
        assert not has_filters(r)


# ── 가격 ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("q, expected_krw", [
    ("10만원 이하", 100000),
    ("10만 원 이하", 100000),
    ("5만원대 이하", 50000),
    ("50,000원 이하", 50000),
    ("50000원 이하", 50000),
    ("100000원 미만", 100000),
])
def test_price_upper_bound(q, expected_krw):
    r = parse(q)
    assert r["price"]["max_krw"] == expected_krw
    assert r["price"]["max_usd"] == pytest.approx(expected_krw / 1300, rel=1e-6)


@pytest.mark.parametrize("q, expected_krw", [
    ("5만원 이상", 50000),
    ("5만 원 이상", 50000),
    ("50,000원 이상", 50000),
])
def test_price_lower_bound(q, expected_krw):
    r = parse(q)
    assert r["price"]["min_krw"] == expected_krw


def test_price_range_both_bounds():
    r = parse("5만원 이상 10만원 이하")
    assert r["price"]["min_krw"] == 50000 and r["price"]["max_krw"] == 100000


@pytest.mark.parametrize("q", ["5~10만원", "5만~10만원", "5만원~10만원", "5-10만원"])
def test_price_range_shorthand(q):
    """리뷰 반영: 'A~B만원' 패턴 (예: '5~10만원 운동화')."""
    r = parse(q)
    assert r["price"]["min_krw"] == 50000 and r["price"]["max_krw"] == 100000


def test_price_usd_english():
    r = parse("under $50 black dress")
    assert r["price"]["max_usd"] == pytest.approx(50.0)
    assert r["price"]["max_krw"] == round(50.0 * 1300)


# ── 색 ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("q, expected", [
    ("검정 니트", ["black"]),
    ("검은색 티셔츠", ["black"]),
    ("블랙 원피스", ["black"]),
    ("화이트 셔츠", ["white"]),
    ("네이비 블레이저", ["navy"]),
    ("하늘색 셔츠", ["light blue"]),
])
def test_color_extraction(q, expected):
    r = parse(q)
    assert r["colors"] == expected


def test_color_label_preserves_korean():
    """labels 는 사용자가 입력한 한국어 그대로 (프론트 안내 자연스럽게)."""
    r = parse("검정 니트")
    assert r["labels"]["colors"] == ["검정"]


def test_multiple_colors_both_captured():
    r = parse("검정 또는 화이트 티")
    assert set(r["colors"]) == {"black", "white"}


# ── 카테고리 ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("q, expected", [
    ("검정 니트", ["knit sweater"]),
    ("원피스 추천", ["dress"]),
    ("청바지", ["jeans"]),
    ("후드티", ["hoodie"]),
    ("운동화", ["sneakers"]),
    ("가죽자켓", ["leather jacket"]),
])
def test_category_extraction(q, expected):
    r = parse(q)
    assert r["categories"] == expected


def test_category_longest_match_first():
    """하이 웨이스트 '청바지' vs '진' — 더 긴 '청바지' 가 우선 매칭 → 'jeans' 1개만."""
    r = parse("청바지")
    assert r["categories"] == ["jeans"]


# ── 1글자 키 오탐 방지 (리뷰 피드백 1) ─────────────────────────────────
# "진·탑·티·힐" 등 1글자 키는 **단어 경계** (양쪽 비한글) 에서만 매칭.

@pytest.mark.parametrize("q", [
    "진주 귀걸이",        # 진 ⊂ 진주 — 합성어, jeans 아님
    "사진 찍기 좋은 원피스",   # 진 ⊂ 사진
    "진한 파랑 셔츠",      # 진 ⊂ 진한
])
def test_single_char_key_not_matched_inside_compound(q):
    r = parse(q)
    assert "jeans" not in r["categories"], f"잘못 매칭됨: {q} → {r}"


def test_single_char_key_still_matched_at_boundary():
    """1글자 키라도 공백/문자열 끝으로 둘러싸이면 정상 매칭 (후속 호환)."""
    r = parse("진 티셔츠")
    # "진" (jeans) 와 "티" (t-shirt) 모두 경계라 잡힘
    assert "jeans" in r["categories"]
    assert "t-shirt" in r["categories"]


def test_price_doesnt_shadow_boundary():
    """'사진 찍기 좋은 원피스' → 원피스 (dress) 만, jeans 아님."""
    r = parse("사진 찍기 좋은 원피스")
    assert r["categories"] == ["dress"]


# ── 종합 ───────────────────────────────────────────────────────────────

def test_full_query_price_color_category():
    r = parse("10만원 이하 검정 니트")
    assert r["price"]["max_krw"] == 100000
    assert r["colors"] == ["black"]
    assert r["categories"] == ["knit sweater"]
    assert r["labels"] == {"colors": ["검정"], "categories": ["니트"]}
    assert has_filters(r)


def test_free_text_without_filters_returns_empty():
    """매칭되는 단어가 없으면 빈 결과 — 기본 검색이 그대로 돈다."""
    r = parse("뭐 재밌는 거 없나")
    assert r["colors"] == [] and r["categories"] == [] and r["price"] == {}
    assert not has_filters(r)


# ── 카테고리 동의어 (리뷰 피드백 2) ────────────────────────────────────

def test_category_synonyms_expand_knit_sweater():
    """'니트' → ['knit sweater', 'knit', 'sweater', 'jumper', 'pullover']"""
    terms = get_category_terms("knit sweater")
    assert "jumper" in terms and "pullover" in terms and "knit" in terms


def test_category_synonyms_default_to_single_term():
    """동의어 등록 안 된 카테고리는 그 값 그대로 하나."""
    assert get_category_terms("dress") == ["dress"]


# ── 단어 경계 재검증 (리뷰 피드백 2) ───────────────────────────────────

@pytest.mark.parametrize("text, term, expected", [
    ("red dress", "red", True),
    ("shredded denim", "red", False),            # 'red' ⊂ 'shredded' — False
    ("Fred's shirt", "red", False),              # 'red' ⊂ 'Fred'
    ("sports bra", "bra", True),
    ("bracelet", "bra", False),                  # 'bra' ⊂ 'bracelet'
    ("fancy brand", "bra", False),               # 'bra' ⊂ 'brand'
    ("business suit", "suit", True),
    ("swimsuit set", "suit", False),             # 'suit' ⊂ 'swimsuit'
    ("white t-shirt", "t-shirt", True),
    ("sweatshirt", "t-shirt", False),            # 't-shirt' 하이픈 포함 단어 경계
    ("slip-on sneakers", "slip-on", True),
    (None, "anything", False),
    ("", "anything", False),
])
def test_term_matches_word_boundary(text, term, expected):
    """리뷰 반영: ILIKE '%red%' 가 'shredded' 를 잡는 문제 → `\\b단어\\b` 로 재검증."""
    assert term_matches(text, term) is expected


def test_item_matches_filters_color_requires_word_boundary():
    """상품 제목 'Fred's dress' 는 색 'red' 가 **없는 것** 으로 판정."""
    parsed = parse("빨간 원피스")
    assert not item_matches_filters(parsed, "Fred's dress", None, None)


def test_item_matches_filters_color_in_description():
    """색이 title 에 없고 description 에만 있어도 통과 (H&M 데이터 패턴)."""
    parsed = parse("검정 원피스")
    assert item_matches_filters(parsed, "Classic A-line dress", "Elegant black dress for evening", None)


def test_item_matches_filters_category_via_synonym():
    """'니트' 쿼리 → 상품 제목이 'jumper' 이어도 매칭 (동의어)."""
    parsed = parse("검정 니트")
    assert item_matches_filters(parsed, "black jumper", None, None)


def test_item_matches_filters_category_ignores_description():
    """리뷰 반영: 카테고리는 title · category 만 — description 의 'pair with jeans' 류 오탐 방지."""
    parsed = parse("청바지")
    # 제목에 jeans 없고 설명에만 있어도 통과 안 됨 (너무 느슨해서 1.5만 건 들어온 사례)
    assert not item_matches_filters(parsed, "Red belt with buckle", "Pair with jeans and a tee", "Belt")
    # title 에 jeans 있으면 당연히 통과
    assert item_matches_filters(parsed, "Classic blue jeans", "any desc", None)
    # category 열에 있어도 통과
    assert item_matches_filters(parsed, "Slim-fit denim", None, "Jeans > Slim")


def test_item_matches_filters_color_still_uses_description():
    """색은 description 에 있어도 통과 유지 (H&M 데이터 패턴, PR #99 리뷰 1 반영)."""
    parsed = parse("검정 드레스")
    # 색은 설명, 카테고리는 제목 — 둘 다 어느 한 쪽은 title/category 에 있어야 함.
    assert item_matches_filters(parsed, "Classic A-line dress", "Elegant black dress for evening", None)


def test_item_matches_filters_rejects_mismatch():
    parsed = parse("빨간 니트")
    assert not item_matches_filters(parsed, "blue sweater", None, None)             # 색 불일치
    assert not item_matches_filters(parsed, "red jeans", None, None)                # 카테고리 불일치


def test_high_heel_compound_matched():
    """리뷰 반영: '힐' 1글자 경계 규칙 때문에 '하이힐' 이 모두 안 걸림 → GLOSSARY 명시 등록."""
    r = parse("검정 하이힐")
    assert "heels" in r["categories"]
    assert r["colors"] == ["black"]
