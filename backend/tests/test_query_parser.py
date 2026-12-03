"""Query Understanding (보너스 과제 1): 자연어 검색어 → 가격 · 색 · 카테고리 자동 추출.

규칙 기반이라 재현 100% — LLM · 외부 호출 없음. 미매칭은 조용히 빈 리스트로 (파싱 실패가 검색을 막지 않음).
"""
import pytest

from app.services.query_parser import has_filters, parse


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
