"""검색 필터 메모리 마스크(services/filter_index.py)가 예전 판정(query_parser.item_matches_filters + SQL 가격 비교)과 같은지."""
import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app.models import Item
from app.services import catalog_index, filter_index
from app.services.query_parser import item_matches_filters, parse

ROWS = [  # title, description, category, price
    ("Black Dress", None, "Women > Dress", 50.0),
    ("Shredded jeans", "distressed denim", "Men > Jeans", 40.0),          # red가 shredded 안에만 → 아님
    ("Summer top", "Soft fabric in light blue", "Women > Top", 20.0),     # 색은 설명에만
    ("Linen shirt", "pair with a dress", "Men > Shirt", None),            # dress는 설명에만 → 카테고리 아님, 가격 없음
    ("Cotton T-shirt", "white cotton tee", "Men > T-shirt", 15.0),       # t-shirt 안의 shirt도 단어 경계로 맞음
    ("Knit jumper", "red wool", "Women > Sweater", 90.0),
    ("Red sneakers", None, "Shoes", 70.0),
    ("Plain coat", "black", "Women > Coat", 120.0),
]
QUERIES = ["검정 드레스", "빨간", "파란", "하늘색 상의", "셔츠", "니트", "10만원 이하 검정", "5만원 이상", "흰색 티셔츠", "빨간 운동화"]


@pytest.fixture()
def db(tmp_path):
    engine = app_db.make_engine(f"sqlite:///{tmp_path / 'f.db'}")
    app_db.init_db(engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with Session() as s:
        for i, (t, d, c, p) in enumerate(ROWS):
            v = np.zeros(4, np.float32)
            v[i % 4] = 1
            s.add(Item(source="amazon", source_item_id=str(i), title=t, description=d, category=c, price=p,
                       text_embedding=v.tolist()))
        s.add(Item(source="amazon", source_item_id="noemb", title="Black Dress twin", category="Dress"))  # 임베딩 없음 → 색인 밖
        s.commit()
        catalog_index.invalidate()
        yield s
    catalog_index.invalidate()


def _expected(parsed, ix, db):
    by_id = {it.id: it for it in db.query(Item).all()}
    out = []
    for iid in ix.ids.tolist():
        it = by_id[iid]
        ok = item_matches_filters(parsed, it.title, it.description, it.category)
        pr = parsed["price"]
        if "max_usd" in pr:
            ok &= it.price is not None and it.price <= pr["max_usd"]
        if "min_usd" in pr:
            ok &= it.price is not None and it.price >= pr["min_usd"]
        out.append(ok)
    return np.array(out)


@pytest.mark.parametrize("q", QUERIES)
def test_masks_match_old_rules(db, q):
    parsed = parse(q)
    ix = catalog_index.get_index(db)
    fm = filter_index.get_masks(db, ix, parsed)
    got = fm.price_mask(parsed) & fm.text_mask(parsed)
    assert got.tolist() == _expected(parsed, ix, db).tolist()


def test_masks_built_once_per_index(db):
    ix = catalog_index.get_index(db)
    fm = filter_index.get_masks(db, ix)
    assert filter_index.get_masks(db, ix, parse("검정 드레스")) is fm
    assert len(fm.price) == len(ix) == len(ROWS)           # 임베딩 없는 상품은 색인 밖


def test_masks_same_when_scanned_in_small_chunks(db, monkeypatch):
    """#115 리뷰: 메모리를 아끼려고 SCAN_CHUNK개씩 판정 — 청크 경계가 있어도 결과가 같다."""
    ix = catalog_index.get_index(db)
    whole = filter_index.get_masks(db, ix)
    monkeypatch.setattr(filter_index, "SCAN_CHUNK", 3)
    ix._filters = None
    chunked = filter_index.get_masks(db, ix)
    assert chunked is not whole
    np.testing.assert_array_equal(chunked.price, whole.price)
    for t in whole.color:
        assert chunked.color[t].tolist() == whole.color[t].tolist()
    for t in whole.cat:
        assert chunked.cat[t].tolist() == whole.cat[t].tolist()
