"""scripts/export_ranker_impressions: 추천 요청의 item_ids를 노출로 펼치고 같은 request_id 이벤트로 라벨을 붙인다."""
import uuid

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db import Base
from app.models import Event, Item, RecommendRequest, User
from scripts.export_ranker_impressions import impressions, main, summary


def _db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    db = Session(engine)
    db.add_all([Item(id=i, source="hm", source_item_id=str(i), title=f"i{i}", price=1.0) for i in range(1, 6)])
    db.add_all([User(id=1, source="sim"), User(id=2, source="sim")])
    db.flush()
    r1, r2, r3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    db.add_all([RecommendRequest(request_id=r1, user_id=1, k=3, item_ids=[1, 2, 3], session_id="log1m:c0:s0"),
                RecommendRequest(request_id=r2, user_id=2, k=2, item_ids=[4, 5], session_id="log1m:c1:s0"),
                RecommendRequest(request_id=r3, user_id=1, k=2, item_ids=[1, 2], session_id="other:c0:s0")])
    db.flush()
    db.add_all([Event(user_id=1, item_id=2, type="click", request_id=r1, position=2, session_id="log1m:c0:s0"),
                Event(user_id=1, item_id=2, type="add_to_cart", request_id=r1, session_id="log1m:c0:s0"),
                Event(user_id=1, item_id=2, type="purchase", request_id=r1, session_id="log1m:c0:s0"),
                Event(user_id=2, item_id=4, type="view", request_id=r2, position=1, session_id="log1m:c1:s0"),
                # setup 구매는 라벨이 아니다
                Event(user_id=2, item_id=5, type="purchase", request_id=r2, is_setup=True, session_id="log1m:c1:s0"),
                Event(user_id=1, item_id=1, type="click", request_id=r3, position=1, session_id="other:c0:s0")])
    db.commit()
    return db, r1


def test_impressions_expand_requests_and_label_clicks():
    db, r1 = _db()
    df = impressions(db, ["log1m"])
    assert len(df) == 5 and set(df.session_id) == {"log1m:c0:s0", "log1m:c1:s0"}
    hit = df[(df.request_id == str(r1)) & (df.item_id == 2)].iloc[0]
    assert hit.position == 2 and hit.clicked == 1 and hit.carted == 1 and hit.purchased == 1
    assert df.clicked.sum() == 1 and df.purchased.sum() == 1          # setup 구매 · 다른 실행 클릭 제외
    assert len(impressions(db)) == 7                                    # run-id 없으면 전체
    neg = impressions(db, ["log1m"], negatives_only=True)
    assert len(neg) == 4 and neg.clicked.sum() == 0


def test_summary_counts_and_position_ctr(tmp_path):
    db, _ = _db()
    info = summary(impressions(db, ["log1m"]), ["log1m"], tmp_path / "x.parquet")
    assert info["impressions"] == 5 and info["negatives"] == 4 and info["clicked"] == 1
    assert info["by_position_ctr"][2] == 0.5 and info["requests"] == 2


def test_main_writes_csv_and_summary(tmp_path, monkeypatch):
    db, _ = _db()
    import app.db as app_db
    monkeypatch.setattr(app_db, "SessionLocal", lambda: db)
    out = tmp_path / "imp.csv"
    info = main(["--run-id", "log1m", "--out", str(out)])
    assert out.exists() and out.with_suffix(".json").exists() and info["impressions"] == 5
