"""잠재 취향 (simulator/taste.py) — 작은 가짜 임베딩으로 수식 · 결정론 · 연결만 확인."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator import build_taste_embeddings as build
from simulator.config import load_config
from simulator.engine import preference_score
from simulator.persona_behavior import PersonaBehavior
from simulator.taste import TasteSpace, load_taste

CONFIG = load_config(Path(__file__).resolve().parents[1] / "personas.yaml")
SETTINGS = CONFIG["taste_model"]


def _space(seed=42, idiosyncrasy=0.0, **over):
    """두 무리: a:0..9 는 e0 근처, b:0..9 는 e1 근처 (8차원)."""
    rng = np.random.default_rng(0)
    rows, keys = [], []
    for group, axis in (("a", 0), ("b", 1)):
        for i in range(10):
            v = rng.normal(0, 0.05, 8)
            v[axis] += 1
            rows.append(v)
            keys.append(f"{group}:{i}")
    settings = {**SETTINGS, "idiosyncrasy": idiosyncrasy, **over}
    return TasteSpace(np.array(rows), keys, {"encoder": "fake", "shares_service_encoder": False}, settings, seed)


def _customer(history, cid="sim-x-0000"):
    return {"customer_id": cid, "initial_purchase_keys": history}


def test_taste_prefers_items_that_look_like_history():
    space = _space()
    c = _customer(["a:0", "a:1", "a:2"])
    near = [space.taste_affinity(c, f"a:{i}") for i in range(3, 10)]
    far = [space.taste_affinity(c, f"b:{i}") for i in range(10)]
    assert min(near) > max(far)
    assert all(0 <= x <= 1 for x in near + far)


def test_missing_item_is_neutral_and_counted():
    space = _space()
    assert space.taste_affinity(_customer(["a:0"]), "nope:1") == 0.5
    assert space.summary()["missing_item_embedding"] == 1


def test_customer_without_history_gets_a_fixed_random_taste():
    space = _space()
    c = _customer([], cid="sim-window-0001")
    first = [space.taste_affinity(c, f"a:{i}") for i in range(10)]
    again = [_space().taste_affinity(c, f"a:{i}") for i in range(10)]
    assert first == again                                            # 같은 seed · 고객이면 같은 취향
    assert space.summary()["customers_without_history_embedding"] == 1


def test_idiosyncrasy_makes_customers_with_same_history_differ():
    space = _space(idiosyncrasy=1.0)
    x = [space.taste_affinity(_customer(["a:0"], "sim-x-0001"), f"a:{i}") for i in range(10)]
    y = [space.taste_affinity(_customer(["a:0"], "sim-x-0002"), f"a:{i}") for i in range(10)]
    assert x != y


def test_idiosyncratic_affinity_is_fixed_per_customer_item():
    space = _space()
    c = _customer(["a:0"])
    values = [space.idiosyncratic_affinity(c, f"b:{i}") for i in range(10)]
    assert values == [space.idiosyncratic_affinity(c, f"b:{i}") for i in range(10)]
    assert all(0 <= v < 1 for v in values) and len(set(values)) == 10
    assert values != [_space(seed=7).idiosyncratic_affinity(c, f"b:{i}") for i in range(10)]


def test_blend_formula_and_shares():
    space = _space()
    spec = {"taste_share": 0.4}
    s_noise = SETTINGS["noise_share"]
    got = space.blend(0.5, {"taste_affinity": 1.0, "idiosyncratic_affinity": 0.0}, spec)
    assert got == pytest.approx((1 - 0.4 - s_noise) * 0.5 + 0.4)
    assert space.shares({}) == (SETTINGS["default_taste_share"], s_noise)


def test_preference_score_without_taste_is_unchanged_rule_score():
    """--taste-embeddings 가 없으면 예전과 완전히 같은 점수 (조건 a 재현)."""
    products = {"a:0": {"item_key": "a:0", "brand_norm": "x", "price": 10.0, "category": "c", "popularity_affinity": 0.7},
                "a:1": {"item_key": "a:1", "brand_norm": "y", "price": 30.0, "category": "c", "popularity_affinity": 0.2}}
    customer = {"customer_id": "sim-x-0000", "initial_purchase_keys": ["a:0"], "preferred_brands": ["x"],
                "budget": 20.0, "preferred_category": "c"}
    spec = {"preference_weights": {"brand_affinity": 0.5, "price_affinity": 0.3, "popularity_affinity": 0.2}}
    score, f, _ = preference_score(customer, products["a:1"], products, spec)
    assert score == pytest.approx(0.2 * 0.2) and "taste_affinity" not in f
    blended, g, _ = preference_score(customer, products["a:1"], products, {**spec, "taste_share": 0.3}, _space())
    assert {"taste_affinity", "idiosyncratic_affinity", "rule_score"} <= set(g)
    assert g["rule_score"] == pytest.approx(score) and 0 <= blended <= 1


def test_config_rejects_shares_over_one(tmp_path):
    text = (Path(__file__).resolve().parents[1] / "personas.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "p.yaml"
    bad.write_text(text.replace("  noise_share: 0.15", "  noise_share: 0.7"), encoding="utf-8")
    with pytest.raises(ValueError, match="taste_share"):
        load_config(bad)


def _write_dir(path, keys, dim=4, info=None):
    path.mkdir()
    np.save(path / "embeddings.npy", np.random.default_rng(1).normal(size=(len(keys), dim)).astype(np.float32))
    (path / "keys.json").write_text(json.dumps(keys))
    (path / "info.json").write_text(json.dumps(info if info is not None
                                               else {"encoder": "fake", "shares_service_encoder": False}))
    return path


def test_load_requires_encoder_provenance(tmp_path):
    assert load_taste(None, CONFIG, 42) is None
    with pytest.raises(ValueError, match="shares_service_encoder"):
        load_taste(_write_dir(tmp_path / "t", ["a:0", "a:1"], info={}), CONFIG, 42)


def test_load_falls_back_to_default_when_taste_model_missing(tmp_path):
    """PR #104 리뷰: 보정본 yaml 에 taste_model 섹션이 없어도 기본값으로 동작 (경고 1 회)."""
    config_no_taste = {k: v for k, v in CONFIG.items() if k != "taste_model"}
    directory = _write_dir(tmp_path / "t", ["a:0", "a:1"])
    with pytest.warns(UserWarning, match="taste_model 설정이 없어"):
        space = load_taste(directory, config_no_taste, 42)
    # 기본값으로 로드 성공 — 추후 호출 그대로 돌아감
    assert space is not None and space.settings["default_taste_share"] == 0.3


def test_calibrated_final_yaml_has_taste_model():
    """PR #104 리뷰 반영 확인: 보정본에도 taste_model 섹션이 있다 (명시적)."""
    cal_cfg = load_config(Path(__file__).resolve().parents[1] / "personas_calibrated_final.yaml")
    assert "taste_model" in cal_cfg
    assert cal_cfg["taste_model"]["noise_share"] + max(
        p.get("taste_share", cal_cfg["taste_model"]["default_taste_share"]) for p in cal_cfg["personas"]
    ) <= 1 + 1e-9


# ---- PersonaBehavior 연결 (test_persona_behavior 와 같은 작은 카탈로그) ----
@pytest.fixture
def catalog(tmp_path):
    rows, events = [], []
    for source, year in (("amazon", 2023), ("hm", 2020)):
        for i in range(8):
            rows.append(dict(source=source, item_id=i, source_item_id=f"{source}-{i}", brand_norm="a" if i < 4 else "b",
                             cat_target="Women", cat_type="Clothing", category_l1="여성", category_l2="상의",
                             category_l3="티셔츠", price=10.0 + i, price_source="real"))
            events.append(dict(source=source, item_id=i, split="train", feedback=1.0, ts=f"{year}-08-{i + 1:02d}", type="purchase"))
    pd.DataFrame(rows).to_parquet(tmp_path / "items.parquet")
    pd.DataFrame(events).to_parquet(tmp_path / "events.parquet")
    snap = {"kind": "simulator_db_item_snapshot_v1", "items": [
        dict(id=100 + n, source=r["source"], source_item_id=r["source_item_id"]) for n, r in enumerate(rows)]}
    (tmp_path / "db_items.json").write_text(json.dumps(snap))
    keys = [f"{r['source']}:{r['item_id']}" for r in rows][:-2]       # 2개는 사진 없음 → 중립
    _write_dir(tmp_path / "taste", keys)
    return tmp_path


def test_persona_behavior_with_taste_is_deterministic_and_reported(catalog):
    recs = [(p, "hm", f"hm-{i}") for p, i in enumerate(range(8), start=1)]
    make = lambda: PersonaBehavior(catalog, catalog / "db_items.json", 14, taste_dir=catalog / "taste")
    a, b = make(), make()
    assert [a.actions(ci, 0, recs) for ci in range(14)] == [b.actions(ci, 0, recs) for ci in range(14)]
    taste = a.summary()["taste"]
    assert taste["encoder"] == "fake" and taste["shares_service_encoder"] is False
    assert taste["lookups"] == 14 * 8 and taste["missing_item_embedding"] == 14 * 2
    assert PersonaBehavior(catalog, catalog / "db_items.json", 14).summary()["taste"] is None


# ---- 임베딩 빌더 ----
def test_from_service_marks_shared_encoder(tmp_path):
    v2 = tmp_path / "v2"
    v2.mkdir()
    pd.DataFrame({"row": [0, 1, 2], "source": ["amazon", "amazon", "hm"], "item_id": [5, 6, 7]}).to_parquet(v2 / "catalog.parquet")
    np.save(v2 / "image_pca256.npy", np.eye(3, 4, dtype=np.float32))
    np.save(v2 / "has_image.npy", np.array([True, False, True]))
    (v2 / "info.json").write_text(json.dumps({"image_model": "hf-hub:Marqo/marqo-fashionSigLIP"}))
    info = build.from_service(v2, tmp_path / "out")
    assert info["shares_service_encoder"] is True and info["rows"] == 2
    assert json.loads((tmp_path / "out" / "keys.json").read_text()) == ["amazon:5", "hm:7"]
    space = load_taste(tmp_path / "out", CONFIG, 42)
    assert space.summary()["shares_service_encoder"] is True


def test_list_images_reads_folder_layout(tmp_path):
    for source, item in (("amazon", 3), ("hm", 11)):
        (tmp_path / "images" / source).mkdir(parents=True, exist_ok=True)
        (tmp_path / "images" / source / f"{item}.jpg").write_bytes(b"x")
    assert [k for k, _ in build.list_images(tmp_path / "images")] == ["amazon:3", "hm:11"]
