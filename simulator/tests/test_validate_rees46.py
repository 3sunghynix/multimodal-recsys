"""REES46 검증 (simulator.validate_rees46) — 구간 · 판정 규칙 · 작은 합성 데이터 실행."""
import numpy as np
import pandas as pd

from simulator.validate_rees46 import run_scope, sessionize, wilson


def test_wilson_brackets_rate():
    lo, hi = wilson(30, 100)
    assert lo < 0.3 < hi and wilson(0, 0) == (None, None)


def test_run_scope_on_synthetic_events():
    rng = np.random.default_rng(0)
    rows = []
    for v in range(300):
        day = pd.Timestamp("2019-10-01") + pd.Timedelta(days=int(rng.integers(0, 30)))
        for s in range(int(rng.integers(1, 4))):
            t = day + pd.Timedelta(hours=8 * s)
            item = int(rng.integers(0, 40))
            rows.append((v, t, "view", item))
            if rng.random() < 0.3:
                rows.append((v, t + pd.Timedelta(minutes=1), "addtocart", item))
                if rng.random() < 0.5:
                    rows.append((v, t + pd.Timedelta(minutes=2), "transaction", item))
    e = pd.DataFrame(rows, columns=["visitorid", "time", "event", "itemid"])
    e["timestamp"] = e.time.astype("int64") // 1_000_000
    e["category"] = e.itemid % 5
    e["category_code"], e["brand"], e["price"] = "apparel.shoes", (e.itemid % 3).astype(str), 10.0 + e.itemid
    vals = {p: {"cart_probability": 0.1, "purchase_probability": 0.4} for p in
            ("practical", "impulse_buyer", "careful_explorer", "trendsetter", "window_shopper", "value_seeker", "brand_loyal")}
    out = run_scope(sessionize(e), vals, vals, {})
    assert out["cells"] <= 10 and 0 <= out["passes"] <= out["cells"]
    assert set(out["exploratory_price_brand"]) == {"value_seeker", "brand_loyal"}
