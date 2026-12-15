"""M5 tests on tiny SYNTHETIC fixtures (no real M5 data)."""
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.m5_ingestion import build_weekly_panel, ingest_m5
from src.data.m5_validation import CALENDAR_COLS, build_m5_validation_report
from src.data.m5_validation import SchemaError


def _calendar() -> pd.DataFrame:
    dates = pd.date_range("2011-01-29", periods=15)
    wk = [11101] * 7 + [11102] * 7 + [11103]
    cal = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": wk,
                        "weekday": dates.day_name(), "wday": range(1, 16),
                        "month": dates.month, "year": dates.year,
                        "d": [f"d_{i}" for i in range(1, 16)]})
    for c in CALENDAR_COLS:
        if c not in cal:
            cal[c] = None
    return cal[CALENDAR_COLS]


def _sales() -> pd.DataFrame:
    meta = pd.DataFrame({
        "id": ["a", "b", "c"],
        "item_id": ["HOBBIES_1_001", "HOUSEHOLD_1_001", "HOUSEHOLD_1_001"],
        "dept_id": ["HOBBIES_1", "HOUSEHOLD_1", "HOUSEHOLD_1"],
        "cat_id": ["HOBBIES", "HOUSEHOLD", "HOUSEHOLD"],
        "store_id": ["CA_1", "CA_1", "TX_1"],
        "state_id": ["CA", "CA", "TX"]}).astype("category")
    days = pd.DataFrame(np.ones((3, 15), dtype="int32"), columns=[f"d_{i}" for i in range(1, 16)])
    days.iloc[0, 7:14] = 2          # series a, week 2 -> 14 units
    return pd.concat([meta, days], axis=1)


def _prices() -> pd.DataFrame:
    rows = [("CA_1", "HOBBIES_1_001", 11101, 2.0), ("CA_1", "HOBBIES_1_001", 11102, 2.5),
            ("CA_1", "HOBBIES_1_001", 11103, 2.5),
            ("CA_1", "HOUSEHOLD_1_001", 11102, 5.0), ("CA_1", "HOUSEHOLD_1_001", 11103, 4.0),
            ("TX_1", "HOUSEHOLD_1_001", 11101, 3.0), ("TX_1", "HOUSEHOLD_1_001", 11102, 3.0),
            ("TX_1", "HOUSEHOLD_1_001", 11103, 3.0)]
    return pd.DataFrame(rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("RDP_PROJECT_ROOT", str(tmp_path))
    c = load_config()
    c["validation_m5"]["min_series"] = 1
    return c


def test_weekly_panel_aggregation():
    panel = build_weekly_panel(_sales(), _calendar(), _prices())
    assert len(panel) == 9                                   # 3 series x 3 weeks
    a = panel[(panel.item_id == "HOBBIES_1_001")].sort_values("wm_yr_wk")
    assert a["units"].tolist() == [7, 14, 1]
    assert a["days_in_week"].tolist() == [7, 7, 1]           # last week partial
    assert a["sell_price"].tolist() == [2.0, 2.5, 2.5]
    b = panel[(panel.item_id == "HOUSEHOLD_1_001") & (panel.store_id == "CA_1")]
    assert b.sort_values("wm_yr_wk")["has_price"].tolist() == [False, True, True]  # pre-launch


def test_missing_calendar_day_raises():
    with pytest.raises(SchemaError):
        build_weekly_panel(_sales(), _calendar().iloc[:10], _prices())


def test_report_price_variation(cfg):
    sales, cal, pr = _sales(), _calendar(), _prices()
    panel = build_weekly_panel(sales, cal, pr)
    before = pr.copy(deep=True)
    r = build_m5_validation_report(cal, pr, sales, panel, cfg)
    pd.testing.assert_frame_equal(pr, before)                # read-only
    assert r["n_series"] == 3 and r["n_weeks"] == 3
    assert r["n_prelaunch_rows_no_price"] == 1
    assert r["n_partial_weeks"] == 1
    pv = r["price_variation"]
    assert pv["n_series_ge_1_changes"] == 2                  # a and b changed, c constant
    assert pv["n_series_ge_3_changes"] == 0
    assert r["status"] == "passed_with_warnings"             # thin price variation


def test_negative_price_is_error(cfg):
    sales, cal, pr = _sales(), _calendar(), _prices()
    panel = build_weekly_panel(sales, cal, pr)
    pr.loc[0, "sell_price"] = -1.0
    assert build_m5_validation_report(cal, pr, sales, panel, cfg)["status"] == "failed"


def test_ingest_m5_end_to_end(cfg, tmp_path):
    src = tmp_path / "m5src"
    src.mkdir()
    _calendar().to_csv(src / "calendar.csv", index=False)
    _prices().to_csv(src / "sell_prices.csv", index=False)
    _sales().to_csv(src / "sales_train_evaluation.csv", index=False)
    z = tmp_path / "m5.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in src.iterdir():
            zf.write(f, f.name)
    cfg["datasets"]["m5"].update(url=z.as_uri(), md5=None)
    out = ingest_m5(cfg)
    assert out["status"] in {"passed", "passed_with_warnings"}
    assert pd.read_parquet(out["panel"]).shape[0] == 9
    assert ingest_m5(cfg)["panel"] == out["panel"]           # cached path
