"""Download, extract and convert M5 into a weekly store-item panel.

Daily wide sales (30,490 x 1,941) are aggregated to weeks in numpy (no 59M-row
long frame). Nothing is dropped: weeks without a price are flagged
(``has_price=False``), not removed.

CLI:  python -m src.data.m5_ingestion --config configs/settings.yml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.m5_validation import SchemaError, build_m5_validation_report, validate_m5_schema

log = logging.getLogger(__name__)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def md5_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url: str, dest: Path, expected_md5: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "dynamic-pricing/0.2"})
        with urllib.request.urlopen(request) as response, tmp.open("wb") as output:
            for block in iter(lambda: response.read(1 << 20), b""):
                output.write(block)
        tmp.rename(dest)
    if expected_md5 and md5_file(dest) != expected_md5:
        raise ValueError(f"M5 checksum mismatch for {dest}; delete the partial file and retry.")
    return dest


def extract_m5(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "calendar.csv").exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(out_dir)


def _find(out_dir: Path, name: str) -> Path | None:
    hits = sorted(out_dir.rglob(name))
    return hits[0] if hits else None


def read_m5_tables(out_dir: Path, sales_preference: list[str]):
    """Return (calendar, prices, sales_wide, sales_filename)."""
    cal_p, price_p = _find(out_dir, "calendar.csv"), _find(out_dir, "sell_prices.csv")
    sales_p = next((p for n in sales_preference if (p := _find(out_dir, n))), None)
    if not (cal_p and price_p and sales_p):
        raise FileNotFoundError(f"M5 csv files not found under {out_dir}")
    calendar = pd.read_csv(cal_p)
    prices = pd.read_csv(price_p, dtype={"store_id": "category", "item_id": "category"})
    header = pd.read_csv(sales_p, nrows=0).columns
    dtypes = {c: "int32" for c in header if c.startswith("d_")}
    dtypes.update({c: "category" for c in header if not c.startswith("d_")})
    sales = pd.read_csv(sales_p, dtype=dtypes)
    return calendar, prices, sales, sales_p.name


def build_weekly_panel(sales: pd.DataFrame, calendar: pd.DataFrame,
                       prices: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily wide sales to a weekly long panel joined with sell_price."""
    validate_m5_schema(calendar, prices, sales)
    d_cols = sorted((c for c in sales.columns if c.startswith("d_")),
                    key=lambda c: int(c.split("_")[1]))
    cal = calendar.drop_duplicates("d").set_index("d")
    if not set(d_cols) <= set(cal.index):
        raise SchemaError("Some sales day columns are missing from calendar.csv")
    cal = cal.loc[d_cols]
    weeks = cal["wm_yr_wk"].to_numpy()
    starts = np.r_[0, np.flatnonzero(weeks[1:] != weeks[:-1]) + 1]
    wk_ids = weeks[starts]
    if len(set(wk_ids)) != len(wk_ids):
        raise SchemaError("Calendar weeks are not contiguous in day order")
    days_in_week = np.diff(np.r_[starts, len(weeks)])
    week_start = pd.to_datetime(cal["date"]).to_numpy()[starts]

    units = np.add.reduceat(sales[d_cols].to_numpy(dtype=np.int32), starts, axis=1)
    n_series, n_weeks = units.shape

    panel = pd.DataFrame({
        c: pd.Categorical.from_codes(np.repeat(sales[c].cat.codes.to_numpy()
                                               if str(sales[c].dtype) == "category"
                                               else pd.Categorical(sales[c]).codes, n_weeks),
                                     categories=(sales[c].cat.categories
                                                 if str(sales[c].dtype) == "category"
                                                 else pd.Categorical(sales[c]).categories))
        for c in ["store_id", "item_id", "dept_id", "cat_id", "state_id"]})
    panel["wm_yr_wk"] = np.tile(wk_ids, n_series).astype("int32")
    panel["week_start"] = np.tile(week_start, n_series)
    panel["units"] = units.reshape(-1)
    panel["days_in_week"] = np.tile(days_in_week, n_series).astype("int8")

    p = prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]].copy()
    for c in ("store_id", "item_id"):
        p[c] = pd.Categorical(p[c].astype(str), categories=panel[c].cat.categories)
    p = p.dropna(subset=["store_id", "item_id"])
    panel = panel.merge(p, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    panel["has_price"] = panel["sell_price"].notna()
    if len(panel) != n_series * n_weeks:
        raise SchemaError("Duplicate (store,item,week) prices produced extra panel rows")
    return panel


def ingest_m5(cfg: dict[str, Any], force: bool = False) -> dict[str, str]:
    ds = cfg["datasets"]["m5"]
    raw_dir = Path(cfg["resolved_paths"]["raw"]) / "m5"
    proc_dir = Path(cfg["resolved_paths"]["processed"])
    metrics_dir = Path(cfg["resolved_paths"]["metrics"])
    for d in (proc_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    zip_path = download_file(ds["url"], raw_dir / ds["zip_name"], expected_md5=ds.get("md5"))
    extract_m5(zip_path, raw_dir / "extracted")
    calendar, prices, sales, sales_name = read_m5_tables(
        raw_dir / "extracted", ds["sales_file_preference"])

    panel_path = proc_dir / "m5_weekly_panel.parquet"
    if panel_path.exists() and not force:
        panel = pd.read_parquet(panel_path)
    else:
        panel = build_weekly_panel(sales, calendar, prices)
        panel.to_parquet(panel_path, index=False)
        calendar.to_parquet(proc_dir / "m5_calendar.parquet", index=False)

    report = build_m5_validation_report(calendar, prices, sales, panel, cfg)
    report["source"] = {"zip": str(zip_path), "zip_sha256": sha256_file(zip_path),
                        "sales_file": sales_name, "doi": ds["doi"],
                        "license": ds["license"], "currency": ds["currency"]}
    report_path = metrics_dir / "01_m5_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("M5 validation status: %s", report["status"])
    return {"zip": str(zip_path), "panel": str(panel_path),
            "report": str(report_path), "status": report["status"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = ingest_m5(load_config(a.config), force=a.force)
    print(json.dumps(out, indent=2))
    if out["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
