"""Download, extract and convert the UCI Online Retail II dataset.

Raw artefacts (zip + original xlsx) are never modified. The only derived file
is a combined parquet in ``data/processed`` (column-normalised, sheets
concatenated, nothing dropped) so the slow xlsx parse happens once.

CLI:  python -m src.data.ingestion --config configs/settings.yml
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

import pandas as pd

from src.config import load_config
from src.data.validation import build_validation_report, normalise_columns, validate_schema

log = logging.getLogger(__name__)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def md5_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()  # noqa: S324 - integrity check only (Zenodo publishes md5)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None = None,
                  expected_md5: str | None = None) -> Path:
    """Download ``url`` to ``dest`` unless it already exists (idempotent)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        log.info("Already present, skipping download: %s", dest)
    else:
        log.info("Downloading %s", url)
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "dynamic-pricing/0.1"})
        with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:  # noqa: S310
            while block := resp.read(1 << 20):
                out.write(block)
        tmp.rename(dest)
    digest = sha256_file(dest)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"Checksum mismatch for {dest}: {digest} != {expected_sha256}")
    if expected_md5 and md5_file(dest) != expected_md5:
        raise ValueError(f"MD5 mismatch for {dest}; delete the file and retry, or check the source.")
    return dest


def extract_xlsx(zip_path: Path, out_dir: Path) -> Path:
    """Extract the zip (if needed) and return the path to the xlsx file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.xlsx"))
    if not existing:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(out_dir)
        existing = sorted(out_dir.glob("*.xlsx"))
    if not existing:
        raise FileNotFoundError(f"No .xlsx found in {zip_path}")
    return existing[0]


def load_excel_all_sheets(xlsx_path: Path) -> pd.DataFrame:
    """Read every sheet, normalise columns, add ``SourceSheet``, concatenate.

    Slow (openpyxl, ~1M rows); callers should cache the result as parquet.
    """
    sheets = pd.read_excel(xlsx_path, sheet_name=None, engine="openpyxl",
                           dtype={"Invoice": str, "InvoiceNo": str, "StockCode": str})
    frames = []
    for name, sdf in sheets.items():
        sdf = normalise_columns(sdf)
        validate_schema(sdf)
        sdf["SourceSheet"] = str(name)
        frames.append(sdf)
    df = pd.concat(frames, ignore_index=True)
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    return df


def ingest_uci(cfg: dict[str, Any], force: bool = False) -> dict[str, str]:
    """Run download -> extract -> convert -> validate. Returns output paths."""
    ds = cfg["datasets"]["uci_online_retail_ii"]
    raw_dir = Path(cfg["resolved_paths"]["raw"]) / "uci_online_retail_ii"
    proc_dir = Path(cfg["resolved_paths"]["processed"])
    metrics_dir = Path(cfg["resolved_paths"]["metrics"])
    for d in (proc_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    zip_path = download_file(ds["url"], raw_dir / ds["zip_name"], ds.get("sha256"))
    xlsx_path = extract_xlsx(zip_path, raw_dir)

    parquet_path = proc_dir / "uci_online_retail_ii_ingested.parquet"
    if parquet_path.exists() and not force:
        log.info("Loading cached parquet %s", parquet_path)
        df = pd.read_parquet(parquet_path)
    else:
        df = load_excel_all_sheets(xlsx_path)
        df.to_parquet(parquet_path, index=False)

    report = build_validation_report(df, cfg)
    report["source"] = {"zip": str(zip_path), "zip_sha256": sha256_file(zip_path),
                        "xlsx": str(xlsx_path), "license": ds["license"],
                        "citation": " ".join(str(ds["citation"]).split())}
    report_path = metrics_dir / "01_dataset_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Validation status: %s", report["status"])
    return {"zip": str(zip_path), "xlsx": str(xlsx_path),
            "parquet": str(parquet_path), "report": str(report_path),
            "status": report["status"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--force", action="store_true", help="re-parse xlsx")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = ingest_uci(load_config(args.config), force=args.force)
    print(json.dumps(out, indent=2))
    if out["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
