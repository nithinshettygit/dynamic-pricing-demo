"""Phase 1 tests. Use tiny SYNTHETIC fixtures only (no real UCI data)."""
import zipfile

import pandas as pd
import pytest

from src.config import load_config
from src.data.ingestion import download_file, extract_xlsx, ingest_uci, load_excel_all_sheets
from src.data.schema import SchemaError
from src.data.validation import build_validation_report, normalise_columns, validate_schema


def _frame(prefix: int = 0) -> pd.DataFrame:
    return pd.DataFrame({
        "Invoice": ["500001", "500002", "C500003", "500004", "500005", "500006"],
        "StockCode": ["A1", "A1", "A1", "POST", "B2", "B2"],
        "Description": ["x", "x", "x", "postage", "y", None],
        "Quantity": [5, 3, -2, 1, 0, 4],
        "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-08", "2010-01-09",
                                       "2010-01-10", "2010-01-11", "2010-01-12"]),
        "Price": [2.0, 2.5, 2.5, 18.0, 1.0, 0.0],
        "Customer ID": [1.0, 2.0, 2.0, None, 3.0, 3.0],
        "Country": ["UK"] * 6,
    })


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("RDP_PROJECT_ROOT", str(tmp_path))
    c = load_config()
    c["validation"]["min_rows"] = 1
    return c


def test_legacy_columns_normalised():
    df = _frame().rename(columns={"Invoice": "InvoiceNo", "Price": "UnitPrice", "Customer ID": "CustomerID"})
    out = normalise_columns(df)
    validate_schema(out)


def test_missing_column_raises():
    with pytest.raises(SchemaError):
        validate_schema(_frame().drop(columns=["Price"]))


def test_report_counts(cfg):
    r = build_validation_report(_frame(), cfg)
    assert r["n_rows"] == 6
    assert r["n_cancellation_rows"] == 1
    assert r["n_nonpositive_quantity_excl_cancellations"] == 1   # Quantity 0
    assert r["n_nonpositive_price"] == 1
    assert r["n_non_product_stock_code_rows"] == 1               # POST
    assert r["missing_values"]["Customer ID"]["count"] == 1
    assert r["n_valid_sale_rows"] == 2                           # only A1 rows
    assert r["price_variation"]["products_with_valid_sales"] == 1
    assert r["currency"] == "GBP"
    # A1 has only 2 distinct prices -> variation warning must fire
    assert r["status"] == "passed_with_warnings"
    assert any("distinct prices" in w for w in r["warnings"])


def test_unparsable_dates_fail(cfg):
    df = _frame().astype({"InvoiceDate": object})
    df.loc[0, "InvoiceDate"] = "not-a-date"
    assert build_validation_report(df, cfg)["status"] == "failed"


def test_validation_does_not_mutate(cfg):
    df = _frame()
    before = df.copy(deep=True)
    build_validation_report(df, cfg)
    pd.testing.assert_frame_equal(df, before)


def _make_zip(tmp_path):
    xlsx = tmp_path / "online_retail_II.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        _frame().to_excel(w, sheet_name="Year 2009-2010", index=False)
        _frame().to_excel(w, sheet_name="Year 2010-2011", index=False)
    z = tmp_path / "src.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(xlsx, xlsx.name)
    return z


def test_download_extract_load(tmp_path):
    z = _make_zip(tmp_path)
    dest = download_file(z.as_uri(), tmp_path / "dl" / "d.zip")
    assert dest.exists()
    assert download_file(z.as_uri(), dest) == dest               # idempotent
    with pytest.raises(ValueError):
        download_file(z.as_uri(), dest, expected_sha256="0" * 64)
    xlsx = extract_xlsx(dest, tmp_path / "ex")
    df = load_excel_all_sheets(xlsx)
    assert len(df) == 12 and set(df["SourceSheet"]) == {"Year 2009-2010", "Year 2010-2011"}


def test_ingest_end_to_end(cfg, tmp_path):
    z = _make_zip(tmp_path)
    cfg["datasets"]["uci_online_retail_ii"]["url"] = z.as_uri()
    out = ingest_uci(cfg)
    assert out["status"] in {"passed", "passed_with_warnings"}
    assert pd.read_parquet(out["parquet"]).shape[0] == 12
    out2 = ingest_uci(cfg)                                       # cached path
    assert out2["parquet"] == out["parquet"]
