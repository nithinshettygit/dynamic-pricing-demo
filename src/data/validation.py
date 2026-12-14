"""Read-only validation of the raw UCI Online Retail II data.

Validation never mutates or drops data; it only measures problems so that
cleaning decisions (notebook 02) are explicit and documented.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.data.schema import CANONICAL_COLUMNS, COLUMN_ALIASES, SchemaError


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and map legacy column names to canonical names."""
    out = df.rename(columns=lambda c: str(c).strip())
    return out.rename(columns=COLUMN_ALIASES)


def validate_schema(df: pd.DataFrame) -> None:
    """Raise :class:`SchemaError` if any canonical column is missing."""
    missing = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {missing}. Found: {list(df.columns)}")


def build_validation_report(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serialisable validation report.

    ``status`` is ``failed`` on hard errors, ``passed_with_warnings`` or ``passed``.
    """
    vcfg = cfg["validation"]
    errors: list[str] = []
    warnings: list[str] = []

    df = normalise_columns(df)
    validate_schema(df)  # raises on missing columns
    n = len(df)
    if n == 0:
        raise SchemaError("Dataset is empty.")
    if n < vcfg["min_rows"]:
        warnings.append(f"Only {n:,} rows; expected ~1.07M for the full dataset.")

    invoice = df["Invoice"].astype(str)
    qty = pd.to_numeric(df["Quantity"], errors="coerce")
    price = pd.to_numeric(df["Price"], errors="coerce")
    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    stock = df["StockCode"].astype(str).str.strip()

    bad_date = float(dates.isna().mean())
    bad_qty = float(qty.isna().mean())
    bad_price = float(price.isna().mean())
    if bad_date > vcfg["max_unparsable_date_frac"]:
        errors.append(f"{bad_date:.4%} of InvoiceDate values unparsable.")
    for name, frac in (("Quantity", bad_qty), ("Price", bad_price)):
        if frac > vcfg["max_unparsable_numeric_frac"]:
            errors.append(f"{frac:.4%} of {name} values non-numeric.")

    is_cancel = invoice.str.upper().str.startswith("C")
    non_product = stock.str.upper().isin({s.upper() for s in vcfg["non_product_stock_codes"]}) \
        | stock.str.lower().str.startswith("gift_")
    valid_sale = (~is_cancel) & (qty > 0) & (price > 0) & (~non_product)

    # Price-variation diagnostic: can product-level elasticity be estimated at all?
    distinct = df.loc[valid_sale].assign(_p=price[valid_sale].round(4)) \
        .groupby("StockCode")["_p"].nunique()
    variation = {f"products_with_ge_{k}_distinct_prices": int((distinct >= k).sum())
                 for k in vcfg["elasticity_min_distinct_prices"]}
    variation["products_with_valid_sales"] = int(len(distinct))
    if len(distinct) and (distinct >= 3).mean() < 0.5:
        warnings.append("Fewer than half of products have >=3 distinct prices: "
                        "product-level elasticity will often be unidentifiable.")

    report: dict[str, Any] = {
        "currency": "GBP",  # UCI source currency (never converted)
        "n_rows": int(n),
        "n_columns": int(df.shape[1]),
        "date_min": None if dates.isna().all() else str(dates.min()),
        "date_max": None if dates.isna().all() else str(dates.max()),
        "missing_values": {c: {"count": int(df[c].isna().sum()),
                               "pct": round(float(df[c].isna().mean()) * 100, 4)}
                           for c in CANONICAL_COLUMNS},
        "n_cancellation_rows": int(is_cancel.sum()),
        "n_nonpositive_quantity_excl_cancellations": int(((qty <= 0) & ~is_cancel).sum()),
        "n_nonpositive_price": int((price <= 0).sum()),
        "n_non_product_stock_code_rows": int(non_product.sum()),
        "n_exact_duplicate_rows": int(df.duplicated().sum()),
        "n_unique_products": int(stock.nunique()),
        "n_unique_customers": int(df["Customer ID"].nunique()),
        "n_countries": int(df["Country"].nunique()),
        "n_valid_sale_rows": int(valid_sale.sum()),
        "price_variation": variation,
        "errors": errors,
        "warnings": warnings,
    }
    report["status"] = "failed" if errors else ("passed_with_warnings" if warnings else "passed")
    return report
