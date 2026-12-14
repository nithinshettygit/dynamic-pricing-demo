"""Expected schema of the UCI Online Retail II dataset."""
from __future__ import annotations

CANONICAL_COLUMNS: list[str] = [
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "Price", "Customer ID", "Country",
]

# Older "Online Retail" (v1) column names -> canonical names.
COLUMN_ALIASES: dict[str, str] = {
    "InvoiceNo": "Invoice",
    "UnitPrice": "Price",
    "CustomerID": "Customer ID",
}


class SchemaError(ValueError):
    """Raised when required columns are missing from a dataset."""
