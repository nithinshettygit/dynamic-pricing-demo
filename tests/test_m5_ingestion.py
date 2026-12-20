from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from src.data.m5_ingestion import extract_m5, read_m5_tables


CALENDAR_CSV = "d,date,wm_yr_wk\nd_1,2011-01-29,11101\n"
PRICES_CSV = "store_id,item_id,wm_yr_wk,sell_price\nCA_1,ITEM_1,11101,1.0\n"
SALES_CSV = (
    "id,item_id,dept_id,cat_id,store_id,state_id,d_1\n"
    "ITEM_1_CA_1,ITEM_1,FOODS_1,FOODS,CA_1,CA,1\n"
)
SALES_PREFERENCE = ["sales_train_evaluation.csv", "sales_train_validation.csv"]


def _write_archive(path):
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("calendar.csv", CALENDAR_CSV)
        archive.writestr("sell_prices.csv", PRICES_CSV)
        archive.writestr("sales_train_evaluation.csv", SALES_CSV)
        archive.writestr("sales_train_validation.csv", SALES_CSV)


def _write_existing_tables(out_dir, *, empty_evaluation):
    out_dir.mkdir(parents=True)
    (out_dir / "calendar.csv").write_text(CALENDAR_CSV, encoding="utf-8")
    (out_dir / "sell_prices.csv").write_text(PRICES_CSV, encoding="utf-8")
    evaluation = out_dir / "sales_train_evaluation.csv"
    evaluation.write_text("" if empty_evaluation else SALES_CSV, encoding="utf-8")
    (out_dir / "sales_train_validation.csv").write_text(SALES_CSV, encoding="utf-8")


def test_extract_m5_repairs_empty_preferred_sales_file(tmp_path):
    archive_path = tmp_path / "m5.zip"
    out_dir = tmp_path / "extracted"
    _write_archive(archive_path)
    _write_existing_tables(out_dir, empty_evaluation=True)

    extract_m5(archive_path, out_dir)
    _, _, sales, sales_name = read_m5_tables(out_dir, SALES_PREFERENCE)

    assert sales_name == "sales_train_evaluation.csv"
    assert len(sales) == 1


def test_read_m5_tables_skips_empty_preferred_sales_candidate(tmp_path):
    out_dir = tmp_path / "extracted"
    _write_existing_tables(out_dir, empty_evaluation=True)

    _, _, sales, sales_name = read_m5_tables(out_dir, SALES_PREFERENCE)

    assert sales_name == "sales_train_validation.csv"
    assert len(sales) == 1
