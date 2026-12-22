"""Tests de scripts.charger_catalogue : lecture des pièces dans DuckDB."""

import duckdb

from lego_engine.ingest import load_csv
from scripts.charger_catalogue import lire_catalogue


def test_lire_catalogue_separe_le_nom_et_la_categorie(tmp_path):
    db_path = tmp_path / "test.duckdb"
    parts_csv = tmp_path / "parts.csv"
    parts_csv.write_text(
        "part_num,name,part_cat_id,part_material\n30374,Bar 4L (Lightsaber Blade / Wand),32,\n"
    )
    categories_csv = tmp_path / "part_categories.csv"
    categories_csv.write_text("id,name\n32,Bars\n")
    with duckdb.connect(str(db_path)) as con:
        load_csv(con, "parts", parts_csv)
        load_csv(con, "part_categories", categories_csv)

    assert lire_catalogue(db_path) == [
        ("30374", "Bar 4L (Lightsaber Blade / Wand)", "Bars")
    ]
