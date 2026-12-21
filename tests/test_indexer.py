"""Tests de scripts.indexer : choix des pièces et du texte à encoder, lus dans DuckDB."""

import duckdb

from lego_engine.ingest import load_csv
from scripts.indexer import lire_pieces


def test_lire_pieces_sans_variantes(tmp_path):
    """Une variante est exclue si sa base existe ; une pièce imprimée sans base est gardée."""
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "parts.csv"
    csv_path.write_text(
        "part_num,name,part_cat_id,part_material\n"
        "1000,Kept Base,,\n"
        "1000pr1000,Excluded Variant,,\n"
        "2000pr2000,Printed without base,,\n"
        "1000pat1000pr1000,Imbricated variant,,\n"
    )
    with duckdb.connect(str(db_path), read_only=False) as con:
        load_csv(con, "parts", csv_path)
    pieces = lire_pieces(db_path=db_path, limite=5, sans_variantes=True)
    assert ("1000", "Kept Base") in pieces
    assert ("1000pr1000", "Excluded Variant") not in pieces
    assert ("2000pr2000", "Printed without base") in pieces
    assert ("1000pat1000pr1000", "Imbricated variant") not in pieces


def test_lire_pieces_avec_categorie(tmp_path):
    """Avec la catégorie, le texte est « nom (catégorie) » ; combinable avec l'exclusion des variantes."""
    db_path = tmp_path / "test.duckdb"
    parts_csv = tmp_path / "parts.csv"
    parts_csv.write_text(
        "part_num,name,part_cat_id,part_material\n"
        "1000,Brick 2 x 4,11,\n"
        "1000pr1000,Brick 2 x 4 with Print,11,\n"
    )
    categories_csv = tmp_path / "part_categories.csv"
    categories_csv.write_text("id,name\n11,Bricks\n")
    with duckdb.connect(str(db_path), read_only=False) as con:
        load_csv(con, "parts", parts_csv)
        load_csv(con, "part_categories", categories_csv)

    pieces = lire_pieces(db_path, limite=5, sans_variantes=True, avec_categorie=True)

    assert pieces == [("1000", "Brick 2 x 4 (Bricks)")]
