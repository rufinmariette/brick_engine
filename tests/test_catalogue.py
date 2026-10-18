"""Tests de lego_engine.catalogue."""

from pathlib import Path

import duckdb
import pytest

from lego_engine.catalogue import get_part, list_colors, search_parts
from lego_engine.ingest import load_csv



FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()

@pytest.mark.parametrize("limit", [1, 2])
def test_mcp_returns_right_length(con, limit):
    """Le retour d'un appel MCP a la bonne longueur."""
    load_csv(con, "parts", FIXTURES / "parts.csv")
    results = search_parts(con, "brick", limit)
    assert len(results) == limit


def test_search_parts_ranks_shorter_names_first(con, tmp_path):
    """À mot-clé égal, la pièce de base (nom le plus court) passe avant ses variantes imprimées."""
    csv_path = tmp_path / "parts.csv"
    csv_path.write_text(
        "part_num,name,part_cat_id,part_material\n"
        "1000,Brick 2 x 2 with Print on Top,3,Plastic\n"
        "2000,Brick 2 x 2,3,Plastic\n"
    )
    load_csv(con, "parts", csv_path)
    assert search_parts(con, "brick 2 x 2", 1) == [("2000", "Brick 2 x 2")]


def test_get_part_returns_part_with_category(con):
    """get_part retourne la pièce avec le nom de sa catégorie et garde les zéros de tête (003381)."""
    load_csv(con, "part_categories", FIXTURES / "part_categories.csv")
    load_csv(con, "parts", FIXTURES / "parts.csv")
    part = get_part(con, "003381")
    assert part == {"part_num": "003381", "name": "Sticker Sheet for Set 663-1, Test", "category": "Stickers"}


def test_get_part_unknown_returns_none(con):
    """get_part retourne None pour un numéro de pièce inconnu."""
    load_csv(con, "part_categories", FIXTURES / "part_categories.csv")
    load_csv(con, "parts", FIXTURES / "parts.csv")
    assert get_part(con, "inconnue") is None


def test_list_colors_returns_all_colors_ordered_by_id(con):
    """list_colors sans filtre retourne les 3 couleurs, triées par id, sous forme de dictionnaires."""
    load_csv(con, "colors", FIXTURES / "colors.csv")
    colors = list_colors(con)
    assert [c["name"] for c in colors] == ["[Unknown]", "Black", "Trans-Clear"]
    assert colors[1] == {"id": 0, "name": "Black", "rgb": "05131D", "is_trans": False}


def test_list_colors_filters_on_transparency(con):
    """transparent=True ne garde que les couleurs transparentes, transparent=False que les opaques."""
    load_csv(con, "colors", FIXTURES / "colors.csv")
    assert [c["name"] for c in list_colors(con, transparent=True)] == ["Trans-Clear"]
    assert [c["name"] for c in list_colors(con, transparent=False)] == ["[Unknown]", "Black"]
