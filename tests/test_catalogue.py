"""Tests de lego_engine.catalogue."""

from pathlib import Path

import duckdb
import pytest

from lego_engine.catalogue import find_color, get_part, list_colors, list_colors_simple, search_parts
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


def test_list_colors_simple_returns_columns_once_then_rows(con):
    """list_colors_simple donne les noms de colonnes une seule fois, puis une ligne de valeurs par couleur."""
    load_csv(con, "colors", FIXTURES / "colors.csv")
    result = list_colors_simple(con)
    assert result["columns"] == ["id", "name", "rgb", "is_trans"]
    assert len(result["rows"]) == 3
    assert result["rows"][1] == (0, "Black", "05131D", False)


def test_list_colors_simple_filters_on_transparency(con):
    """transparent=True ne garde que les lignes des couleurs transparentes, et garde les colonnes."""
    load_csv(con, "colors", FIXTURES / "colors.csv")
    result = list_colors_simple(con, transparent=True)
    assert result["columns"] == ["id", "name", "rgb", "is_trans"]
    assert [row[1] for row in result["rows"]] == ["Trans-Clear"]


@pytest.fixture
def blue_colors(con, tmp_path):
    """Trois bleus et un rouge, avec des ids qui ne suivent pas l'ordre de longueur des noms."""
    csv_path = tmp_path / "colors.csv"
    csv_path.write_text(
        "id,name,rgb,is_trans,num_parts,num_sets,y1,y2\n"
        "5,Dark Blue,0A3463,False,1,1,1990,2020\n"
        "9,Blue,0055BF,False,1,1,1957,2027\n"
        "7,Sky Blue,7DBFDD,False,1,1,1990,2020\n"
        "2,Red,C91A09,False,1,1,1957,2027\n"
    )
    load_csv(con, "colors", csv_path)


def test_find_color_ranks_shorter_names_first(con, blue_colors):
    """'blue' trouve les trois bleus, le nom le plus court (Blue) avant Sky Blue puis Dark Blue."""
    assert [c["name"] for c in find_color(con, "blue", 10)] == ["Blue", "Sky Blue", "Dark Blue"]


def test_find_color_ignores_case_and_returns_color_dict(con, blue_colors):
    """La casse du mot-clé est ignorée et chaque couleur a la forme {id, name, rgb, is_trans}."""
    assert find_color(con, "BLUE", 1) == [{"id": 9, "name": "Blue", "rgb": "0055BF", "is_trans": False}]


def test_find_color_respects_limit(con, blue_colors):
    """limit borne le nombre de couleurs retournées."""
    assert len(find_color(con, "blue", 2)) == 2


def test_find_color_no_match_returns_empty_list(con, blue_colors):
    """Un nom absent du catalogue donne une liste vide, pas une erreur."""
    assert find_color(con, "violet", 10) == []
