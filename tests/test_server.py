"""Tests de lego_engine.server, avec le vrai protocole MCP sur stdio (le serveur tourne en sous-processus)."""

import asyncio
import sys
from pathlib import Path

import duckdb
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from lego_engine import server
from lego_engine.ingest import ingest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "lego.duckdb"
    ingest(path, FIXTURES, fetch=False)
    return path


def _params(db):
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "lego_engine.server"],
        env={"LEGO_DB": str(db)},
    )


def call(db, tool, arguments):
    """Lance le serveur, appelle un outil et retourne son résultat structuré.

    Un print() parasite sur stdout casserait la poignée de main : ces tests protègent aussi cette règle.
    """

    async def run():
        async with Client(_params(db)) as client:
            result = await client.call_tool(tool, arguments)
        assert not result.is_error
        structured = result.structured_content
        # Les retours qui ne sont pas des objets (liste, null) sont enveloppés dans {"result": ...}.
        return structured["result"] if "result" in structured else structured

    return asyncio.run(run())


def list_tools(db):
    async def run():
        async with Client(_params(db)) as client:
            return (await client.list_tools()).tools

    return asyncio.run(run())


def test_connection_is_read_only(db, monkeypatch):
    """La connexion du serveur refuse toute écriture."""
    monkeypatch.setenv("LEGO_DB", str(db))
    con = server._connect()
    with pytest.raises(duckdb.Error):
        con.execute("CREATE TABLE intrus (a INTEGER)")
    con.close()


def test_tools_are_exposed_with_a_description(db):
    """Les quatre outils sont exposés, chacun avec la description que le client lira pour décider de l'appeler."""
    tools = list_tools(db)
    assert {t.name for t in tools} == {
        "search_parts",
        "get_part",
        "list_colors",
        "find_color",
    }
    assert all(t.description for t in tools)


def test_get_part_over_stdio(db):
    """get_part retourne la fiche de la pièce, avec ses zéros de tête et sa catégorie."""
    part = call(db, "get_part", {"part_num": "003381"})
    assert part == {
        "part_num": "003381",
        "name": "Sticker Sheet for Set 663-1, Test",
        "category": "Stickers",
    }


def test_get_part_unknown_over_stdio(db):
    """get_part retourne null pour un numéro de pièce inconnu."""
    assert call(db, "get_part", {"part_num": "inconnue"}) is None


def test_list_colors_over_stdio(db):
    """list_colors(transparent=True) ne retourne que les couleurs transparentes."""
    result = call(db, "list_colors", {"transparent": True})
    assert result == {
        "columns": ["id", "name", "rgb", "is_trans"],
        "rows": [[1, "Trans-Clear", "FCFCFC", True]],
    }


def test_find_color_over_stdio(db):
    """find_color retrouve une couleur par un fragment de son nom, avec son id et son code RGB."""
    colors = call(db, "find_color", {"name": "trans"})
    assert colors == {
        "columns": ["id", "name", "rgb", "is_trans"],
        "rows": [[1, "Trans-Clear", "FCFCFC", True]],
    }


def test_search_parts_over_stdio(db):
    """search_parts respecte limit et ne retourne que des pièces dont le nom contient le mot-clé."""
    results = call(db, "search_parts", {"keyword": "brick", "limit": 2})
    assert results["columns"] == ["part_num", "name"]
    assert len(results["rows"]) == 2
    assert all("brick" in name.lower() for _, name in results["rows"])
