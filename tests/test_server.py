"""Tests de lego_engine.server : un client MCP en mémoire, sans sous-processus, ni Postgres, ni Ollama."""

import asyncio
import inspect
from pathlib import Path

import duckdb
import pytest
from mcp import Client

from lego_engine import server
from lego_engine.ingest import ingest
from lego_engine.outils import OutilsCatalogue
from tests.fakes import FausseConnexion, FauxEncodeur

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def db(tmp_path, monkeypatch):
    """La base DuckDB que liront get_part, list_colors et find_color."""
    path = tmp_path / "lego.duckdb"
    ingest(path, FIXTURES, fetch=False)
    monkeypatch.setenv("LEGO_DB", str(path))


def outils_avec(*lignes):
    """Les outils branchés sur une fausse connexion, qui renvoie toujours ces lignes."""
    return OutilsCatalogue(FauxEncodeur(), FausseConnexion(list(lignes)))


def appeler(outils, nom, arguments):
    """La réponse du serveur à l'appel d'un outil."""

    async def run():
        async with Client(server.creer_serveur(outils)) as client:
            return await client.call_tool(nom, arguments)

    return asyncio.run(run())


def lister(outils):
    async def run():
        async with Client(server.creer_serveur(outils)) as client:
            return (await client.list_tools()).tools

    return {outil.name: outil for outil in asyncio.run(run())}


def test_expose_les_outils_du_catalogue_et_ceux_sans_equivalent():
    assert set(lister(outils_avec())) == {
        "rechercher_pieces",
        "compter_pieces",
        "verifier_compatibilite",
        "get_part",
        "list_colors",
        "find_color",
    }


@pytest.mark.parametrize(
    "nom", ["rechercher_pieces", "compter_pieces", "verifier_compatibilite"]
)
def test_la_description_et_les_parametres_viennent_d_outils_catalogue(nom):
    methode = getattr(OutilsCatalogue, nom)

    expose = lister(outils_avec())[nom]

    assert expose.description == methode.__doc__
    parametres = [p for p in inspect.signature(methode).parameters if p != "self"]
    assert list(expose.input_schema["properties"]) == parametres


def test_rechercher_pieces_renvoie_le_texte_de_l_outil():
    resultat = appeler(
        outils_avec(("3001", "Brick 2 x 4", "Bricks")),
        "rechercher_pieces",
        {"requete": "brick 2 x 4"},
    )

    assert not resultat.is_error
    assert resultat.content[0].text == "3001 | Brick 2 x 4 | Bricks"


def test_une_erreur_d_arguments_arrive_au_client_avec_son_texte():
    """Sans ce texte, le modèle saurait qu'il s'est trompé, mais pas en quoi."""
    resultat = appeler(
        outils_avec(("3001", "Bricks")),
        "compter_pieces",
        {"pieces": [{"part_num": "99x", "quantite": 1}]},
    )

    assert resultat.is_error
    assert "absentes du catalogue : 99x" in resultat.content[0].text


def test_une_panne_arrive_au_client_sans_son_texte():
    """Le texte d'une panne peut contenir un hôte ou un mot de passe : il reste dans les logs du serveur."""

    class ConnexionCoupee:
        def execute(self, *args):
            raise RuntimeError("connexion à hote-interne perdue")

    resultat = appeler(
        OutilsCatalogue(FauxEncodeur(), ConnexionCoupee()),
        "compter_pieces",
        {"pieces": [{"part_num": "3001", "quantite": 1}]},
    )

    assert resultat.is_error
    assert "hote-interne" not in resultat.content[0].text


def test_connection_is_read_only(db):
    """La connexion DuckDB du serveur refuse toute écriture."""
    con = server._connect()
    with pytest.raises(duckdb.Error):
        con.execute("CREATE TABLE intrus (a INTEGER)")
    con.close()


@pytest.mark.parametrize(
    ("nom", "arguments", "attendu"),
    [
        (
            "get_part",
            {"part_num": "003381"},
            {
                "result": {
                    "part_num": "003381",
                    "name": "Sticker Sheet for Set 663-1, Test",
                    "category": "Stickers",
                }
            },
        ),
        ("get_part", {"part_num": "inconnue"}, {"result": None}),
        (
            "list_colors",
            {"transparent": True},
            {
                "columns": ["id", "name", "rgb", "is_trans"],
                "rows": [[1, "Trans-Clear", "FCFCFC", True]],
            },
        ),
        (
            "find_color",
            {"name": "trans"},
            {
                "columns": ["id", "name", "rgb", "is_trans"],
                "rows": [[1, "Trans-Clear", "FCFCFC", True]],
            },
        ),
    ],
)
def test_les_outils_duckdb_repondent(db, nom, arguments, attendu):
    resultat = appeler(outils_avec(), nom, arguments)

    assert not resultat.is_error
    assert resultat.structured_content == attendu
