"""Tests de lego_engine.client_mcp : run_agent utilise les outils d'un serveur MCP en mémoire."""

import pytest

from lego_engine.agent import run_agent
from lego_engine.client_mcp import outils_mcp
from lego_engine.llm import AppelOutil, Reponse
from lego_engine.outils import OutilsCatalogue
from lego_engine.server import creer_serveur
from tests.fakes import FausseConnexion, FauxEncodeur, FauxModele


@pytest.fixture
def serveur():
    return creer_serveur(
        OutilsCatalogue(FauxEncodeur(), FausseConnexion([("3001", "Bricks")]))
    )


def test_ne_donne_que_les_outils_demandes_avec_le_schema_du_serveur(serveur):
    with outils_mcp(serveur, ["compter_pieces"]) as outils:
        assert list(outils) == ["compter_pieces"]
        fonction = outils["compter_pieces"].schema["function"]

    assert fonction["name"] == "compter_pieces"
    assert fonction["description"] == OutilsCatalogue.compter_pieces.__doc__
    assert fonction["parameters"]["required"] == ["pieces"]


def test_run_agent_appelle_un_outil_du_serveur(serveur):
    appel = AppelOutil(
        "compter_pieces", {"pieces": [{"part_num": "3001", "quantite": 4}]}
    )
    modele = FauxModele(Reponse("", [appel]), Reponse("4 pièces."))

    with outils_mcp(serveur, ["compter_pieces"]) as outils:
        reponse, messages = run_agent("Combien ?", modele, outils)

    assert reponse == "4 pièces."
    assert messages[2]["content"] == "4"


def test_une_erreur_du_serveur_devient_une_value_error_avec_son_texte(serveur):
    """run_agent ne laisse le modèle se corriger que sur une TypeError ou une ValueError."""
    with outils_mcp(serveur, ["compter_pieces"]) as outils:
        with pytest.raises(ValueError, match="absentes du catalogue : 99x"):
            outils["compter_pieces"](pieces=[{"part_num": "99x", "quantite": 1}])
