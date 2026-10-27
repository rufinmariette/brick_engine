"""Tests de lego_engine.couleurs."""

from pathlib import Path

import duckdb
import pytest

from lego_engine.couleurs import valider_couleurs
from lego_engine.ingest import load_csv

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    load_csv(connection, "colors", FIXTURES / "colors.csv")
    yield connection
    connection.close()


def test_known_colors_are_accepted(con):
    """Des noms présents dans le catalogue ne lèvent rien."""
    valider_couleurs(con, ["Black", "Trans-Clear"])


def test_match_ignores_case(con):
    """La casse est ignorée : 'black' désigne la couleur 'Black'."""
    valider_couleurs(con, ["black", "TRANS-CLEAR"])


def test_unknown_color_raises_and_names_it(con):
    """Un nom absent du catalogue lève une erreur qui le cite, sans le remplacer par une autre couleur."""
    with pytest.raises(ValueError, match="bleu"):
        valider_couleurs(con, ["Black", "bleu"])


def test_match_is_exact_not_a_fragment(con):
    """'Trans' est un fragment de 'Trans-Clear' mais pas une couleur du catalogue : rejeté."""
    with pytest.raises(ValueError, match="Trans"):
        valider_couleurs(con, ["Trans"])


def test_all_unknown_colors_are_reported_at_once(con):
    """Toutes les couleurs inconnues sont citées d'un coup, pour corriger en une fois."""
    with pytest.raises(ValueError) as erreur:
        valider_couleurs(con, ["bleu", "Black", "rouge"])
    assert "bleu" in str(erreur.value)
    assert "rouge" in str(erreur.value)
    assert "Black" not in str(erreur.value)
