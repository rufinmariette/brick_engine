"""Tests de scripts.tester_choix_outil : la notation, avec des appels écrits à la main."""

import pytest

from lego_engine.llm import AppelOutil
from scripts.tester_choix_outil import noter

RECHERCHE = {
    "outil": "rechercher_pieces",
    "arguments": {"dimensions": "1x6"},
    "mots": ["brick"],
}
COMPTE = {"outil": "compter_pieces", "arguments": {"pieces": {"3001": 12}}}


@pytest.mark.parametrize(
    ("arguments", "arguments_ok", "requete_ok"),
    [
        ({"requete": "brick 1 x 6", "dimensions": "1 x 6"}, True, True),
        ({"requete": "brick 1x6"}, False, True),
        ({"requete": "brique 1x6", "dimensions": "1x6"}, True, False),
        ({"requete": "brick", "dimensions": "1x6"}, True, False),
        ({"requete": "brick 1x6", "dimensions": "1x6", "k": 3}, False, True),
    ],
)
def test_note_une_recherche(arguments, arguments_ok, requete_ok):
    note = noter(RECHERCHE, [AppelOutil("rechercher_pieces", arguments)])

    assert note == {"outil": True, "arguments": arguments_ok, "requete": requete_ok}


@pytest.mark.parametrize(
    ("pieces", "attendu"),
    [
        ([{"part_num": "3001", "quantite": "12"}], True),
        ([{"part_num": "3001", "quantite": 1}], False),
        ("3001", False),
    ],
)
def test_note_un_comptage(pieces, attendu):
    note = noter(COMPTE, [AppelOutil("compter_pieces", {"pieces": pieces})])

    assert note == {"outil": True, "arguments": attendu, "requete": None}


def test_sans_outil_attendu_seule_l_abstention_est_juste():
    assert noter({"outil": None}, [])["outil"] is True
    assert noter({"outil": None}, [AppelOutil("compter_pieces", {})])["outil"] is False
