"""Tests de scripts.tester_choix_outil : la notation, avec des appels écrits à la main."""

import pytest

from lego_engine.llm import AppelOutil
from scripts.tester_choix_outil import demandes_instables, noter

RECHERCHE = {
    "outil": "rechercher_pieces",
    "arguments": {"dimensions": "1x6"},
    "mots": ["brick"],
}
COMPTE = {"outil": "compter_pieces", "arguments": {"pieces": {"3001": 12}}}


@pytest.mark.parametrize(
    ("arguments", "arguments_ok", "requete_ok"),
    [
        ({"requete": "brick 1 x 6"}, True, True),
        ({"requete": "brique 1x6"}, True, False),
        ({"requete": "brick"}, False, False),
        ({"requete": "brick 1x6", "k": 3}, False, True),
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


def test_une_demande_est_instable_si_un_seul_passage_differe():
    def chercher(requete):
        return [AppelOutil("rechercher_pieces", {"requete": requete})]

    passages = [
        [chercher("brick"), chercher("plate"), []],
        [chercher("brick"), chercher("plate"), []],
        [chercher("brick"), chercher("round plate"), chercher("ok")],
    ]

    assert demandes_instables(passages) == 2
    assert demandes_instables(passages[:1]) == 0
