"""Tests du jeu de cas tests/fixtures/cases.jsonl, la référence du banc d'essai."""

import json
from pathlib import Path

import pytest

from lego_engine.scoring import UNITES_EN_MM
from lego_engine.specification import Specification

CASES = Path(__file__).parent / "fixtures" / "cases.jsonl"
LIGNES = [
    (numero, ligne)
    for numero, ligne in enumerate(CASES.read_text(encoding="utf-8").splitlines(), 1)
    if ligne.strip()
]
IDS = [f"ligne{numero}" for numero, _ in LIGNES]
DIMENSIONS = {"longueur", "largeur", "hauteur"}


def test_cases_file_is_not_empty():
    """Garde-fou : un fichier vide ne donnerait aucun test paramétré, et tout passerait sans rien vérifier."""
    assert LIGNES


@pytest.mark.parametrize("numero, ligne", LIGNES, ids=IDS)
def test_each_case_line_is_valid_json_with_an_attendu(numero, ligne):
    """Chaque ligne est un objet JSON valide qui porte un champ « attendu »."""
    cas = json.loads(ligne)
    assert isinstance(cas, dict)
    assert "attendu" in cas


@pytest.mark.parametrize("numero, ligne", LIGNES, ids=IDS)
def test_each_attendu_is_a_valid_specification(numero, ligne):
    """Le champ « attendu » de chaque cas respecte le schéma et les règles de cohérence de Specification."""
    Specification.model_validate(json.loads(ligne)["attendu"])


@pytest.mark.parametrize("numero, ligne", LIGNES, ids=IDS)
def test_each_case_line_has_the_expected_structure(numero, ligne):
    """Chaque ligne a ses clés obligatoires, avec les bons types, et rien d'autre que les clés connues."""
    cas = json.loads(ligne)
    assert {"id", "description", "holdout", "alerte_attendue", "attendu"} <= cas.keys()
    assert set(cas) <= {
        "id",
        "description",
        "holdout",
        "alerte_attendue",
        "plages_mm",
        "attendu",
    }
    assert isinstance(cas["id"], int)
    assert isinstance(cas["description"], str) and cas["description"].strip()
    assert isinstance(cas["holdout"], bool)
    assert isinstance(cas["alerte_attendue"], bool)


def test_ids_are_unique():
    """Deux cas avec le même id se mélangeraient dans les tableaux du banc."""
    ids = [json.loads(ligne)["id"] for _, ligne in LIGNES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("numero, ligne", LIGNES, ids=IDS)
def test_alerte_attendue_matches_the_alerts_of_attendu(numero, ligne):
    """alerte_attendue dit la même chose que attendu.alertes : le score ne lit que la seconde."""
    cas = json.loads(ligne)
    assert cas["alerte_attendue"] == bool(
        Specification.model_validate(cas["attendu"]).alertes
    )


@pytest.mark.parametrize("numero, ligne", LIGNES, ids=IDS)
def test_plages_mm_are_ranges_that_contain_the_expected_value(numero, ligne):
    """Une plage porte sur une dimension connue, avec 0 < min < max, et contient la valeur attendue :
    sinon la réponse parfaite serait elle-même fausse."""
    cas = json.loads(ligne)
    attendu = Specification.model_validate(cas["attendu"])
    for dimension, (minimum, maximum) in cas.get("plages_mm", {}).items():
        assert dimension in DIMENSIONS
        assert 0 < minimum < maximum
        valeur = getattr(attendu, dimension)
        assert valeur is not None, (
            f"plage donnée pour {dimension}, mais pas de valeur attendue"
        )
        assert minimum <= valeur.valeur * UNITES_EN_MM[valeur.unite] <= maximum
