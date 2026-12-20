"""Tests de scripts.evaluer_recherche : moyennes par type, avec une fausse recherche."""

import pytest

from scripts.evaluer_recherche import evaluer, moyennes


def test_moyennes_par_type_et_total():
    cas = [
        {"id": 1, "type": "exact", "requete": "a", "attendues": ["1"]},
        {"id": 2, "type": "exact", "requete": "b", "attendues": ["2"]},
        {"id": 3, "type": "faute", "requete": "c", "attendues": ["3"]},
    ]
    reponses = {"a": ["1"], "b": ["9", "2"], "c": ["9"]}

    resultat = moyennes(evaluer(cas, lambda requete, limite: reponses[requete]))

    assert resultat["exact"] == pytest.approx(
        {"rappel@5": 1, "rappel@20": 1, "MRR": 0.75}
    )
    assert resultat["faute"] == pytest.approx({"rappel@5": 0, "rappel@20": 0, "MRR": 0})
    assert resultat["total"] == pytest.approx(
        {"rappel@5": 2 / 3, "rappel@20": 2 / 3, "MRR": 0.5}
    )
