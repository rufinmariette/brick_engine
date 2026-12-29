"""Tests de scripts.rapport : la règle de décision de docs/decision_reflexion.md, et les réglages affichés."""

import pytest

from scripts.rapport import decider, section_reglages


@pytest.mark.parametrize(
    ("gain", "bas", "rapport_temps", "decision"),
    [
        (4, 0.02, 2.0, "avec réflexion"),
        (3, 0.02, 1.5, "sans réflexion"),
        (9, 0.04, 2.1, "sans réflexion"),
        (4, 0.0, 1.5, "incertain, sans réflexion par défaut"),
    ],
)
def test_la_regle_de_decision(gain, bas, rapport_temps, decision):
    assert decider(gain, bas, rapport_temps) == decision


def test_le_rapport_affiche_la_version_d_ollama_et_l_empreinte_du_modele():
    sans = {"ollama": "0.41.0", "empreinte": "bbb", "reflexion": False}

    tableau = section_reglages(sans, sans | {"reflexion": True})

    assert "| ollama | 0.41.0 | 0.41.0 |" in tableau
    assert "| empreinte | bbb | bbb |" in tableau
    assert "| reflexion | False | True |" in tableau
