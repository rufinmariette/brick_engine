"""Tests de scripts.juger : les métriques et le contenu du prompt, avec un faux modèle."""

import math

import pytest

from lego_engine.llm import Reponse
from scripts.juger import juger, mesurer, rediger_prompt
from tests.fakes import FauxModele

FICHE = {
    "demande": "Combien de pièces ?",
    "outils": "résultat : 15",
    "reponse": "Il y en a 15.",
    "attendu": "ATTENDU-SECRET",
    "noms": "3001 : Brick 2 x 4",
    "correcte": False,
    "raison": "RAISON-SECRETE",
    "origine": "ORIGINE-SECRETE",
    "modele": "MODELE-SECRET",
}


def test_les_metriques_portent_sur_les_reponses_fausses():
    # Les notes humaines et celles du code sur les 15 fiches annotées à l'aveugle.
    humain = [True] * 10 + [False] * 5
    code = [True] * 14 + [False]

    m = mesurer(humain, code)

    assert (m["reperees"], m["manquees"], m["fausses_alarmes"]) == (1, 4, 0)
    assert (m["rappel"], m["precision"]) == (0.2, 1.0)
    assert m["kappa"] == pytest.approx(0.25)


def test_un_juge_toujours_content_a_un_kappa_nul():
    m = mesurer([True, True, False, False], [True] * 4)

    assert (m["rappel"], m["kappa"]) == (0, 0)
    assert math.isnan(m["precision"])


def test_le_kappa_est_indefini_si_tout_est_faux_des_deux_cotes():
    assert math.isnan(mesurer([False] * 5, [False] * 5)["kappa"])


def test_le_prompt_ne_contient_ni_la_note_ni_le_modele():
    prompt = rediger_prompt(FICHE, avec_attendu=True)

    assert "ATTENDU-SECRET" in prompt
    for secret in ("RAISON-SECRETE", "ORIGINE-SECRETE", "MODELE-SECRET"):
        assert secret not in prompt
    assert "ATTENDU-SECRET" not in rediger_prompt(FICHE, avec_attendu=False)


def test_la_justification_est_ecrite_avant_le_verdict():
    modele = FauxModele(Reponse('{"justification": "Ligne 4.", "correcte": false}'))

    verdict = juger(modele, FICHE, avec_attendu=True)

    assert list(verdict.model_dump()) == ["justification", "correcte"]
    assert verdict.correcte is False
