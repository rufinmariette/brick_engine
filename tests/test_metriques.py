"""Tests de lego_engine.metriques : rappel@k et rang réciproque."""

import pytest

from lego_engine.metriques import rang_reciproque, rappel_a_k

# Classements inventés, valeurs attendues calculées à la main.
RESULTATS_A = ["3002", "3020", "3795", "3001", "3021"]
ATTENDUES_A = ["3001", "3020", "87079"]
RESULTATS_B = ["85984", "3039", "3040b", "3660", "3665"]
ATTENDUES_B = ["54200"]


@pytest.mark.parametrize(
    ("resultats", "attendues", "k", "valeur"),
    [
        (RESULTATS_A, ATTENDUES_A, 3, 1 / 3),
        (RESULTATS_A, ATTENDUES_A, 5, 2 / 3),
        (RESULTATS_B, ATTENDUES_B, 5, 0),
    ],
)
def test_rappel_a_k(resultats, attendues, k, valeur):
    assert rappel_a_k(resultats, attendues, k) == pytest.approx(valeur)


def test_rang_reciproque_prend_la_premiere_bonne_reponse():
    assert rang_reciproque(RESULTATS_A, ATTENDUES_A) == pytest.approx(1 / 2)


def test_rang_reciproque_vaut_zero_si_rien_n_est_trouve():
    assert rang_reciproque(RESULTATS_B, ATTENDUES_B) == 0
