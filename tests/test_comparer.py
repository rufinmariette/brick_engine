"""Tests de scripts.comparer : intervalle bootstrap de la moyenne et différence appariée."""

import numpy as np
import pytest

from scripts.comparer import differences, intervalle_bootstrap


def test_des_valeurs_constantes_donnent_un_intervalle_de_largeur_nulle():
    assert intervalle_bootstrap(np.full(40, 0.5)) == pytest.approx((0.5, 0.5))


def test_la_meme_graine_donne_le_meme_intervalle():
    valeurs = np.array([0.0, 0.2, 0.5, 1.0])

    assert intervalle_bootstrap(valeurs, graine=1) == intervalle_bootstrap(
        valeurs, graine=1
    )


def test_sur_des_valeurs_0_ou_1_l_intervalle_est_proche_de_la_formule_normale():
    valeurs = np.array([1.0] * 25 + [0.0] * 15)
    p = valeurs.mean()
    marge = 1.96 * np.sqrt(p * (1 - p) / len(valeurs))

    assert intervalle_bootstrap(valeurs) == pytest.approx(
        (p - marge, p + marge), abs=0.03
    )


def test_differences_soustrait_la_reference_requete_par_requete():
    notes = [
        {"id": 1, "rappel@5": 1.0, "rappel@20": 1.0, "MRR": 0.5},
        {"id": 2, "rappel@5": 0.0, "rappel@20": 1.0, "MRR": 0.1},
    ]
    reference = [
        {"id": 1, "rappel@5": 0.0, "rappel@20": 1.0, "MRR": 0.25},
        {"id": 2, "rappel@5": 0.5, "rappel@20": 0.0, "MRR": 0.1},
    ]

    assert differences(notes, reference) == [
        {"id": 1, "rappel@5": 1.0, "rappel@20": 0.0, "MRR": 0.25},
        {"id": 2, "rappel@5": -0.5, "rappel@20": 1.0, "MRR": 0.0},
    ]
