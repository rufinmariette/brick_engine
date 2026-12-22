"""Tests de scripts.fusionner : fusion des rangs de plusieurs classements."""

from scripts import fusionner as module
from scripts.fusionner import fusionner


def test_une_piece_moyenne_partout_passe_devant_la_premiere_d_une_seule_liste():
    vecteurs = ["X"] + [f"v{i}" for i in range(2, 10)] + ["Y"]
    trigrammes = [f"t{i}" for i in range(1, 10)] + ["Y"]

    fusion = fusionner([vecteurs, trigrammes], 20)

    assert fusion.index("Y") < fusion.index("X")


def test_garde_les_pieces_d_une_seule_liste_et_respecte_la_limite():
    classements = [["a", "b"], ["b", "c"]]

    assert set(fusionner(classements, 20)) == {"a", "b", "c"}
    assert fusionner(classements, 2) == ["b", "a"]


def test_a_score_egal_le_premier_classement_passe_devant():
    vecteurs = [f"v{i}" for i in range(20)]
    trigrammes = [f"t{i}" for i in range(20)]

    fusion = fusionner([vecteurs, trigrammes], 40)

    assert fusion[::2] == vecteurs
    assert fusion[1::2] == trigrammes


def test_le_premier_rang_vaut_1(monkeypatch):
    # Constante 0 : a = 1/1, b = 1/2 + 1/3. Avec un premier rang à 0, le calcul diviserait par zéro.
    monkeypatch.setattr(module, "CONSTANTE_RRF", 0)

    assert fusionner([["a", "b"], ["c", "d", "b"]], 1) == ["a"]
