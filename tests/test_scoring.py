"""Tests de lego_engine.scoring : notation d'une Specification obtenue contre celle attendue."""

import pytest

from lego_engine.scoring import POIDS, notes_par_champ, score
from lego_engine.specification import Specification


def donnees(**surcharges):
    """Les données d'une Specification complète et valide, dont on remplace les champs utiles au test."""
    champs = {
        "objet": {"categorie": "maison", "nom": "maison"},
        "longueur": {"valeur": 24, "unite": "cm"},
        "largeur": {"valeur": 16, "unite": "cm"},
        "hauteur": {"valeur": 18, "unite": "cm"},
        "couleurs": [
            {"partie": "murs", "couleur": "Red"},
            {"partie": "porte", "couleur": "Yellow"},
        ],
        "pieces_cible": 400,
        "pieces_min": None,
        "pieces_max": None,
        "creux": None,
        "particularites": ["porte"],
        "autres_particularites": [],
        "alertes": [],
    }
    return {**champs, **surcharges}


def spec(**surcharges):
    return Specification(**donnees(**surcharges))


def test_weights_add_up_to_one():
    """Les poids totalisent 1 : sinon une réponse parfaite n'aurait pas la note 1."""
    assert sum(POIDS.values()) == pytest.approx(1.0)


def test_identical_specifications_are_exact():
    """Deux spécifications identiques : réponse valide, note 1, réponse exacte."""
    assert score(spec(), spec()) == {
        "niveau1": True,
        "niveau2": pytest.approx(1.0),
        "niveau3": True,
    }


def test_none_spec_scores_zero():
    """Si toutes les tentatives ont échoué (None) : rien de valide, note 0, rien d'exact."""
    assert score(None, spec()) == {"niveau1": False, "niveau2": 0.0, "niveau3": False}


def test_same_length_in_mm_and_cm_is_exact():
    """24 cm et 240 mm sont la même longueur : les unités sont converties avant de comparer."""
    resultat = score(
        spec(longueur={"valeur": 240, "unite": "mm"}),
        spec(longueur={"valeur": 24, "unite": "cm"}),
    )
    assert resultat["niveau3"] is True


def test_dimension_within_tolerance_is_accepted():
    """25 cm contre 24 cm : écart de 4,2 %, sous les 5 % de tolérance."""
    assert (
        score(spec(longueur={"valeur": 25, "unite": "cm"}), spec())["niveau3"] is True
    )


def test_dimension_beyond_tolerance_costs_its_weight():
    """27 cm contre 24 cm : écart de 12,5 %, hors tolérance, la longueur perd son poids (0,10)."""
    resultat = score(spec(longueur={"valeur": 27, "unite": "cm"}), spec())
    assert resultat["niveau2"] == pytest.approx(0.90)
    assert resultat["niveau3"] is False


def test_tiny_dimension_gets_a_one_mm_floor():
    """5 mm attendus : 5 % ne feraient que 0,25 mm, le plancher de 1 mm accepte 5,9 mm mais pas 7 mm."""
    attendue = spec(longueur={"valeur": 5, "unite": "mm"})
    assert (
        score(spec(longueur={"valeur": 5.9, "unite": "mm"}), attendue)["niveau3"]
        is True
    )
    assert (
        score(spec(longueur={"valeur": 7, "unite": "mm"}), attendue)["niveau3"] is False
    )


def test_missing_dimension_costs_its_weight():
    """Une dimension attendue mais absente de la réponse est fausse, comme une dimension inventée."""
    assert score(spec(hauteur=None), spec())["niveau2"] == pytest.approx(0.90)
    assert score(spec(), spec(hauteur=None))["niveau2"] == pytest.approx(0.90)


def test_dimension_in_range_is_accepted_whatever_the_exact_value():
    """Avec une plage en mm (description vague), toute valeur dans la plage est juste."""
    plages = {"longueur": [100, 350]}
    resultat = score(
        spec(longueur={"valeur": 30, "unite": "cm"}), spec(), plages_mm=plages
    )
    assert resultat["niveau3"] is True


def test_dimension_out_of_range_is_refused():
    """40 cm (400 mm) sort de la plage [100, 350] : la longueur perd son poids."""
    plages = {"longueur": [100, 350]}
    resultat = score(
        spec(longueur={"valeur": 40, "unite": "cm"}), spec(), plages_mm=plages
    )
    assert resultat["niveau2"] == pytest.approx(0.90)


def test_colors_are_compared_as_a_set():
    """Les mêmes couleurs dans un autre ordre, avec une autre casse et d'autres parties : exact."""
    obtenues = [
        {"partie": "porte", "couleur": "yellow"},
        {"partie": "mur", "couleur": "RED"},
    ]
    assert score(spec(couleurs=obtenues), spec())["niveau3"] is True


def test_empty_sets_on_both_sides_are_a_perfect_match():
    """Ni couleur ni particularité attendues, et aucune obtenue : c'est juste (pas de division par zéro)."""
    vide = {"couleurs": [], "particularites": []}
    assert score(spec(**vide), spec(**vide))["niveau3"] is True


def test_one_missing_color_gives_partial_credit():
    """Une couleur sur deux trouvée : recouvrement de 1/2, donc 0,20 × 0,5 de perdu."""
    resultat = score(spec(couleurs=[{"partie": None, "couleur": "Red"}]), spec())
    assert resultat["niveau2"] == pytest.approx(0.90)
    assert resultat["niveau3"] is False


def test_wrong_category_costs_its_weight():
    """Une mauvaise catégorie perd 0,25 : la réponse reste valide mais n'est plus exacte."""
    resultat = score(spec(objet={"categorie": "tour", "nom": "maison"}), spec())
    assert resultat == {
        "niveau1": True,
        "niveau2": pytest.approx(0.75),
        "niveau3": False,
    }


def test_free_texts_are_ignored():
    """Le nom, les autres particularités et le texte des alertes ne comptent pas."""
    obtenue = spec(
        objet={"categorie": "maison", "nom": "pavillon"},
        autres_particularites=["jardin"],
        alertes=["une alerte"],
    )
    attendue = spec(alertes=["une alerte différente"])
    assert score(obtenue, attendue)["niveau3"] is True


def test_missing_alert_costs_its_weight():
    """Le cas attend une alerte et la réponse n'en lève aucune : perte de 0,05."""
    resultat = score(
        spec(), spec(alertes=["60 cm ne tient pas dans une boîte de 25 cm"])
    )
    assert resultat["niveau2"] == pytest.approx(0.95)
    assert resultat["niveau3"] is False


def test_unexpected_alert_costs_its_weight():
    """Une alerte levée alors que le cas n'en attend pas coûte autant."""
    assert score(spec(alertes=["inutile"]), spec())["niveau2"] == pytest.approx(0.95)


def test_all_poids_in_notes():
    """Tous les champs sur lesquels le modele est évalué sont présents dans notes."""
    assert set(POIDS) == set(notes_par_champ(spec(), spec(), None))


@pytest.mark.parametrize(
    "champ, valeur",
    [("creux", True), ("pieces_cible", 300), ("pieces_min", 10), ("pieces_max", 500)],
)
def test_each_exact_field_costs_exactly_its_weight(champ, valeur):
    """Un champ comparé tout ou rien (creux, pièces) qui diffère fait perdre exactement son poids."""
    resultat = score(spec(**{champ: valeur}), spec())
    assert resultat["niveau2"] == pytest.approx(1 - POIDS[champ])
    assert resultat["niveau3"] is False


def test_one_missing_particularity_gives_partial_credit():
    """Une particularité sur deux trouvée : recouvrement de 1/2, donc 0,10 × 0,5 de perdu."""
    attendue = spec(particularites=["porte", "fenetres"])
    assert score(spec(particularites=["porte"]), attendue)["niveau2"] == pytest.approx(
        0.95
    )
