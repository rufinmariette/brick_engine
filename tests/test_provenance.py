"""Tests de lego_engine.provenance : quels numéros de pièce ont une source, et lesquels sont refusés."""

import pytest

from lego_engine.llm import AppelOutil
from lego_engine.provenance import a_une_source, controler_appel, controler_reponse


def question(texte):
    return {"role": "user", "content": texte}


def resultat(texte):
    return {"role": "tool", "tool_name": "rechercher_pieces", "content": texte}


@pytest.mark.parametrize(
    ("numero", "texte", "attendu"),
    [
        ("3001", "Compatible avec la 3001.", True),
        ("3068b", "La pièce 3068b, tu connais ?", True),
        ("3068", "La pièce 3068b, tu connais ?", False),
        ("300", "La pièce 3001", False),
        ("2", "Une brique 2x4", False),
        ("14728c21", "La pièce 14728c21.6", False),
        ("14728c21.6", "La pièce 14728c21.6.", True),
        ("14728c21.6", "La pièce 14728c21x6", False),
        ("3001", "La (3001), la **3001** ou la 3001?", True),
        ("3001", '{"gammes": {"3001": "standard"}}', True),
    ],
)
def test_le_numero_doit_figurer_en_mot_entier(numero, texte, attendu):
    assert a_une_source(numero, [question(texte)]) is attendu


def test_un_resultat_d_outil_est_une_source():
    """Chaque ligne du résultat compte, pas seulement la première."""
    messages = [
        question("une pièce 2x4"),
        resultat("3001 | Brick 2 x 4 | Bricks\n3020 | Plate 2 x 4 | Plates"),
    ]

    assert a_une_source("3001", messages)
    assert a_une_source("3020", messages)


def test_le_texte_du_modele_n_est_pas_une_source():
    messages = [question("une brique"), {"role": "assistant", "content": "La 3005 ?"}]

    assert not a_une_source("3005", messages)


@pytest.mark.parametrize("role", ["tool", "user"])
def test_une_alerte_qui_cite_le_numero_n_est_pas_une_source(role):
    messages = [
        question("une brique"),
        {"role": role, "content": "3005 refusé", "alerte": True},
    ]

    assert not a_une_source("3005", messages)


def test_controler_appel_ne_cite_que_les_numeros_sans_source():
    messages = [question("la 3001 et une plaque")]
    compter = AppelOutil(
        "compter_pieces",
        {"pieces": [{"part_num": p, "quantite": 1} for p in ("3001", "3024")]},
    )
    verifier = AppelOutil(
        "verifier_compatibilite", {"part_num_1": "3001", "part_num_2": "3005"}
    )

    refus_compter = controler_appel(compter, messages)
    refus_verifier = controler_appel(verifier, messages)

    assert refus_compter and "3024" in refus_compter and "3001" not in refus_compter
    assert refus_verifier and "3005" in refus_verifier and "3001" not in refus_verifier


@pytest.mark.parametrize(
    "appel",
    [
        AppelOutil("rechercher_pieces", {"requete": "brick 3005"}),
        AppelOutil("compter_pieces", {"pieces": "3005"}),
        AppelOutil("compter_pieces", {}),
        AppelOutil("verifier_compatibilite", {}),
    ],
)
def test_une_recherche_ou_un_appel_mal_forme_passe_le_controle(appel):
    assert controler_appel(appel, [question("une brique")]) is None


@pytest.mark.parametrize(
    "texte",
    [
        "12 briques 2x4 inclinées à 45 degrés, en 2 x 4 x 1 1/3.",
        "LEGO, fondé en 1932, a créé la brique en 1958.",
        "Prends la **3001**.",
    ],
)
def test_controler_reponse_accepte(texte):
    assert controler_reponse(texte, [question("la 3001 ?")]) is None


def test_controler_reponse_refuse_un_numero_invente():
    refus = controler_reponse("C'est la **4005**.", [question("une Duplo 2x2 ?")])

    assert refus and "4005" in refus


def test_controler_reponse_prend_une_quantite_pour_un_numero():
    """Faux positif connu, accepté pour garder une règle simple ; un total rendu par compter_pieces a une source."""
    assert controler_reponse("Une boîte de 1500 pièces.", [question("Quoi acheter ?")])
