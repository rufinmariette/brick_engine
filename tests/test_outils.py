"""Tests de lego_engine.outils : ce que le modèle voit des outils, et ce qu'ils transmettent à la recherche."""

import numpy as np
import pytest
from ollama._utils import convert_function_to_tool

from lego_engine.dimensions import motif_dimensions
from lego_engine.outils import OutilsCatalogue
from tests.fakes import FausseConnexion, FauxEncodeur


def schema(outil):
    """Ce que le modèle voit de l'outil : nom, description et paramètres."""
    return convert_function_to_tool(outil).model_dump(exclude_none=True)["function"]


def test_le_modele_ne_voit_que_la_requete():
    outils = OutilsCatalogue(FauxEncodeur(), FausseConnexion([]))

    parametres = schema(outils.rechercher_pieces)["parameters"]

    assert list(parametres["properties"]) == ["requete"]
    assert parametres["required"] == ["requete"]


def test_les_outils_et_leurs_parametres_sont_decrits():
    outils = OutilsCatalogue(FauxEncodeur(), FausseConnexion([]))

    for outil in (
        outils.rechercher_pieces,
        outils.compter_pieces,
        outils.verifier_compatibilite,
    ):
        vu = schema(outil)
        assert vu.get("description")
        for nom, parametre in vu["parameters"]["properties"].items():
            assert parametre["description"], f"{nom} n'a pas de description"


def test_transmet_la_requete_intacte_et_demande_cinq_pieces():
    conn = FausseConnexion([])

    OutilsCatalogue(FauxEncodeur(), conn).rechercher_pieces("brick 2 x 4")

    parametres = conn.appels[-1][1]
    np.testing.assert_array_equal(
        parametres["vecteur"], FauxEncodeur().encoder_requete("brick 2 x 4")
    )
    assert parametres["k"] == 5


@pytest.mark.parametrize(
    ("requete", "motif"),
    [("plate 2 x 4", motif_dimensions("2x4")), ("window", None)],
)
def test_filtre_sur_les_dimensions_lues_dans_la_requete(requete, motif):
    conn = FausseConnexion([])

    OutilsCatalogue(FauxEncodeur(), conn).rechercher_pieces(requete)

    assert conn.appels[-1][1]["motif"] == motif


def test_la_recherche_donne_une_ligne_par_piece():
    conn = FausseConnexion(
        [("3001", "Brick 2 x 4", "Bricks"), ("3020", "Plate 2 x 4", "Plates")]
    )

    resultat = OutilsCatalogue(FauxEncodeur(), conn).rechercher_pieces("2 x 4")

    assert resultat == "3001 | Brick 2 x 4 | Bricks\n3020 | Plate 2 x 4 | Plates"


def test_une_recherche_sans_resultat_le_dit():
    outils = OutilsCatalogue(FauxEncodeur(), FausseConnexion([]))

    assert outils.rechercher_pieces("brick 99 x 99") == "Aucune pièce trouvée."


def outils_avec(*lignes):
    """Les outils branchés sur un catalogue réduit à ces lignes (part_num, categorie)."""
    return OutilsCatalogue(FauxEncodeur(), FausseConnexion(list(lignes)))


def test_compter_pieces_additionne_les_quantites_meme_pour_un_numero_repete():
    outils = outils_avec(("3001", "Bricks"), ("3020", "Plates"))

    total = outils.compter_pieces(
        [
            {"part_num": "3001", "quantite": 4},
            {"part_num": "3020", "quantite": "2"},
            {"part_num": "3001", "quantite": 1},
        ]
    )

    assert total == 7


def test_compter_pieces_cite_les_pieces_inexistantes_au_lieu_d_un_total_partiel():
    outils = outils_avec(("3001", "Bricks"))

    with pytest.raises(ValueError, match="absentes du catalogue : 99x, 88y"):
        outils.compter_pieces(
            [
                {"part_num": "3001", "quantite": 4},
                {"part_num": "99x", "quantite": 1},
                {"part_num": "88y", "quantite": 1},
            ]
        )


@pytest.mark.parametrize(
    "pieces",
    ["3001", ["3001"], [{"part_num": "3001"}], [{"part_num": "3001", "quantite": 0}]],
)
def test_compter_pieces_refuse_une_liste_mal_formee(pieces):
    with pytest.raises(ValueError, match="pieces doit être|supérieure ou égale à 1"):
        outils_avec(("3001", "Bricks")).compter_pieces(pieces)


@pytest.mark.parametrize(
    ("categorie", "gamme", "meme_gamme"),
    [("Plates", "standard", True), ("Duplo, Quatro and Primo", "Duplo", False)],
)
def test_verifier_compatibilite_compare_les_gammes_et_dit_sa_limite(
    categorie, gamme, meme_gamme
):
    outils = outils_avec(("3001", "Bricks"), ("autre", categorie))

    resultat = outils.verifier_compatibilite("3001", "autre")

    assert resultat["meme_gamme"] == meme_gamme
    assert resultat["gammes"] == {"3001": "standard", "autre": gamme}
    assert "s'emboîtent" in resultat["non_verifie"]


def test_verifier_compatibilite_refuse_une_piece_inexistante():
    with pytest.raises(ValueError, match="absentes du catalogue : 99x"):
        outils_avec(("3001", "Bricks")).verifier_compatibilite("3001", "99x")
