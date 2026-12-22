"""Tests de lego_engine.recherche, avec un faux encodeur et une fausse connexion."""

import numpy as np
import pytest

from lego_engine.dimensions import motif_dimensions
from lego_engine.recherche import RECHERCHE, rechercher_pieces
from tests.fakes import FausseConnexion, FauxEncodeur


def lancer(conn, k=2, dimensions=None):
    return rechercher_pieces(
        "brick 2x4",
        k,
        encodeur=FauxEncodeur(),
        conn=conn,
        dimensions=dimensions,
    )


def test_renvoie_des_pieces_compactes_dans_l_ordre_de_la_base():
    conn = FausseConnexion(
        [("3001", "Brick 2 x 4", "Bricks"), ("3020", "Plate 2 x 4", "Plates")]
    )

    assert lancer(conn) == [
        {"part_num": "3001", "nom": "Brick 2 x 4", "categorie": "Bricks"},
        {"part_num": "3020", "nom": "Plate 2 x 4", "categorie": "Plates"},
    ]


def test_encode_la_requete_et_transmet_k():
    conn = FausseConnexion([])

    lancer(conn, k=7)

    parametres = conn.appels[-1][1]
    np.testing.assert_array_equal(
        parametres["vecteur"], FauxEncodeur().encoder_requete("brick 2x4")
    )
    assert parametres["k"] == 7
    assert parametres["motif"] is None


def test_la_requete_sql_utilise_le_motif_des_dimensions():
    conn = FausseConnexion([])

    lancer(conn, dimensions="2x4")

    assert conn.appels[-1][1]["motif"] == motif_dimensions("2x4")
    assert "%(motif)s" in RECHERCHE.as_string(None)


def test_des_dimensions_illisibles_levent_une_erreur_avant_la_recherche():
    conn = FausseConnexion([])

    with pytest.raises(ValueError, match="dimensions illisibles"):
        lancer(conn, dimensions="grand")

    assert conn.appels == []


def test_desactive_l_index_avant_la_recherche():
    conn = FausseConnexion([])

    lancer(conn)

    assert conn.appels[0][0] == "SET LOCAL enable_indexscan = off"
    assert len(conn.appels) == 2
