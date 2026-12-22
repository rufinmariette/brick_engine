"""Tests de lego_engine.recherche, avec un faux modèle, un faux encodeur et une fausse connexion."""

from contextlib import nullcontext

import numpy as np

from lego_engine.llm import Reponse
from lego_engine.recherche import rechercher_pieces
from tests.fakes import FauxEncodeur, FauxModele


class FausseConnexion:
    """Renvoie toujours les mêmes lignes et garde chaque appel ; le SQL n'est pas exécuté."""

    def __init__(self, lignes):
        self.lignes = lignes
        self.appels = []

    def transaction(self):
        return nullcontext()

    def execute(self, requete, parametres=None):
        self.appels.append((requete, parametres))
        return self

    def fetchall(self):
        return self.lignes


def lancer(conn, k=2):
    return rechercher_pieces(
        "brique 2x4",
        k,
        encodeur=FauxEncodeur(),
        modele=FauxModele(Reponse(texte='{"requete": "brick 2x4"}')),
        conn=conn,
    )


def test_renvoie_des_pieces_compactes_dans_l_ordre_de_la_base():
    conn = FausseConnexion(
        [("3001", "Brick 2 x 4", "Bricks"), ("3020", "Plate 2 x 4", "Plates")]
    )

    assert lancer(conn) == [
        {"part_num": "3001", "nom": "Brick 2 x 4", "categorie": "Bricks"},
        {"part_num": "3020", "nom": "Plate 2 x 4", "categorie": "Plates"},
    ]


def test_encode_la_requete_traduite_et_transmet_k():
    conn = FausseConnexion([])

    lancer(conn, k=7)

    vecteur, k = conn.appels[-1][1]
    np.testing.assert_array_equal(vecteur, FauxEncodeur().encoder_requete("brick 2x4"))
    assert k == 7


def test_desactive_l_index_avant_la_recherche():
    conn = FausseConnexion([])

    lancer(conn)

    assert conn.appels[0][0] == "SET LOCAL enable_indexscan = off"
    assert len(conn.appels) == 2
