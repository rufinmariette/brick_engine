"""Les outils montrés au modèle : leur signature et leur docstring sont tout ce qu'il en voit."""

from typing import Any

import psycopg

from lego_engine import recherche
from lego_engine.dimensions import extraire_dimensions
from lego_engine.encodeur import Encodeur

NB_RESULTATS = 5

# Catégorie du catalogue -> gamme. Une catégorie absente est classée « standard ».
GAMMES = {
    "Duplo, Quatro and Primo": "Duplo",
    "Modulex": "Modulex",
    "Clikits": "Clikits",
    "Znap": "Znap",
}


class OutilsCatalogue:
    """Porte les dépendances des outils, pour qu'elles n'apparaissent pas dans le schéma envoyé au modèle."""

    def __init__(self, encodeur: Encodeur, conn: psycopg.Connection) -> None:
        self.encodeur = encodeur
        self.conn = conn

    def rechercher_pieces(self, requete: str) -> str:
        """Utilise cet outil quand tu cherches une pièce LEGO à partir de son nom ou d'un terme qui la décrit
        ("brick", "plate 1 x 2") et que tu n'as pas encore son numéro, ou quand tu cherches à identifier quelles pièces existantes répondent à ton besoin.
        Les noms du catalogue Rebrickable sont en anglais : cherche avec des mots anglais.
        Tu peux décrire la pièce ou son usage.
        N'appelle pas cet outil pour avoir des informations générales.
        Il renvoie maximum 5 pièces proches, de la plus proche à la moins proche (il peut se tromper), une par ligne : numéro | nom | catégorie.
        Si le résultat ne te satisfait pas, tu peux le rappeler avec une requete reformulée.

        Args:
            requete: type de pièce en anglais, suivi de ses dimensions recopiées telles quelles s'il y en a. exemple : pour "brique plate 2x4", appelle cet outil avec requete="plate 2x4". Les pièces qui n'ont pas ces dimensions sont écartées.
        """
        pieces = recherche.rechercher_pieces(
            requete,
            NB_RESULTATS,
            encodeur=self.encodeur,
            conn=self.conn,
            dimensions=extraire_dimensions(requete),
        )
        if not pieces:
            return "Aucune pièce trouvée."
        # Une ligne par pièce plutôt que du JSON, qui répète les clés : le modèle relit ce texte à chaque étape.
        # split() puis join() retirent les sauts de ligne : un nom ne peut pas imiter une ligne « numéro | nom ».
        return "\n".join(
            " ".join(f"{p['part_num']} | {p['nom']} | {p['categorie']}".split())
            for p in pieces
        )

    def compter_pieces(self, pieces: list[dict[str, Any]]) -> int:
        """Utilise cet outil pour calculer le nombre total de pièces d'une liste, quand tu connais le numéro
        et la quantité de chaque pièce. Ne fais jamais ce calcul toi-même.
        Il renvoie le total, ou une erreur qui cite les numéros absents du catalogue.

        Args:
            pieces: la liste des pièces, chacune avec son numéro et sa quantité. exemple : [{"part_num": "<numéro>", "quantite": 6}, {"part_num": "<numéro>", "quantite": 1}].
        """
        try:
            lignes = [(str(p["part_num"]), int(p["quantite"])) for p in pieces]
        except (TypeError, KeyError, ValueError):
            raise ValueError(
                'pieces doit être une liste comme [{"part_num": "<numéro>", "quantite": 6}]'
            ) from None
        if any(quantite < 1 for _, quantite in lignes):
            raise ValueError("chaque quantite doit être supérieure ou égale à 1")
        self._categories([part_num for part_num, _ in lignes])
        return sum(quantite for _, quantite in lignes)

    def verifier_compatibilite(
        self, part_num_1: str, part_num_2: str
    ) -> dict[str, Any]:
        """Utilise cet outil quand on demande si deux pièces LEGO vont ensemble, et que tu connais leurs deux numéros.
        Il dit seulement si elles sont de la même gamme (standard, Duplo, Modulex, Clikits, Znap).
        Il ne sait pas si elles s'emboîtent : dis-le dans ta réponse.

        Args:
            part_num_1: numéro de la première pièce.
            part_num_2: numéro de la deuxième pièce.
        """
        categories = self._categories([part_num_1, part_num_2])
        gammes = {
            part_num: GAMMES.get(categories[part_num], "standard")
            for part_num in (part_num_1, part_num_2)
        }
        return {
            "meme_gamme": gammes[part_num_1] == gammes[part_num_2],
            "gammes": gammes,
            "non_verifie": "si les pièces s'emboîtent : le catalogue ne décrit ni leurs tenons, ni leurs trous, ni leurs axes",
        }

    def _categories(self, part_nums: list[str]) -> dict[str, str]:
        """La catégorie de chaque pièce ; ValueError si un numéro n'est pas dans le catalogue."""
        lignes = self.conn.execute(
            "SELECT part_num, categorie FROM catalogue WHERE part_num = ANY(%s)",
            [part_nums],
        ).fetchall()
        categories: dict[str, str] = dict(lignes)
        inconnus = [p for p in dict.fromkeys(part_nums) if p not in categories]
        if inconnus:
            raise ValueError(f"pièces absentes du catalogue : {', '.join(inconnus)}")
        return categories
