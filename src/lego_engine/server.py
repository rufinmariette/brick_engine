"""Serveur MCP (stdio) pour interroger le catalogue de briques Rebrickable."""

import logging
import os
import sys

import duckdb
from mcp.server.mcpserver import MCPServer

from lego_engine import catalogue

server = MCPServer("lego-catalogue")


def _connect():
    # Le chemin vient de l'environnement : un client MCP lance le serveur depuis un dossier imprévisible.
    return duckdb.connect(os.environ.get("LEGO_DB", "data/lego.duckdb"), read_only=True)


def _query(fn, *args, **kwargs):
    """Ouvre la base le temps d'un appel, pour ne pas verrouiller le fichier entre deux requêtes."""
    con = _connect()
    try:
        return fn(con, *args, **kwargs)
    finally:
        con.close()


@server.tool()
def search_parts(keyword: str, limit: int = 10) -> dict[str, list]:
    """Utilise cet outil quand tu cherches une pièce LEGO à partir de son nom ou d'un mot qui la décrit
    ("brick", "plate 1 x 2") et que tu n'as pas encore son numéro.

    Les noms du catalogue Rebrickable sont en anglais : cherche avec des mots anglais. La recherche
    ignore la casse et porte sur un fragment du nom.

    Args:
        keyword: mot ou fragment à chercher dans le nom de la pièce.
        limit: nombre maximal de résultats retournés.

    Returns:
        {"columns": ["part_num", "name"], "rows": [[...], ...]} : columns donne une seule fois les noms
        des champs et chaque ligne de rows contient les valeurs dans cet ordre, la pièce au nom le plus
        court d'abord. rows est vide si rien ne correspond. Pour connaître la catégorie d'une pièce,
        appelle ensuite get_part avec son part_num.
    """
    return _query(catalogue.search_parts, keyword, limit)


@server.tool()
def get_part(part_num: str) -> dict | None:
    """Utilise cet outil quand tu connais le numéro exact d'une pièce LEGO (par exemple obtenu avec
    search_parts) et que tu veux sa fiche : nom et catégorie.

    Le numéro est du texte et peut commencer par des zéros ("003381") ou finir par une lettre ("3001a") :
    passe-le tel quel. Retourne null si le numéro n'existe pas. Pour chercher une pièce par son nom,
    utilise search_parts, pas cet outil.

    Args:
        part_num: numéro de pièce Rebrickable exact, par exemple "3001".
    """
    return _query(catalogue.get_part, part_num)


@server.tool()
def list_colors(transparent: bool | None = None) -> dict[str, list]:
    """Utilise cet outil pour parcourir toutes les couleurs LEGO du catalogue (plusieurs centaines).
    Si tu connais déjà le nom de la couleur, même approximatif, utilise plutôt find_color.

    Args:
        transparent: true pour ne garder que les couleurs transparentes, false pour les opaques ;
            omets-le pour obtenir toutes les couleurs.

    Returns:
        {"columns": [...], "rows": [[...], ...]} : columns donne une seule fois les noms des champs
        ("id", "name", "rgb", "is_trans") et chaque ligne de rows contient les valeurs dans cet ordre.
        rgb est un code hexadécimal sans "#".
    """
    return _query(catalogue.list_colors, transparent)


@server.tool()
def find_color(name: str, limit: int = 5) -> dict[str, list]:
    """Utilise cet outil quand tu cherches une couleur LEGO à partir de son nom ("blue", "dark red",
    "trans") et que tu veux son id et son code RGB. Préfère-le à list_colors, qui renvoie des centaines
    de couleurs, quand tu connais déjà le nom, même approximatif.

    Les noms du catalogue Rebrickable sont en anglais américain : écris "gray" et non "grey", et
    cherche "bleu" avec "blue". Les couleurs transparentes commencent par "Trans-". La recherche
    ignore la casse et porte sur un fragment du nom.

    Args:
        name: mot ou fragment du nom de la couleur.
        limit: nombre maximal de couleurs retournées.

    Returns:
        {"columns": ["id", "name", "rgb", "is_trans"], "rows": [[...], ...]} : columns donne une seule
        fois les noms des champs et chaque ligne de rows contient les valeurs dans cet ordre, la couleur
        au nom le plus court d'abord (pour "blue", "Blue" avant "Sky Blue"). rows est vide si rien ne
        correspond. rgb est un code hexadécimal sans "#".
    """
    return _query(catalogue.find_color, name, limit)


def main():
    # Sur un serveur stdio, stdout sert au protocole : un print() casserait la connexion. Logs sur stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    server.run()


if __name__ == "__main__":
    main()
