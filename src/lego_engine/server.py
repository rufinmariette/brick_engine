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
def search_parts(keyword: str, limit: int = 10) -> list[tuple[str, str]]:
    """Utilise cet outil quand tu cherches une pièce LEGO à partir de son nom ou d'un mot qui la décrit
    ("brick", "plate 1 x 2") et que tu n'as pas encore son numéro.

    Les noms du catalogue Rebrickable sont en anglais : cherche avec des mots anglais. La recherche
    ignore la casse et porte sur un fragment du nom.

    Args:
        keyword: mot ou fragment à chercher dans le nom de la pièce.
        limit: nombre maximal de résultats retournés.

    Returns:
        Liste de paires [part_num, name], vide si rien ne correspond. Pour connaître la catégorie
        d'une pièce, appelle ensuite get_part avec son part_num.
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
def list_colors(transparent: bool | None = None) -> list[dict]:
    """Utilise cet outil pour connaître les couleurs LEGO disponibles et leurs codes, par exemple pour
    retrouver l'id et le code RGB d'une couleur à partir de son nom ("Red", "Trans-Clear") avant de la
    citer dans une liste de pièces.

    Args:
        transparent: true pour ne garder que les couleurs transparentes, false pour les opaques ;
            omets-le pour obtenir toutes les couleurs.
    """
    return _query(catalogue.list_colors, transparent)


def main():
    # Sur un serveur stdio, stdout sert au protocole : un print() casserait la connexion. Logs sur stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    server.run()


if __name__ == "__main__":
    main()
