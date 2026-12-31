"""Serveur MCP (stdio) : les outils d'OutilsCatalogue (Postgres), plus la fiche d'une pièce et les couleurs (DuckDB)."""

import functools
import logging
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import duckdb
import psycopg
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pgvector.psycopg import register_vector

from lego_engine import catalogue
from lego_engine.ollama_encodeur import OllamaEncodeur
from lego_engine.outils import OutilsCatalogue
from lego_engine.recherche import (
    DIMENSION,
    MODELE,
    PREFIXE_DOCUMENT,
    PREFIXE_REQUETE,
)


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


def get_part(part_num: str) -> dict | None:
    """Utilise cet outil quand tu connais le numéro exact d'une pièce LEGO (par exemple obtenu avec
    rechercher_pieces) et que tu veux sa fiche : nom et catégorie.

    Le numéro est du texte et peut commencer par des zéros ("003381") ou finir par une lettre ("3001a") :
    passe-le tel quel. Retourne null si le numéro n'existe pas. Pour chercher une pièce par son nom,
    utilise rechercher_pieces, pas cet outil.

    Args:
        part_num: numéro de pièce Rebrickable exact, par exemple "3001".
    """
    return _query(catalogue.get_part, part_num)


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


@contextmanager
def ouvrir_outils() -> Iterator[OutilsCatalogue]:
    """Les outils branchés sur Postgres et Ollama. La connexion est fermée à la sortie du bloc with."""
    encodeur = OllamaEncodeur(MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE, DIMENSION)
    with psycopg.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        # Lecture seule, sur les deux tables utiles : scripts/compte_lecture.sql.
        user="lego_lecture",
        password=os.environ["POSTGRES_LECTURE_PASSWORD"],
        dbname="postgres",
        # La connexion dure autant que le serveur : sans autocommit, une seule erreur SQL bloquerait tous les appels suivants.
        autocommit=True,
    ) as conn:
        register_vector(conn)
        yield OutilsCatalogue(encodeur, conn)


def _adapter(outil: Callable[..., Any], verrou: threading.Lock) -> Callable[..., Any]:
    """L'outil tel que le serveur l'expose : un seul appel à la fois, et des erreurs lisibles par le client.

    functools.wraps garde le nom, la signature et la docstring, dont MCP tire le schéma.
    """

    @functools.wraps(outil)
    def adapte(*args: Any, **kwargs: Any) -> Any:
        with verrou:
            try:
                return outil(*args, **kwargs)
            except ValueError as e:
                raise ToolError(e) from e

    return adapte


def creer_serveur(outils: OutilsCatalogue) -> MCPServer:
    """Le serveur et ses outils, sans le lancer : un test peut lui donner des outils branchés sur des faux."""
    serveur = MCPServer("lego-catalogue")
    # MCP exécute les appels simultanés dans des threads différents, qui partageraient la même connexion Postgres.
    verrou = threading.Lock()
    for outil in (
        outils.rechercher_pieces,
        outils.compter_pieces,
        outils.verifier_compatibilite,
    ):
        serveur.add_tool(_adapter(outil, verrou))
    for fonction in (get_part, list_colors, find_color):
        serveur.add_tool(fonction)
    return serveur


def main() -> None:
    # Sur un serveur stdio, stdout est réservé au protocole : pas de print(), les logs vont sur stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    with ouvrir_outils() as outils:
        creer_serveur(outils).run()


if __name__ == "__main__":
    main()
