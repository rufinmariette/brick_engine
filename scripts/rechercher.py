"""Recherche sémantique : les pièces les plus proches d'une requête texte.

Usage : POSTGRES_PASSWORD=... .venv/bin/python -m scripts.rechercher "brique plate 2 x 4"
"""

import os
import sys

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from lego_engine.encodeur import Encodeur
from lego_engine.ollama_encodeur import OllamaEncodeur
from lego_engine.recherche import DIMENSION, MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE


def rechercher(
    conn: psycopg.Connection,
    encodeur: Encodeur,
    requete: str,
    limite: int,
    table: str = "pieces",
) -> list[tuple[str, str, float]]:
    """Les `limite` pièces de `table` les plus proches de la requête : (part_num, nom, distance)."""
    vecteur = encodeur.encoder_requete(requete)
    requete_sql = sql.SQL(
        "SELECT part_num, nom, embedding <=> %s FROM {} ORDER BY 3 LIMIT %s"
    ).format(sql.Identifier(table))
    return conn.execute(requete_sql, [vecteur, limite]).fetchall()


def main() -> None:
    requete = sys.argv[1]
    hote = os.environ.get("POSTGRES_HOST", "localhost")
    mot_de_passe = os.environ["POSTGRES_PASSWORD"]
    encodeur = OllamaEncodeur(MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE, DIMENSION)
    with psycopg.connect(
        host=hote, port=5432, user="postgres", password=mot_de_passe, dbname="postgres"
    ) as conn:
        register_vector(conn)
        results = rechercher(conn, encodeur, requete, 5)
        for row in results:
            print(f"{row[2]} {row[0]} {row[1]}")


if __name__ == "__main__":
    main()
