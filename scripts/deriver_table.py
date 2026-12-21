"""Crée une table de pièces par copie d'une table existante, sans les variantes imprimées ou à motif.

Les vecteurs sont recopiés, pas réencodés : même modèle, même texte encodé, seul le corpus change.
Pas d'index HNSW : le banc mesure en recherche exacte.

Usage : POSTGRES_PASSWORD=... .venv/bin/python -m scripts.deriver_table
"""

import os

import psycopg
from psycopg import sql

from scripts.indexer import DB_DUCKDB, NB_PIECES, lire_pieces

SOURCE = "pieces"
CIBLE = "pieces_nomic_nom_base"


def main() -> None:
    gardees = [num for num, _ in lire_pieces(DB_DUCKDB, NB_PIECES, sans_variantes=True)]
    hote = os.environ.get("POSTGRES_HOST", "localhost")
    with psycopg.connect(
        host=hote,
        port=5432,
        user="postgres",
        password=os.environ["POSTGRES_PASSWORD"],
        dbname="postgres",
    ) as conn:
        # CREATE TABLE sans IF NOT EXISTS : échoue plutôt que de toucher une table existante.
        conn.execute(
            sql.SQL(
                "CREATE TABLE {} AS SELECT * FROM {} WHERE part_num = ANY(%s)"
            ).format(sql.Identifier(CIBLE), sql.Identifier(SOURCE)),
            [gardees],
        )
        conn.commit()
        copiees = conn.execute(
            sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(CIBLE))
        ).fetchone()
        print(
            f"{len(gardees)} pièces gardées dans DuckDB, {copiees} copiées dans {CIBLE}"
        )


if __name__ == "__main__":
    main()
