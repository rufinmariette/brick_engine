"""Copie le nom et la catégorie de chaque pièce de DuckDB dans la table `catalogue` de Postgres.

rechercher_pieces la joint à ses résultats : la colonne `nom` des tables de vecteurs contient le texte encodé.

Usage : POSTGRES_PASSWORD=... .venv/bin/python -m scripts.charger_catalogue
"""

import os
from pathlib import Path

import duckdb
import psycopg

from scripts.indexer import DB_DUCKDB


def lire_catalogue(db_path: Path) -> list[tuple[str, str, str]]:
    """Toutes les pièces de DuckDB : (part_num, nom, catégorie)."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.execute(
            "SELECT p.part_num, p.name, c.name "
            "FROM parts p JOIN part_categories c ON c.id = p.part_cat_id"
        ).fetchall()


def main() -> None:
    pieces = lire_catalogue(DB_DUCKDB)
    with psycopg.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=5432,
        user="postgres",
        password=os.environ["POSTGRES_PASSWORD"],
        dbname="postgres",
    ) as conn:
        # CREATE TABLE sans IF NOT EXISTS : échoue plutôt que de toucher une table existante.
        conn.execute(
            "CREATE TABLE catalogue "
            "(part_num text PRIMARY KEY, nom text NOT NULL, categorie text NOT NULL)"
        )
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO catalogue VALUES (%s, %s, %s)", pieces)
    print(f"{len(pieces)} pièces copiées dans catalogue")


if __name__ == "__main__":
    main()
