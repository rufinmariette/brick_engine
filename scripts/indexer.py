"""Indexe des pièces DuckDB dans Postgres/pgvector : lit, encode par lots, insère.

Usage : POSTGRES_PASSWORD=... .venv/bin/python -m scripts.indexer [--table pieces] [--sans-variantes] [--avec-categorie]

La colonne `nom` de la table contient le texte encodé (avec la catégorie si --avec-categorie).

Vérification après indexation :
    SELECT count(*), vector_dims(embedding) FROM pieces GROUP BY 2;
"""

import argparse
import os
from pathlib import Path

import duckdb
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from lego_engine.encodeur import Encodeur
from lego_engine.ollama_encodeur import OllamaEncodeur

NB_PIECES = 500000
TAILLE_LOT = 50
DB_DUCKDB = Path("data/lego.duckdb")
MODELE = "nomic-embed-text"
PREFIXE_DOCUMENT = "search_document: "
PREFIXE_REQUETE = "search_query: "
DIMENSION = 768


# Variante imprimée ou à motif : suffixe pr/pat, et la pièce de base (suffixe coupé) existe au catalogue.
# Les pièces qui n'existent qu'imprimées n'ont pas de base : elles restent dans le corpus.
FILTRE_SANS_VARIANTES = r"""
    WHERE NOT (
        regexp_matches(p.part_num, '(pr|pat)')
        AND EXISTS (
            SELECT 1 FROM parts base
            WHERE base.part_num = regexp_replace(p.part_num, '(pr|pat)\w*$', '')
        )
    )
"""


def lire_pieces(
    db_path: Path,
    limite: int,
    sans_variantes: bool = False,
    avec_categorie: bool = False,
) -> list[tuple[str, str]]:
    """Les `limite` premières pièces (par part_num) : (part_num, texte à encoder).

    Le texte est le nom, suivi de la catégorie entre parenthèses si `avec_categorie`.
    """
    filtre = FILTRE_SANS_VARIANTES if sans_variantes else ""
    if avec_categorie:
        texte = "p.name || ' (' || c.name || ')'"
        jointure = "JOIN part_categories c ON c.id = p.part_cat_id"
    else:
        texte = "p.name"
        jointure = ""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute(
            f"SELECT p.part_num, {texte} FROM parts p {jointure} {filtre} ORDER BY p.part_num LIMIT ?",
            [limite],
        ).fetchall()
    finally:
        con.close()


def creer_table(conn: psycopg.Connection, encoder: Encodeur, table: str) -> None:
    """Crée l'extension et la table. register_vector vient après CREATE EXTENSION, sinon le type vector est inconnu."""
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.execute(
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS {} ("
            "part_num text PRIMARY KEY, nom text NOT NULL, embedding vector({}))"
        ).format(sql.Identifier(table), sql.Literal(encoder.dimension))
    )
    conn.commit()


def creer_index(conn: psycopg.Connection, table: str) -> None:
    """Crée l'index HNSW (distance cosinus, comme `<=>` dans rechercher.py), après l'insertion : plus rapide à construire."""
    conn.execute(
        sql.SQL(
            "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops)"
        ).format(sql.Identifier(f"{table}_embedding_hnsw"), sql.Identifier(table))
    )
    conn.commit()


def indexer(
    conn: psycopg.Connection,
    encodeur: Encodeur,
    pieces: list[tuple[str, str]],
    taille_lot: int,
    table: str,
) -> None:
    """Encode les noms par lots et insère. Une pièce déjà présente est ignorée : on peut relancer le script."""
    for debut in range(0, len(pieces), taille_lot):
        lot = pieces[debut : debut + taille_lot]
        vecteurs = encodeur.encoder_documents([nom for _, nom in lot])
        lignes = [
            (num, nom, vecteur)
            for (num, nom), vecteur in zip(lot, vecteurs, strict=True)
        ]
        with conn.cursor() as cur:
            cur.executemany(
                sql.SQL(
                    "INSERT INTO {} VALUES (%s, %s, %s) ON CONFLICT (part_num) DO NOTHING"
                ).format(sql.Identifier(table)),
                lignes,
            )
        conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="pieces")
    parser.add_argument("--sans-variantes", action="store_true")
    parser.add_argument("--avec-categorie", action="store_true")
    args = parser.parse_args()
    # Hôte "localhost" depuis l'hôte (le port 5432 doit être publié dans compose.yaml), "db" depuis le conteneur app.
    hote = os.environ.get("POSTGRES_HOST", "localhost")
    mot_de_passe = os.environ["POSTGRES_PASSWORD"]
    encodeur = OllamaEncodeur(MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE, DIMENSION)
    with psycopg.connect(
        host=hote, port=5432, user="postgres", password=mot_de_passe, dbname="postgres"
    ) as conn:
        creer_table(conn, encodeur, args.table)
        pieces = lire_pieces(
            DB_DUCKDB, NB_PIECES, args.sans_variantes, args.avec_categorie
        )
        indexer(conn, encodeur, pieces, TAILLE_LOT, args.table)
        creer_index(conn, args.table)


if __name__ == "__main__":
    main()
