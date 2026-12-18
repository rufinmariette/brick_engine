"""Indexe des pièces DuckDB dans Postgres/pgvector : lit, encode par lots, insère.

Vérification après indexation :
    SELECT count(*), vector_dims(embedding) FROM pieces GROUP BY 2;
"""

import os
from pathlib import Path

import duckdb
import psycopg
from pgvector.psycopg import register_vector

from lego_engine.encodeur import Encodeur
from lego_engine.ollama_encodeur import OllamaEncodeur

NB_PIECES = 500000
TAILLE_LOT = 50
DB_DUCKDB = Path("data/lego.duckdb")
MODELE = "nomic-embed-text"
PREFIXE_DOCUMENT = "search_document: "
PREFIXE_REQUETE = "search_query: "
DIMENSION = 768


def lire_pieces(db_path: Path, limite: int) -> list[tuple[str, str]]:
    """Les `limite` premières pièces (par part_num) : (part_num, nom)."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute(
            "SELECT part_num, name FROM parts ORDER BY part_num LIMIT ?", [limite]
        ).fetchall()
    finally:
        con.close()


def creer_table(conn: psycopg.Connection, encoder: Encodeur) -> None:
    """Crée l'extension et la table. register_vector vient après CREATE EXTENSION, sinon le type vector est inconnu."""
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS pieces ("
        f"part_num text PRIMARY KEY, nom text NOT NULL, embedding vector({encoder.dimension}))"
    )
    conn.commit()


def creer_index(conn: psycopg.Connection) -> None:
    """Crée l'index HNSW (distance cosinus, comme `<=>` dans rechercher.py), après l'insertion : plus rapide à construire."""
    conn.execute(
        "CREATE INDEX IF NOT EXISTS pieces_embedding_hnsw "
        "ON pieces USING hnsw (embedding vector_cosine_ops)"
    )
    conn.commit()


def indexer(
    conn: psycopg.Connection,
    encodeur: Encodeur,
    pieces: list[tuple[str, str]],
    taille_lot: int,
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
                "INSERT INTO pieces VALUES (%s, %s, %s) ON CONFLICT (part_num) DO NOTHING",
                lignes,
            )
        conn.commit()


def main() -> None:
    # Hôte "localhost" depuis l'hôte (le port 5432 doit être publié dans compose.yaml), "db" depuis le conteneur app.
    hote = os.environ.get("POSTGRES_HOST", "localhost")
    mot_de_passe = os.environ["POSTGRES_PASSWORD"]
    encodeur = OllamaEncodeur(MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE, DIMENSION)
    with psycopg.connect(
        host=hote, port=5432, user="postgres", password=mot_de_passe, dbname="postgres"
    ) as conn:
        creer_table(conn, encodeur)
        indexer(conn, encodeur, lire_pieces(DB_DUCKDB, NB_PIECES), TAILLE_LOT)
        creer_index(conn)


if __name__ == "__main__":
    main()
