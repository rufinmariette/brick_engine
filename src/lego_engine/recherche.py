"""Recherche de pièces par le sens, avec la meilleure configuration mesurée (voir README, « Recherche de pièces »)."""

import psycopg
from psycopg import sql

from lego_engine.encodeur import Encodeur
from lego_engine.llm import ModeleChat
from lego_engine.traduction import traduire_requete

TABLE = "pieces_nomic_nomcat_base"

RECHERCHE = sql.SQL("""
    WITH proches AS (
        SELECT part_num, embedding <=> %s AS distance
        FROM {}
        ORDER BY distance, part_num
        LIMIT %s
    )
    SELECT part_num, catalogue.nom, catalogue.categorie
    FROM proches JOIN catalogue USING (part_num)
    ORDER BY distance, part_num
""").format(sql.Identifier(TABLE))


def rechercher_pieces(
    requete: str,
    k: int,
    *,
    encodeur: Encodeur,
    modele: ModeleChat,
    conn: psycopg.Connection,
) -> list[dict[str, str]]:
    """Les k pièces les plus proches de la requête, de la meilleure à la moins bonne : part_num, nom, categorie.

    La requête est traduite en anglais avant l'encodage. `conn` doit avoir été passée à register_vector,
    et la table `catalogue` exister (scripts.charger_catalogue).
    """
    vecteur = encodeur.encoder_requete(traduire_requete(modele, requete))
    with conn.transaction():
        # Recherche exacte : l'index HNSW dégrade le rappel. SET LOCAL ne vaut que pour cette transaction.
        conn.execute("SET LOCAL enable_indexscan = off")
        lignes = conn.execute(RECHERCHE, [vecteur, k]).fetchall()
    return [
        {"part_num": part_num, "nom": nom, "categorie": categorie}
        for part_num, nom, categorie in lignes
    ]
