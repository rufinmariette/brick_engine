"""Recherche de pièces par le sens, avec la meilleure configuration mesurée (voir README, « Recherche de pièces »)."""

import psycopg
from psycopg import sql

from lego_engine.dimensions import motif_dimensions
from lego_engine.encodeur import Encodeur

# L'encodeur des index : une requête doit être encodée par le modèle qui a encodé les pièces.
MODELE = "nomic-embed-text"
PREFIXE_DOCUMENT = "search_document: "
PREFIXE_REQUETE = "search_query: "
DIMENSION = 768

TABLE = "pieces_nomic_nomcat_base"

# Le filtre passe avant LIMIT : après, il retirerait des pièces du top k sans les remplacer.
RECHERCHE = sql.SQL("""
    WITH proches AS (
        SELECT part_num, embedding <=> %(vecteur)s AS distance
        FROM {}
        WHERE %(motif)s::text IS NULL OR nom ~* %(motif)s
        ORDER BY distance, part_num
        LIMIT %(k)s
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
    conn: psycopg.Connection,
    dimensions: str | None = None,
) -> list[dict[str, str]]:
    """Les k pièces les plus proches de la requête, de la meilleure à la moins bonne : part_num, nom, categorie.

    Avec `dimensions` (« 2x4 »), seules les pièces dont le nom porte ces dimensions sont classées.
    La requête doit être en anglais, comme les noms du catalogue. `conn` doit avoir été passée à register_vector,
    et la table `catalogue` exister (scripts.charger_catalogue).
    """
    parametres = {
        "vecteur": encodeur.encoder_requete(requete),
        "k": k,
        "motif": motif_dimensions(dimensions) if dimensions else None,
    }
    with conn.transaction():
        # Recherche exacte : l'index HNSW dégrade le rappel. SET LOCAL ne vaut que pour cette transaction.
        conn.execute("SET LOCAL enable_indexscan = off")
        lignes = conn.execute(RECHERCHE, parametres).fetchall()
    return [
        {"part_num": part_num, "nom": nom, "categorie": categorie}
        for part_num, nom, categorie in lignes
    ]
