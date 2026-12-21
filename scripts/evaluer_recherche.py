"""Mesure une stratégie de recherche sur les requêtes de tests/fixtures/requetes_recherche.jsonl.

Usage : POSTGRES_PASSWORD=... .venv/bin/python -m scripts.evaluer_recherche --strategie trigrammes|vecteurs [--table pieces] [--traduire]

La recherche vectorielle est exacte (index HNSW désactivé) : on ne mesure que le corpus et le modèle.
"""

import argparse
import json
import os
from collections.abc import Callable
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from lego_engine.llm import ModeleChat
from lego_engine.metriques import rang_reciproque, rappel_a_k
from lego_engine.ollama_chat import OllamaChat
from lego_engine.ollama_encodeur import OllamaEncodeur
from lego_engine.traduction import traduire_requete
from scripts.indexer import DIMENSION, MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE
from scripts.rechercher import rechercher

REQUETES = Path("tests/fixtures/requetes_recherche.jsonl")
LIMITE = 20
MODELE_CHAT = "llama3.2:3b"

# Une stratégie : (requête, nombre de résultats) -> part_num, du meilleur au moins bon.
Strategie = Callable[[str, int], list[str]]


def rechercher_trigrammes(
    conn: psycopg.Connection, requete: str, limite: int, table: str = "pieces"
) -> list[str]:
    """Les pièces dont le nom partage le plus de trigrammes avec la requête ; ex æquo départagés par part_num."""
    requete_sql = sql.SQL(
        "SELECT part_num FROM {} ORDER BY similarity(nom, %s) DESC, part_num LIMIT %s"
    ).format(sql.Identifier(table))
    lignes = conn.execute(requete_sql, [requete, limite]).fetchall()
    return [ligne[0] for ligne in lignes]


def avec_traduction(strategie: Strategie, modele: ModeleChat) -> Strategie:
    """La même stratégie, appliquée à la requête traduite en anglais ; affiche chaque traduction."""

    def strategie_traduite(requete: str, limite: int) -> list[str]:
        traduction = traduire_requete(modele, requete)
        print(f"{requete!r} -> {traduction!r}")
        return strategie(traduction, limite)

    return strategie_traduite


def evaluer(cas: list[dict], strategie: Strategie) -> list[dict]:
    """Les métriques de chaque requête, avec les résultats obtenus."""
    notes = []
    for c in cas:
        resultats = strategie(c["requete"], LIMITE)
        notes.append(
            {
                **c,
                "resultats": resultats,
                "rappel@5": rappel_a_k(resultats, c["attendues"], 5),
                "rappel@20": rappel_a_k(resultats, c["attendues"], 20),
                "MRR": rang_reciproque(resultats, c["attendues"]),
            }
        )
    return notes


def moyennes(notes: list[dict]) -> dict[str, dict[str, float]]:
    """La moyenne de chaque métrique, par type de requête puis sur l'ensemble (« total »)."""
    groupes: dict[str, list[dict]] = {}
    for note in notes:
        groupes.setdefault(note["type"], []).append(note)
    groupes["total"] = notes
    return {
        nom: {
            m: sum(n[m] for n in groupe) / len(groupe)
            for m in ("rappel@5", "rappel@20", "MRR")
        }
        for nom, groupe in groupes.items()
    }


def afficher(notes: list[dict]) -> None:
    """Affiche les moyennes, puis le top 5 des requêtes dont une pièce attendue y manque."""
    print(f"{'type':<12}{'rappel@5':>10}{'rappel@20':>11}{'MRR':>7}")
    for nom, m in moyennes(notes).items():
        print(f"{nom:<12}{m['rappel@5']:>10.2f}{m['rappel@20']:>11.2f}{m['MRR']:>7.2f}")
    print("\nRequêtes dont le rappel@5 est inférieur à 1 :")
    for n in notes:
        if n["rappel@5"] < 1:
            print(
                f"{n['id']:>3} {n['requete']!r} attendues={n['attendues']} top5={n['resultats'][:5]}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategie", choices=["trigrammes", "vecteurs"], required=True
    )
    parser.add_argument("--table", default="pieces")
    parser.add_argument("--traduire", action="store_true")
    args = parser.parse_args()

    cas = [
        json.loads(ligne) for ligne in REQUETES.read_text(encoding="utf-8").splitlines()
    ]
    hote = os.environ.get("POSTGRES_HOST", "localhost")
    with psycopg.connect(
        host=hote,
        port=5432,
        user="postgres",
        password=os.environ["POSTGRES_PASSWORD"],
        dbname="postgres",
    ) as conn:
        strategie: Strategie
        if args.strategie == "trigrammes":
            conn.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
            strategie = lambda requete, limite: rechercher_trigrammes(  # noqa: E731
                conn, requete, limite, args.table
            )
        else:
            register_vector(conn)
            conn.execute("SET enable_indexscan = off")
            encodeur = OllamaEncodeur(
                MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE, DIMENSION
            )
            strategie = lambda requete, limite: [  # noqa: E731
                ligne[0]
                for ligne in rechercher(conn, encodeur, requete, limite, args.table)
            ]
        if args.traduire:
            strategie = avec_traduction(strategie, OllamaChat(MODELE_CHAT))
        afficher(evaluer(cas, strategie))


if __name__ == "__main__":
    main()
