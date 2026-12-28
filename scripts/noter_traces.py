"""Attache aux traces MLflow les verdicts d'un juge, ou les notes humaines de tests/fixtures/annotations_juge.jsonl.

Usage :
    .venv/bin/python -m scripts.noter_traces --juge qwen_avec --source "qwen3.5:4b, avec attendu"
    .venv/bin/python -m scripts.noter_traces --humain

--juge lit .cache/juge/NOM.json, écrit par scripts.juger. --source dit quel modèle a jugé, et dans quelles conditions :
le fichier ne le contient pas.
--humain n'envoie que les fiches annotées à l'aveugle : une note pré-annotée passerait pour une note humaine.
Demande le service `mlflow` de compose.yaml, et les traces des passages notés (scripts.evaluer_agent --tracer).
Relancer la même commande ajoute les notes une seconde fois.
"""

import argparse
import json
from typing import Any

from mlflow.entities import AssessmentSource

from scripts.annoter import lire
from scripts.juger import SORTIE
from scripts.tracage import connecter, noter_trace


def notes_du_juge(lignes: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    """Les arguments de noter_trace pour chaque verdict écrit par scripts.juger."""
    return [
        {
            "evaluation": ligne["passage"],
            "question": ligne["demande"],
            "nom": "juge",
            "correcte": ligne["juge"]["correcte"],
            "raison": ligne["juge"]["justification"],
            "source": AssessmentSource(source_type="LLM_JUDGE", source_id=source),
        }
        for ligne in lignes
    ]


def notes_humaines(fiches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Les arguments de noter_trace pour chaque fiche annotée à l'aveugle ; les pré-annotées sont écartées."""
    return [
        {
            "evaluation": fiche["passage"],
            "question": fiche["demande"],
            "nom": "humain",
            "correcte": fiche["correcte"],
            "raison": fiche["raison"],
            "source": AssessmentSource(source_type="HUMAN", source_id="annotateur"),
        }
        for fiche in fiches
        if fiche["origine"] == "aveugle"
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    choix = parser.add_mutually_exclusive_group(required=True)
    choix.add_argument("--juge", metavar="NOM")
    choix.add_argument("--humain", action="store_true")
    parser.add_argument("--source")
    args = parser.parse_args()
    if args.juge and not args.source:
        parser.error("--juge demande --source")
    if args.humain:
        notes = notes_humaines(lire())
    else:
        chemin = SORTIE / f"{args.juge}.json"
        lignes = json.loads(chemin.read_text(encoding="utf-8"))
        notes = notes_du_juge(lignes, args.source)
    if not connecter():
        raise SystemExit(1)
    for note in notes:
        noter_trace(**note)
    print(f"{len(notes)} notes enregistrées dans MLflow.")


if __name__ == "__main__":
    main()
