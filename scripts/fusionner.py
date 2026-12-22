"""Recherche hybride : fusionne les classements de deux évaluations enregistrées, puis les note.

Usage : .venv/bin/python -m scripts.fusionner .cache/evaluations/VECTEURS.json .cache/evaluations/TRIGRAMMES.json

Écrit .cache/evaluations/hybride.json, à lire avec scripts.comparer. Ni Postgres ni Ollama ne sont nécessaires.
"""

import argparse
import json
from pathlib import Path

from scripts.evaluer_recherche import EVALUATIONS, enregistrer, evaluer

# Valeur usuelle, non réglée sur nos requêtes : elle atténue l'avantage des tout premiers rangs.
CONSTANTE_RRF = 60


def fusionner(classements: list[list[str]], limite: int) -> list[str]:
    """Les pièces triées par somme de 1 / (CONSTANTE_RRF + rang) sur les classements (Reciprocal Rank Fusion)."""
    scores: dict[str, float] = {}
    for classement in classements:
        for rang, part_num in enumerate(classement, start=1):
            scores[part_num] = scores.get(part_num, 0) + 1 / (CONSTANTE_RRF + rang)
    # sorted garde l'ordre d'insertion des ex æquo : le premier classement passe devant.
    return sorted(scores, key=lambda part_num: -scores[part_num])[:limite]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fichiers", nargs=2, type=Path)
    args = parser.parse_args()

    evaluations = [json.loads(f.read_text(encoding="utf-8")) for f in args.fichiers]
    classements = {
        a["requete"]: [a["resultats"], b["resultats"]]
        for a, b in zip(*evaluations, strict=True)
    }
    notes = evaluer(
        evaluations[0],
        lambda requete, limite: fusionner(classements[requete], limite),
    )
    enregistrer(notes, EVALUATIONS / "hybride.json")


if __name__ == "__main__":
    main()
