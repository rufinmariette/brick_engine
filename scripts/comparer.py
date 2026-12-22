"""Affiche les métriques d'évaluations enregistrées, avec leur intervalle de confiance à 95 %.

Usage : .venv/bin/python -m scripts.comparer .cache/evaluations/*.json [--reference FICHIER]

Avec --reference, affiche l'écart à cette évaluation, requête par requête (différence appariée).
Les fichiers sont écrits par scripts.evaluer_recherche. Ni Postgres ni Ollama ne sont nécessaires.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.evaluer_recherche import par_type

METRIQUES = ("rappel@5", "rappel@20", "MRR")
N_TIRAGES = 10_000


def intervalle_bootstrap(
    valeurs: np.ndarray, n_tirages: int = N_TIRAGES, graine: int = 0
) -> tuple[float, float]:
    """L'intervalle à 95 % de la moyenne, en rééchantillonnant les valeurs (une par requête)."""
    # Un seul générateur pour tous les tirages : recréé dans la boucle, il redonnerait le même échantillon.
    rng = np.random.default_rng(seed=graine)
    moyennes = []
    for _ in range(n_tirages):
        echantillon = rng.choice(valeurs, size=len(valeurs), replace=True)
        moyennes.append(echantillon.mean())
    return tuple(np.quantile(moyennes, [0.025, 0.975]))


def differences(notes: list[dict], reference: list[dict]) -> list[dict]:
    """Les notes moins celles de la référence, requête par requête ; mêmes requêtes, dans le même ordre."""
    return [
        {**n, **{m: n[m] - r[m] for m in METRIQUES}}
        for n, r in zip(notes, reference, strict=True)
    ]


def afficher(nom: str, notes: list[dict]) -> None:
    """Affiche chaque métrique par type puis au total : moyenne [bas ; haut]."""
    print(f"\n{nom}")
    print(f"{'type':<12}" + "".join(f"{m:<22}" for m in METRIQUES))
    for type_requete, groupe in par_type(notes).items():
        ligne = f"{type_requete:<12}"
        for m in METRIQUES:
            valeurs = np.array([note[m] for note in groupe])
            bas, haut = intervalle_bootstrap(valeurs)
            ligne += f"{f'{valeurs.mean():.2f} [{bas:.2f} ; {haut:.2f}]':<22}"
        print(ligne)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fichiers", nargs="+", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    for fichier in args.fichiers:
        notes = json.loads(fichier.read_text(encoding="utf-8"))
        nom = fichier.stem
        if args.reference:
            reference = json.loads(args.reference.read_text(encoding="utf-8"))
            notes = differences(notes, reference)
            nom = f"{nom} moins {args.reference.stem}"
        afficher(nom, notes)


if __name__ == "__main__":
    main()
