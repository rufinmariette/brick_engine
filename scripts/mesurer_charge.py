"""Envoie les mêmes questions à l'API avec 1, 2, 4 puis 8 clients simultanés : temps, débit et refus.

Chaque client pose une question, attend la réponse, puis prend la suivante. L'API doit tourner (lego_engine.api).
Usage : .venv/bin/python -m scripts.mesurer_charge
"""

import argparse
import json
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

DEMANDES = Path("tests/fixtures/demandes_agent.jsonl")
MEMOIRE_MIN_MO = 1000


def memoire_disponible_mo() -> int:
    for ligne in Path("/proc/meminfo").read_text().splitlines():
        if ligne.startswith("MemAvailable:"):
            return int(ligne.split()[1]) // 1024
    raise RuntimeError("MemAvailable absent de /proc/meminfo")


def poser(adresse: str, question: str) -> tuple[int, float]:
    """Le code HTTP et la durée, ou le code 0 si la mémoire est trop basse pour envoyer la question."""
    if memoire_disponible_mo() < MEMOIRE_MIN_MO:
        return 0, 0.0
    debut = time.perf_counter()
    reponse = httpx.post(
        f"{adresse}/questions", json={"question": question}, timeout=120
    )
    return reponse.status_code, time.perf_counter() - debut


def main() -> None:
    parser = argparse.ArgumentParser(description="Mesure l'API sous charge.")
    parser.add_argument("--adresse", default="http://127.0.0.1:8000")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--questions", type=int, default=8, help="par palier")
    args = parser.parse_args()

    lignes = DEMANDES.read_text().splitlines()[: args.questions]
    questions = [json.loads(ligne)["demande"] for ligne in lignes]
    # Charge les modèles : sinon le premier palier paierait leur chargement.
    poser(args.adresse, questions[0])

    print("clients | médiane | plus lent | débit (200/min) | codes | mémoire libre")
    for clients in args.clients:
        debut = time.perf_counter()
        with ThreadPoolExecutor(clients) as executeur:
            mesures = list(executeur.map(lambda q: poser(args.adresse, q), questions))
        total = time.perf_counter() - debut
        codes = Counter(code for code, _ in mesures)
        durees = [duree for code, duree in mesures if code == 200] or [0.0]
        print(
            f"{clients:7} | {statistics.median(durees):5.1f} s | {max(durees):7.1f} s | "
            f"{codes[200] / total * 60:15.0f} | {dict(codes)} | {memoire_disponible_mo()} Mo",
            flush=True,
        )
        if codes[0]:
            print(f"Arrêt : moins de {MEMOIRE_MIN_MO} Mo de mémoire disponible.")
            return


if __name__ == "__main__":
    main()
