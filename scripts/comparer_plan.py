"""Compare l'agent sans plan et avec un plan écrit d'avance, sur tests/fixtures/demandes_plan.jsonl.

Usage : POSTGRES_PASSWORD=... .venv/bin/python -m scripts.comparer_plan
"""

import argparse
import json
import os
import re
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector

from lego_engine.agent import AgentArreteError, EtapesEpuiseesError, run_agent
from lego_engine.llm import Message, ModeleChat
from lego_engine.ollama_chat import OllamaChat
from lego_engine.ollama_encodeur import OllamaEncodeur
from lego_engine.outils import OutilsCatalogue
from lego_engine.recherche import DIMENSION, MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE
from scripts.try_agent import formater_message

DEMANDES = Path("tests/fixtures/demandes_plan.jsonl")
PLANIFICATION = (
    "\nPour l'instant, ne cherche pas à répondre, mais indique les étapes que tu vas devoir suivre pour répondre à la question.\n"
    "Tu auras accès à des outils te permettant de rechercher des pieces dans une base de données, de calculer un total à partir d'un détail de nombres de pièces et de vérifier si 2 pièces sont compatibles."
)


def executer(
    question: str,
    modele: ModeleChat,
    outils: dict[str, Callable[..., Any]],
    avec_plan: bool,
) -> tuple[str, list[Message], str]:
    """Renvoie (réponse, conversation, raison de l'arrêt : "" si l'agent a répondu)."""
    if avec_plan:
        # Sans outils : le modèle ne peut qu'écrire le plan, pas commencer à l'exécuter.
        plan = modele.repondre(
            [{"role": "user", "content": question + PLANIFICATION}], temperature=0
        ).texte
        question = f"{question}\n\nPlan à suivre :\n{plan}"
    try:
        reponse, messages = run_agent(question, modele, outils)
        return reponse, messages, ""
    except EtapesEpuiseesError as e:
        return e.reponse, e.messages, str(e)
    except AgentArreteError as e:
        return "", e.messages, str(e)


def manquants(reponse: str, attendus: list[str]) -> list[str]:
    """Les attendus absents de la réponse, cherchés en mots entiers : « 6 » n'est pas dans « 3666 »."""
    return [a for a in attendus if not re.search(rf"\b{a}\b", reponse)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--passages", type=int, default=3)
    args = parser.parse_args()
    demandes = [
        json.loads(ligne) for ligne in DEMANDES.read_text(encoding="utf-8").splitlines()
    ]
    modele = OllamaChat()
    encodeur = OllamaEncodeur(MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE, DIMENSION)
    with psycopg.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        user="postgres",
        password=os.environ["POSTGRES_PASSWORD"],
        dbname="postgres",
    ) as conn:
        register_vector(conn)
        catalogue = OutilsCatalogue(encodeur, conn)
        outils: dict[str, Callable[..., Any]] = {
            "rechercher_pieces": catalogue.rechercher_pieces,
            "compter_pieces": catalogue.compter_pieces,
            "verifier_compatibilite": catalogue.verifier_compatibilite,
        }
        # Non mesuré : charge les deux modèles en mémoire.
        modele.repondre([{"role": "user", "content": "ok"}], temperature=0)
        encodeur.encoder_requete("brick")

        resultats: dict[bool, list[tuple[bool, int, float]]] = {False: [], True: []}
        for passage in range(args.passages):
            for demande in demandes:
                for avec_plan in (False, True):
                    debut = time.perf_counter()
                    reponse, messages, arret = executer(
                        demande["demande"], modele, outils, avec_plan
                    )
                    duree = time.perf_counter() - debut
                    absents = manquants(reponse, demande["attendus"])
                    nb_appels = sum(m["role"] == "tool" for m in messages)
                    reussi = not absents and not arret
                    resultats[avec_plan].append((reussi, nb_appels, duree))
                    print(
                        f"\n[{passage + 1}] demande {demande['id']}, {'avec' if avec_plan else 'sans'} plan : "
                        f"{'réussi' if reussi else 'ÉCHEC'}, {nb_appels} appels, {duree:.1f} s"
                        f"{f', absents : {absents}' if absents else ''}{f', arrêt : {arret}' if arret else ''}",
                        flush=True,
                    )
                    if passage == 0:
                        if avec_plan:
                            print(messages[0]["content"])
                        for message in messages[1:]:
                            print("  ", formater_message(message))
                    print("   Réponse :", " ".join(reponse.split())[:500])

    print()
    for avec_plan, lignes in resultats.items():
        reussites, appels, durees = zip(*lignes, strict=True)
        print(
            f"{'avec' if avec_plan else 'sans'} plan : réussite {sum(reussites)}/{len(lignes)}, "
            f"appels d'outils {sum(appels) / len(lignes):.1f} en moyenne, temps médian {statistics.median(durees):.1f} s"
        )


if __name__ == "__main__":
    main()
