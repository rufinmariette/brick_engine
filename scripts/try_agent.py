"""Pose des questions à l'agent et affiche la conversation, une ligne par message.

Usage : .venv/bin/python -m scripts.try_agent "Donne-moi l'id d'une pièce carrée" "Qu'est-ce que LEGO ?"
"""

import argparse
import json
from collections.abc import Callable, Sequence
from typing import Any

from lego_engine.agent import AgentArreteError, EtapesEpuiseesError, run_agent
from lego_engine.llm import Message
from lego_engine.ollama_chat import MODELE_PAR_DEFAUT, OllamaChat
from lego_engine.server import get_part, search_parts

LARGEUR_MAX = 200
LARGEUR_OUTIL = 50


def tronquer(texte: str, largeur: int = LARGEUR_MAX) -> str:
    """Le texte sur une seule ligne, coupé pour faire au plus `largeur` caractères (ellipse comprise)."""
    texte = " ".join(texte.split())
    if len(texte) <= largeur:
        return texte
    return texte[: largeur - 1] + "…"


def formater_message(message: Message) -> str:
    """Une ligne « rôle | outil | contenu » : l'outil est celui qui répond (tool) ou que l'assistant demande."""
    outil = message.get("tool_name", "")
    appels = message.get("appels", [])
    if appels:
        outil = ", ".join(
            f"{appel.nom}({json.dumps(appel.arguments, ensure_ascii=False)})"
            for appel in appels
        )
    return f"{message['role']:<9}| {tronquer(outil, LARGEUR_OUTIL):<{LARGEUR_OUTIL}}| {tronquer(message['content'])}"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Pose des questions à l'agent et affiche la conversation."
    )
    parser.add_argument("questions", nargs="+", help="une ou plusieurs questions")
    parser.add_argument("--modele", default=MODELE_PAR_DEFAUT)
    parser.add_argument(
        "--max-etapes",
        type=int,
        default=5,
        help="nombre maximal d'appels au modèle par question",
    )
    args = parser.parse_args(argv)

    outils: dict[str, Callable[..., Any]] = {
        fonction.__name__: fonction for fonction in (search_parts, get_part)
    }
    for question in args.questions:
        print(f"\n=== {question}")
        try:
            reponse, messages = run_agent(
                question, OllamaChat(args.modele), outils, max_etapes=args.max_etapes
            )
        except AgentArreteError as erreur:
            for message in erreur.messages:
                print(formater_message(message))
            print(f"\nÉchec : {erreur}")
            if isinstance(erreur, EtapesEpuiseesError):
                print(f"Réponse partielle : {erreur.reponse}")
            continue
        for message in messages:
            print(formater_message(message))
        print(f"\nRéponse : {reponse}")


if __name__ == "__main__":
    main()
