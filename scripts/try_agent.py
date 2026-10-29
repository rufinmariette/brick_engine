"""Pose des questions à l'agent et affiche la conversation, une ligne par message.

Usage : .venv/bin/python -m scripts.try_agent "Donne-moi l'id d'une pièce carrée" "Qu'est-ce que LEGO ?"
"""

import argparse
import json
from collections.abc import Callable, Sequence
from typing import Any

from lego_engine.agent import EtapesEpuiseesError, run_agent
from lego_engine.server import get_part, search_parts

LARGEUR_MAX = 200
LARGEUR_OUTIL = 50


def tronquer(texte: str, largeur: int = LARGEUR_MAX) -> str:
    """Le texte sur une seule ligne, coupé pour faire au plus `largeur` caractères (ellipse comprise)."""
    texte = " ".join(texte.split())
    if len(texte) <= largeur:
        return texte
    return texte[: largeur - 1] + "…"


def _champ(message: Any, nom: str) -> Any:
    """Lit un champ d'un message : un dict (user, tool) ou un objet (réponse de l'assistant)."""
    if isinstance(message, dict):
        return message.get(nom)
    return getattr(message, nom, None)


def formater_message(message: Any) -> str:
    """Une ligne « rôle | outil | contenu » : l'outil est celui qui répond (tool) ou que l'assistant demande."""
    outil = _champ(message, "tool_name") or ""
    appels = _champ(message, "tool_calls") or []
    if appels:
        outil = ", ".join(
            f"{appel.function.name}({json.dumps(dict(appel.function.arguments), ensure_ascii=False)})" for appel in appels
        )
    return f"{_champ(message, 'role') or '?':<9}| {tronquer(outil, LARGEUR_OUTIL):<{LARGEUR_OUTIL}}| {tronquer(_champ(message, 'content') or '')}"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pose des questions à l'agent et affiche la conversation.")
    parser.add_argument("questions", nargs="+", help="une ou plusieurs questions")
    parser.add_argument("--modele", default="llama3.2:3b")
    parser.add_argument("--max-etapes", type=int, default=5, help="nombre maximal d'appels au modèle par question")
    args = parser.parse_args(argv)

    outils: dict[str, Callable[..., Any]] = {fonction.__name__: fonction for fonction in (search_parts, get_part)}
    for question in args.questions:
        print(f"\n=== {question}")
        try:
            reponse, messages = run_agent(question, args.modele, outils, max_etapes=args.max_etapes)
        except EtapesEpuiseesError as erreur:
            print(f"Échec : le modèle réclame encore un outil ({erreur})")
            continue
        for message in messages:
            print(formater_message(message))
        print(f"\nRéponse : {reponse}")


if __name__ == "__main__":
    main()
