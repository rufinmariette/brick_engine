"""Démonstration : interrompre l'agent avant un outil, sauvegarder son état, et le reprendre dans un autre processus.

Usage : POSTGRES_LECTURE_PASSWORD=... .venv/bin/python -m scripts.demo_reprise poser "Les pièces 3001 et 3003 sont-elles de la même gamme ?"
        puis : ... -m scripts.demo_reprise valider   (ou refuser)

L'état est dans .cache/demo_reprise.sqlite. `poser` efface la conversation précédente.
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context

from lego_engine.llm import AppelOutil, Message, Reponse
from lego_engine.ollama_chat import OllamaChat
from lego_engine.provenance import controler_appel, controler_reponse
from lego_engine.server import ouvrir_outils
from scripts.agent_langgraph import Etat, construire_graphe, etat_initial
from scripts.try_agent import formater_message

FICHIER = Path(".cache/demo_reprise.sqlite")
CONVERSATION: RunnableConfig = {"configurable": {"thread_id": "demo"}}


class ModeleBavard(OllamaChat):
    """Affiche chaque appel au modèle, pour voir s'il est rappelé à la reprise."""

    def repondre(self, messages: list[Message], **options: Any) -> Reponse:
        print("   [appel au modèle]")
        return super().repondre(messages, **options)


def refuser(graphe: CompiledStateGraph[Etat]) -> None:
    """Répond « refusé » à la place des outils demandés, puis laisse le modèle continuer."""
    etat = graphe.get_state(CONVERSATION).values
    # Seul `content` est lu par le modèle ; `erreur` ne sert qu'à l'arrêt après deux erreurs de suite.
    texte = (
        "Appel refusé par l'utilisateur : tu n'as pas cette information. "
        "Dis-le, et ne réponds pas de mémoire."
    )
    refus = {
        "messages": [
            Message(role="tool", tool_name=appel.nom, content=texte, alerte=True)
            for appel in etat["messages"][-1]["appels"]
        ],
        "erreur": texte,
        "erreurs_de_suite": etat["erreurs_de_suite"] + 1,
    }
    graphe.update_state(CONVERSATION, refus, as_node="outils")
    graphe.invoke(None, CONVERSATION)


def afficher(graphe: CompiledStateGraph[Etat]) -> None:
    """La conversation sauvegardée, et le nœud par lequel elle reprendra."""
    etat = graphe.get_state(CONVERSATION)
    for message in etat.values["messages"]:
        print(formater_message(message))
    print(f"\nProchain nœud : {etat.next or 'aucun, terminé'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["poser", "valider", "refuser"])
    parser.add_argument("question", nargs="?")
    args = parser.parse_args()
    if args.action == "poser":
        FICHIER.unlink(missing_ok=True)
    FICHIER.parent.mkdir(exist_ok=True)
    with (
        ouvrir_outils() as catalogue,
        SqliteSaver.from_conn_string(str(FICHIER)) as sauvegarde,
        tracing_context(enabled=False),
    ):
        # Seuls nos types déclarés ici sont reconstruits à la lecture du fichier.
        sauvegarde.serde = JsonPlusSerializer(allowed_msgpack_modules=[AppelOutil])
        outils: dict[str, Callable[..., Any]] = {
            "rechercher_pieces": catalogue.rechercher_pieces,
            "compter_pieces": catalogue.compter_pieces,
            "verifier_compatibilite": catalogue.verifier_compatibilite,
        }
        graphe = construire_graphe(
            ModeleBavard(),
            outils,
            controler_appel=controler_appel,
            controler_reponse=controler_reponse,
        ).compile(checkpointer=sauvegarde, interrupt_before=["outils"])
        if args.action == "poser":
            graphe.invoke(etat_initial(args.question), CONVERSATION)
        elif args.action == "valider":
            graphe.invoke(None, CONVERSATION)  # None : reprendre l'état sauvegardé
        else:
            refuser(graphe)
        afficher(graphe)


if __name__ == "__main__":
    main()
