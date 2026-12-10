import json
from collections.abc import Callable
from typing import Any

from lego_engine.llm import AppelOutil, Message, ModeleChat


class EtapesEpuiseesError(Exception):
    """Le modèle réclame encore un outil alors que max_etapes appels au modèle ont été faits."""

    def __init__(self, message: str, messages: list[Message]) -> None:
        super().__init__(message)
        # La conversation jusqu'à la dernière demande d'outil : sans elle, un agent qui boucle ne peut pas être analysé.
        self.messages = messages


def _en_texte(resultat: Any) -> str:
    """Le résultat d'un outil tel que le modèle le lit : du JSON pour un dict ou une liste, str() sinon."""
    if isinstance(resultat, (dict, list)):
        # default=str : une valeur que JSON ne sait pas écrire (Decimal, date) ne doit pas arrêter l'agent.
        return json.dumps(resultat, ensure_ascii=False, default=str)
    return str(resultat)


def _executer(outils: dict[str, Callable[..., Any]], tool_call: AppelOutil) -> str:
    """Lance l'outil demandé. Un outil inconnu ou en échec n'arrête pas l'agent : le modèle reçoit un texte d'erreur."""
    nom = tool_call.nom
    if nom not in outils:
        return f"Outil inconnu: {nom}, les outils disponibles sont {', '.join(outils)}"
    try:
        return _en_texte(outils[nom](**tool_call.arguments))
    except Exception as e:
        return f"Erreur rencontrée: {e}."


def run_agent(
    question: str,
    modele: ModeleChat,
    outils: dict[str, Callable[..., Any]],
    max_etapes: int = 5,
) -> tuple[str, list[Message]]:
    """Pose la question au modèle, exécute les outils qu'il demande, et renvoie (réponse, conversation).

    Une étape est un appel au modèle. Si le modèle redemande un outil à la dernière étape,
    EtapesEpuiseesError est levée sans exécuter cet outil.
    """
    if max_etapes < 1:
        raise ValueError("max_etapes doit être positif")
    messages: list[Message] = [{"role": "user", "content": question}]

    etape = 0
    while True:
        etape += 1
        reponse = modele.repondre(
            messages=messages, temperature=0, outils=list(outils.values())
        )
        messages.append(
            Message(role="assistant", content=reponse.texte, appels=reponse.appels)
        )
        if not reponse.appels:
            return reponse.texte, messages
        if etape == max_etapes:
            raise EtapesEpuiseesError(f"{etape}/{max_etapes} etapes", messages)
        for tool_call in reponse.appels:
            messages.append(
                {
                    "role": "tool",
                    "tool_name": tool_call.nom,
                    "content": _executer(outils, tool_call),
                }
            )
