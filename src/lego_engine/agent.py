import json
from collections.abc import Callable
from typing import Any

import ollama

from lego_engine.server import get_part, search_parts


class EtapesEpuiseesError(Exception):
    """Le modèle réclame encore un outil alors que max_etapes appels au modèle ont été faits."""


def _en_texte(resultat: Any) -> str:
    """Le résultat d'un outil tel que le modèle le lit : du JSON pour un dict ou une liste, str() sinon."""
    if isinstance(resultat, (dict, list)):
        # default=str : une valeur que JSON ne sait pas écrire (Decimal, date) ne doit pas arrêter l'agent.
        return json.dumps(resultat, ensure_ascii=False, default=str)
    return str(resultat)


def _executer(outils: dict[str, Callable[..., Any]], tool_call: Any) -> str:
    """Lance l'outil demandé. Un outil inconnu ou en échec n'arrête pas l'agent : le modèle reçoit un texte d'erreur."""
    nom = tool_call.function.name
    if nom not in outils:
        return f"Outil inconnu: {nom}, les outils disponibles sont {', '.join(outils)}"
    try:
        return _en_texte(outils[nom](**tool_call.function.arguments))
    except Exception as e:
        return f"Erreur rencontrée: {e}."


def run_agent(
    question: str,
    model: str,
    outils: dict[str, Callable[..., Any]],
    chat: Callable[..., Any] = ollama.chat,
    max_etapes: int = 5,
) -> tuple[str, list[Any]]:
    """Pose la question au modèle, exécute les outils qu'il demande, et renvoie (réponse, conversation).

    Une étape est un appel au modèle. Si le modèle redemande un outil à la dernière étape,
    EtapesEpuiseesError est levée sans exécuter cet outil.
    """
    if max_etapes < 1:
        raise ValueError("max_etapes doit être positif")
    messages: list[Any] = [{"role": "user", "content": question}]
    tools = list(outils.values())
    etape = 0
    while True:
        etape += 1
        response = chat(model, messages=messages, options={"temperature": 0}, tools=tools)
        messages.append(response.message)
        if not response.message.tool_calls:
            return response.message.content, messages
        if etape == max_etapes:
            raise EtapesEpuiseesError(f"{etape}/{max_etapes} etapes")
        for tool_call in response.message.tool_calls:
            messages.append({"role": "tool", "tool_name": tool_call.function.name, "content": _executer(outils, tool_call)})


if __name__ == "__main__":
    q1="Donne moi l'id d'une piece carrée"
    q2="Donne moi les détails de la piece 2335"
    q3="Explique moi ce qu'est LEGO"
    questions = [q1, q2, q3]
    outils: dict[str, Callable[..., Any]] = {search_parts.__name__: search_parts, get_part.__name__: get_part}
    for q in questions:
        r, m=run_agent(question=q, model="llama3.2:3b", outils=outils)
        print("QUESTION")
        print(q)
        print("REPONSE")
        print(r)
        print("TRACE")
        print(m)