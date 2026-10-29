from collections.abc import Callable
from typing import Any

import ollama

from lego_engine.server import get_part, search_parts


class EtapesEpuiseesError(Exception):
    """Le modèle réclame encore un outil alors que max_etapes appels au modèle ont été faits."""


def run_agent(question, model, outils: dict[str, Callable], chat=ollama.chat, max_etapes=5):
    messages= [{'role':'user', 'content':question}]
    etape=1
    response = chat(model, messages=messages, options={"temperature": 0}, tools=list(outils.values()))
    messages.append(response.message)
    while etape<max_etapes:
        if response.message.tool_calls:
            for tool_call in response.message.tool_calls:
                if tool_call.function.name in outils.keys():
                    function=outils[tool_call.function.name]
                    try:
                        arguments=tool_call.function.arguments
                        tool_results=str(function(**arguments))
                    except Exception as e:  
                        tool_results=f'Erreur rencontrée: {str(e)}.'
                else:
                    tool_results=f'Outil inconnu: {tool_call.function.name}, les outils disponibles sont {", ".join(outils.keys())}'
                messages.append({'role':'tool', 'tool_name':tool_call.function.name, 'content':tool_results})
            response = chat(model, messages=messages, options={"temperature": 0}, tools=list(outils.values()))
            messages.append(response.message)
            etape+=1
        else:
            break
    if etape >= max_etapes and response.message.tool_calls:
        raise EtapesEpuiseesError(f"{etape}/{max_etapes} etapes")
    return response.message.content, messages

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