"""La boucle de lego_engine.agent.run_agent, écrite comme un graphe LangGraph, pour comparer les deux orchestrations.

Les nœuds réutilisent ModeleChat, les outils et les règles de lego_engine.agent : seul l'enchaînement change.
Demande le groupe de dépendances `langgraph`, absent de la production. Afficher le graphe (Mermaid) :
.venv/bin/python -m scripts.agent_langgraph
"""

import operator
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from lego_engine.agent import (
    ALERTE_MAL_FORMEE,
    ALERTE_PLUS_D_ETAPES,
    AgentArreteError,
    EtapesEpuiseesError,
    _AppelInvalideError,
    _controler_repetition,
    _est_mal_formee,
    _executer,
)
from lego_engine.llm import AppelOutil, Message, ModeleChat


class Etat(TypedDict):
    """Ce qui circule dans le graphe. Un nœud ne renvoie que les clés qu'il change.

    Annotated[..., operator.add] : la liste renvoyée s'ajoute à celle de l'état, au lieu de la remplacer.
    """

    messages: Annotated[list[Message], operator.add]
    demandes: Annotated[list[AppelOutil], operator.add]
    etapes: int
    erreur: str | None  # celle de la dernière étape
    erreurs_de_suite: int


def construire_graphe(
    modele: ModeleChat,
    outils: dict[str, Callable[..., Any]],
    max_etapes: int = 5,
    controler_appel: Callable[[AppelOutil, list[Message]], str | None] | None = None,
    controler_reponse: Callable[[str, list[Message]], str | None] | None = None,
) -> StateGraph[Etat]:
    """Le graphe non compilé : l'appelant choisit à la compilation s'il est sauvegardé ou interrompu."""

    # LangGraph type ses nœuds avec un paramètre nommé `state` : un autre nom marche, mais mypy le refuse.
    def noeud_modele(state: Etat) -> dict[str, Any]:
        reponse = modele.repondre(
            messages=state["messages"], temperature=0, outils=list(outils.values())
        )
        message = Message(
            role="assistant", content=reponse.texte, appels=reponse.appels
        )
        return {"messages": [message], "etapes": state["etapes"] + 1}

    def noeud_outils(state: Etat) -> dict[str, Any]:
        messages, demandes = list(state["messages"]), list(state["demandes"])
        erreur = None
        for appel in state["messages"][-1]["appels"]:
            message: Message = {"role": "tool", "tool_name": appel.nom, "content": ""}
            alerte = controler_appel(appel, messages) if controler_appel else None
            if alerte:
                erreur = alerte
            else:
                demandes.append(appel)
                alerte = _controler_repetition(appel, demandes, messages)
            if alerte is None:
                try:
                    message["content"] = _executer(outils, appel)
                except _AppelInvalideError as e:
                    alerte = erreur = str(e)
                except Exception as e:
                    raise AgentArreteError(
                        f"outil {appel.nom} en panne : {e}", messages
                    ) from e
            if alerte is not None:
                message["content"] = alerte
                message["alerte"] = True
            messages.append(message)
        return {
            "messages": messages[len(state["messages"]) :],
            "demandes": demandes[len(state["demandes"]) :],
            "erreur": erreur,
            "erreurs_de_suite": state["erreurs_de_suite"] + 1 if erreur else 0,
        }

    def noeud_controle(state: Etat) -> dict[str, Any]:
        texte = state["messages"][-1]["content"]
        erreur = None
        if _est_mal_formee(texte):
            erreur = ALERTE_MAL_FORMEE
        elif controler_reponse:
            erreur = controler_reponse(texte, state["messages"])
        if erreur is None:
            return {"erreur": None}
        return {
            "messages": [{"role": "user", "content": erreur, "alerte": True}],
            "erreur": erreur,
            "erreurs_de_suite": state["erreurs_de_suite"] + 1,
        }

    def noeud_arret(state: Etat) -> dict[str, Any]:
        raise AgentArreteError(
            f"deux erreurs de suite : {state['erreur']}", state["messages"]
        )

    def noeud_conclusion(state: Etat) -> dict[str, Any]:
        consigne: Message = {
            "role": "user",
            "content": ALERTE_PLUS_D_ETAPES,
            "alerte": True,
        }
        messages = [*state["messages"], consigne]
        texte = modele.repondre(messages=messages, temperature=0).texte
        messages.append({"role": "assistant", "content": texte})
        raise EtapesEpuiseesError(f"{max_etapes} étapes sans réponse", messages, texte)

    def apres_modele(state: Etat) -> str:
        return "outils" if state["messages"][-1]["appels"] else "controle"

    def apres_etape(state: Etat) -> str:
        if state["erreurs_de_suite"] == 2:
            return "arret"
        return "conclusion" if state["etapes"] == max_etapes else "modele"

    def apres_controle(state: Etat) -> str:
        return END if state["erreur"] is None else apres_etape(state)

    graphe = StateGraph(Etat)
    graphe.add_node("modele", noeud_modele)
    graphe.add_node("outils", noeud_outils)
    graphe.add_node("controle", noeud_controle)
    graphe.add_node("arret", noeud_arret)
    graphe.add_node("conclusion", noeud_conclusion)
    graphe.add_edge(START, "modele")
    graphe.add_conditional_edges("modele", apres_modele, ["outils", "controle"])
    suites = ["modele", "conclusion", "arret"]
    graphe.add_conditional_edges("outils", apres_etape, suites)
    graphe.add_conditional_edges("controle", apres_controle, [END, *suites])
    return graphe


def etat_initial(question: str) -> Etat:
    """L'état à l'entrée du graphe : la question, et des compteurs à zéro."""
    return {
        "messages": [{"role": "user", "content": question}],
        "demandes": [],
        "etapes": 0,
        "erreur": None,
        "erreurs_de_suite": 0,
    }


def run_agent_langgraph(
    question: str,
    modele: ModeleChat,
    outils: dict[str, Callable[..., Any]],
    max_etapes: int = 5,
    controler_appel: Callable[[AppelOutil, list[Message]], str | None] | None = None,
    controler_reponse: Callable[[str, list[Message]], str | None] | None = None,
) -> tuple[str, list[Message]]:
    """Même contrat que run_agent : mêmes arguments, même résultat, mêmes exceptions."""
    if max_etapes < 1:
        raise ValueError("max_etapes doit être positif")
    graphe = construire_graphe(
        modele, outils, max_etapes, controler_appel, controler_reponse
    ).compile()
    # Rien ne part vers LangSmith, même si une variable d'environnement l'active.
    with tracing_context(enabled=False):
        messages = graphe.invoke(etat_initial(question))["messages"]
    return messages[-1]["content"], messages


if __name__ == "__main__":
    # Le dessin ne dépend que des nœuds et des arêtes : ni modèle ni outils.
    print(construire_graphe(None, {}).compile().get_graph().draw_mermaid())  # type: ignore[arg-type]
