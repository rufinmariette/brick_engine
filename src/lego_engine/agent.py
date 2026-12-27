import json
from collections.abc import Callable
from typing import Any

from lego_engine.llm import AppelOutil, Message, ModeleChat

ALERTE_MAL_FORMEE = (
    "Ta réponse est vide, ou contient un appel d'outil écrit comme du texte. "
    "Refais l'appel d'outil, ou réponds à la question en français."
)
ALERTE_PLUS_D_ETAPES = (
    "Tu n'as plus d'étapes : aucun outil ne sera exécuté. "
    "Réponds avec ce que tu as déjà trouvé, et dis ce qui manque."
)


class AgentArreteError(Exception):
    """L'agent s'est arrêté sans réponse complète."""

    def __init__(self, message: str, messages: list[Message]) -> None:
        super().__init__(message)
        # Toute la conversation : sans elle, un agent qui boucle ne peut pas être analysé.
        self.messages = messages


class EtapesEpuiseesError(AgentArreteError):
    """max_etapes appels au modèle n'ont pas suffi. `reponse` est ce qu'il a pu conclure, sans doute incomplet."""

    def __init__(self, message: str, messages: list[Message], reponse: str) -> None:
        super().__init__(message, messages)
        self.reponse = reponse


class _AppelInvalideError(Exception):
    """Le modèle s'est trompé d'outil ou d'arguments : il peut se corriger."""


def _en_texte(resultat: Any) -> str:
    """Le résultat d'un outil tel que le modèle le lit : du JSON pour un dict ou une liste, str() sinon."""
    if isinstance(resultat, (dict, list)):
        # default=str : une valeur que JSON ne sait pas écrire (Decimal, date) ne doit pas arrêter l'agent.
        return json.dumps(resultat, ensure_ascii=False, default=str)
    return str(resultat)


def _executer(outils: dict[str, Callable[..., Any]], appel: AppelOutil) -> str:
    """Lance l'outil demandé. TypeError et ValueError accusent les arguments ; toute autre exception est une panne."""
    if appel.nom not in outils:
        raise _AppelInvalideError(
            f"Outil inconnu: {appel.nom}, les outils disponibles sont {', '.join(outils)}"
        )
    try:
        return _en_texte(outils[appel.nom](**appel.arguments))
    except (TypeError, ValueError) as e:
        raise _AppelInvalideError(f"Erreur rencontrée: {e}.") from e


def _est_mal_formee(texte: str) -> bool:
    """Une réponse sans appel d'outil qui ne peut pas être finale : vide, ou un appel écrit en JSON dans le texte."""
    return not texte.strip() or texte.lstrip().startswith("{")


def _controler_repetition(
    appel: AppelOutil, demandes: list[AppelOutil], messages: list[Message]
) -> str | None:
    """Repère un appel (outil et arguments) déjà demandé, à la suite ou non.

    demandes contient tous les appels depuis la question, `appel` compris.
    1re fois : None, l'outil sera exécuté. 2e fois : le texte d'alerte à envoyer au modèle à la place du résultat.
    3e fois : lève AgentArreteError.
    """
    nb_demandes = demandes.count(appel)
    if nb_demandes == 1:
        return None
    if nb_demandes == 2:
        return (
            f"Tu as réalisé deux fois l'appel {appel}, qui donnera donc le même résultat. "
            "C'est donc inutile. Choisis une autre action : utiliser d'autres paramètres, d'autres outils ou répondre directement."
        )
    raise AgentArreteError(f"appel demandé trois fois : {appel}", messages)


def run_agent(
    question: str,
    modele: ModeleChat,
    outils: dict[str, Callable[..., Any]],
    max_etapes: int = 5,
    controler_appel: Callable[[AppelOutil, list[Message]], str | None] | None = None,
    controler_reponse: Callable[[str, list[Message]], str | None] | None = None,
) -> tuple[str, list[Message]]:
    """Pose la question au modèle, exécute les outils qu'il demande, et renvoie (réponse, conversation).

    Une étape est un appel au modèle. Après max_etapes étapes sans réponse, un dernier appel sans outils lui fait
    conclure, et EtapesEpuiseesError porte cette conclusion.
    AgentArreteError est levée si un outil est en panne, si le même appel est demandé trois fois, ou si le modèle
    se trompe (appel invalide, réponse mal formée, refus d'un contrôle) deux étapes de suite.

    Les contrôles reçoivent un appel ou une réponse finale, avec la conversation. Ils renvoient le texte du refus,
    envoyé au modèle, ou None. La conclusion d'EtapesEpuiseesError n'est pas contrôlée.
    """
    if max_etapes < 1:
        raise ValueError("max_etapes doit être positif")
    messages: list[Message] = [{"role": "user", "content": question}]
    demandes: list[AppelOutil] = []
    erreur_precedente = False

    for _ in range(max_etapes):
        reponse = modele.repondre(
            messages=messages, temperature=0, outils=list(outils.values())
        )
        messages.append(
            Message(role="assistant", content=reponse.texte, appels=reponse.appels)
        )
        erreur = None
        if not reponse.appels:
            if _est_mal_formee(reponse.texte):
                erreur = ALERTE_MAL_FORMEE
            elif controler_reponse:
                erreur = controler_reponse(reponse.texte, messages)
            if erreur is None:
                return reponse.texte, messages
            messages.append({"role": "user", "content": erreur, "alerte": True})
        for appel in reponse.appels:
            message: Message = {"role": "tool", "tool_name": appel.nom, "content": ""}
            alerte = controler_appel(appel, messages) if controler_appel else None
            if alerte:
                # Pas ajouté à demandes : le même appel devient légitime une fois la pièce trouvée.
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
        if erreur and erreur_precedente:
            raise AgentArreteError(f"deux erreurs de suite : {erreur}", messages)
        erreur_precedente = erreur is not None

    messages.append({"role": "user", "content": ALERTE_PLUS_D_ETAPES, "alerte": True})
    conclusion = modele.repondre(messages=messages, temperature=0)
    messages.append({"role": "assistant", "content": conclusion.texte})
    raise EtapesEpuiseesError(
        f"{max_etapes} étapes sans réponse", messages, conclusion.texte
    )
