"""D'où vient un numéro de pièce : de la question ou d'un outil, jamais de la mémoire du modèle.

Un numéro inventé peut exister au catalogue (3005 est une brique 1x1, pas une 2x4) : vérifier qu'il existe ne suffit pas.
Les deux contrôles se passent à run_agent. Ils renvoient le texte du refus, à envoyer au modèle, ou None.
"""

import re

from lego_engine.llm import AppelOutil, Message

# Dans un texte libre : un mot qui commence par au moins 4 chiffres, sauf les années 1900 à 2099.
# Rate les numéros comme 973c01 (10 % des pièces de base), et prend « 1500 pièces » pour un numéro.
NUMERO = re.compile(r"(?<![\w.,-])(?!(?:19|20)\d\d\b)\d{4,}\w*(?:\.\d+)?")


def a_une_source(numero: str, messages: list[Message]) -> bool:
    """Vrai si le numéro figure, en mot entier, dans la question ou dans un vrai résultat d'outil.

    Un message marqué `alerte` vient de notre code et peut citer un numéro refusé : il ne prouve rien.
    Dans un résultat de recherche, seule la première colonne compte : le nom est un texte libre, qui peut contenir
    un numéro glissé là pour tromper l'agent.
    """
    # Un point suivi d'un caractère fait partie du numéro (14728c21.6) ; sinon il termine la phrase.
    mot_entier = re.compile(rf"(?<![\w.]){re.escape(numero)}(?!\w|\.\w)")
    for message in messages:
        if message["role"] in ["user", "tool"] and not message.get("alerte"):
            texte = message["content"]
            if message.get("tool_name") == "rechercher_pieces":
                texte = "\n".join(ligne.split(" | ")[0] for ligne in texte.splitlines())
            if mot_entier.search(texte):
                return True
    return False


def _numeros_demandes(appel: AppelOutil) -> list[str]:
    """Les numéros de pièce passés à un outil. Des arguments mal formés sont ignorés : l'outil les refusera."""
    if appel.nom == "verifier_compatibilite":
        cles = ("part_num_1", "part_num_2")
        return [str(appel.arguments[cle]) for cle in cles if cle in appel.arguments]
    if appel.nom == "compter_pieces":
        pieces = appel.arguments.get("pieces")
        if isinstance(pieces, list):
            return [
                str(p["part_num"])
                for p in pieces
                if isinstance(p, dict) and "part_num" in p
            ]
    return []


def _sans_source(numeros: list[str], messages: list[Message]) -> list[str]:
    """Les numéros sans source, chacun une seule fois."""
    return [n for n in dict.fromkeys(numeros) if not a_une_source(n, messages)]


def controler_appel(appel: AppelOutil, messages: list[Message]) -> str | None:
    """Refuse un appel qui utilise un numéro sans source."""
    inventes = _sans_source(_numeros_demandes(appel), messages)
    if not inventes:
        return None
    return (
        f"Appel refusé : {', '.join(inventes)} ne vient ni de la question ni d'un résultat d'outil. "
        "Cherche d'abord la pièce avec rechercher_pieces, puis refais cet appel avec le numéro trouvé."
    )


def controler_reponse(texte: str, messages: list[Message]) -> str | None:
    """Refuse une réponse finale qui cite un numéro sans source."""
    inventes = _sans_source(NUMERO.findall(texte), messages)
    if not inventes:
        return None
    return (
        f"Réponse refusée : {', '.join(inventes)} ne vient ni de la question ni d'un résultat d'outil. "
        "Cherche la pièce avec rechercher_pieces, ou réponds sans citer ce numéro."
    )
