"""Ce que l'application attend d'un modèle de conversation. N'importe aucun fournisseur : ce sont eux qui s'y adaptent."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired, Protocol, TypedDict


@dataclass(frozen=True)
class AppelOutil:
    """Un outil que le modèle demande d'exécuter."""

    nom: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Reponse:
    """Une réponse du modèle : un texte, des appels d'outil, ou les deux."""

    texte: str
    appels: list[AppelOutil] = field(default_factory=list)
    # Tokens du prompt, puis de la réponse ; None si le fournisseur ne les donne pas.
    tokens_lus: int | None = None
    tokens_produits: int | None = None


class Message(TypedDict):
    """Un message de la conversation, au format de l'application. Chaque adaptateur le convertit pour son fournisseur."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    appels: NotRequired[list[AppelOutil]]  # rôle assistant : les outils demandés
    tool_name: NotRequired[str]  # rôle tool : l'outil dont content est le résultat
    # Vrai si le texte vient de notre code (refus, erreur, répétition) : il n'apporte aucune information.
    alerte: NotRequired[bool]


class ModeleChat(Protocol):
    """Un modèle de conversation. Les erreurs réseau remontent telles quelles."""

    def repondre(
        self,
        messages: list[Message],
        *,
        temperature: float,
        outils: Sequence[Callable[..., Any]] = (),
        schema: dict[str, Any] | None = None,
    ) -> Reponse: ...
