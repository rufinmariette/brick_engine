"""Faux partagés par les tests."""

from collections.abc import Callable, Sequence
from typing import Any

from lego_engine.llm import Message, ModeleChat, Reponse


class FauxModele:
    """Un ModeleChat scripté : renvoie ou lève, dans l'ordre, ce qu'on lui a donné, et garde chaque appel."""

    def __init__(self, *reponses: Reponse | Exception) -> None:
        self.reponses = list(reponses)
        self.appels: list[list[Message]] = []
        self.arguments: list[dict[str, Any]] = []

    def repondre(
        self,
        messages: list[Message],
        *,
        temperature: float,
        outils: Sequence[Callable[..., Any]] = (),
        schema: dict[str, Any] | None = None,
    ) -> Reponse:
        # L'appelant complète la même liste entre deux appels : on en garde une copie à chaque appel.
        self.appels.append(list(messages))
        self.arguments.append(
            {"temperature": temperature, "outils": outils, "schema": schema}
        )
        reponse = self.reponses.pop(0)
        if isinstance(reponse, Exception):
            raise reponse
        return reponse


# Fait vérifier par mypy que le faux suit l'interface : sans cette ligne, il pourrait s'en écarter sans que rien ne le dise.
_conforme: type[ModeleChat] = FauxModele
