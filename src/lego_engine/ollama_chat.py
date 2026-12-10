"""Adaptateur Ollama : le seul module qui connaît la forme des objets de la bibliothèque ollama."""

from collections.abc import Callable, Sequence
from typing import Any

import ollama

from lego_engine.llm import AppelOutil, Message, Reponse


def _vers_ollama(message: Message) -> dict[str, Any]:
    """Un message au format de l'application, traduit au format d'Ollama.

    Ollama ignore sans erreur une clé qu'il ne connaît pas : un "appels" non traduit disparaît en silence.
    """
    traduit: dict[str, Any] = {"role": message["role"], "content": message["content"]}
    if "tool_name" in message:
        traduit["tool_name"] = message["tool_name"]
    if message.get("appels"):
        traduit["tool_calls"] = [
            {"function": {"name": appel.nom, "arguments": appel.arguments}}
            for appel in message["appels"]
        ]
    return traduit


def _depuis_ollama(reponse: ollama.ChatResponse) -> Reponse:
    """La réponse d'Ollama, traduite au format de l'application."""
    return Reponse(
        texte=reponse.message.content or "",
        appels=[
            AppelOutil(nom=call.function.name, arguments=dict(call.function.arguments))
            for call in reponse.message.tool_calls or []
        ],
    )


class OllamaChat:
    """Un modèle servi par Ollama, derrière l'interface ModeleChat."""

    def __init__(self, modele: str) -> None:
        self.modele = modele

    def repondre(
        self,
        messages: list[Message],
        *,
        temperature: float,
        outils: Sequence[Callable[..., Any]] = (),
        schema: dict[str, Any] | None = None,
    ) -> Reponse:
        reponse = ollama.chat(
            self.modele,
            messages=[_vers_ollama(message) for message in messages],
            tools=outils,
            format=schema,
            options={"temperature": temperature},
        )
        return _depuis_ollama(reponse)
