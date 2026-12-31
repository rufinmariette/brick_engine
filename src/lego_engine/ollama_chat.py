"""Adaptateur Ollama : le seul module qui connaît la forme des objets de la bibliothèque ollama."""

import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import ollama

from lego_engine.llm import AppelOutil, Message, Reponse

MODELE_PAR_DEFAUT = "qwen3.5:4b"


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


def traduire_outils(outils: Sequence[Callable[..., Any]]) -> list[Any]:
    """Un outil qui porte déjà son schéma (MCP) l'envoie tel quel ; pour une fonction, ollama le déduit de sa docstring."""
    return [getattr(outil, "schema", outil) for outil in outils]


def _depuis_ollama(reponse: ollama.ChatResponse) -> Reponse:
    """La réponse d'Ollama, traduite au format de l'application."""
    return Reponse(
        texte=reponse.message.content or "",
        appels=[
            AppelOutil(nom=call.function.name, arguments=dict(call.function.arguments))
            for call in reponse.message.tool_calls or []
        ],
        tokens_lus=reponse.prompt_eval_count,
        tokens_produits=reponse.eval_count,
    )


class OllamaChat:
    """Un modèle servi par Ollama, derrière l'interface ModeleChat."""

    def __init__(
        self,
        modele: str = MODELE_PAR_DEFAUT,
        reflexion: bool | None = False,
        num_ctx: int = 8192,
        max_tokens: int = 1024,
        options: dict[str, Any] | None = None,
        echeance: float | None = None,
    ) -> None:
        """reflexion : le modèle écrit un brouillon avant de répondre. None garde le réglage d'Ollama pour ce modèle.

        num_ctx : taille de la fenêtre en tokens, prompt et réponse compris. Au-delà, Ollama retire sans erreur
        les premiers messages, donc la question.
        max_tokens : tokens produits au plus par appel ; au-delà, Ollama coupe la réponse sans erreur. Sur les 50 demandes
        d'évaluation, le maximum est de 299 sans réflexion et de 839 avec.
        options : autres réglages d'Ollama (num_batch, num_gpu, seed…). Il choisit lui-même ceux qui manquent.
        echeance : heure limite (time.monotonic()) commune à tous les appels ; au-delà, TimeoutError. None : pas de limite.
        """
        self.modele = modele
        self.reflexion = reflexion
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self.options = options or {}
        self.echeance = echeance

    def repondre(
        self,
        messages: list[Message],
        *,
        temperature: float,
        outils: Sequence[Callable[..., Any]] = (),
        schema: dict[str, Any] | None = None,
    ) -> Reponse:
        arguments: dict[str, Any] = {
            "messages": [_vers_ollama(message) for message in messages],
            "tools": traduire_outils(outils),
            "think": self.reflexion,
            "format": schema,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
                **self.options,
            },
        }
        if self.echeance is None:
            return _depuis_ollama(ollama.chat(self.modele, **arguments))
        restant = self.echeance - time.monotonic()
        if restant <= 0:
            raise TimeoutError("délai dépassé avant l'appel au modèle")
        try:
            # Au bout du délai, le client coupe la connexion, et Ollama arrête alors son calcul.
            with ollama.Client(timeout=restant) as client:
                return _depuis_ollama(client.chat(self.modele, **arguments))
        except httpx.TimeoutException as e:
            raise TimeoutError("délai dépassé pendant l'appel au modèle") from e
