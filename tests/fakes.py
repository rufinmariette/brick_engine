"""Faux partagés par les tests."""

import hashlib
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

import numpy as np

from lego_engine.encodeur import Encodeur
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


class FauxEncodeur:
    """Un Encodeur déterministe : le même texte donne toujours le même vecteur, sans Ollama."""

    def __init__(self, dimension: int = 768) -> None:
        self.dimension = dimension

    def _vecteur(self, texte: str) -> np.ndarray:
        # hashlib et non hash() : hash() change à chaque lancement de Python, le vecteur ne serait plus déterministe.
        graine = int.from_bytes(hashlib.sha256(texte.encode()).digest()[:8])
        return np.random.default_rng(graine).random(self.dimension)

    def encoder_documents(self, textes: list[str]) -> np.ndarray:
        return np.array([self._vecteur(texte) for texte in textes])

    def encoder_requete(self, texte: str) -> np.ndarray:
        return np.array(self._vecteur(texte))


_encodeur_conforme: type[Encodeur] = FauxEncodeur


class FausseConnexion:
    """Renvoie toujours les mêmes lignes et garde chaque appel ; le SQL n'est pas exécuté."""

    def __init__(self, lignes):
        self.lignes = lignes
        self.appels = []

    def transaction(self):
        return nullcontext()

    def execute(self, requete, parametres=None):
        self.appels.append((requete, parametres))
        return self

    def fetchall(self):
        return self.lignes
