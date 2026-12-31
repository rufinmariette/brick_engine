"""L'agent prêt à répondre à une demande : modèle, outils et contrôles de provenance réunis. Ne connaît pas HTTP."""

import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Any

from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from lego_engine.agent import EtapesEpuiseesError, run_agent
from lego_engine.encodeur import Encodeur
from lego_engine.llm import ModeleChat
from lego_engine.outils import OutilsCatalogue
from lego_engine.provenance import controler_appel, controler_reponse

Outils = dict[str, Callable[..., Any]]


@dataclass(frozen=True)
class Resultat:
    """Une réponse de l'agent. complete est faux s'il a dû conclure faute d'étapes : ce texte n'est pas contrôlé."""

    texte: str
    complete: bool


class SurchargeError(Exception):
    """Trop de demandes en cours et en attente : celle-ci est refusée sans attendre."""


class Limiteur:
    """Laisse passer `en_cours` demandes à la fois, en fait attendre `en_attente`, et refuse les suivantes."""

    def __init__(self, en_cours: int, en_attente: int) -> None:
        self._entrees = threading.BoundedSemaphore(en_cours + en_attente)
        self._tours = threading.BoundedSemaphore(en_cours)

    @contextmanager
    def place(self, echeance: float) -> Iterator[None]:
        """Attend son tour, au plus jusqu'à echeance (time.monotonic()). Lève SurchargeError ou TimeoutError."""
        if not self._entrees.acquire(blocking=False):
            raise SurchargeError("aucune place, même en attente")
        try:
            if not self._tours.acquire(timeout=max(0, echeance - time.monotonic())):
                raise TimeoutError("délai dépassé en attendant son tour")
            try:
                yield
            finally:
                self._tours.release()
        finally:
            self._entrees.release()


class ServiceAgent:
    """Répond à des demandes indépendantes, éventuellement en même temps depuis plusieurs threads."""

    def __init__(
        self,
        creer_modele: Callable[[float], ModeleChat],
        ouvrir_outils: Callable[[], AbstractContextManager[Outils]],
        limiteur: Limiteur,
        delai_max: float,
    ) -> None:
        """creer_modele : reçoit l'heure limite de la demande (time.monotonic()), que le modèle doit respecter.
        ouvrir_outils : donne à chaque demande ses propres outils, et les libère à la fin.
        delai_max : en secondes, attente comprise.
        """
        self.creer_modele = creer_modele
        self.ouvrir_outils = ouvrir_outils
        self.limiteur = limiteur
        self.delai_max = delai_max

    def repondre(self, question: str) -> Resultat:
        """SurchargeError, TimeoutError, les pannes et AgentArreteError remontent telles quelles."""
        echeance = time.monotonic() + self.delai_max
        # La connexion Postgres n'est prise qu'une fois son tour venu.
        with self.limiteur.place(echeance), self.ouvrir_outils() as outils:
            try:
                texte, _ = run_agent(
                    question,
                    self.creer_modele(echeance),
                    outils,
                    controler_appel=controler_appel,
                    controler_reponse=controler_reponse,
                )
            except EtapesEpuiseesError as e:
                return Resultat(e.reponse, complete=False)
        return Resultat(texte, complete=True)


def creer_pool(taille: int) -> ConnectionPool:
    """Le pool de connexions Postgres, encore fermé. L'ouvrir n'échoue pas si Postgres est arrêté : il réessaie."""
    return ConnectionPool(
        kwargs={
            "host": os.environ.get("POSTGRES_HOST", "localhost"),
            # Lecture seule, sur les deux tables utiles : scripts/compte_lecture.sql.
            "user": "lego_lecture",
            "password": os.environ["POSTGRES_LECTURE_PASSWORD"],
            "dbname": "postgres",
            "autocommit": True,
        },
        configure=register_vector,
        # Teste la connexion avant de la prêter : après un redémarrage de Postgres, les anciennes sont mortes.
        check=ConnectionPool.check_connection,
        min_size=1,
        max_size=taille,
        # Secondes d'attente d'une connexion avant PoolTimeout (30 par défaut).
        timeout=3,
        open=False,
    )


def outils_du_pool(
    pool: ConnectionPool, encodeur: Encodeur
) -> Callable[[], AbstractContextManager[Outils]]:
    """Pour ServiceAgent : chaque demande garde une connexion du pool jusqu'à sa réponse."""

    @contextmanager
    def ouvrir() -> Iterator[Outils]:
        with pool.connection() as conn:
            catalogue = OutilsCatalogue(encodeur, conn)
            yield {
                "rechercher_pieces": catalogue.rechercher_pieces,
                "compter_pieces": catalogue.compter_pieces,
                "verifier_compatibilite": catalogue.verifier_compatibilite,
            }

    return ouvrir
