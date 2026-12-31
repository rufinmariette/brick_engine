"""API HTTP de l'agent. Les routes traduisent du HTTP vers ServiceAgent et retour, sans logique métier.

Lancer : POSTGRES_LECTURE_PASSWORD=... .venv/bin/python -m lego_engine.api
"""

import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated
from uuid import uuid4

import httpx
import ollama
import psycopg
import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints

from lego_engine.agent import AgentArreteError
from lego_engine.ollama_chat import MODELE_PAR_DEFAUT, OllamaChat
from lego_engine.ollama_encodeur import OllamaEncodeur
from lego_engine.recherche import (
    DIMENSION,
    MODELE,
    PREFIXE_DOCUMENT,
    PREFIXE_REQUETE,
)
from lego_engine.service import (
    Limiteur,
    ServiceAgent,
    SurchargeError,
    creer_pool,
    outils_du_pool,
)

log = logging.getLogger(__name__)

# En caractères : compter les tokens demanderait le tokenizer du modèle. Environ 300 tokens, sur une fenêtre de 8192.
QUESTION_MAX = 1000
# Secondes annoncées au client refusé : environ deux demandes traitées.
REESSAYER_APRES = 10


class Demande(BaseModel):
    """Une question à l'agent, sans ses espaces de début et de fin."""

    question: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=QUESTION_MAX),
    ]


class ReponseAgent(BaseModel):
    """Ce que reçoit le client quand l'agent a répondu, même partiellement."""

    id: str
    reponse: str
    # Faux : l'agent a manqué d'étapes, et sa conclusion n'a pas été contrôlée.
    complete: bool


class ReponseErreur(BaseModel):
    """Ce que reçoit le client en cas d'échec. Le détail technique est dans les logs, sous le même id."""

    id: str
    erreur: str
    message: str


@dataclass(frozen=True)
class Issue:
    """Comment une erreur se présente au client."""

    code: int
    erreur: str
    message: str


AGENT_ARRETE = Issue(
    502,
    "agent_arrete",
    "L'agent n'a pas réussi à répondre. Reformulez votre question.",
)
SERVICE_INDISPONIBLE = Issue(
    503,
    "service_indisponible",
    "Le service est momentanément indisponible. Réessayez plus tard.",
)
SURCHARGE = Issue(
    503, "surcharge", "Trop de demandes en cours. Réessayez dans quelques secondes."
)
DELAI_DEPASSE = Issue(
    504, "delai_depasse", "La réponse a pris trop de temps. Réessayez plus tard."
)
ERREUR_INTERNE = Issue(500, "erreur_interne", "Une erreur interne est survenue.")

# Ollama ou Postgres arrêté, injoignable ou en erreur.
PANNES = (
    ConnectionError,
    httpx.HTTPError,
    ollama.ResponseError,
    psycopg.OperationalError,
)


def classer(erreur: BaseException) -> Issue:
    """L'issue du contrat qui correspond à une exception levée par ServiceAgent.repondre."""
    if isinstance(erreur, SurchargeError):
        return SURCHARGE
    if isinstance(erreur, TimeoutError):
        return DELAI_DEPASSE
    if isinstance(erreur, PANNES):
        return SERVICE_INDISPONIBLE
    if isinstance(erreur, AgentArreteError):
        return AGENT_ARRETE if erreur.__cause__ is None else classer(erreur.__cause__)
    return ERREUR_INTERNE


Verifications = dict[str, Callable[[], object]]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Au démarrage, ouvre le pool Postgres et construit le service, réglé par l'environnement. À l'arrêt, ferme le pool."""
    encodeur = OllamaEncodeur(MODELE, PREFIXE_DOCUMENT, PREFIXE_REQUETE, DIMENSION)
    en_cours = int(os.environ.get("LEGO_EN_COURS", "2"))
    # En cours + en attente doit rester sous 40, le nombre de threads des routes def : au-delà, un refus attendrait.
    en_attente = int(os.environ.get("LEGO_EN_ATTENTE", "10"))

    def creer_modele(echeance: float) -> OllamaChat:
        return OllamaChat(
            os.environ.get("LEGO_MODELE", MODELE_PAR_DEFAUT),
            reflexion=os.environ.get("LEGO_REFLEXION") == "1",
            echeance=echeance,
        )

    # Une connexion de plus que les demandes en cours, pour /pret.
    with creer_pool(taille=en_cours + 1) as pool:

        def verifier_postgres() -> None:
            with pool.connection(timeout=2) as conn:
                conn.execute("SELECT 1 FROM catalogue LIMIT 1")

        app.state.service = ServiceAgent(
            creer_modele,
            outils_du_pool(pool, encodeur),
            Limiteur(en_cours, en_attente),
            delai_max=float(os.environ.get("LEGO_DELAI_MAX", "60")),
        )
        app.state.verifications = {
            "postgres": verifier_postgres,
            "ollama": ollama.Client(timeout=2).list,
        }
        yield


app = FastAPI(title="lego-engine", lifespan=lifespan)


def donner_service(request: Request) -> ServiceAgent:
    service: ServiceAgent = request.app.state.service
    return service


def donner_verifications(request: Request) -> Verifications:
    verifications: Verifications = request.app.state.verifications
    return verifications


# def et non async def : run_agent est synchrone, il bloquerait la boucle d'événements, donc tous les clients.
@app.post(
    "/questions",
    response_model=ReponseAgent,
    responses={code: {"model": ReponseErreur} for code in (500, 502, 503, 504)},
)
def poser_question(
    demande: Demande, service: Annotated[ServiceAgent, Depends(donner_service)]
) -> ReponseAgent | JSONResponse:
    """Pose une question à l'agent, et attend sa réponse."""
    id_demande = uuid4().hex
    debut = time.perf_counter()
    try:
        resultat = service.repondre(demande.question)
    except Exception as e:
        issue = classer(e)
        duree = time.perf_counter() - debut
        log.error(
            "demande %s : %s en %.1f s", id_demande, issue.erreur, duree, exc_info=e
        )
        corps = ReponseErreur(id=id_demande, erreur=issue.erreur, message=issue.message)
        entetes = {"Retry-After": str(REESSAYER_APRES)} if issue is SURCHARGE else None
        return JSONResponse(corps.model_dump(), status_code=issue.code, headers=entetes)
    log.info(
        "demande %s : complete=%s en %.1f s",
        id_demande,
        resultat.complete,
        time.perf_counter() - debut,
    )
    return ReponseAgent(
        id=id_demande, reponse=resultat.texte, complete=resultat.complete
    )


# async def : répond depuis la boucle d'événements, même si tous les threads sont pris par des demandes.
@app.get("/vivant")
async def vivant() -> dict[str, bool]:
    """Le processus répond. Ne vérifie aucune dépendance : redémarrer l'API ne réparerait pas Postgres."""
    return {"vivant": True}


@app.get("/pret")
def pret(
    verifications: Annotated[Verifications, Depends(donner_verifications)],
) -> JSONResponse:
    """200 si une demande peut aboutir maintenant, 503 sinon, avec l'état de chaque dépendance."""
    etats = {}
    for nom, verifier in verifications.items():
        try:
            verifier()
            etats[nom] = True
        except Exception as e:
            log.warning("%s n'est pas prêt : %s", nom, e)
            etats[nom] = False
    return JSONResponse(etats, status_code=200 if all(etats.values()) else 503)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=os.environ.get("LEGO_API_HOST", "127.0.0.1"), port=8000)


if __name__ == "__main__":
    main()
