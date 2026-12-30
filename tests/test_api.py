"""Tests de l'API : un par issue du contrat, sans Ollama ni Postgres. Le lifespan ne s'exécute pas (TestClient sans with)."""

import inspect
import time
from contextlib import contextmanager

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import PoolTimeout

from lego_engine.api import (
    QUESTION_MAX,
    app,
    classer,
    donner_service,
    donner_verifications,
    poser_question,
)
from lego_engine.llm import AppelOutil, Reponse
from lego_engine.service import Limiteur, ServiceAgent, SurchargeError
from tests.fakes import FauxModele

SECRET = "détail technique à ne pas montrer"


def rechercher(requete):
    return f"3001 | {requete} | Bricks"


def en_panne(requete):
    raise psycopg.OperationalError(SECRET)


def appel(requete):
    return Reponse("", [AppelOutil("rechercher_pieces", {"requete": requete})])


@pytest.fixture
def poser():
    """Pose une question à l'API, avec ce modèle et cet outil à la place des vrais."""

    def _poser(
        modele, question="une question", outil=rechercher, limiteur=None, delai_max=60
    ):
        @contextmanager
        def ouvrir_outils():
            yield {"rechercher_pieces": outil}

        service = ServiceAgent(
            lambda echeance: modele,
            ouvrir_outils,
            limiteur or Limiteur(en_cours=1, en_attente=0),
            delai_max,
        )
        app.dependency_overrides[donner_service] = lambda: service
        return TestClient(app).post("/questions", json={"question": question})

    yield _poser
    app.dependency_overrides.clear()


def verifier_erreur(reponse, code, erreur):
    """Le code, le nom de l'erreur, un id, et aucun détail technique."""
    assert reponse.status_code == code
    corps = reponse.json()
    assert corps["erreur"] == erreur
    assert corps["id"]
    assert SECRET not in reponse.text


def test_complete_answer(poser):
    reponse = poser(FauxModele(appel("brick"), Reponse("C'est la 3001.")))
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["reponse"] == "C'est la 3001."
    assert corps["complete"] is True
    assert set(corps) == {"id", "reponse", "complete"}


def test_exhausted_steps_give_a_partial_answer(poser):
    """Cinq étapes sans réponse : 200, mais le client sait que la conclusion est partielle."""
    etapes = [appel(f"brick {i}") for i in range(5)]
    reponse = poser(FauxModele(*etapes, Reponse("Je n'ai pas tout trouvé.")))
    assert reponse.status_code == 200
    assert reponse.json()["complete"] is False
    assert reponse.json()["reponse"] == "Je n'ai pas tout trouvé."


@pytest.mark.parametrize("question", ["", "   ", "a" * (QUESTION_MAX + 1)])
def test_invalid_question_never_reaches_the_model(poser, question):
    modele = FauxModele()
    assert poser(modele, question).status_code == 422
    assert modele.appels == []


def test_model_wrong_twice_in_a_row(poser):
    verifier_erreur(poser(FauxModele(Reponse(""), Reponse(""))), 502, "agent_arrete")


def test_broken_tool(poser):
    """run_agent emballe la panne dans la même exception qu'un modèle qui se trompe : le code doit rester 503."""
    reponse = poser(FauxModele(appel("brick")), outil=en_panne)
    verifier_erreur(reponse, 503, "service_indisponible")


def test_ollama_down(poser):
    reponse = poser(FauxModele(ConnectionError(SECRET)))
    verifier_erreur(reponse, 503, "service_indisponible")


def test_overload_is_refused_at_once(poser):
    """Aucune place : 503 avec Retry-After, et le modèle n'est jamais appelé."""
    limiteur, modele = Limiteur(en_cours=1, en_attente=0), FauxModele()
    with limiteur.place(time.monotonic() + 60):
        reponse = poser(modele, limiteur=limiteur)
    verifier_erreur(reponse, 503, "surcharge")
    assert int(reponse.headers["Retry-After"]) > 0
    assert modele.appels == []


def test_waiting_counts_in_the_time_limit(poser):
    """Le délai expire pendant que la demande attend son tour : 504, sans appeler le modèle."""
    limiteur, modele = Limiteur(en_cours=1, en_attente=1), FauxModele()
    with limiteur.place(time.monotonic() + 60):
        reponse = poser(modele, limiteur=limiteur, delai_max=0.05)
    verifier_erreur(reponse, 504, "delai_depasse")
    assert modele.appels == []


def test_model_too_slow(poser):
    verifier_erreur(poser(FauxModele(TimeoutError(SECRET))), 504, "delai_depasse")


def test_places_are_given_back_after_an_error():
    """Sinon chaque erreur ferait perdre une place, jusqu'à ce que l'API refuse tout."""
    limiteur = Limiteur(en_cours=1, en_attente=0)
    with pytest.raises(KeyError), limiteur.place(time.monotonic() + 1):
        raise KeyError
    with limiteur.place(time.monotonic() + 1):
        with pytest.raises(SurchargeError), limiteur.place(time.monotonic() + 1):
            pass
    with limiteur.place(time.monotonic() + 1):
        pass


def test_bug_in_our_code(poser):
    verifier_erreur(poser(FauxModele(KeyError(SECRET))), 500, "erreur_interne")


def test_bug_in_a_tool(poser):
    """Un outil qui plante sur un bug n'est pas une dépendance arrêtée : réessayer ne servirait à rien."""

    def outil_bogue(requete):
        raise KeyError(SECRET)

    reponse = poser(FauxModele(appel("brick")), outil=outil_bogue)
    verifier_erreur(reponse, 500, "erreur_interne")


@pytest.mark.parametrize(
    "erreur", [PoolTimeout(), ConnectionRefusedError(), httpx.ReadTimeout("")]
)
def test_real_outages_are_subclasses(erreur):
    """Les bibliothèques lèvent des sous-classes des erreurs de PANNES. PoolTimeout : Postgres arrêté."""
    assert classer(erreur).code == 503


def test_the_long_route_runs_in_a_thread():
    """En async def, run_agent bloquerait la boucle d'événements, donc tous les autres clients."""
    assert not inspect.iscoroutinefunction(poser_question)


def test_alive_checks_no_dependency():
    assert TestClient(app).get("/vivant").status_code == 200


@pytest.mark.parametrize(("postgres_ok", "code"), [(True, 200), (False, 503)])
def test_ready_only_if_every_dependency_answers(postgres_ok, code):
    def verifier_postgres():
        if not postgres_ok:
            raise psycopg.OperationalError(SECRET)

    app.dependency_overrides[donner_verifications] = lambda: {
        "postgres": verifier_postgres,
        "ollama": lambda: None,
    }
    try:
        reponse = TestClient(app).get("/pret")
    finally:
        app.dependency_overrides.clear()
    assert reponse.status_code == code
    assert reponse.json() == {"postgres": postgres_ok, "ollama": True}
