"""Tests du traçage, hors ligne : les spans sont lus en mémoire, et leur envoi vise un port où rien n'écoute.

Les tests qui utilisent `spans` vérifient donc aussi que l'agent répond quand MLflow est coupé en route.
"""

from types import SimpleNamespace

import mlflow
import pytest
from mlflow.entities import AssessmentSource
from mlflow.entities.trace_location import MlflowExperimentLocation
from ollama._utils import convert_function_to_tool

from lego_engine.agent import AgentArreteError, EtapesEpuiseesError
from lego_engine.llm import AppelOutil, Reponse
from lego_engine.outils import OutilsCatalogue
from scripts import tracage
from scripts.tracage import (
    ModeleTrace,
    connecter,
    etiqueter,
    noter_trace,
    run_agent_trace,
    tracer_outil,
)
from tests.fakes import FauxModele

PORT_FERME = "http://127.0.0.1:9"


@pytest.fixture
def spans(monkeypatch):
    """Les spans terminés, dans l'ordre de leur fin : la racine est le dernier."""
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    mlflow.set_tracking_uri(PORT_FERME)
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id="0"))
    termines: list = []
    with mlflow.tracing.configure(span_processors=[termines.append]):
        yield termines
    mlflow.tracing.reset()


def addition(a, b):
    """Additionne deux nombres."""
    return a + b


def demander(nom, **arguments):
    """L'appel que le modèle demande : l'outil `nom` avec ces arguments."""
    return AppelOutil(nom, arguments)


def test_one_trace_holds_model_and_tool_spans_as_siblings(spans):
    """L'arbre : la demande contient tous les appels, qui sont frères ; un outil porte l'étape qui l'a demandé."""
    modele = FauxModele(
        Reponse("", [demander("addition", a=1, b=2), demander("addition", a=3, b=4)]),
        Reponse("3 et 7"),
    )
    reponse, _ = run_agent_trace("q", modele, {"addition": addition})
    assert reponse == "3 et 7"
    racine = spans[-1]
    assert racine.name == "demande"
    assert racine.parent_id is None
    assert [(s.name, s.attributes["etape"]) for s in spans[:-1]] == [
        ("modèle 1", 1),
        ("addition", 1),
        ("addition", 1),
        ("modèle 2", 2),
    ]
    assert {s.parent_id for s in spans[:-1]} == {racine.span_id}
    assert racine.outputs == "3 et 7"
    assert racine.attributes["cause_arret"] == "réponse"


def test_model_span_records_what_the_model_saw_and_its_tokens(spans):
    """Entrées, réglages, outils proposés et tokens. Un modèle qui ne compte pas ses tokens n'en invente pas."""
    modele = FauxModele(
        Reponse("bonjour", tokens_lus=10, tokens_produits=3), Reponse("ok")
    )
    modele_trace = ModeleTrace(modele)
    question = [{"role": "user", "content": "q"}]
    reponse = modele_trace.repondre(question, temperature=0.5, outils=[addition])
    assert reponse.texte == "bonjour"
    modele_trace.repondre(question, temperature=0)
    avec, sans = spans
    assert avec.inputs == {"messages": question}
    assert avec.outputs["texte"] == "bonjour"
    assert avec.attributes["temperature"] == 0.5
    assert avec.attributes["outils_proposes"] == {
        "addition": "Additionne deux nombres."
    }
    assert avec.attributes["mlflow.chat.tokenUsage"] == {
        "input_tokens": 10,
        "output_tokens": 3,
        "total_tokens": 13,
    }
    assert "mlflow.chat.tokenUsage" not in sans.attributes


def test_model_receives_every_argument_through_the_wrapper(spans):
    """L'enveloppe ne perd aucun argument en route."""
    modele = FauxModele(Reponse("ok"))
    messages = [{"role": "user", "content": "q"}]
    ModeleTrace(modele).repondre(
        messages, temperature=0.3, outils=[addition], schema={"type": "object"}
    )
    assert modele.appels == [messages]
    assert modele.arguments == [
        {"temperature": 0.3, "outils": [addition], "schema": {"type": "object"}}
    ]


def test_refused_call_has_no_span_but_shows_in_the_alerts(spans):
    """Un appel refusé n'atteint pas l'outil : seule la racine en garde la trace."""
    modele = FauxModele(Reponse("", [demander("addition", a=1, b=2)]), Reponse("fini"))
    run_agent_trace(
        "q", modele, {"addition": addition}, controler_appel=lambda *_: "refusé"
    )
    assert [s.name for s in spans] == ["modèle 1", "modèle 2", "demande"]
    assert spans[-1].attributes["alertes"] == ["refusé"]


def test_broken_tool_marks_its_span_and_the_request_in_error(spans):
    """Une panne remonte comme sans traçage, et la cause se lit sur la racine."""

    def panne():
        raise RuntimeError("base coupée")

    modele = FauxModele(Reponse("", [demander("panne")]))
    with pytest.raises(AgentArreteError, match="base coupée"):
        run_agent_trace("q", modele, {"panne": panne})
    _, outil, racine = spans
    assert outil.status.status_code == "ERROR"
    assert racine.status.status_code == "ERROR"
    assert "base coupée" in racine.attributes["cause_arret"]


def test_partial_answer_is_recorded_when_steps_run_out(spans):
    """EtapesEpuiseesError porte une réponse partielle : elle doit se lire dans la trace."""
    modele = FauxModele(
        Reponse("", [demander("addition", a=1, b=2)]), Reponse("partiel")
    )
    with pytest.raises(EtapesEpuiseesError):
        run_agent_trace("q", modele, {"addition": addition}, max_etapes=1)
    assert spans[-1].outputs == "partiel"
    assert "1 étapes sans réponse" in spans[-1].attributes["cause_arret"]


@pytest.mark.parametrize(
    "nom", ["rechercher_pieces", "compter_pieces", "verifier_compatibilite"]
)
def test_wrapped_tool_keeps_the_schema_sent_to_the_model(nom):
    """Tracer ne doit pas changer ce que le modèle lit de l'outil."""
    outil = getattr(OutilsCatalogue(None, None), nom)  # type: ignore[arg-type]
    enveloppe = tracer_outil(nom, outil, ModeleTrace(FauxModele()))
    assert convert_function_to_tool(enveloppe) == convert_function_to_tool(outil)


def test_unreachable_server_is_a_warning_not_an_error(monkeypatch, capsys):
    """MLflow éteint au démarrage : l'appelant l'apprend et continue sans traces."""
    monkeypatch.setattr(tracage, "ADRESSE", PORT_FERME)
    assert connecter() is False
    assert "non tracées" in capsys.readouterr().err


def test_labels_go_to_the_trace_that_just_ended(spans, monkeypatch):
    """La réussite n'est connue qu'après la demande : elle rejoint sa trace, pas la précédente."""
    recues = []
    monkeypatch.setattr(mlflow, "set_trace_tag", lambda *tag: recues.append(tag))
    run_agent_trace("première", FauxModele(Reponse("ok")), {})
    run_agent_trace("seconde", FauxModele(Reponse("ok")), {})
    etiqueter({"type": "recherche", "reussite": "oui"})
    seconde = spans[-1].trace_id
    assert recues == [(seconde, "type", "recherche"), (seconde, "reussite", "oui")]


def test_labels_lost_by_a_dead_server_are_a_warning(spans, capsys):
    """Une évaluation en cours ne s'arrête pas parce que MLflow est tombé."""
    run_agent_trace("q", FauxModele(Reponse("ok")), {})
    etiqueter({"reussite": "oui"})
    assert "Étiquettes non enregistrées" in capsys.readouterr().err


def test_a_verdict_goes_to_the_only_trace_of_its_question(monkeypatch):
    def trace(identifiant, question):
        racine = SimpleNamespace(inputs={"question": question})
        return SimpleNamespace(
            data=SimpleNamespace(spans=[racine]),
            info=SimpleNamespace(trace_id=identifiant),
        )

    traces = [
        trace("t1", "autre"),
        trace("t2", "q"),
        trace("t3", "x"),
        trace("t4", "x"),
    ]
    notes: list = []
    monkeypatch.setattr(mlflow, "search_traces", lambda **_: traces)
    monkeypatch.setattr(mlflow, "log_feedback", lambda **note: notes.append(note))
    juge = AssessmentSource(source_type="LLM_JUDGE", source_id="modele")

    assert noter_trace("passage", "q", "juge", False, "Ligne 4.", juge) == "t2"
    assert (notes[0]["trace_id"], notes[0]["value"]) == ("t2", False)
    for question in ("inconnue", "x"):
        with pytest.raises(ValueError, match="traces pour"):
            noter_trace("passage", question, "juge", False, "Ligne 4.", juge)
    assert len(notes) == 1
