"""Trace l'agent dans MLflow : une trace par demande, un span par appel au modèle et par outil exécuté.

run_agent ne sait pas qu'il est tracé : il reçoit un modèle et des outils enveloppés. Un appel refusé ou répété n'atteint
pas l'outil, donc n'a pas de span : il se lit dans les alertes de la racine.
"""

import functools
import inspect
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

# Avant l'import de mlflow, qui les lit en se chargeant : aucune statistique d'usage ne part vers ses auteurs.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
# Sans ces deux réglages, un serveur éteint bloque le démarrage et la fin du programme plusieurs minutes.
os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "5"

import mlflow  # noqa: E402
from mlflow.entities import AssessmentSource, SpanType  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.tracing.constant import SpanAttributeKey  # noqa: E402

from lego_engine.agent import (  # noqa: E402
    AgentArreteError,
    EtapesEpuiseesError,
    run_agent,
)
from lego_engine.llm import AppelOutil, Message, ModeleChat, Reponse  # noqa: E402

ADRESSE = "http://127.0.0.1:5000"
EXPERIENCE = "agent-lego"


def connecter() -> bool:
    """Prépare l'envoi des traces. Faux, avec un avertissement, si MLflow ne répond pas : utiliser alors run_agent."""
    mlflow.set_tracking_uri(ADRESSE)
    try:
        mlflow.set_experiment(EXPERIENCE)
    except MlflowException as e:
        print(f"MLflow injoignable, demandes non tracées : {e}", file=sys.stderr)
        return False
    return True


def etiqueter(etiquettes: dict[str, str]) -> None:
    """Ajoute des étiquettes à la dernière trace. MLflow coupé en route : un avertissement, sans arrêter l'appelant."""
    # L'envoi se fait en arrière-plan : le serveur doit avoir reçu la trace avant ses étiquettes.
    mlflow.flush_trace_async_logging()
    trace_id = mlflow.get_last_active_trace_id()
    if trace_id is None:
        return
    try:
        for cle, valeur in etiquettes.items():
            mlflow.set_trace_tag(trace_id, cle, valeur)
    except MlflowException as e:
        print(f"Étiquettes non enregistrées : {e}", file=sys.stderr)


def noter_trace(
    evaluation: str,
    question: str,
    nom: str,
    correcte: bool,
    raison: str,
    source: AssessmentSource,
) -> str:
    """Attache un verdict et sa raison à la trace de cette question dans ce passage. Renvoie l'identifiant de la trace.

    Sert après coup, quand un juge ou un humain note des réponses déjà tracées. `connecter` doit avoir été appelé.
    ValueError si aucune trace ne correspond, ou plusieurs : le verdict irait peut-être à la mauvaise.
    """
    traces = [
        trace
        for trace in mlflow.search_traces(
            filter_string=f"tags.evaluation = '{evaluation}'", return_type="list"
        )
        if trace.data.spans[0].inputs["question"] == question
    ]
    if len(traces) != 1:
        raise ValueError(f"{len(traces)} traces pour {question!r} dans {evaluation}")
    trace_id: str = traces[0].info.trace_id
    mlflow.log_feedback(
        trace_id=trace_id, name=nom, value=correcte, rationale=raison, source=source
    )
    return trace_id


class ModeleTrace:
    """Un ModeleChat qui ouvre un span autour de chaque appel au vrai modèle. À créer pour chaque demande."""

    def __init__(self, modele: ModeleChat) -> None:
        self.modele = modele
        self.etape = 0

    def _attributs(
        self, temperature: float, outils: Sequence[Callable[..., Any]]
    ) -> dict[str, Any]:
        """Les conditions de l'appel : ce que les messages ne disent pas."""
        return {
            "etape": self.etape,
            "temperature": temperature,
            # La docstring aussi : le modèle la lit, et un exemple mal choisi peut expliquer un mauvais appel.
            "outils_proposes": {
                getattr(o, "__name__", str(o)): inspect.getdoc(o) for o in outils
            },
            # Propres à OllamaChat : None pour un modèle qui n'a pas ces réglages.
            SpanAttributeKey.MODEL: getattr(self.modele, "modele", None),
            "reflexion": getattr(self.modele, "reflexion", None),
            "num_ctx": getattr(self.modele, "num_ctx", None),
        }

    def repondre(
        self,
        messages: list[Message],
        *,
        temperature: float,
        outils: Sequence[Callable[..., Any]] = (),
        schema: dict[str, Any] | None = None,
    ) -> Reponse:
        self.etape += 1
        with mlflow.start_span(
            f"modèle {self.etape}", span_type=SpanType.CHAT_MODEL
        ) as span:
            span.set_inputs({"messages": messages})
            span.set_attributes(self._attributs(temperature=temperature, outils=outils))
            reponse = self.modele.repondre(
                messages=messages, temperature=temperature, outils=outils, schema=schema
            )
            _noter_tokens(span=span, reponse=reponse)
            span.set_outputs({"texte": reponse.texte, "appels": reponse.appels})
        return reponse


def _noter_tokens(span: mlflow.entities.LiveSpan, reponse: Reponse) -> None:
    """Sous la clé de MLflow, qui en fait la somme sur la trace. Rien si le modèle ne les donne pas."""
    if reponse.tokens_lus is None or reponse.tokens_produits is None:
        return
    span.set_attribute(
        SpanAttributeKey.CHAT_USAGE,
        {
            "input_tokens": reponse.tokens_lus,
            "output_tokens": reponse.tokens_produits,
            "total_tokens": reponse.tokens_lus + reponse.tokens_produits,
        },
    )


def tracer_outil(
    nom: str, outil: Callable[..., Any], modele: ModeleTrace
) -> Callable[..., Any]:
    """Le même outil, avec un span autour de chaque exécution. `modele` donne le numéro de l'étape qui l'a demandé."""

    # wraps garde la signature et la docstring, dont Ollama tire la description envoyée au modèle.
    @functools.wraps(outil)
    def enveloppe(**arguments: Any) -> Any:
        with mlflow.start_span(nom, span_type=SpanType.TOOL) as span:
            span.set_inputs(arguments)
            span.set_attribute("etape", modele.etape)
            resultat = outil(**arguments)
            span.set_outputs(resultat)
        return resultat

    return enveloppe


def run_agent_trace(
    question: str,
    modele: ModeleChat,
    outils: dict[str, Callable[..., Any]],
    max_etapes: int = 5,
    controler_appel: Callable[[AppelOutil, list[Message]], str | None] | None = None,
    controler_reponse: Callable[[str, list[Message]], str | None] | None = None,
) -> tuple[str, list[Message]]:
    """Même contrat que run_agent : mêmes arguments, même résultat, mêmes exceptions."""
    modele_trace = ModeleTrace(modele)
    outils_traces = {
        nom: tracer_outil(nom, outil, modele_trace) for nom, outil in outils.items()
    }
    with mlflow.start_span("demande", span_type=SpanType.AGENT) as racine:
        racine.set_inputs({"question": question})
        try:
            reponse, messages = run_agent(
                question,
                modele_trace,
                outils_traces,
                max_etapes,
                controler_appel,
                controler_reponse,
            )
        except AgentArreteError as e:
            racine.set_attributes(_bilan(e.messages, cause_arret=str(e)))
            if isinstance(e, EtapesEpuiseesError):
                racine.set_outputs(e.reponse)
            raise
        racine.set_attributes(_bilan(messages, cause_arret="réponse"))
        racine.set_outputs(reponse)
    return reponse, messages


def _bilan(messages: list[Message], cause_arret: str) -> dict[str, Any]:
    """Comment la demande s'est terminée, et les refus ou erreurs envoyés au modèle en route."""
    alertes = [m["content"] for m in messages if m.get("alerte")]
    return {"cause_arret": cause_arret, "alertes": alertes}
