"""Tests de scripts.try_agent : la trace lisible de la conversation d'un agent."""

from contextlib import nullcontext

import pytest

from lego_engine.agent import EtapesEpuiseesError
from lego_engine.llm import AppelOutil
from lego_engine.outils import OutilsCatalogue
from scripts import try_agent
from scripts.try_agent import LARGEUR_MAX, formater_message, tronquer
from tests.fakes import FausseConnexion, FauxEncodeur


def assistant_avec_appel(nom, **arguments):
    """Un message d'assistant de l'historique de run_agent, qui demande un outil."""
    return {"role": "assistant", "content": "", "appels": [AppelOutil(nom, arguments)]}


def test_short_text_is_unchanged():
    """Un texte qui tient dans la largeur n'est pas modifié."""
    assert tronquer("bonjour") == "bonjour"


def test_text_of_exactly_the_maximum_width_is_unchanged():
    """La largeur maximale est incluse : 200 caractères passent tels quels."""
    assert tronquer("x" * LARGEUR_MAX) == "x" * LARGEUR_MAX


def test_long_text_is_cut_to_the_maximum_width_with_an_ellipsis():
    """Un texte trop long est coupé pour faire 200 caractères au total, ellipse comprise."""
    resultat = tronquer("x" * 500)
    assert len(resultat) == LARGEUR_MAX
    assert resultat.endswith("…")


def test_newlines_become_spaces():
    """Un retour à la ligne casserait la règle une ligne par message."""
    assert tronquer("a\nb\r\nc") == "a b c"


def test_user_message_line_shows_role_and_content():
    """La ligne d'un message user donne le rôle et le contenu."""
    ligne = formater_message({"role": "user", "content": "Bonjour"})
    assert "user" in ligne
    assert "Bonjour" in ligne


def test_tool_message_line_shows_the_tool_name():
    """La ligne d'un résultat d'outil donne le nom de l'outil en plus du rôle et du contenu."""
    ligne = formater_message(
        {"role": "tool", "tool_name": "rechercher_pieces", "content": '{"rows": []}'}
    )
    assert "tool" in ligne
    assert "rechercher_pieces" in ligne
    assert '{"rows": []}' in ligne


def test_assistant_message_shows_the_requested_tool_and_its_arguments():
    """La ligne d'un message d'assistant montre l'outil demandé et ses arguments."""
    ligne = formater_message(
        assistant_avec_appel("rechercher_pieces", requete="square")
    )
    assert "assistant" in ligne
    assert "rechercher_pieces" in ligne
    assert "square" in ligne


def test_assistant_message_without_tool_calls_shows_its_content():
    """Une réponse finale de l'assistant montre son texte."""
    message = {"role": "assistant", "content": "La pièce 3003.", "appels": []}
    assert "La pièce 3003." in formater_message(message)


def test_line_is_a_single_line_with_truncated_content():
    """Un contenu long et multiligne reste sur une ligne, coupé à la largeur maximale."""
    ligne = formater_message(
        {"role": "tool", "tool_name": "get_part", "content": "x\n" * 500}
    )
    assert "\n" not in ligne
    assert "x " * 101 not in ligne


@pytest.mark.parametrize(
    "message",
    [
        assistant_avec_appel("get_part", part_num="3001"),
        {"role": "tool", "tool_name": "get_part", "content": "ok"},
    ],
)
def test_line_is_not_a_raw_repr(message):
    """La trace ne montre jamais le repr d'un message : ni dict Python, ni nom de classe."""
    ligne = formater_message(message)
    assert "AppelOutil(" not in ligne
    assert "'role'" not in ligne


@pytest.fixture
def faux_agent(monkeypatch):
    """Remplace run_agent : note ses appels, renvoie une réponse et une conversation, ou lève s'il le faut."""
    appels = []

    def run_agent(question, modele, outils, **kwargs):
        appels.append(
            {"question": question, "modele": modele, "outils": outils, **kwargs}
        )
        if question == "trop long":
            raise EtapesEpuiseesError("5 étapes sans réponse", [], "partiel")
        return f"réponse à {question}", [{"role": "user", "content": question}]

    monkeypatch.setattr(try_agent, "run_agent", run_agent)
    # Sans Postgres : run_agent est remplacé, les outils ne sont donc jamais appelés.
    outils = OutilsCatalogue(FauxEncodeur(), FausseConnexion([]))
    monkeypatch.setattr(try_agent, "ouvrir_outils", lambda: nullcontext(outils))
    return appels


def test_each_question_is_asked_with_the_catalogue_tools(faux_agent):
    """Chaque question en argument est posée à l'agent, avec les outils du catalogue, le modèle et la limite choisis."""
    try_agent.main(["--modele", "autre", "--max-etapes", "2", "Q1", "Q2"])
    assert [a["question"] for a in faux_agent] == ["Q1", "Q2"]
    assert faux_agent[0]["modele"].modele == "autre"
    assert faux_agent[0]["max_etapes"] == 2
    assert set(faux_agent[0]["outils"]) == {
        "rechercher_pieces",
        "compter_pieces",
        "verifier_compatibilite",
    }


def test_the_trace_and_the_answer_are_printed(faux_agent, capsys):
    """Pour chaque question : la question, une ligne par message, puis la réponse."""
    try_agent.main(["Q1"])
    sortie = capsys.readouterr().out
    assert "Q1" in sortie
    assert "réponse à Q1" in sortie
    assert "user" in sortie


def test_an_exhausted_agent_is_reported_and_the_next_question_still_runs(
    faux_agent, capsys
):
    """Une question qui épuise les étapes est signalée sans arrêter les suivantes."""
    try_agent.main(["trop long", "Q2"])
    sortie = capsys.readouterr().out
    assert "5 étapes sans réponse" in sortie
    assert "partiel" in sortie
    assert [a["question"] for a in faux_agent] == ["trop long", "Q2"]
    assert "réponse à Q2" in sortie
