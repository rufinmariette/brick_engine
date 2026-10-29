"""Tests de scripts.try_agent : la trace lisible de la conversation d'un agent."""

from types import SimpleNamespace

import pytest

from lego_engine.agent import EtapesEpuiseesError
from scripts import try_agent
from scripts.try_agent import LARGEUR_MAX, formater_message, tronquer


def assistant_avec_appel(nom, **arguments):
    """Un message d'assistant tel qu'ollama le renvoie : un objet, avec des tool_calls."""
    appel = SimpleNamespace(function=SimpleNamespace(name=nom, arguments=arguments))
    return SimpleNamespace(role="assistant", content="", tool_calls=[appel])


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
    ligne = formater_message({"role": "tool", "tool_name": "search_parts", "content": '{"rows": []}'})
    assert "tool" in ligne
    assert "search_parts" in ligne
    assert '{"rows": []}' in ligne


def test_assistant_object_shows_the_requested_tool_and_its_arguments():
    """Un message d'assistant est un objet, pas un dict : la ligne montre l'outil demandé et ses arguments."""
    ligne = formater_message(assistant_avec_appel("search_parts", keyword="square"))
    assert "assistant" in ligne
    assert "search_parts" in ligne
    assert "square" in ligne


def test_assistant_object_without_tool_calls_shows_its_content():
    """Une réponse finale de l'assistant montre son texte."""
    message = SimpleNamespace(role="assistant", content="La pièce 3003.", tool_calls=None)
    assert "La pièce 3003." in formater_message(message)


def test_line_is_a_single_line_with_truncated_content():
    """Un contenu long et multiligne reste sur une ligne, coupé à la largeur maximale."""
    ligne = formater_message({"role": "tool", "tool_name": "get_part", "content": "x\n" * 500})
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
    """La trace ne montre jamais le repr d'un message : ni « role=… », ni dict Python, ni nom de classe."""
    ligne = formater_message(message)
    assert "role=" not in ligne
    assert "tool_calls=" not in ligne
    assert "'role'" not in ligne
    assert "namespace(" not in ligne


@pytest.fixture
def faux_agent(monkeypatch):
    """Remplace run_agent : note ses appels, renvoie une réponse et une conversation, ou lève s'il le faut."""
    appels = []

    def run_agent(question, model, outils, **kwargs):
        appels.append({"question": question, "model": model, "outils": outils, **kwargs})
        if question == "trop long":
            raise EtapesEpuiseesError("5/5 etapes")
        return f"réponse à {question}", [{"role": "user", "content": question}]

    monkeypatch.setattr(try_agent, "run_agent", run_agent)
    return appels


def test_each_question_is_asked_with_the_server_tools(faux_agent):
    """Chaque question en argument est posée à l'agent, avec search_parts et get_part, le modèle et la limite choisis."""
    try_agent.main(["--modele", "autre", "--max-etapes", "2", "Q1", "Q2"])
    assert [a["question"] for a in faux_agent] == ["Q1", "Q2"]
    assert faux_agent[0]["model"] == "autre"
    assert faux_agent[0]["max_etapes"] == 2
    assert set(faux_agent[0]["outils"]) == {"search_parts", "get_part"}


def test_the_trace_and_the_answer_are_printed(faux_agent, capsys):
    """Pour chaque question : la question, une ligne par message, puis la réponse."""
    try_agent.main(["Q1"])
    sortie = capsys.readouterr().out
    assert "Q1" in sortie
    assert "réponse à Q1" in sortie
    assert "user" in sortie


def test_an_exhausted_agent_is_reported_and_the_next_question_still_runs(faux_agent, capsys):
    """Une question qui épuise les étapes est signalée sans arrêter les suivantes."""
    try_agent.main(["trop long", "Q2"])
    sortie = capsys.readouterr().out
    assert "5/5 etapes" in sortie
    assert [a["question"] for a in faux_agent] == ["trop long", "Q2"]
    assert "réponse à Q2" in sortie
