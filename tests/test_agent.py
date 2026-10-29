"""Tests de run_agent : la boucle d'appels d'outils. Le modèle est remplacé par des réponses scriptées."""

from types import SimpleNamespace

import pytest

from lego_engine.agent import EtapesEpuiseesError, run_agent

QUESTION = "combien font 2 plus 3 ?"


def texte(contenu):
    """Une réponse du modèle qui répond directement, sans demander d'outil."""
    return SimpleNamespace(message=SimpleNamespace(role="assistant", content=contenu, tool_calls=None))


def appel_outil(nom, **arguments):
    """Une réponse du modèle qui demande d'appeler l'outil `nom` avec ces arguments."""
    fonction = SimpleNamespace(name=nom, arguments=arguments)
    return SimpleNamespace(message=SimpleNamespace(role="assistant", content="", tool_calls=[SimpleNamespace(function=fonction)]))


class FauxChat:
    """Remplace ollama.chat : renvoie, dans l'ordre, les réponses scriptées, et garde chaque appel."""

    def __init__(self, *reponses):
        self.reponses = list(reponses)
        self.appels = []
        self.arguments = []

    def __call__(self, model, messages, **kwargs):
        # run_agent complète la même liste entre deux appels : on en garde une copie à chaque appel.
        self.appels.append(list(messages))
        self.arguments.append(kwargs)
        return self.reponses.pop(0)


def messages_outil(messages):
    """Les messages de rôle « tool » d'une conversation (les autres peuvent être des objets, pas des dict)."""
    return [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]


@pytest.fixture
def journal():
    """Les arguments reçus par l'outil addition, dans l'ordre des appels."""
    return []


@pytest.fixture
def outils(journal):
    """Deux outils, et rien d'autre : addition, qui note ses appels dans le journal, et casse, qui lève une exception."""

    def addition(a, b):
        journal.append({"a": a, "b": b})
        return str(a + b)

    def casse():
        raise ValueError("boum")

    return {"addition": addition, "casse": casse}


def test_direct_answer_makes_a_single_call(outils, journal):
    """Pas d'appel d'outil : la réponse du modèle est renvoyée, après un seul appel au modèle."""
    chat = FauxChat(texte("5"))
    r, _ = run_agent(QUESTION, "m", outils, chat=chat)
    assert r == "5"
    assert len(chat.appels) == 1
    assert journal == []


def test_the_question_is_sent_as_a_user_message(outils):
    """La question arrive au modèle comme un message de rôle user (et non comme la liste des messages)."""
    chat = FauxChat(texte("5"))
    run_agent(QUESTION, "m", outils, chat=chat)
    assert chat.appels[0][-1] == {"role": "user", "content": QUESTION}


def test_every_call_gets_the_tools_and_temperature_zero(outils):
    """Chaque appel au modèle reçoit les outils (sans quoi il ne peut pas les demander) et la température 0."""
    chat = FauxChat(appel_outil("addition", a=2, b=3), texte("5"))
    run_agent(QUESTION, "m", outils, chat=chat)
    assert len(chat.arguments) == 2
    for arguments in chat.arguments:
        assert outils["addition"] in arguments["tools"]
        assert arguments["options"]["temperature"] == 0


def test_tool_call_runs_the_tool_and_returns_the_next_answer(outils, journal):
    """Un appel d'outil : l'outil reçoit les bons arguments, le résultat repart en message tool, le 2e appel répond."""
    chat = FauxChat(appel_outil("addition", a=2, b=3), texte("La somme est 5."))
    r, _ = run_agent(QUESTION, "m", outils, chat=chat)
    assert r == "La somme est 5."
    assert journal == [{"a": 2, "b": 3}]
    assert len(chat.appels) == 2
    assert messages_outil(chat.appels[0]) == []
    assert messages_outil(chat.appels[1]) == [{"role": "tool", "tool_name": "addition", "content": "5"}]


def test_unknown_tool_sends_a_textual_error_to_the_model(outils):
    """Un outil inconnu ne plante pas : le modèle reçoit un message d'erreur qui nomme l'outil, et peut répondre."""
    chat = FauxChat(appel_outil("inexistant", x=1), texte("Je n'ai pas cet outil."))
    r, _ = run_agent(QUESTION, "m", outils, chat=chat)
    assert r == "Je n'ai pas cet outil."
    (message,) = messages_outil(chat.appels[1])
    assert message["tool_name"] == "inexistant"
    assert isinstance(message["content"], str)
    assert "inexistant" in message["content"]


def test_tool_that_raises_is_handled_like_an_unknown_tool(outils):
    """Un outil qui lève une exception ne plante pas : le modèle reçoit le texte de l'erreur."""
    chat = FauxChat(appel_outil("casse"), texte("L'outil a échoué."))
    r, _ = run_agent(QUESTION, "m", outils, chat=chat)
    assert r == "L'outil a échoué."
    (message,) = messages_outil(chat.appels[1])
    assert message["tool_name"] == "casse"
    assert "boum" in message["content"]


def test_too_many_steps_raises_after_exactly_max_etapes_calls(outils):
    """Un modèle qui redemande un outil sans jamais répondre : exactement max_etapes appels, puis l'exception."""
    chat = FauxChat(*[appel_outil("addition", a=1, b=1) for _ in range(5)])
    with pytest.raises(EtapesEpuiseesError):
        run_agent(QUESTION, "m", outils, chat=chat, max_etapes=3)
    assert len(chat.appels) == 3


def test_answer_on_the_last_allowed_step_is_returned(outils):
    """Répondre à la dernière étape autorisée n'est pas une erreur : la limite ne coupe qu'un appel de trop."""
    chat = FauxChat(appel_outil("addition", a=1, b=1), appel_outil("addition", a=2, b=2), texte("4"))
    r, _ = run_agent(QUESTION, "m", outils, chat=chat, max_etapes=3)
    assert r == "4"
    assert len(chat.appels) == 3
