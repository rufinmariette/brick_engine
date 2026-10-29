"""Tests de run_agent : la boucle d'appels d'outils. Le modèle est remplacé par des réponses scriptées."""

from decimal import Decimal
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


def appels_outils(*appels):
    """Une réponse du modèle qui demande plusieurs outils d'un coup : chaque appel est un couple (nom, arguments)."""
    tool_calls = [SimpleNamespace(function=SimpleNamespace(name=nom, arguments=arguments)) for nom, arguments in appels]
    return SimpleNamespace(message=SimpleNamespace(role="assistant", content="", tool_calls=tool_calls))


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
    """Trois outils, et rien d'autre : addition, qui note ses appels dans le journal, et deux qui lèvent une exception."""

    def addition(a, b):
        journal.append({"a": a, "b": b})
        return str(a + b)

    def casse():
        raise ValueError("boum")

    def cle_manquante():
        raise KeyError("clef")

    return {"addition": addition, "casse": casse, "cle_manquante": cle_manquante}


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
    assert message["content"].startswith("Outil inconnu")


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


def test_tool_that_raises_key_error_is_an_error_not_an_unknown_tool(outils):
    """Un KeyError levé par le code de l'outil est une erreur d'exécution : l'outil existe, il ne doit pas être dit inconnu."""
    chat = FauxChat(appel_outil("cle_manquante"), texte("Échec."))
    run_agent(QUESTION, "m", outils, chat=chat)
    (message,) = messages_outil(chat.appels[1])
    assert message["content"].startswith("Erreur rencontrée")
    assert "Outil inconnu" not in message["content"]


def test_assistant_messages_keep_their_tool_calls_at_every_round(outils):
    """Chaque demande d'outil du modèle reste dans la conversation, juste avant son résultat, à chaque tour :
    sans elle, le modèle ne sait pas ce qu'il a demandé."""
    premiere = appel_outil("addition", a=2, b=3)
    seconde = appel_outil("addition", a=4, b=5)
    chat = FauxChat(premiere, seconde, texte("fini"))
    run_agent(QUESTION, "m", outils, chat=chat)
    # Le 3e appel voit : question, 1re demande, 1er résultat, 2e demande, 2e résultat.
    conversation = chat.appels[2]
    assert conversation[1] is premiere.message
    assert conversation[2]["role"] == "tool"
    assert conversation[3] is seconde.message
    assert conversation[4]["role"] == "tool"


def test_two_tool_calls_in_one_reply_give_two_tool_messages_in_order(outils, journal):
    """Deux outils demandés dans une même réponse : les deux sont exécutés, et leurs résultats suivent l'ordre demandé."""
    chat = FauxChat(appels_outils(("addition", {"a": 1, "b": 2}), ("addition", {"a": 3, "b": 4})), texte("fini"))
    run_agent(QUESTION, "m", outils, chat=chat)
    assert journal == [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    assert messages_outil(chat.appels[1]) == [
        {"role": "tool", "tool_name": "addition", "content": "3"},
        {"role": "tool", "tool_name": "addition", "content": "7"},
    ]


def test_max_etapes_one_allows_a_direct_answer(outils):
    """Avec une seule étape, une réponse directe passe."""
    chat = FauxChat(texte("5"))
    r, _ = run_agent(QUESTION, "m", outils, chat=chat, max_etapes=1)
    assert r == "5"
    assert len(chat.appels) == 1


def test_max_etapes_one_raises_when_a_tool_is_requested(outils, journal):
    """Avec une seule étape, une demande d'outil lève l'exception après un seul appel, sans exécuter l'outil."""
    chat = FauxChat(appel_outil("addition", a=1, b=1), texte("jamais atteint"))
    with pytest.raises(EtapesEpuiseesError):
        run_agent(QUESTION, "m", outils, chat=chat, max_etapes=1)
    assert len(chat.appels) == 1
    assert journal == []


@pytest.mark.parametrize(
    "resultat, attendu",
    [
        ({"nom": "carré", "n": 2}, '{"nom": "carré", "n": 2}'),
        (["a", "é"], '["a", "é"]'),
        (5, "5"),
        ("texte", "texte"),
    ],
)
def test_tool_result_is_sent_as_text(resultat, attendu):
    """Un dict ou une liste part en JSON sans échapper les accents ; tout le reste part avec str()."""
    chat = FauxChat(appel_outil("donne"), texte("ok"))
    run_agent(QUESTION, "m", {"donne": lambda: resultat}, chat=chat)
    assert messages_outil(chat.appels[1])[0]["content"] == attendu


def test_values_json_cannot_encode_fall_back_to_str():
    """Une valeur que JSON ne sait pas écrire (Decimal, date) ne plante pas l'agent : elle passe par str()."""
    chat = FauxChat(appel_outil("donne"), texte("ok"))
    run_agent(QUESTION, "m", {"donne": lambda: {"prix": Decimal("1.5")}}, chat=chat)
    assert messages_outil(chat.appels[1])[0]["content"] == '{"prix": "1.5"}'


@pytest.mark.parametrize("max_etapes", [0, -1])
def test_max_etapes_below_one_is_refused_before_any_call(outils, max_etapes):
    """Zéro étape n'a pas de sens : erreur explicite, et le modèle n'est pas appelé."""
    chat = FauxChat(texte("5"))
    with pytest.raises(ValueError, match="max_etapes"):
        run_agent(QUESTION, "m", outils, chat=chat, max_etapes=max_etapes)
    assert chat.appels == []
