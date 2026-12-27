"""Tests de run_agent : la boucle d'appels d'outils. Le modèle est remplacé par des réponses scriptées."""

from decimal import Decimal

import pytest

from lego_engine.agent import (
    ALERTE_PLUS_D_ETAPES,
    AgentArreteError,
    EtapesEpuiseesError,
    run_agent,
)
from lego_engine.llm import AppelOutil, Reponse
from tests.fakes import FauxModele

QUESTION = "combien font 2 plus 3 ?"


def appel_outil(nom, **arguments):
    """Une réponse du modèle qui demande d'appeler l'outil `nom` avec ces arguments."""
    return Reponse("", [AppelOutil(nom, arguments)])


def messages_outil(messages):
    """Les messages de rôle « tool » d'une conversation."""
    return [m for m in messages if m["role"] == "tool"]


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
    modele = FauxModele(Reponse("5"))
    r, _ = run_agent(QUESTION, modele, outils)
    assert r == "5"
    assert len(modele.appels) == 1
    assert journal == []


def test_the_question_is_sent_as_a_user_message(outils):
    """La question arrive au modèle comme un message de rôle user (et non comme la liste des messages)."""
    modele = FauxModele(Reponse("5"))
    run_agent(QUESTION, modele, outils)
    assert modele.appels[0][-1] == {"role": "user", "content": QUESTION}


def test_every_call_gets_the_tools_and_temperature_zero(outils):
    """Chaque appel au modèle reçoit les outils (sans quoi il ne peut pas les demander) et la température 0."""
    modele = FauxModele(appel_outil("addition", a=2, b=3), Reponse("5"))
    run_agent(QUESTION, modele, outils)
    assert len(modele.arguments) == 2
    for arguments in modele.arguments:
        assert outils["addition"] in arguments["outils"]
        assert arguments["temperature"] == 0


def test_tool_call_runs_the_tool_and_returns_the_next_answer(outils, journal):
    """Un appel d'outil : l'outil reçoit les bons arguments, le résultat repart en message tool, le 2e appel répond."""
    modele = FauxModele(appel_outil("addition", a=2, b=3), Reponse("La somme est 5."))
    r, _ = run_agent(QUESTION, modele, outils)
    assert r == "La somme est 5."
    assert journal == [{"a": 2, "b": 3}]
    assert len(modele.appels) == 2
    assert messages_outil(modele.appels[0]) == []
    assert messages_outil(modele.appels[1]) == [
        {"role": "tool", "tool_name": "addition", "content": "5"}
    ]


def test_unknown_tool_sends_a_textual_error_to_the_model(outils):
    """Un outil inconnu ne plante pas : le modèle reçoit un message d'erreur qui nomme l'outil, et peut répondre."""
    modele = FauxModele(
        appel_outil("inexistant", x=1), Reponse("Je n'ai pas cet outil.")
    )
    r, _ = run_agent(QUESTION, modele, outils)
    assert r == "Je n'ai pas cet outil."
    (message,) = messages_outil(modele.appels[1])
    assert message["tool_name"] == "inexistant"
    assert isinstance(message["content"], str)
    assert "inexistant" in message["content"]
    assert message["content"].startswith("Outil inconnu")


def test_tool_that_refuses_its_arguments_is_handled_like_an_unknown_tool(outils):
    """Un outil qui refuse ses arguments (ValueError) n'arrête pas l'agent : le modèle reçoit le texte de l'erreur."""
    modele = FauxModele(appel_outil("casse"), Reponse("L'outil a échoué."))
    r, _ = run_agent(QUESTION, modele, outils)
    assert r == "L'outil a échoué."
    (message,) = messages_outil(modele.appels[1])
    assert message["tool_name"] == "casse"
    assert "boum" in message["content"]


def test_too_many_steps_ends_with_a_conclusion_without_tools(outils, journal):
    """max_etapes étapes sans réponse : un dernier appel, sans outils et prévenu, puis l'exception avec sa conclusion."""
    modele = FauxModele(
        *[appel_outil("addition", a=i, b=1) for i in range(3)], Reponse("Partiel.")
    )
    with pytest.raises(EtapesEpuiseesError) as erreur:
        run_agent(QUESTION, modele, outils, max_etapes=3)
    assert erreur.value.reponse == "Partiel."
    assert len(modele.appels) == 4
    assert len(journal) == 3
    assert not modele.arguments[-1]["outils"]
    assert "plus d'étapes" in modele.appels[-1][-1]["content"]


def test_the_exception_carries_the_whole_conversation(outils):
    """Un agent qui boucle est le cas où il faut lire la trace : l'exception la porte, conclusion comprise."""
    modele = FauxModele(appel_outil("addition", a=1, b=1), Reponse("Partiel."))
    with pytest.raises(EtapesEpuiseesError) as erreur:
        run_agent(QUESTION, modele, outils, max_etapes=1)
    assert erreur.value.messages == [
        {"role": "user", "content": QUESTION},
        {
            "role": "assistant",
            "content": "",
            "appels": [AppelOutil("addition", {"a": 1, "b": 1})],
        },
        {"role": "tool", "tool_name": "addition", "content": "2"},
        {"role": "user", "content": ALERTE_PLUS_D_ETAPES, "alerte": True},
        {"role": "assistant", "content": "Partiel."},
    ]


def test_answer_on_the_last_allowed_step_is_returned(outils):
    """Répondre à la dernière étape autorisée n'est pas une erreur : la limite ne coupe qu'un appel de trop."""
    modele = FauxModele(
        appel_outil("addition", a=1, b=1),
        appel_outil("addition", a=2, b=2),
        Reponse("4"),
    )
    r, _ = run_agent(QUESTION, modele, outils, max_etapes=3)
    assert r == "4"
    assert len(modele.appels) == 3


def test_a_broken_tool_stops_the_agent(outils):
    """Une exception qui n'accuse pas les arguments est une panne : arrêt immédiat, sans rappeler le modèle."""
    modele = FauxModele(appel_outil("cle_manquante"), Reponse("inventé"))
    with pytest.raises(AgentArreteError, match="cle_manquante en panne"):
        run_agent(QUESTION, modele, outils)
    assert len(modele.appels) == 1


def test_the_second_identical_call_is_not_run_and_the_third_stops(outils, journal):
    """Même appel, même entrecoupé d'un autre : exécuté une fois, puis une alerte, puis l'arrêt."""
    repete = appel_outil("addition", a=1, b=1)
    modele = FauxModele(repete, appel_outil("addition", a=2, b=2), repete, repete)
    with pytest.raises(AgentArreteError) as erreur:
        run_agent(QUESTION, modele, outils)
    assert not isinstance(erreur.value, EtapesEpuiseesError)
    assert len(modele.appels) == 4
    assert journal == [{"a": 1, "b": 1}, {"a": 2, "b": 2}]
    # L'alerte remplace le résultat : le modèle ne relit pas « 2 ».
    assert messages_outil(modele.appels[3])[-1]["content"] != "2"


def test_two_wrong_calls_in_a_row_stop_the_agent(outils):
    """Des arguments invalides sont signalés au modèle ; une deuxième erreur à l'étape suivante arrête l'agent."""
    modele = FauxModele(appel_outil("addition", x=1), appel_outil("addition", y=1))
    with pytest.raises(AgentArreteError, match="deux erreurs de suite"):
        run_agent(QUESTION, modele, outils)
    assert "unexpected keyword" in messages_outil(modele.appels[1])[0]["content"]


def test_a_corrected_error_does_not_count_later(outils):
    """Une étape réussie entre deux erreurs remet le compteur à zéro."""
    modele = FauxModele(
        appel_outil("addition", x=1),
        appel_outil("addition", a=1, b=1),
        appel_outil("addition", y=1),
        Reponse("2"),
    )
    assert run_agent(QUESTION, modele, outils)[0] == "2"


@pytest.mark.parametrize("texte", ["", "  ", '{"name":"addition","parameters":{"a":1'])
def test_an_empty_or_malformed_reply_is_not_the_final_answer(outils, texte):
    """Une réponse vide ou un appel écrit en texte : le modèle est prévenu une fois, puis l'agent s'arrête."""
    modele = FauxModele(Reponse(texte), Reponse("5"))
    assert run_agent(QUESTION, modele, outils)[0] == "5"
    assert modele.appels[1][-1]["role"] == "user"

    with pytest.raises(AgentArreteError, match="deux erreurs de suite"):
        run_agent(QUESTION, FauxModele(Reponse(texte), Reponse(texte)), outils)


def test_assistant_messages_keep_their_tool_calls_at_every_round(outils):
    """Chaque demande d'outil du modèle reste dans la conversation, juste avant son résultat, à chaque tour :
    sans elle, le modèle ne sait pas ce qu'il a demandé."""
    modele = FauxModele(
        appel_outil("addition", a=2, b=3),
        appel_outil("addition", a=4, b=5),
        Reponse("fini"),
    )
    run_agent(QUESTION, modele, outils)
    # Le 3e appel voit : question, 1re demande, 1er résultat, 2e demande, 2e résultat.
    conversation = modele.appels[2]
    assert conversation[1] == {
        "role": "assistant",
        "content": "",
        "appels": [AppelOutil("addition", {"a": 2, "b": 3})],
    }
    assert conversation[2]["role"] == "tool"
    assert conversation[3] == {
        "role": "assistant",
        "content": "",
        "appels": [AppelOutil("addition", {"a": 4, "b": 5})],
    }
    assert conversation[4]["role"] == "tool"


def test_the_whole_conversation_is_returned(outils):
    """La conversation renvoyée est complète et dans l'ordre, textes compris, jusqu'à la réponse finale incluse."""
    modele = FauxModele(
        Reponse("Je calcule.", [AppelOutil("addition", {"a": 2, "b": 3})]),
        Reponse("La somme est 5."),
    )
    _, conversation = run_agent(QUESTION, modele, outils)
    assert conversation == [
        {"role": "user", "content": QUESTION},
        {
            "role": "assistant",
            "content": "Je calcule.",
            "appels": [AppelOutil("addition", {"a": 2, "b": 3})],
        },
        {"role": "tool", "tool_name": "addition", "content": "5"},
        {"role": "assistant", "content": "La somme est 5.", "appels": []},
    ]


def test_two_tool_calls_in_one_reply_give_two_tool_messages_in_order(outils, journal):
    """Deux outils demandés dans une même réponse : les deux sont exécutés, et leurs résultats suivent l'ordre demandé."""
    demande = Reponse(
        "",
        [
            AppelOutil("addition", {"a": 1, "b": 2}),
            AppelOutil("addition", {"a": 3, "b": 4}),
        ],
    )
    modele = FauxModele(demande, Reponse("fini"))
    run_agent(QUESTION, modele, outils)
    assert journal == [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    assert messages_outil(modele.appels[1]) == [
        {"role": "tool", "tool_name": "addition", "content": "3"},
        {"role": "tool", "tool_name": "addition", "content": "7"},
    ]


def test_max_etapes_one_allows_a_direct_answer(outils):
    """Avec une seule étape, une réponse directe passe."""
    modele = FauxModele(Reponse("5"))
    r, _ = run_agent(QUESTION, modele, outils, max_etapes=1)
    assert r == "5"
    assert len(modele.appels) == 1


def test_max_etapes_one_runs_the_tool_then_concludes(outils, journal):
    """Avec une seule étape, l'outil demandé est exécuté : son résultat sert à la conclusion."""
    modele = FauxModele(appel_outil("addition", a=1, b=1), Reponse("2"))
    with pytest.raises(EtapesEpuiseesError):
        run_agent(QUESTION, modele, outils, max_etapes=1)
    assert len(modele.appels) == 2
    assert journal == [{"a": 1, "b": 1}]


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
    modele = FauxModele(appel_outil("donne"), Reponse("ok"))
    run_agent(QUESTION, modele, {"donne": lambda: resultat})
    assert messages_outil(modele.appels[1])[0]["content"] == attendu


def test_values_json_cannot_encode_fall_back_to_str():
    """Une valeur que JSON ne sait pas écrire (Decimal, date) ne plante pas l'agent : elle passe par str()."""
    modele = FauxModele(appel_outil("donne"), Reponse("ok"))
    run_agent(QUESTION, modele, {"donne": lambda: {"prix": Decimal("1.5")}})
    assert messages_outil(modele.appels[1])[0]["content"] == '{"prix": "1.5"}'


@pytest.mark.parametrize("max_etapes", [0, -1])
def test_max_etapes_below_one_is_refused_before_any_call(outils, max_etapes):
    """Zéro étape n'a pas de sens : erreur explicite, et le modèle n'est pas appelé."""
    modele = FauxModele(Reponse("5"))
    with pytest.raises(ValueError, match="max_etapes"):
        run_agent(QUESTION, modele, outils, max_etapes=max_etapes)
    assert modele.appels == []


def test_a_refused_call_is_not_run_and_may_be_asked_again(outils, journal):
    """Un appel refusé par le contrôle n'est pas exécuté ; redemandé une fois légitime, il l'est, sans alerte de répétition."""
    refus = iter(["cherche d'abord", None])
    modele = FauxModele(
        appel_outil("addition", a=2, b=3),
        appel_outil("addition", a=2, b=3),
        Reponse("5"),
    )
    r, messages = run_agent(
        QUESTION, modele, outils, controler_appel=lambda appel, messages: next(refus)
    )
    assert r == "5"
    assert journal == [{"a": 2, "b": 3}]
    assert messages_outil(messages) == [
        {
            "role": "tool",
            "tool_name": "addition",
            "content": "cherche d'abord",
            "alerte": True,
        },
        {"role": "tool", "tool_name": "addition", "content": "5"},
    ]


def test_two_refused_calls_in_a_row_stop_the_agent(outils, journal):
    """Un refus compte comme une erreur : deux étapes de suite, l'agent s'arrête."""
    modele = FauxModele(*[appel_outil("addition", a=i, b=1) for i in range(2)])
    with pytest.raises(AgentArreteError, match="deux erreurs de suite : non"):
        run_agent(QUESTION, modele, outils, controler_appel=lambda *_: "non")
    assert journal == []


def test_a_refused_answer_can_be_corrected(outils):
    """Une réponse finale refusée revient au modèle avec le motif, et la suivante est renvoyée."""
    modele = FauxModele(Reponse("C'est 4005."), Reponse("Je ne sais pas."))
    r, _ = run_agent(
        QUESTION,
        modele,
        outils,
        controler_reponse=lambda texte, _: "sans source" if "4005" in texte else None,
    )
    assert r == "Je ne sais pas."
    assert modele.appels[1][-1] == {
        "role": "user",
        "content": "sans source",
        "alerte": True,
    }


def test_our_own_messages_are_marked_as_alerts(outils):
    """Erreur d'outil et répétition : marquées `alerte`, pour ne pas passer pour des informations."""
    modele = FauxModele(
        appel_outil("addition", a=1, b=1),
        appel_outil("addition", a=1, b=1),
        appel_outil("casse"),
        Reponse("2"),
    )
    _, messages = run_agent(QUESTION, modele, outils)
    assert [m.get("alerte", False) for m in messages_outil(messages)] == [
        False,
        True,
        True,
    ]
