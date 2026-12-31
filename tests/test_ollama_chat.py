"""Tests de l'adaptateur Ollama : les conversions sans réseau, puis deux appels au vrai Ollama (marqués integration).

Les conversions se testent avec de vrais objets ollama (ChatResponse, Message), pas des imitations : c'est ce qui
fait échouer ces tests si la bibliothèque change de forme.
"""

import socket
import time
from unittest.mock import create_autospec

import ollama
import pytest

from lego_engine.llm import AppelOutil, Reponse
from lego_engine.ollama_chat import OllamaChat, _depuis_ollama, _vers_ollama

# --- Conversions, sans réseau ---


def reponse_ollama(content, tool_calls=None):
    """Une vraie réponse de la bibliothèque, construite depuis le JSON que le serveur envoie."""
    message = {"role": "assistant", "content": content, "tool_calls": tool_calls}
    return ollama.ChatResponse.model_validate({"message": message})


def test_message_without_tool_call_is_unchanged():
    """Un message user (ou system, ou tool) part vers Ollama tel quel."""
    message = {"role": "tool", "content": "reponse addition", "tool_name": "addition"}
    resultat = _vers_ollama(message)
    assert resultat == {
        "role": "tool",
        "content": "reponse addition",
        "tool_name": "addition",
    }
    # Inchangé ne suffit pas : Ollama doit aussi connaître la clé, sinon il l'ignore sans erreur.
    assert ollama.Message.model_validate(resultat).tool_name == "addition"


def test_assistant_message_without_calls_has_no_tool_key():
    """Une réponse finale (appels vide) part sans appels ni tool_calls : on ne compte pas sur Ollama pour les ignorer."""
    message = {"role": "assistant", "content": "La somme est 5.", "appels": []}
    assert _vers_ollama(message) == {"role": "assistant", "content": "La somme est 5."}


def test_assistant_tool_calls_survive_the_conversion():
    """Les outils demandés sont encore là une fois le message relu par ollama.Message, qui ignore les clés inconnues."""
    message = {
        "role": "assistant",
        "content": "tool call",
        "appels": [
            AppelOutil("addition", {"a": 2, "b": 3}),
            AppelOutil("division", {"a": 4, "b": 1}),
        ],
    }
    resultat = ollama.Message.model_validate(_vers_ollama(message))
    assert [
        (appel.function.name, appel.function.arguments) for appel in resultat.tool_calls
    ] == [("addition", {"a": 2, "b": 3}), ("division", {"a": 4, "b": 1})]
    assert resultat.content == "tool call"


def test_converting_a_message_does_not_modify_the_history():
    """Le message d'origine garde ses appels : il sera reconverti à chaque étape."""
    message = {
        "role": "assistant",
        "content": "",
        "appels": [AppelOutil("addition", {"a": 2})],
    }
    _vers_ollama(message)
    assert message == {
        "role": "assistant",
        "content": "",
        "appels": [AppelOutil("addition", {"a": 2})],
    }


def test_text_reply_becomes_a_reponse_without_calls():
    """Une réponse sans outil (tool_calls vaut None) donne un texte et une liste d'appels vide."""
    assert _depuis_ollama(reponse_ollama("La somme est 5.")) == Reponse(
        "La somme est 5.", []
    )


def test_tool_calls_become_appels_in_order():
    """Les outils demandés deviennent des AppelOutil, dans le même ordre, et un content None devient un texte vide."""
    reponse = reponse_ollama(
        None,
        [
            {"function": {"name": "addition", "arguments": {"a": 2, "b": 3}}},
            {"function": {"name": "division", "arguments": {"a": 4, "b": 1}}},
        ],
    )
    assert _depuis_ollama(reponse) == Reponse(
        "",
        [
            AppelOutil("addition", {"a": 2, "b": 3}),
            AppelOutil("division", {"a": 4, "b": 1}),
        ],
    )


def test_token_counts_come_from_ollama():
    """Les tokens gardent leur sens : lus dans le prompt, puis produits par le modèle."""
    reponse = ollama.ChatResponse.model_validate(
        {"message": {"role": "assistant"}, "prompt_eval_count": 900, "eval_count": 40}
    )
    traduite = _depuis_ollama(reponse)
    assert (traduite.tokens_lus, traduite.tokens_produits) == (900, 40)


def test_the_deadline_cuts_a_call_that_takes_too_long(monkeypatch):
    """Un serveur qui accepte la connexion et ne répond jamais : TimeoutError à l'échéance, puis connexion coupée."""
    with socket.create_server(("127.0.0.1", 0)) as serveur:
        monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{serveur.getsockname()[1]}")
        debut = time.monotonic()
        with pytest.raises(TimeoutError):
            OllamaChat(echeance=debut + 0.2).repondre([], temperature=0)
        assert time.monotonic() - debut < 2
        connexion, _ = serveur.accept()
        connexion.settimeout(2)
        while connexion.recv(4096):  # recv renvoie b"" quand le client a coupé
            pass
        connexion.close()


def test_no_call_once_the_deadline_has_passed(monkeypatch):
    client = create_autospec(ollama.Client)
    monkeypatch.setattr(ollama, "Client", client)
    with pytest.raises(TimeoutError):
        OllamaChat(echeance=time.monotonic() - 1).repondre([], temperature=0)
    client.assert_not_called()


def test_every_setting_reaches_ollama_under_its_own_name(monkeypatch):
    """Chaque réglage, de la température à la fenêtre, arrive à ollama.chat sous le nom de paramètre d'Ollama."""
    # create_autospec garde la signature du vrai ollama.chat : un paramètre qui n'existe pas lève TypeError.
    chat = create_autospec(ollama.chat, return_value=reponse_ollama("ok"))
    monkeypatch.setattr(ollama, "chat", chat)
    # Un message que la conversion change : avec un simple message user, oublier de convertir ne se verrait pas.
    messages = [
        {
            "role": "assistant",
            "content": "",
            "appels": [AppelOutil("addition", {"a": 2})],
        }
    ]
    outils = [len]
    schema = {"type": "object"}
    modele = OllamaChat(
        "m", reflexion=True, num_ctx=1000, max_tokens=500, options={"num_batch": 512}
    )
    reponse = modele.repondre(messages, temperature=0.3, outils=outils, schema=schema)
    assert reponse == Reponse("ok", [])
    chat.assert_called_once_with(
        "m",
        messages=[_vers_ollama(message) for message in messages],
        tools=outils,
        think=True,
        format=schema,
        options={
            "temperature": 0.3,
            "num_ctx": 1000,
            "num_predict": 500,
            "num_batch": 512,
        },
    )


# --- Intégration : le vrai Ollama, avec llama3.2:3b ---


MODELE = "llama3.2:3b"


def stock(part_num: str) -> str:
    """Donne le nombre d'exemplaires d'une pièce en stock.

    Args:
        part_num: l'identifiant de la pièce
    """
    return "817"  # un nombre que le modèle ne peut pas deviner : s'il le répète, c'est qu'il a lu le résultat


@pytest.mark.integration
def test_simple_call_returns_text():
    """Un appel simple renvoie un texte non vide et aucun appel d'outil."""
    reponse = OllamaChat(MODELE).repondre(
        [{"role": "user", "content": "Dis bonjour."}], temperature=0
    )
    assert reponse.texte
    assert reponse.appels == []


@pytest.mark.integration
def test_tool_call_round_trip():
    """Le modèle demande l'outil ; l'historique (demande et résultat) lui est renvoyé, et il répond avec ce résultat."""
    modele = OllamaChat(MODELE)
    messages = [
        {
            "role": "user",
            "content": "Combien d'exemplaires de la pièce 3001 sont en stock ?",
        }
    ]
    demande = modele.repondre(messages, temperature=0, outils=[stock])
    assert [appel.nom for appel in demande.appels] == ["stock"]

    messages.append(
        {"role": "assistant", "content": demande.texte, "appels": demande.appels}
    )
    messages.append({"role": "tool", "tool_name": "stock", "content": stock("3001")})
    # Les outils sont renvoyés, comme dans run_agent : sans eux, llama3.2:3b ignore le résultat présent dans l'historique.
    assert "817" in modele.repondre(messages, temperature=0, outils=[stock]).texte
