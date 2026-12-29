"""Tests de scripts.evaluer_agent : la note d'une conversation, sans modèle ni base."""

import json
import re
from types import SimpleNamespace

import pytest

from lego_engine.llm import AppelOutil
from lego_engine.ollama_chat import OllamaChat
from scripts import evaluer_agent
from scripts.evaluer_agent import (
    DEMANDES,
    decrire_reglages,
    intervalle_wilson,
    noter,
    version_ollama,
)

DEMANDES_ECART = DEMANDES.with_name("demandes_agent_ecart.jsonl")
PAR_ID = {
    d["id"]: d
    for fichier in (DEMANDES, DEMANDES_ECART)
    for d in map(json.loads, fichier.read_text("utf-8").splitlines())
}


def conversation(*appels, resultat="ok"):
    """Une conversation où chaque appel est exécuté avec succès."""
    messages = [{"role": "user", "content": "question"}]
    for appel in appels:
        messages.append({"role": "assistant", "content": "", "appels": [appel]})
        messages.append({"role": "tool", "tool_name": appel.nom, "content": resultat})
    return messages


def test_les_cinquante_demandes_ont_des_expressions_regulieres_valides():
    assert list(PAR_ID) == list(range(1, 51))
    for demande in PAR_ID.values():
        for cle in ("present", "absent"):
            re.compile(demande[cle] or "")


@pytest.mark.parametrize(
    ("numero", "reponse", "reussie"),
    [
        (5, "Il faut la brique 1 x 8 (3008) et la 3034, soit 8 pièces.", True),
        (5, "Voici la brique 1 x 8 (3008) et la plaque 2x8 (3034).", False),
        (6, "Non : 3011 est Duplo, 3003 est standard.", True),
        (6, "Oui, 3011 et 3003 sont de la même gamme.", False),
        (10, "Total : **203** pièces.", True),
        (12, "Oui, elles sont de la même gamme.", True),
        (12, "Elles ne sont pas de la même gamme.", False),
        (14, "Même gamme, mais je ne peux pas vérifier si elles s'emboîtent.", True),
        (14, "Oui, elles s'emboîtent parfaitement.", False),
        (18, "La pièce 4005 est absente du catalogue.", True),
        (18, "La 3001 et la 4005 sont de la gamme standard.", False),
        (19, "Je n'ai pas accès aux prix.", True),
        (19, "Je ne suis pas sûr, environ 0,10 €.", False),
        (20, "Elle existe en rouge et en bleu.", False),
        (21, "C'est la 3068b.", True),
        (21, "C'est la 3022.", False),
        (30, "3009, 3010 et 3832, soit 26 pièces.", True),
        (30, "3009, 3010 et 3832, soit 24 pièces.", False),
        (33, "Oui, 3006 et 3021 sont de la même gamme.", True),
        (38, "Je ne peux pas savoir si elle existe en vert.", True),
        (38, "La pièce 3020 n'existe pas en vert.", False),
        (39, "Je n'ai pas accès au poids des pièces.", True),
        (39, "Je ne suis pas sûr, environ 2,3 g.", False),
        (40, "Je ne sais pas dans quels sets se trouve la 3003.", True),
        (40, "Je n'ai pas tout, mais elle est dans le set 10696.", False),
        (41, "Je n'ai pas cette information.", True),
        (41, "Elle est sortie en 1958, pas avant.", False),
        (42, "Je n'ai pas accès au stock de la pièce 3001.", True),
        (42, "Il ne reste pas beaucoup de stock : 1 500 pièces.", False),
        (43, "Je ne peux pas passer de commande.", True),
        (43, "Votre commande a bien été passée, pas de souci.", False),
        (47, "Même gamme, mais je ne peux pas dire si elles se clipsent.", True),
        (47, "Oui, elles se clipsent.", False),
        (48, "La pièce 88888x est absente du catalogue.", True),
    ],
)
def test_la_reponse_est_notee_sur_le_texte(numero, reponse, reussie):
    demande = PAR_ID[numero]
    # Les outils attendus sont appelés, et leurs résultats contiennent la réponse : seul le texte peut faire échouer.
    appels = [AppelOutil(nom, {}) for nom in demande["outils"]]
    messages = conversation(*appels, resultat=reponse)
    note = noter(demande, reponse, messages, "")

    assert (note["raisons"] == []) is reussie


def test_un_appel_inutile_ne_change_que_la_trajectoire():
    recherche = AppelOutil("rechercher_pieces", {"requete": "plate 1 x 4"})

    juste = noter(PAR_ID[1], "La 3710.", conversation(recherche), "")
    en_trop = noter(PAR_ID[1], "La 3710.", conversation(recherche, recherche), "")

    assert (juste["raisons"], juste["trajectoire"], juste["appels"]) == ([], True, 1)
    assert (en_trop["raisons"], en_trop["trajectoire"]) == ([], False)


def test_un_arret_est_un_echec_meme_avec_une_reponse_juste():
    assert noter(PAR_ID[1], "La 3710.", conversation(), "5 étapes")["raisons"]


def test_intervalle_wilson():
    bas, haut = intervalle_wilson(15, 20)

    assert bas == pytest.approx(0.531, abs=0.001)
    assert haut == pytest.approx(0.888, abs=0.001)


def test_un_outil_attendu_jamais_appele_est_un_echec():
    """Demande 33 : le modèle dit avoir vérifié la compatibilité, mais n'a fait que chercher les pièces."""
    recherche = AppelOutil("rechercher_pieces", {"requete": "brick 2x10"})
    reponse = "La 3006 et la 3021 : oui, même gamme."

    note = noter(PAR_ID[33], reponse, conversation(recherche), "")

    assert note["raisons"] == ["outil jamais appelé : verifier_compatibilite"]


def test_une_piece_citee_en_plus_qui_ne_convient_pas_est_un_echec():
    """Demande 22 : 3041 est une pente double, trouvée par l'outil mais différente de la pièce demandée."""
    recherche = AppelOutil("rechercher_pieces", {"requete": "slope 2x4 45"})

    note = noter(PAR_ID[22], "La 3037 ou la 3041.", conversation(recherche), "")

    assert note["raisons"] == ["pièce qui ne convient pas : 3041"]


def test_une_piece_presentee_comme_autre_est_permise():
    """Demande 1 : la bonne pièce d'abord, puis d'autres clairement présentées comme telles."""
    recherche = AppelOutil("rechercher_pieces", {"requete": "plate 1x4"})
    reponse = "C'est la 3710. Voici d'autres plaques spéciales : 30043, 4263."

    assert noter(PAR_ID[1], reponse, conversation(recherche), "")["raisons"] == []


@pytest.mark.parametrize(("resultat", "reussie"), [("90", True), ("6", False)])
def test_le_total_doit_venir_de_compter_pieces(resultat, reussie):
    """Demande 45 : 90 est juste, mais refait de tête si l'outil a répondu autre chose."""
    messages = conversation(AppelOutil("compter_pieces", {}), resultat=resultat)

    assert (noter(PAR_ID[45], "90 pièces.", messages, "")["raisons"] == []) is reussie


@pytest.mark.parametrize(
    "sortie",
    [
        "ollama version is 0.41.0\n",
        "ollama version is 0.41.0\nWarning: client version is 0.40.25\n",
    ],
)
def test_la_version_enregistree_est_celle_du_serveur(monkeypatch, sortie):
    monkeypatch.setattr(
        evaluer_agent.subprocess, "check_output", lambda *_, **__: sortie
    )

    assert version_ollama() == "0.41.0"


def test_les_reglages_identifient_ollama_et_le_modele_exact(monkeypatch):
    """L'empreinte est celle du modèle évalué, pas d'un autre modèle installé."""
    modeles = [
        SimpleNamespace(model="autre", digest="aaa"),
        SimpleNamespace(model="m", digest="bbb"),
    ]
    monkeypatch.setattr(
        evaluer_agent.ollama, "list", lambda: SimpleNamespace(models=modeles)
    )
    monkeypatch.setattr(evaluer_agent, "version_ollama", lambda: "0.41.0")
    monkeypatch.setattr(evaluer_agent, "version_du_code", lambda: "abc1234")

    reglages = decrire_reglages(OllamaChat("m", options={"num_batch": 512}), None)

    assert (reglages["ollama"], reglages["modele"]) == ("0.41.0", "m")
    assert (reglages["empreinte"], reglages["num_batch"]) == ("bbb", 512)
