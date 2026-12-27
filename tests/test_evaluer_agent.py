"""Tests de scripts.evaluer_agent : la note d'une conversation, sans modèle ni base."""

import json
import re

import pytest

from lego_engine.llm import AppelOutil
from scripts.evaluer_agent import DEMANDES, intervalle_wilson, noter

PAR_ID = {d["id"]: d for d in map(json.loads, DEMANDES.read_text("utf-8").splitlines())}


def conversation(*appels):
    """Une conversation où chaque appel est exécuté avec succès."""
    messages = [{"role": "user", "content": "question"}]
    for appel in appels:
        messages.append({"role": "assistant", "content": "", "appels": [appel]})
        messages.append({"role": "tool", "tool_name": appel.nom, "content": "ok"})
    return messages


def test_les_vingt_demandes_ont_des_expressions_regulieres_valides():
    assert list(PAR_ID) == list(range(1, 21))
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
    ],
)
def test_la_reponse_est_notee_sur_le_texte(numero, reponse, reussie):
    note = noter(PAR_ID[numero], reponse, conversation(), "")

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
