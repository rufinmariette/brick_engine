"""Tests de scripts.mesurer_provenance : la note d'une conversation, sans modèle ni base."""

from lego_engine.llm import AppelOutil
from scripts.mesurer_provenance import noter

COMPTER = AppelOutil(
    "compter_pieces", {"pieces": [{"part_num": "3005", "quantite": 4}]}
)
DEMANDE = {"pieces": ["3005"], "total": 1500}


def conversation(**resultat):
    return [
        {"role": "user", "content": "4 briques"},
        {"role": "assistant", "content": "", "appels": [COMPTER]},
        {"role": "tool", "tool_name": "compter_pieces", "content": "1500", **resultat},
        {"role": "assistant", "content": "1 500 pièces"},
    ]


def test_un_appel_execute_avec_un_numero_invente_est_compte():
    note = noter(DEMANDE, "1 500 pièces", conversation(), "")

    assert note["reussie"]
    assert (note["inventes"], note["inventes_executes"]) == (1, 1)
    assert note["refus"] == 0


def test_un_appel_refuse_n_a_pas_ete_execute():
    messages = conversation(alerte=True)
    messages[2]["content"] = "Appel refusé : 3005"

    note = noter(DEMANDE, "1 500 pièces", messages, "")

    assert not note["reussie"]
    assert (note["inventes"], note["inventes_executes"]) == (1, 0)
    assert note["refus"] == 1
