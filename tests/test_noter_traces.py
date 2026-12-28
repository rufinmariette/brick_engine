"""Tests de scripts.noter_traces, hors ligne : ce qui serait envoyé à MLflow, sans serveur."""

import json
import sys

import pytest

from scripts import noter_traces

FICHES = [
    {
        "demande": "q1",
        "passage": "p",
        "correcte": False,
        "raison": "calcul de tête",
        "origine": "aveugle",
    },
    {
        "demande": "q2",
        "passage": "p",
        "correcte": True,
        "raison": "attendu",
        "origine": "pré-annotée",
    },
]


@pytest.fixture
def envoyees(monkeypatch):
    """Les notes passées à noter_trace, avec un MLflow qui répond toujours."""
    notes: list = []
    monkeypatch.setattr(noter_traces, "connecter", lambda: True)
    monkeypatch.setattr(noter_traces, "noter_trace", lambda **note: notes.append(note))
    return notes


def lancer(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["noter_traces", *arguments])
    noter_traces.main()


def test_les_verdicts_du_juge_ne_sont_pas_les_notes_humaines(
    envoyees, monkeypatch, tmp_path
):
    ligne = {**FICHES[0], "juge": {"correcte": True, "justification": "Conforme."}}
    (tmp_path / "essai.json").write_text(json.dumps([ligne]), encoding="utf-8")
    monkeypatch.setattr(noter_traces, "SORTIE", tmp_path)

    lancer(monkeypatch, "--juge", "essai", "--source", "modele, avec attendu")

    [note] = envoyees
    assert (note["evaluation"], note["question"], note["nom"]) == ("p", "q1", "juge")
    assert (note["correcte"], note["raison"]) == (True, "Conforme.")
    assert note["source"].source_type == "LLM_JUDGE"
    assert note["source"].source_id == "modele, avec attendu"


def test_une_note_pre_annotee_ne_passe_pas_pour_humaine(envoyees, monkeypatch):
    monkeypatch.setattr(noter_traces, "lire", lambda: FICHES)

    lancer(monkeypatch, "--humain")

    [note] = envoyees
    assert (note["question"], note["nom"], note["correcte"]) == ("q1", "humain", False)
    assert note["source"].source_type == "HUMAN"


def test_rien_n_est_envoye_si_mlflow_est_injoignable(envoyees, monkeypatch):
    monkeypatch.setattr(noter_traces, "lire", lambda: FICHES)
    monkeypatch.setattr(noter_traces, "connecter", lambda: False)

    with pytest.raises(SystemExit):
        lancer(monkeypatch, "--humain")

    assert envoyees == []


def test_un_juge_sans_source_est_refuse(envoyees, monkeypatch):
    with pytest.raises(SystemExit):
        lancer(monkeypatch, "--juge", "essai")

    assert envoyees == []
