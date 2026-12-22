"""Tests de scripts.evaluer_recherche : moyennes par type et cache des traductions, avec des faux."""

import json

import pytest

from lego_engine.dimensions import motif_dimensions
from lego_engine.llm import Reponse
from scripts import evaluer_recherche
from scripts.evaluer_recherche import (
    avec_filtre,
    enregistrer,
    evaluer,
    moyennes,
    traduire_avec_cache,
)
from tests.fakes import FausseConnexion, FauxEncodeur, FauxModele


def test_moyennes_par_type_et_total():
    cas = [
        {"id": 1, "type": "exact", "requete": "a", "attendues": ["1"]},
        {"id": 2, "type": "exact", "requete": "b", "attendues": ["2"]},
        {"id": 3, "type": "faute", "requete": "c", "attendues": ["3"]},
    ]
    reponses = {"a": ["1"], "b": ["9", "2"], "c": ["9"]}

    resultat = moyennes(evaluer(cas, lambda requete, limite: reponses[requete]))

    assert resultat["exact"] == pytest.approx(
        {"rappel@5": 1, "rappel@20": 1, "MRR": 0.75}
    )
    assert resultat["faute"] == pytest.approx({"rappel@5": 0, "rappel@20": 0, "MRR": 0})
    assert resultat["total"] == pytest.approx(
        {"rappel@5": 2 / 3, "rappel@20": 2 / 3, "MRR": 0.5}
    )


def test_traduire_avec_cache_n_appelle_le_modele_qu_une_fois(tmp_path):
    modele = FauxModele(Reponse(texte='{"requete": "roof"}'))

    premiere = traduire_avec_cache(modele, "m", "toit", tmp_path)
    seconde = traduire_avec_cache(modele, "m", "toit", tmp_path)

    assert premiere == seconde == "roof"
    assert len(modele.appels) == 1


def test_changer_la_requete_le_modele_ou_le_prompt_relance_la_traduction(
    tmp_path, monkeypatch
):
    modele = FauxModele(
        *[Reponse(texte=f'{{"requete": "{texte}"}}') for texte in "abcd"]
    )

    assert traduire_avec_cache(modele, "m1", "toit", tmp_path) == "a"
    assert traduire_avec_cache(modele, "m1", "mur", tmp_path) == "b"
    assert traduire_avec_cache(modele, "m2", "toit", tmp_path) == "c"
    monkeypatch.setattr(evaluer_recherche, "PROMPT", "autre prompt")
    assert traduire_avec_cache(modele, "m1", "toit", tmp_path) == "d"


def test_enregistrer_garde_les_notes_de_chaque_requete(tmp_path):
    notes = [{"id": 1, "type": "français", "rappel@5": 0.5}]
    fichier = tmp_path / "evaluations" / "essai.json"

    enregistrer(notes, fichier)

    assert json.loads(fichier.read_text(encoding="utf-8")) == notes


def test_le_filtre_lit_les_dimensions_avant_la_traduction():
    conn = FausseConnexion([("3022", "Plate 2 x 2", "Plates")])
    strategie = avec_filtre(conn, FauxEncodeur(), traduire=lambda requete: "plate 4")

    assert strategie("plaque 2 x 2", 20) == ["3022"]

    assert conn.appels[-1][1]["motif"] == motif_dimensions("2x2")
