"""Tests de lego_engine.traduction, avec un faux modèle."""

from lego_engine.llm import Reponse
from lego_engine.traduction import traduire_requete
from tests.fakes import FauxModele


def test_traduire_requete_renvoie_le_champ_requete_de_la_reponse():
    modele = FauxModele(Reponse(texte='{"requete": "flat brick 2x4"}'))

    traduction = traduire_requete(modele, "brique plate 2x4")

    assert traduction == "flat brick 2x4"


def test_traduire_requete_envoie_la_requete_sans_hasard_et_avec_un_schema():
    modele = FauxModele(Reponse(texte='{"requete": "flat brick 2x4"}'))

    traduire_requete(modele, "brique plate 2x4")

    assert "brique plate 2x4" in modele.appels[0][-1]["content"]
    assert modele.arguments[0]["temperature"] == 0
    assert modele.arguments[0]["schema"]["required"] == ["requete"]
