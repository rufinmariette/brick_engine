import pytest

from scripts import evaluer_agent
from scripts.controler_regression import controler

REGLAGES = {"version": "a", "empreinte_code": "abc", "ollama": "1.0"}
AUCUNE = {"empreinte_code": "", "demandes": {}}


def passage(*reussites, duree=2.0):
    """Une ligne par demande, numérotées à partir de 1."""
    return [
        {"id": i, "raisons": [] if reussie else ["échec"], "duree": duree}
        for i, reussie in enumerate(reussites, start=1)
    ]


def lancer(reference, mesure, acceptation=AUCUNE, empreinte="abc", **reglages):
    return controler(
        reference, mesure, REGLAGES, REGLAGES | reglages, acceptation, empreinte
    )


def test_un_gain_sans_perte_passe():
    assert lancer(passage(True, False), passage(True, True)) == ([], [])


def test_une_demande_perdue_bloque_malgre_des_gains():
    blocages, _ = lancer(passage(True, False, False), passage(False, True, True))
    assert blocages == ["demandes perdues : [1]"]


@pytest.mark.parametrize(
    ("acceptation", "bloque"),
    [
        ({"empreinte_code": "abc", "demandes": {"1": "cas rare"}}, False),
        ({"empreinte_code": "abc", "demandes": {"1": ""}}, True),
        ({"empreinte_code": "abc", "demandes": {"2": "cas rare"}}, True),
        ({"empreinte_code": "ancienne", "demandes": {"1": "cas rare"}}, True),
    ],
)
def test_un_recul_accepte_vaut_pour_cette_demande_et_cette_empreinte(
    acceptation, bloque
):
    blocages, _ = lancer(passage(True, True), passage(False, True), acceptation)
    assert bool(blocages) == bloque


def test_une_mesure_perimee_bloque():
    blocages, _ = lancer(passage(True), passage(True), empreinte="nouvelle")
    assert "périmée" in blocages[0]


def test_des_reglages_differents_bloquent_sauf_la_version():
    assert lancer(passage(True), passage(True), version="b") == ([], [])
    blocages, _ = lancer(passage(True), passage(True), ollama="2.0")
    assert "ollama" in blocages[0]


def test_une_mesure_incomplete_bloque():
    blocages, _ = lancer(passage(True, False), passage(True))
    assert "mêmes demandes" in blocages[0]


@pytest.mark.parametrize("duree", [1.0, 4.0])
def test_un_temps_tres_different_avertit_sans_bloquer(duree):
    blocages, avertissements = lancer(passage(True), passage(True, duree=duree))
    assert not blocages
    assert "temps médian" in avertissements[0]


def test_l_empreinte_change_avec_un_fichier_evalue(tmp_path, monkeypatch):
    fichier = tmp_path / "outils.py"
    fichier.write_text("avant")
    monkeypatch.setattr(evaluer_agent, "FICHIERS_EVALUES", [fichier])
    avant = evaluer_agent.empreinte_code()
    fichier.write_text("après")
    assert evaluer_agent.empreinte_code() != avant
