"""Tests du cache de scripts.benchmark : le modèle est remplacé par un faux generate_reply."""

import json

import pytest
from pydantic import BaseModel

from lego_engine.extraction import ReponseInvalideError
from lego_engine.specification import Specification
from scripts import benchmark

CAS = {"description": "une tour"}


def une_specification():
    return Specification(
        objet={"categorie": "tour", "nom": "tour"},
        longueur=None,
        largeur=None,
        hauteur=None,
        couleurs=[],
        pieces_cible=None,
        pieces_min=None,
        pieces_max=None,
        creux=None,
        particularites=[],
        autres_particularites=[],
        alertes=[],
    )


@pytest.fixture
def banc(tmp_path, monkeypatch):
    """Un banc isolé : prompts et cache dans tmp_path, et un faux generate_reply qui compte ses appels."""
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "v1.txt").write_text("prompt de test", encoding="utf-8")
    monkeypatch.setattr(benchmark, "PROMPTS", prompts)
    monkeypatch.setattr(benchmark, "CACHE", tmp_path / "cache")

    appels = []

    def faux_generate_reply(description, modele, prompt_version, max_attempts):
        appels.append(description)
        return une_specification(), 1

    monkeypatch.setattr(benchmark, "generate_reply", faux_generate_reply)
    return appels


def test_cache_key_is_stable(banc):
    """La même demande donne la même clé : sinon le cache ne servirait jamais."""
    assert benchmark.cle_cache("m", "v1", "une tour", 3) == benchmark.cle_cache(
        "m", "v1", "une tour", 3
    )


def test_cache_key_changes_when_the_schema_changes(banc, monkeypatch):
    """Changer Specification (champ ajouté ou retiré) change la clé : un ancien résultat n'est plus relu."""
    avant = benchmark.cle_cache("m", "v1", "une tour", 3)

    class AutreSchema(BaseModel):
        un_champ: int

    monkeypatch.setattr(benchmark, "Specification", AutreSchema)
    assert benchmark.cle_cache("m", "v1", "une tour", 3) != avant


def test_cached_result_is_reused(banc):
    """Deuxième exécution identique : le résultat vient du cache, le modèle n'est pas rappelé."""
    premier = benchmark.executer("m", "v1", CAS)
    second = benchmark.executer("m", "v1", CAS)
    assert len(banc) == 1
    assert second == premier


def test_no_cache_calls_the_model_again_and_overwrites(banc):
    """Sans cache, le modèle est rappelé malgré un résultat enregistré, et le fichier est réécrit."""
    benchmark.executer("m", "v1", CAS)
    benchmark.executer("m", "v1", CAS, utiliser_cache=False)
    assert len(banc) == 2
    assert len(list(benchmark.CACHE.glob("*.json"))) == 1


def test_failed_reply_is_cached_with_its_raw_text(banc, monkeypatch):
    """Un échec enregistre spec=None et le texte brut de la dernière réponse du modèle."""

    def toujours_invalide(description, modele, prompt_version, max_attempts):
        raise ReponseInvalideError("échec", '{"alertes": ["perte de poids"]')

    monkeypatch.setattr(benchmark, "generate_reply", toujours_invalide)
    resultat = benchmark.executer("m", "v1", CAS)
    assert resultat["spec"] is None
    assert resultat["reponse_brute"] == '{"alertes": ["perte de poids"]'
    fichier = next(benchmark.CACHE.glob("*.json"))
    assert (
        json.loads(fichier.read_text(encoding="utf-8"))["reponse_brute"]
        == resultat["reponse_brute"]
    )
