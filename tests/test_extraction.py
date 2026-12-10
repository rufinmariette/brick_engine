"""Tests de Specification et de generate_reply (le modèle ne passe jamais par Ollama ici)."""

import json

import pytest
from pydantic import ValidationError

from lego_engine.extraction import ReponseInvalideError, generate_reply
from lego_engine.llm import Reponse
from lego_engine.specification import Specification
from tests.fakes import FauxModele


def donnees(**surcharges):
    """Les données brutes d'une Specification valide, dont on remplace les champs utiles au test."""
    champs = {
        "objet": {"categorie": "tour", "nom": "tour de guet"},
        "longueur": None,
        "largeur": None,
        "hauteur": None,
        "couleurs": [],
        "pieces_cible": None,
        "pieces_min": None,
        "pieces_max": None,
        "creux": None,
        "particularites": [],
        "autres_particularites": [],
        "alertes": [],
    }
    return {**champs, **surcharges}


def spec(**surcharges):
    return Specification(**donnees(**surcharges))


def test_pieces_min_above_pieces_max_raises():
    """pieces_min supérieur à pieces_max lève une erreur : la valeur n'est pas corrigée en silence."""
    with pytest.raises(ValidationError, match="pieces_min"):
        spec(pieces_min=500, pieces_max=100)


@pytest.mark.parametrize("cible", [50, 600])
def test_pieces_cible_outside_min_max_raises(cible):
    """pieces_cible hors de [pieces_min, pieces_max] lève une erreur, des deux côtés (pas de clipping)."""
    with pytest.raises(ValidationError, match="pieces_cible"):
        spec(pieces_cible=cible, pieces_min=100, pieces_max=500)


def test_pieces_cible_between_min_and_max_is_kept_as_is():
    """Une cible dans l'intervalle, bornes comprises, est acceptée et gardée telle quelle."""
    assert spec(pieces_cible=100, pieces_min=100, pieces_max=500).pieces_cible == 100
    assert spec(pieces_cible=500, pieces_min=100, pieces_max=500).pieces_cible == 500


def test_missing_pieces_values_are_not_compared():
    """Une borne absente (None) n'est pas comparée : on ne contrôle que ce qui est présent."""
    assert spec(pieces_min=100).pieces_min == 100
    assert spec(pieces_cible=50, pieces_max=500).pieces_cible == 50
    assert spec(pieces_cible=900, pieces_min=100).pieces_cible == 900


# --- Forme du schéma : ce que le modèle de langage peut ou non renvoyer ---


def test_valid_json_output_is_parsed():
    """Une sortie JSON valide, telle que la renvoie Ollama (une chaîne), devient une Specification."""
    sortie = json.dumps(donnees(hauteur={"valeur": 30, "unite": "cm"}))
    resultat = Specification.model_validate_json(sortie)
    assert resultat.objet.categorie == "tour"
    assert resultat.hauteur.valeur == 30


def test_unknown_category_raises():
    """Une catégorie hors de la liste (ici 'château') est rejetée, pas acceptée en texte libre."""
    with pytest.raises(ValidationError, match="categorie"):
        spec(objet={"categorie": "château", "nom": "forteresse"})


@pytest.mark.parametrize("valeur", [-5, 0])
def test_non_positive_dimension_raises(valeur):
    """Une dimension négative ou nulle est rejetée."""
    with pytest.raises(ValidationError, match="valeur"):
        spec(longueur={"valeur": valeur, "unite": "cm"})


def test_extra_key_raises():
    """Une clé inventée par le modèle de langage est rejetée au lieu d'être ignorée."""
    with pytest.raises(ValidationError, match="couleur_du_ciel"):
        Specification(**donnees(couleur_du_ciel="bleu"))


def test_missing_field_raises():
    """Un champ absent est rejeté : un None doit être écrit explicitement, pas oublié."""
    brut = donnees()
    del brut["hauteur"]
    with pytest.raises(ValidationError, match="hauteur"):
        Specification(**brut)


# --- generate_reply : boucle de nouvelles tentatives, avec un faux modèle scripté ---


VALIDE = json.dumps(donnees())
INVALIDE = json.dumps(donnees(pieces_min=500, pieces_max=100))
# Le texte exact de notre validateur : il n'existe que dans l'erreur, pas dans les prompts qui décrivent le schéma.
ERREUR_INVALIDE = "pieces_min (500) doit être inférieur ou égal à pieces_max (100)"
# Une réponse coupée en plein milieu, comme quand le modèle atteint sa limite de tokens.
TRONQUEE = VALIDE[: len(VALIDE) // 2]


def test_valid_reply_makes_a_single_call_and_returns_the_specification():
    """Une réponse valide du premier coup : un seul appel, et la Specification est renvoyée."""
    modele = FauxModele(Reponse(VALIDE))
    resultat, essais = generate_reply("une tour", modele)
    assert len(modele.appels) == 1
    assert essais == 1
    assert resultat == Specification(**donnees())


def test_invalid_then_valid_retries_once_and_sends_the_error_back():
    """Invalide puis valide : deux appels, et le deuxième contient l'erreur de validation du premier."""
    modele = FauxModele(Reponse(INVALIDE), Reponse(VALIDE))
    resultat, essais = generate_reply("une tour", modele)
    assert len(modele.appels) == 2
    assert essais == 2
    assert resultat == Specification(**donnees())
    # On ne regarde que les messages ajoutés à la reprise : le prompt système, lui, peut citer pieces_min.
    ajoutes = modele.appels[1][len(modele.appels[0]) :]
    assert any(ERREUR_INVALIDE in m["content"] for m in ajoutes)


def test_retry_ends_with_a_user_message():
    """À la reprise, le dernier message envoyé est celui du rôle user qui demande la correction."""
    modele = FauxModele(Reponse(INVALIDE), Reponse(VALIDE))
    generate_reply("une tour", modele)
    assert modele.appels[1][-1]["role"] == "user"


def test_every_call_sends_the_schema_and_temperature_zero():
    """Chaque appel, reprises comprises, transmet le schéma et la température 0 au modèle."""
    modele = FauxModele(Reponse(INVALIDE), Reponse(VALIDE))
    generate_reply("une tour", modele)
    assert len(modele.arguments) == 2
    for arguments in modele.arguments:
        assert arguments["schema"] == Specification.model_json_schema()
        assert arguments["temperature"] == 0


def test_truncated_json_is_a_validation_error_and_triggers_a_retry():
    """Un JSON coupé en plein milieu est traité comme une erreur de validation : on réessaie."""
    modele = FauxModele(Reponse(TRONQUEE), Reponse(VALIDE))
    resultat, essais = generate_reply("une tour", modele)
    assert essais == 2
    assert resultat == Specification(**donnees())


def test_truncated_json_every_time_raises_reponse_invalide_caused_by_a_validation_error():
    """Toujours tronqué : ReponseInvalideError, dont la cause est une ValidationError (pas un décodage JSON)."""
    modele = FauxModele(Reponse(TRONQUEE), Reponse(TRONQUEE))
    with pytest.raises(ReponseInvalideError) as erreur:
        generate_reply("une tour", modele, max_attempts=2)
    assert len(modele.appels) == 2
    assert isinstance(erreur.value.__cause__, ValidationError)


def test_always_invalid_stops_after_max_attempts_and_raises():
    """Toujours invalide : exactement max_attempts appels, puis ReponseInvalideError qui garde la dernière cause."""
    modele = FauxModele(
        Reponse(INVALIDE), Reponse(INVALIDE), Reponse(INVALIDE), Reponse(INVALIDE)
    )
    with pytest.raises(ReponseInvalideError) as erreur:
        generate_reply("une tour", modele, max_attempts=3)
    assert len(modele.appels) == 3
    assert isinstance(erreur.value.__cause__, ValidationError)
    assert ERREUR_INVALIDE in str(erreur.value.__cause__)


def test_reponse_invalide_carries_the_last_raw_reply():
    """L'erreur garde le texte brut de la DERNIÈRE réponse du modèle, pour pouvoir l'analyser ensuite."""
    modele = FauxModele(Reponse(INVALIDE), Reponse(TRONQUEE))
    with pytest.raises(ReponseInvalideError) as erreur:
        generate_reply("une tour", modele, max_attempts=2)
    assert erreur.value.reponse_brute == TRONQUEE


def test_network_error_is_not_a_reponse_invalide():
    """Une ConnectionError n'est pas convertie en ReponseInvalideError : l'appelant doit pouvoir les distinguer."""
    modele = FauxModele(ConnectionError("ollama injoignable"))
    with pytest.raises(ConnectionError) as erreur:
        generate_reply("une tour", modele)
    assert not isinstance(erreur.value, ReponseInvalideError)


def test_network_error_is_not_retried_as_a_validation_error():
    """Une erreur réseau remonte telle quelle dès le premier appel : réessayer n'y changerait rien."""
    modele = FauxModele(ConnectionError("ollama injoignable"), Reponse(VALIDE))
    with pytest.raises(ConnectionError):
        generate_reply("une tour", modele)
    assert len(modele.appels) == 1
