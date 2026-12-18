"""Tests de l'encodeur : sans Ollama ni Postgres."""

import numpy as np
import ollama
import pytest

from lego_engine.ollama_encodeur import OllamaEncodeur
from tests.fakes import FauxEncodeur


def test_fake_encoder_gives_same_output_twice():
    input = "test query"
    fake_encoder_1 = FauxEncodeur()
    fake_encoder_2 = FauxEncodeur()
    output_1 = fake_encoder_1.encoder_requete(input)
    output_2 = fake_encoder_2.encoder_requete(input)
    assert np.array_equal(output_1, output_2)


def test_fake_encoder_output_shape():
    query = "test query"
    textes = ["texte 1", "texte 2"]
    fake_encoder = FauxEncodeur()
    embedded_query = fake_encoder.encoder_requete(query)
    embedded_textes = fake_encoder.encoder_documents(textes)
    assert embedded_query.shape == (768,)
    assert embedded_textes.shape == (2, 768)


def test_fake_encoder_gives_different_vectors_for_different_texts():
    """Sans cela, un faux qui renvoie toujours le même vecteur passerait tous les tests de forme."""
    fake_encoder = FauxEncodeur()
    assert not np.array_equal(
        fake_encoder.encoder_requete("brique"), fake_encoder.encoder_requete("plaque")
    )


def test_fake_encoder_documents_match_single_encodings():
    """Une ligne du lot est le vecteur du texte seul : l'ordre du lot est conservé."""
    fake_encoder = FauxEncodeur()
    lot = fake_encoder.encoder_documents(["a", "b"])
    assert np.array_equal(lot[0], fake_encoder.encoder_requete("a"))
    assert np.array_equal(lot[1], fake_encoder.encoder_requete("b"))


# --- OllamaEncodeur, sans réseau : ollama.embed est remplacé par un enregistreur ---


@pytest.fixture
def appels_embed(monkeypatch):
    """Remplace ollama.embed : garde chaque appel, renvoie une vraie EmbedResponse (un vecteur par texte reçu)."""
    appels = []

    def faux_embed(model, input):
        appels.append({"model": model, "input": input})
        textes = [input] if isinstance(input, str) else input
        return ollama.EmbedResponse.model_validate(
            {"model": model, "embeddings": [[0.1, 0.2, 0.3] for _ in textes]}
        )

    monkeypatch.setattr(ollama, "embed", faux_embed)
    return appels


def test_documents_are_sent_with_document_prefix(appels_embed):
    encodeur = OllamaEncodeur(
        "m", prefixe_document="doc: ", prefixe_requete="req: ", dimension=768
    )
    resultat = encodeur.encoder_documents(["a", "b"])
    assert appels_embed == [{"model": "m", "input": ["doc: a", "doc: b"]}]
    assert resultat.shape == (2, 3)


def test_query_is_sent_with_query_prefix(appels_embed):
    encodeur = OllamaEncodeur(
        "m", prefixe_document="doc: ", prefixe_requete="req: ", dimension=768
    )
    resultat = encodeur.encoder_requete("a")
    assert appels_embed == [{"model": "m", "input": "req: a"}]
    assert resultat.shape == (3,)


@pytest.mark.integration
def test_real_ollama_returns_768_dimensions():
    """nomic-embed-text produit des vecteurs de 768 dimensions : la taille de la colonne vector(768)."""
    encodeur = OllamaEncodeur(
        "nomic-embed-text",
        prefixe_document="search_document: ",
        prefixe_requete="search_query: ",
        dimension=768,
    )
    assert encodeur.encoder_documents(["plate 2 x 4"]).shape == (1, 768)
    assert encodeur.encoder_requete("brique plate").shape == (768,)
