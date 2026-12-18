"""Adaptateur Ollama pour l'encodeur : le seul module qui importe ollama pour les embeddings."""

import numpy as np
import ollama


class OllamaEncodeur:
    """Un modèle d'embedding servi par Ollama, derrière l'interface Encodeur."""

    def __init__(
        self, modele: str, prefixe_document: str, prefixe_requete: str, dimension: int
    ) -> None:
        self.modele = modele
        self.prefixe_document = prefixe_document
        self.prefixe_requete = prefixe_requete
        self.dimension = dimension

    def encoder_documents(self, textes: list[str]) -> np.ndarray:
        r = ollama.embed(
            model=self.modele, input=[self.prefixe_document + text for text in textes]
        )
        return np.array(r.embeddings)

    def encoder_requete(self, texte: str) -> np.ndarray:
        r = ollama.embed(model=self.modele, input=self.prefixe_requete + texte)
        return np.array(r.embeddings[0])
