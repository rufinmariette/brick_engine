"""Ce que l'application attend d'un encodeur de texte. N'importe aucun fournisseur : ce sont eux qui s'y adaptent."""

from typing import Protocol

import numpy as np


class Encodeur(Protocol):
    """Transforme du texte en vecteurs. Une requête et un document ne s'encodent pas pareil (préfixes).

    Les erreurs réseau remontent telles quelles.
    """

    dimension: int

    def encoder_documents(self, textes: list[str]) -> np.ndarray:
        """Un lot de documents. Renvoie un tableau de forme (len(textes), dimension)."""
        ...

    def encoder_requete(self, texte: str) -> np.ndarray:
        """Une requête. Renvoie un tableau de forme (dimension,)."""
        ...
