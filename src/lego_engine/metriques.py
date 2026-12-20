"""Métriques de recherche, calculées pour une seule requête."""


def rappel_a_k(resultats: list[str], attendues: list[str], k: int) -> float:
    """Part des pièces attendues présentes dans les k premiers résultats."""
    trouvees = [piece for piece in attendues if piece in resultats[:k]]
    return len(trouvees) / len(attendues)


def rang_reciproque(resultats: list[str], attendues: list[str]) -> float:
    """1 / rang de la première pièce attendue (le premier rang vaut 1), ou 0 si aucune n'est trouvée."""
    for rang, piece in enumerate(resultats, start=1):
        if piece in attendues:
            return 1 / rang
    return 0
