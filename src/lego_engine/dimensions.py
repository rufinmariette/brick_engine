"""Dimensions en tenons (« 2 x 4 ») : les lire dans une requête, et les reconnaître dans un nom du catalogue."""

import re

NOMBRE = r"\d+(?: \d+/\d+|/\d+)?"  # 4, 2/3 ou 1 1/3
DIMENSIONS = re.compile(
    rf"(?<![\d/.]){NOMBRE}(?:\s*x\s*{NOMBRE})+(?![\d/])", re.IGNORECASE
)


def extraire_dimensions(texte: str) -> str | None:
    """Les premières dimensions du texte, écrites « 2x4 » ; None s'il n'y en a pas."""
    trouve = DIMENSIONS.search(texte)
    return re.sub(r"\s*x\s*", "x", trouve.group().lower()) if trouve else None


def motif_dimensions(dimensions: str) -> str:
    """L'expression régulière, lisible par Python et par Postgres, des noms qui ont ces dimensions.

    Les deux premières peuvent être inversées. Une dimension non demandée est acceptée :
    « 2x4 » reconnaît « 4 x 2 » et « 2 x 4 x 3 », mais pas « 12 x 4 » ni « 1 x 2 x 4 ».
    ValueError si `dimensions` n'est pas de la forme « 2x4 » ou « 2x4x3 ».
    """
    if not DIMENSIONS.fullmatch(dimensions.strip()):
        raise ValueError(
            f"dimensions illisibles : {dimensions!r}, format attendu : '2x4' ou '2x4x3'"
        )
    premiere, deuxieme, *suite = re.split(r"\s*x\s*", dimensions.strip().lower())
    ordres = [[premiere, deuxieme, *suite], [deuxieme, premiere, *suite]]
    choix = "|".join(" ?x ?".join(ordre) for ordre in ordres)
    # Ni la fin d'un nombre plus grand, ni la suite d'autres dimensions.
    debut = r"(?<![\d/.])(?<!\dx)(?<!\d x )"
    fin = r"(?!\d|/|\.\d| \d+/\d)"
    return f"{debut}({choix}){fin}"
