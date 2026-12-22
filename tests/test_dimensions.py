"""Tests de lego_engine.dimensions : lecture dans une requête, reconnaissance dans un nom du catalogue."""

import re

import pytest

from lego_engine.dimensions import extraire_dimensions, motif_dimensions


@pytest.mark.parametrize(
    ("texte", "attendu"),
    [
        ("brique 2x4", "2x4"),
        ("Brick 2 x 4", "2x4"),
        ("Windscreen 2 X 4 x 2", "2x4x2"),
        ("Slope 1 x 1 x 2/3", "1x1x2/3"),
        ("Brick 2 x 2 x 1 1/2 with Curve", "2x2x1 1/2"),
        ("engrenage 24 dents", None),
        ("Technic Axle 4", None),
    ],
)
def test_extraire_dimensions(texte, attendu):
    assert extraire_dimensions(texte) == attendu


@pytest.mark.parametrize(
    ("dimensions", "nom", "reconnu"),
    [
        ("2x4", "Brick 2 x 4", True),
        ("2 x 4", "Brick 2x4", True),
        ("2x4", "Duplo Brick 4 x 2 Double Slope", True),
        ("2x4", "Brick 2 x 4 x 3", True),
        ("1x1", "Slope 1 x 1 x 2/3", True),
        ("2x4x3", "Brick 2 x 4 x 3", True),
        ("2x4x3", "Brick 2 x 4", False),
        ("2x4x3", "Brick 2 x 3 x 4", False),
        ("2x4", "Plate 12 x 4", False),
        ("2x4", "Plate 2 x 40", False),
        ("2x4", "Panel 1 x 2 x 4", False),
        ("2x4", "Arch 2 x 4 1/2", False),
        ("2x4", "Technic Bush", False),
    ],
)
def test_motif_dimensions(dimensions, nom, reconnu):
    trouve = re.search(motif_dimensions(dimensions), nom, re.IGNORECASE)
    assert bool(trouve) == reconnu


@pytest.mark.parametrize("dimensions", ["", "4", "grand", "2x4 rouge"])
def test_motif_dimensions_refuse_un_format_illisible(dimensions):
    with pytest.raises(ValueError, match="dimensions illisibles"):
        motif_dimensions(dimensions)
