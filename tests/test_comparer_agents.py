"""Tests de scripts.comparer_agents : le test apparié."""

import pytest

from scripts.comparer_agents import p_mcnemar


@pytest.mark.parametrize(
    ("gagnees", "perdues", "p"), [(0, 0, 1), (3, 0, 0.25), (1, 1, 1), (0, 6, 0.03125)]
)
def test_p_mcnemar_ne_depend_que_des_demandes_qui_changent(gagnees, perdues, p):
    assert p_mcnemar(gagnees, perdues) == pytest.approx(p)
