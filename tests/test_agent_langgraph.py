"""Rejoue tous les tests de run_agent sur la version LangGraph : les deux boucles ont le même contrat."""

import pytest

from scripts.agent_langgraph import run_agent_langgraph
from tests.test_agent import *  # noqa: F403


@pytest.fixture(autouse=True)
def boucle_langgraph(monkeypatch):
    """Les tests importés appellent run_agent par son nom dans tests.test_agent : c'est là qu'on le remplace."""
    monkeypatch.setattr("tests.test_agent.run_agent", run_agent_langgraph)
