"""Les droits de la connexion de l'agent, sur la vraie base (scripts/compte_lecture.sql).

Usage : POSTGRES_LECTURE_PASSWORD=... .venv/bin/pytest -m integration tests/test_droits_postgres.py
"""

import psycopg
import pytest

from lego_engine.server import ouvrir_outils

pytestmark = pytest.mark.integration


@pytest.fixture
def conn():
    """Chaque requête est annulée à la fin : si le compte avait trop de droits, le test échouerait sans rien abîmer."""
    with ouvrir_outils() as outils:
        with outils.conn.transaction(force_rollback=True):
            yield outils.conn


@pytest.mark.parametrize("table", ["catalogue", "pieces_nomic_nomcat_base"])
def test_l_agent_lit_ses_deux_tables(conn, table):
    assert conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() == (1,)


@pytest.mark.parametrize(
    "requete",
    [
        "INSERT INTO catalogue SELECT * FROM catalogue WHERE false",
        "UPDATE catalogue SET nom = '' WHERE false",
        "DELETE FROM catalogue WHERE false",
        "DROP TABLE catalogue",
        "CREATE TABLE essai (x int)",
        "CREATE TEMPORARY TABLE essai (x int)",
        "SELECT 1 FROM pieces LIMIT 1",
    ],
)
def test_tout_le_reste_est_refuse(conn, requete):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute(requete)
