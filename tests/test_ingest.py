"""Tests de lego_engine.ingest. Les assertions sont à écrire ; les tests restent skip tant que ce n'est pas fait."""

from pathlib import Path

import duckdb
import pytest

from lego_engine.ingest import check_orphans, ingest, load_csv

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()


def test_load_csv_creates_table_with_expected_columns(con):
    """La table parts a exactement les colonnes de SCHEMAS, dans l'ordre du CSV."""
    pytest.skip("assertions à écrire")


def test_load_csv_types(con):
    """is_trans est booléen, part_num est du texte qui garde ses zéros de tête (003381)."""
    pytest.skip("assertions à écrire")


def test_ingest_returns_row_counts(tmp_path):
    """ingest(..., fetch=False) retourne le nombre de lignes de chaque table fixture."""
    pytest.skip("assertions à écrire")


def test_ingest_is_idempotent(tmp_path):
    """Deux exécutions d'ingest sur la même base donnent les mêmes comptes."""
    pytest.skip("assertions à écrire")


def test_ingest_fails_on_orphan_category(tmp_path):
    """Une pièce dont part_cat_id n'existe pas dans part_categories lève ValueError et ne laisse rien en base."""
    pytest.skip("assertions à écrire")


def test_load_csv_missing_file_raises(con, tmp_path):
    """load_csv sur un chemin inexistant lève FileNotFoundError."""
    pytest.skip("assertions à écrire")


def test_download_decompresses_gzip(tmp_path, monkeypatch):
    """download écrit <table>.csv décompressé à partir de la réponse HTTP (urlopen mocké)."""
    pytest.skip("assertions à écrire")
