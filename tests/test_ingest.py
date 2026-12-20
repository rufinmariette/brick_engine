"""Tests de lego_engine.ingest."""

import gzip
import io
from pathlib import Path

import duckdb
import pytest

from lego_engine.ingest import BASE_URL, SCHEMAS, download, ingest, load_csv

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()


def test_load_csv_creates_table_with_expected_columns(con):
    """La table parts a exactement les colonnes de SCHEMAS, dans l'ordre du CSV."""
    csv_path = FIXTURES / "parts.csv"
    load_csv(con, "parts", csv_path)
    columns = con.execute("PRAGMA table_info(parts)").fetchall()
    header = csv_path.read_text().splitlines()[0].split(",")
    assert [c[1] for c in columns] == list(SCHEMAS["parts"])  # les bonnes colonnes
    assert [c[1] for c in columns] == header  # dans l'ordre du CSV


def test_load_csv_types(con):
    """is_trans est booléen, part_num est du texte qui garde ses zéros de tête (003381)."""
    load_csv(con, "colors", FIXTURES / "colors.csv")
    load_csv(con, "parts", FIXTURES / "parts.csv")
    colors_types = {
        c[1]: c[2] for c in con.execute("PRAGMA table_info(colors)").fetchall()
    }
    parts_types = {
        c[1]: c[2] for c in con.execute("PRAGMA table_info(parts)").fetchall()
    }
    assert colors_types["is_trans"] == "BOOLEAN"
    assert parts_types["part_num"] == "VARCHAR"
    assert parts_types["part_cat_id"] == "INTEGER"
    assert con.execute(
        "SELECT part_num FROM parts WHERE part_cat_id = 58"
    ).fetchone() == ("003381",)


def test_ingest_returns_row_counts(tmp_path):
    """ingest(..., fetch=False) retourne le nombre de lignes de chaque table fixture."""
    counts = ingest(tmp_path / "lego.duckdb", FIXTURES, fetch=False)
    assert counts == {"part_categories": 3, "colors": 3, "parts": 3}


def test_ingest_is_idempotent(tmp_path):
    """Deux exécutions d'ingest sur la même base donnent les mêmes comptes."""
    db = tmp_path / "lego.duckdb"
    first = ingest(db, FIXTURES, fetch=False)
    second = ingest(db, FIXTURES, fetch=False)
    assert first == second


def test_ingest_fails_on_orphan_category(tmp_path):
    """Une pièce dont part_cat_id n'existe pas dans part_categories lève ValueError et ne laisse rien en base."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for table in ("part_categories", "colors"):
        (raw / f"{table}.csv").write_text((FIXTURES / f"{table}.csv").read_text())
    (raw / "parts.csv").write_text(
        "part_num,name,part_cat_id,part_material\n9,Orphan,999,Plastic\n"
    )
    db = tmp_path / "lego.duckdb"
    with pytest.raises(ValueError, match="part_cat_id inconnu"):
        ingest(db, raw, fetch=False)
    con = duckdb.connect(str(db), read_only=True)
    tables = con.execute("SELECT table_name FROM information_schema.tables").fetchall()
    con.close()
    assert tables == []


def test_ingest_download_failure_leaves_db_untouched(tmp_path, monkeypatch):
    """Si un téléchargement échoue, ingest lève l'erreur réseau et ne crée pas le fichier de base."""
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        if len(calls) == 2:
            raise OSError("réseau coupé")
        return io.BytesIO(
            gzip.compress(
                (FIXTURES / url.rsplit("/", 1)[1].removesuffix(".gz")).read_bytes()
            )
        )

    monkeypatch.setattr("lego_engine.ingest.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(OSError, match="réseau coupé"):
        ingest(tmp_path / "lego.duckdb", tmp_path / "raw", fetch=True)
    assert len(calls) == 2
    assert not (tmp_path / "lego.duckdb").exists()


def test_no_fetch_empty_folder_failure_leaves_db_untouched(tmp_path):
    """En mode no fetch, si le dossier raw est vide, ingest lève l'erreur FileNotFoundError et ne crée pas le fichier de base."""
    import re

    with pytest.raises(FileNotFoundError, match=re.escape("Fichier(s) absent(s)")):
        ingest(tmp_path / "lego.duckdb", tmp_path / "raw", fetch=False)
    assert not (tmp_path / "lego.duckdb").exists()


def test_load_csv_missing_file_raises(con, tmp_path):
    """load_csv sur un chemin inexistant lève FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_csv(con, "parts", tmp_path / "absent.csv")


def test_load_csv_rejects_header_mismatch(con, tmp_path):
    """Un en-tête dont les noms ou l'ordre diffèrent de SCHEMAS lève ValueError, même si les types sont compatibles."""
    csv_path = tmp_path / "parts.csv"
    # name et part_material inversés : deux VARCHAR, DuckDB les chargerait sans erreur
    csv_path.write_text(
        "part_num,part_material,part_cat_id,name\n3001,Plastic,3,Brick 2 x 4\n"
    )
    with pytest.raises(ValueError, match="en-tête"):
        load_csv(con, "parts", csv_path)
    tables = con.execute("SELECT table_name FROM information_schema.tables").fetchall()
    assert tables == []


def test_download_decompresses_gzip(tmp_path, monkeypatch):
    """download écrit <table>.csv décompressé à partir de la réponse HTTP (urlopen mocké)."""
    payload = (FIXTURES / "parts.csv").read_bytes()
    compressed = gzip.compress(payload)
    requested = []

    def fake_urlopen(url, timeout):
        requested.append(url)
        return io.BytesIO(compressed)

    monkeypatch.setattr("lego_engine.ingest.urllib.request.urlopen", fake_urlopen)
    path = download("parts", tmp_path)
    assert requested == [f"{BASE_URL}/parts.csv.gz"]
    assert path == tmp_path / "parts.csv"
    assert path.read_bytes() == payload


@pytest.mark.parametrize("cut", [8, 40])
def test_truncated_download_raises(tmp_path, monkeypatch, cut):
    """un flux gzip tronqué lève EOFError et ne laisse aucun fichier parts.csv"""
    payload = (FIXTURES / "parts.csv").read_bytes()
    compressed = gzip.compress(payload)

    def fake_urlopen(url, timeout):
        return io.BytesIO(compressed[:-cut])

    monkeypatch.setattr("lego_engine.ingest.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(EOFError, match="end-of-stream"):
        download("parts", tmp_path)
    assert not (tmp_path / "parts.csv").exists()
    assert not (tmp_path / "parts.csv.part").exists()
