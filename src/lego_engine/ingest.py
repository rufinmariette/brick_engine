"""Ingestion des CSV Rebrickable (parts, part_categories, colors) dans DuckDB."""

import argparse
import csv
import gzip
import shutil
import urllib.request
from pathlib import Path

import duckdb

BASE_URL = "https://cdn.rebrickable.com/media/downloads"
DEFAULT_DB = Path("data/lego.duckdb")
DEFAULT_RAW = Path("data/raw")

# Types explicites : part_num garde ses zéros de tête (ex. 003381), et is_trans vaut True/False.
SCHEMAS = {
    "part_categories": {"id": "INTEGER", "name": "VARCHAR"},
    "colors": {
        "id": "INTEGER",
        "name": "VARCHAR",
        "rgb": "VARCHAR",
        "is_trans": "BOOLEAN",
        "num_parts": "INTEGER",
        "num_sets": "INTEGER",
        "y1": "INTEGER",
        "y2": "INTEGER",
    },
    "parts": {
        "part_num": "VARCHAR",
        "name": "VARCHAR",
        "part_cat_id": "INTEGER",
        "part_material": "VARCHAR",
    },
}


def download(table: str, raw_dir: Path) -> Path:
    """Télécharge <table>.csv.gz et le décompresse en <raw_dir>/<table>.csv."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / f"{table}.csv"
    part_path = csv_path.with_name(csv_path.name + ".part")
    try:
        with urllib.request.urlopen(f"{BASE_URL}/{table}.csv.gz", timeout=60) as resp:
            with gzip.GzipFile(fileobj=resp) as src, part_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        part_path.replace(csv_path)
    finally:
        part_path.unlink(missing_ok=True)
    return csv_path


def load_csv(con: duckdb.DuckDBPyConnection, table: str, csv_path: Path) -> None:
    """Remplace la table <table> par le contenu de csv_path, avec les types de SCHEMAS."""
    # read_csv(columns=...) lit par position : sans ce contrôle, deux colonnes de même type inversées passent sans erreur.
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        header = next(csv.reader(f), [])
    expected = list(SCHEMAS[table])
    if header != expected:
        raise ValueError(
            f"en-tête inattendu pour {table} : {header} au lieu de {expected}"
        )
    columns = ", ".join(
        f"'{name}': '{sql_type}'" for name, sql_type in SCHEMAS[table].items()
    )
    con.execute(
        f"CREATE OR REPLACE TABLE {table} AS "
        f"SELECT * FROM read_csv(?, header=true, columns={{{columns}}})",
        [str(csv_path)],
    )


def _compter(con: duckdb.DuckDBPyConnection, requete: str) -> int:
    """Résultat d'un SELECT count(*) : la ligne existe toujours, mais le type de fetchone() ne le garantit pas."""
    ligne = con.execute(requete).fetchone()
    if ligne is None:
        raise RuntimeError(f"La requête n'a renvoyé aucune ligne : {requete}")
    return ligne[0]


def check_orphans(con: duckdb.DuckDBPyConnection) -> None:
    """Lève une erreur si une pièce pointe vers une catégorie absente."""
    orphans = _compter(
        con,
        "SELECT count(*) FROM parts p "
        "LEFT JOIN part_categories c ON p.part_cat_id = c.id "
        "WHERE p.part_cat_id IS NOT NULL AND c.id IS NULL",
    )
    if orphans:
        raise ValueError(
            f"{orphans} pièce(s) avec un part_cat_id inconnu dans part_categories"
        )


def _fetch_all(raw_dir: Path, fetch: bool) -> dict[str, Path]:
    """Phase 1, sans base : retourne le chemin du CSV de chaque table (téléchargé si fetch, sinon vérifié présent)."""
    if fetch:
        return {table: download(table, raw_dir) for table in SCHEMAS}
    paths = {table: raw_dir / f"{table}.csv" for table in SCHEMAS}
    missing = [path.name for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Fichier(s) absent(s) dans {raw_dir} : {', '.join(missing)}"
        )
    return paths


def _load_all(db_path: str | Path, csv_paths: dict[str, Path]) -> dict[str, int]:
    """Phase 2 : charge et vérifie les tables dans une transaction unique."""
    con = duckdb.connect(str(db_path))
    try:
        con.execute("BEGIN")
        for table, csv_path in csv_paths.items():
            load_csv(con, table, csv_path)
        check_orphans(con)
        counts = {t: _compter(con, f"SELECT count(*) FROM {t}") for t in SCHEMAS}
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    return counts


def ingest(db_path: str | Path, raw_dir: Path, fetch: bool = True) -> dict[str, int]:
    """Récupère d'abord les trois CSV, puis les charge en une transaction. Retourne le nombre de lignes par table."""
    return _load_all(db_path, _fetch_all(raw_dir, fetch))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Charge les CSV Rebrickable dans DuckDB."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="utilise les CSV déjà présents dans --raw",
    )
    args = parser.parse_args(argv)

    args.db.parent.mkdir(parents=True, exist_ok=True)
    counts = ingest(args.db, args.raw, fetch=not args.no_download)
    for table, n in counts.items():
        print(f"{table}: {n} lignes")


if __name__ == "__main__":
    main()
