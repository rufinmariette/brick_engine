# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Le but de ce projet est d'avoir un pipeline qui permet à un utilisateur de décrire un projet de construction LEGO custom par texte et/ou images, et qu'il soit traduit en liste de pièces LEGO nécessaires pour le construire.
Potentiellement avec création de plans d'impression 3D.
Cela passera par une partie LLM et une partie Python déterministe.
On va utiliser Docker et aucun cloud. Pas d'accès à mon compte gcloud connecté, il s'agit de mon compte pro, et je réalise ce projet à titre personnel.
Toute modification passe par des tests.
Mon but est également d'apprendre en réalisant ce projet: avant de modifier plus d’un fichier, propose un plan et attends mon accord ; explique chaque choix de conception en 3 lignes ; n’écris pas les tests à ma place sauf demande.

## Commandes

- Installation : `uv venv .venv && uv pip install -p .venv/bin/python -e '.[dev]'`
- Ingestion Rebrickable → `data/lego.duckdb` (télécharge depuis le CDN) : `.venv/bin/python -m lego_engine.ingest`
  - `--no-download` réutilise les CSV déjà présents dans `data/raw/`
- Tests (hors-ligne) : `.venv/bin/pytest -q`
- Un seul test : `.venv/bin/pytest tests/test_ingest.py::test_nom_du_test`
