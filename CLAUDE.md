# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Le but de ce projet est d'avoir un pipeline qui permet à un utilisateur de décrire un projet de construction LEGO custom par texte et/ou images, et qu'il soit traduit en liste de pièces LEGO nécessaires pour le construire.
Potentiellement avec création de plans d'impression 3D.
Cela passera par une partie LLM et une partie Python déterministe.
On va utiliser Docker et aucun cloud. Pas d'accès à mon compte gcloud connecté, il s'agit de mon compte pro, et je réalise ce projet à titre personnel.
Toute modification passe par des tests.
Mon but est également d'apprendre en réalisant ce projet: avant de modifier plus d’un fichier, propose un plan et attends mon accord ; explique chaque choix de conception en 3 lignes ; tu peux me laisser écrire des tests si c'est pertinent, mais laisse moi en priorité des TODO sur le code lui meme.

Nettoyage de fin de cours : commits libres (petits, sans mention d'IA), et aucun TODO à me laisser.

## Commandes

- Installation : `uv venv .venv && uv pip install -p .venv/bin/python -e . --group dev --group langgraph --group tracing`
- Ingestion Rebrickable → `data/lego.duckdb` (télécharge depuis le CDN) : `.venv/bin/python -m lego_engine.ingest`
  - `--no-download` réutilise les CSV déjà présents dans `data/raw/`
- Tests (hors-ligne) : `.venv/bin/pytest -q`
- Un seul test : `.venv/bin/pytest tests/test_ingest.py::test_nom_du_test`
- Serveur MCP (stdio) : `.venv/bin/python -m lego_engine.server`
  - prérequis : `docker compose up -d db`, Ollama avec `nomic-embed-text`, `POSTGRES_LECTURE_PASSWORD` dans l'environnement ; sans eux il ne démarre pas (Postgres) ou ses recherches échouent (Ollama)
  - la base DuckDB lue est `LEGO_DB` (défaut `data/lego.duckdb`, relatif au dossier de lancement)
  - déclaré pour Claude Code dans `.mcp.json`, où `${POSTGRES_LECTURE_PASSWORD}` est remplacé par la variable du shell qui lance `claude` (`.env` n'est pas lu) : `set -a; source .env; set +a; claude`, depuis la racine du dépôt
  - un serveur du même nom déclaré en portée `local` passe avant celui de `.mcp.json`
  - jamais de `print` dans le serveur : stdout sert au protocole, les logs vont sur stderr
  - Claude Code ne charge un serveur MCP qu'au démarrage de la session
