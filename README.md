# lego-engine

Décrire une construction LEGO custom en langage naturel, et obtenir la liste des pièces nécessaires.
Une partie LLM (local, via Ollama) produit une spécification structurée ; une partie Python déterministe la vérifie.
Tout tourne en local, sans cloud.

## Installation

```bash
uv venv .venv && uv pip install -p .venv/bin/python -e '.[dev]'
```

## Tests

```bash
.venv/bin/pytest -q                  # tout, hors-ligne : aucun appel à Ollama
.venv/bin/pytest tests/test_cases.py # un fichier
.venv/bin/ruff check .               # style
.venv/bin/mypy src scripts experimentation tests
```

## Benchmark

Mesure un prompt sur les cas de `tests/fixtures/cases.jsonl`. Il demande Ollama et le modèle `llama3.2:3b`
(`ollama pull llama3.2:3b`). À lancer depuis la racine du dépôt :

```bash
.venv/bin/python -m scripts.benchmark                      # prompt v4 (défaut)
.venv/bin/python -m scripts.benchmark --versions v3 v4     # comparer des prompts (experimentation/prompts/)
.venv/bin/python -m scripts.benchmark --holdout            # inclure les cas réservés
.venv/bin/python -m scripts.benchmark --no-cache           # ignorer le cache et le réécrire
```

Les résultats sont gardés dans `.cache/bench/`. La clé dépend du modèle, du texte du prompt, de la demande et du
schéma de `Specification` ; elle ne couvre pas les règles du validateur : après les avoir modifiées, ajouter `--no-cache`.

Le banc affiche quatre tableaux :

1. **Synthèse par version** : réponses valides (`niveau1`), note pondérée (`niveau2`), réponses exactes (`niveau3`).
2. **Note moyenne par champ**, sur les réponses valides seulement.
3. **Obtenu / attendu par cas** pour les couleurs, particularités et alertes.
4. **Réponses en échec**, avec le message de validation et la réponse brute du modèle.

## Données et serveur MCP

Ingestion du catalogue Rebrickable dans `data/lego.duckdb` : `.venv/bin/python -m lego_engine.ingest`.
Serveur MCP en lecture seule sur ce catalogue : voir `CLAUDE.md`.
