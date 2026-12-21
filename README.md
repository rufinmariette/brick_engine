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
.venv/bin/pytest -m integration      # seulement les tests qui appellent le vrai Ollama (llama3.2:3b)
.venv/bin/pytest tests/test_cases.py # un fichier
.venv/bin/ruff check .               # style
.venv/bin/mypy                       # types (dossiers dans pyproject.toml)
```

## Benchmark

Mesure un prompt sur les cas de `tests/fixtures/cases.jsonl`. Il demande Ollama et le modèle `llama3.2:3b`
(`ollama pull llama3.2:3b`). À lancer depuis la racine du dépôt :

```bash
.venv/bin/python -m scripts.benchmark                      # prompt v4 (défaut)
.venv/bin/python -m scripts.benchmark --versions v3 v4     # comparer des prompts (src/lego_engine/prompts/)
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

## Agent

`lego_engine.agent.run_agent(question, modele, outils)` pose une question au modèle et lui laisse appeler des outils
du catalogue : il boucle jusqu'à une réponse sans demande d'outil, ou jusqu'à `max_etapes` appels au modèle
(5 par défaut), puis lève `EtapesEpuiseesError`. Il renvoie le couple `(réponse, conversation)`.

- `modele` est un `ModeleChat` (`lego_engine.llm`), par exemple `OllamaChat("llama3.2:3b")` (`lego_engine.ollama_chat`).
- `outils` est un dictionnaire `nom -> fonction`. Les fonctions de `lego_engine.server` (`search_parts`, `get_part`)
  conviennent : `ollama` en tire le schéma de l'outil, avec la description (le texte avant `Args:`) et les arguments
  (la section `Args:`). La section `Returns:` n'est pas transmise au modèle.
- Un outil inconnu ou qui lève une exception n'arrête pas l'agent : le modèle reçoit un message d'erreur textuel.
- Un résultat de type dict ou liste est envoyé en JSON, les autres avec `str()`.

Pour l'essayer (Ollama, et la base `data/lego.duckdb` ingérée ; à lancer depuis la racine du dépôt) :

```bash
.venv/bin/python -m scripts.try_agent "Donne-moi l'id d'une pièce carrée" "Explique-moi ce qu'est LEGO"
.venv/bin/python -m scripts.try_agent --modele llama3.2:3b --max-etapes 3 "Détails de la pièce 3001"
```

Pour chaque question, le script affiche une ligne par message (rôle, outil, contenu tronqué à 200 caractères),
puis la réponse. Les points différés sont dans `docs/BACKLOG.md`.

## Données et serveur MCP

Ingestion du catalogue Rebrickable dans `data/lego.duckdb` : `.venv/bin/python -m lego_engine.ingest`.
Serveur MCP en lecture seule sur ce catalogue : voir `CLAUDE.md`.

## Recherche de pièces

Les pièces sont indexées dans Postgres/pgvector (service `db` de Compose, port 5432 publié). Chaque index est une
table `pieces_<modèle>_<texte>_<corpus>` ; la colonne `nom` contient le texte encodé. `pieces` est l'index d'origine.

| Table | Modèle | Texte encodé | Corpus |
|---|---|---|---|
| `pieces` | nomic-embed-text | nom | tout le catalogue |
| `pieces_nomic_nom_base` | nomic-embed-text | nom | sans les variantes imprimées ou à motif dont la base existe |
| `pieces_nomic_nomcat_base` | nomic-embed-text | nom (catégorie) | idem |

Prérequis : `data/lego.duckdb` ingérée, `docker compose up -d`, Ollama avec `nomic-embed-text` (et `llama3.2:3b`
pour `--traduire`), `POSTGRES_PASSWORD` dans l'environnement. À lancer depuis la racine du dépôt :

```bash
# Indexer (encode chaque texte : long) ; la table est créée si elle n'existe pas, jamais écrasée
.venv/bin/python -m scripts.indexer --table pieces_nomic_nomcat_base --sans-variantes --avec-categorie

# Créer pieces_nomic_nom_base par copie des vecteurs de pieces, sans réencoder (échoue si la table existe)
.venv/bin/python -m scripts.deriver_table

# Mesurer une stratégie sur tests/fixtures/requetes_recherche.jsonl (rappel@5, rappel@20, MRR, par type)
.venv/bin/python -m scripts.evaluer_recherche --strategie vecteurs --table pieces_nomic_nom_base
.venv/bin/python -m scripts.evaluer_recherche --strategie trigrammes --table pieces_nomic_nom_base --traduire
```

- `indexer` : `--table` (défaut `pieces`), `--sans-variantes`, `--avec-categorie`.
- `evaluer_recherche` : `--strategie trigrammes|vecteurs` (obligatoire), `--table` (défaut `pieces`), `--traduire`
  (traduit chaque requête en anglais avec `llama3.2:3b` avant la recherche, et affiche la traduction).
  La recherche vectorielle y est exacte (index HNSW désactivé) : elle ne mesure que le corpus et le modèle.

## Docker

L'image contient les dépendances de prod et `src/` ; `scripts/`, `tests/` et `data/` n'y sont pas.

```bash
docker build -t lego-engine:dev .

# data/ monté en lecture seule (la base doit être ingérée sur l'hôte)
docker run --rm -v "$PWD/data:/app/data:ro" lego-engine:dev \
  python -c "from lego_engine.server import get_part; print(get_part('3001'))"

# Serveur MCP en stdio : -i garde l'entrée standard ouverte
docker run --rm -i -v "$PWD/data:/app/data:ro" lego-engine:dev python -m lego_engine.server
```

Compose lance `db` (Postgres + pgvector) et `app`. Le mot de passe de la base est lu dans `.env` :
`cp .env.example .env`, puis renseigner `POSTGRES_PASSWORD`.

```bash
docker compose up -d     # démarre (construit l'image si besoin)
docker compose down      # arrête et supprime les conteneurs ; le volume pgdata est gardé
docker compose down -v   # supprime aussi le volume pgdata : la base est perdue
```

**Prérequis Ollama.** Ollama tourne sur l'hôte ; le conteneur `app` le joint via `host.docker.internal`.
Par défaut Ollama n'écoute que sur `127.0.0.1`, injoignable depuis un conteneur. Pour qu'il écoute partout :

```bash
sudo systemctl edit ollama
# ajouter :
#   [Service]
#   Environment="OLLAMA_HOST=0.0.0.0"
sudo systemctl restart ollama
```

Ollama est alors joignable depuis tout le réseau, sans authentification. Pour revenir à la configuration d'origine :

```bash
sudo systemctl revert ollama
sudo systemctl restart ollama
```

## CI

GitHub Actions (`.github/workflows/ci.yml`), à chaque push sur `main` et sur chaque pull request :

- **vérifie** : le lockfile à jour, `ruff check`, `ruff format --check`, `mypy`, les tests hors-ligne, puis la
  construction de l'image Docker (sans `uv` dedans, avec `lego_engine` importable) ;
- **ne vérifie pas** : les tests `integration` et le benchmark (pas d'Ollama en CI), le corps des fonctions non
  annotées, les vulnérabilités de l'image, `compose.yaml` et la base Postgres, le vrai catalogue `data/`.

Détail des étapes et reproduction en local : [docs/ci.md](docs/ci.md).
