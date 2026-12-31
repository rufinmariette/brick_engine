# Intégration continue

Workflow : `.github/workflows/ci.yml`. Il tourne à chaque push sur `main` et sur chaque pull request.
Le token du workflow est en lecture seule (`permissions: contents: read`) : la CI ne publie rien.

## Job `inspect`

Installe les dépendances depuis `uv.lock` (`uv sync --locked` : échoue si le lockfile n'est plus à jour), avec
les groupes `langgraph` et `tracing`, dont les tests de `scripts/agent_langgraph.py` et de `scripts/tracage.py` ont besoin et que l'image Docker
n'a pas. Puis :

| Étape | Vérifie |
|---|---|
| `uv run ruff check` | règles de lint choisies dans `pyproject.toml` (`E4`, `E7`, `E9`, `F`, `I`, `B`) |
| `uv run ruff format --check` | le formatage, sans rien réécrire |
| `uv run mypy` | les types de `src`, `scripts`, `experimentation` et `tests` |
| `uv run pytest` | les tests hors-ligne : ceux marqués `integration` sont exclus par `addopts` |
| `uv run python -m scripts.controler_regression` | l'agent n'a pas reculé, d'après les passages commités dans `evaluation/` |

## Job `docker`

Lancé seulement si `inspect` passe (`needs: inspect`).

- construit l'image `lego-engine:dev` ;
- vérifie que `uv` n'est pas dans l'image finale (il ne sert qu'à l'étape builder) ;
- vérifie que `lego_engine.api` s'importe dans l'image, donc que les dépendances de l'API y sont ;
- vérifie que l'image ne tourne pas en root.

## Ce que la CI ne vérifie pas

- que les passages de `evaluation/` viennent vraiment du modèle, ni le contenu de Postgres au moment de la mesure ;
- les tests `integration` et le benchmark : ils demandent Ollama et un modèle, ou la base Postgres, absents de la CI ;
- le corps des fonctions non annotées : mypy ne les vérifie pas sans `check_untyped_defs` ;
- les vulnérabilités de l'image (pas de scan) ;
- `compose.yaml` : aucun service (`db`, `mlflow`, `api`) n'est démarré ;
- l'accès au vrai catalogue : `data/` n'est ni dans le dépôt ni dans l'image ;
- la publication de l'image : rien n'est poussé vers un registre.

Ces points sont suivis dans `docs/BACKLOG.md`.

## Reproduire en local

```bash
uv sync --locked --group langgraph --group tracing
uv run ruff check && uv run ruff format --check && uv run mypy && uv run pytest && uv run python -m scripts.controler_regression
docker build -t lego-engine:dev .
```

## Versions à garder alignées

- `uv` : `version` de `setup-uv` dans le workflow et `uv==...` dans le `Dockerfile`.
- MLflow : image du service `mlflow` dans `compose.yaml` et `mlflow-tracing` dans `pyproject.toml`.
- Python : `.python-version` et l'image de base `python:3.11-slim-bookworm`.
