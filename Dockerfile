# Étape 1 : installe les dépendances de prod dans /app/.venv, à partir du lockfile.
FROM python:3.11-slim-bookworm AS builder

# Même version que dans .github/workflows/ci.yml : les deux changent ensemble.
RUN pip install --no-cache-dir uv==0.12.0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Étape 2 : image finale, sans uv ni cache de build.
FROM python:3.11-slim-bookworm
WORKDIR /app
COPY --from=builder /app/.venv/ /app/.venv
COPY src src

# Le projet n'est pas installé dans le venv : il est importé depuis src.
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src"

# Utilisateur non-root ; uid 1000 pour lire les volumes montés depuis l'hôte.
RUN adduser myuser --disabled-password --gecos "" --uid 1000
USER myuser

# POSTGRES_PASSWORD est fourni au démarrage (compose.yaml), jamais dans l'image.
CMD ["python", "-m", "lego_engine.api"]
