# Backlog

Points différés, pas encore traités. Chacun dit ce qu'on a constaté et la piste envisagée.

## Données et qualité des spécifications

- **Normalisation des couleurs vers le catalogue.** Le modèle écrit des noms libres (« gris foncé »), alors que
  `valider_couleurs` n'accepte que le nom exact du catalogue (« Dark Bluish Gray »). Piste : le modèle propose un nom
  libre, Python le rapproche du catalogue (table de correspondance ou recherche approchée) au lieu de l'imposer
  dans le schéma, ce qui pèserait près de 200 noms dans le prompt.
- **Alertes sur informations manquantes.** La règle du prompt ne suffit pas pour `llama3.2:3b` : il n'alerte pas
  quand une information utile manque. Piste : reformuler la règle, ajouter des exemples, ou détecter le manque
  côté Python.
- **Remplacer `valeurs_inferees` par une origine par champ.** Le champ unique a été retiré de `Specification`.
  Piste : indiquer pour chaque champ s'il est dit, déduit ou absent.

## Agent

- **Embellissement des réponses après un appel d'outil.** Le modèle reformule ou enjolive le résultat de l'outil.
  Piste : consigne dans le prompt système pour s'en tenir aux données renvoyées.
- **Appel d'outil inutile malgré la docstring.** Avec `llama3.2:3b`, une question générale (« Explique-moi ce
  qu'est LEGO ») peut encore déclencher `search_parts`. Piste : précisions dans la description de l'outil (seul
  le texte avant `Args:` est transmis), ou consigne dans le prompt système.

## Évaluation

- **Résultats holdout de v4.** Les cas 6 et 8 de `cases.jsonl` ne tournent qu'avec `--holdout`
  (`.venv/bin/python -m scripts.benchmark --holdout`) : à lancer une fois le prompt figé.
- **Comparaison d'un second modèle.** Le banc accepte `--modele` : lancer v4 avec un autre modèle local et
  comparer fiabilité (`niveau1`) et précision par champ.
- **Étendre `cases.jsonl` à 30 cas (module 1).** Quelques cas seulement : un écart d'un cas change fortement les
  moyennes. Piste : ajouter des cas variés (couleurs, tailles, demandes incomplètes), en gardant une part en holdout.

## Déploiement

- **Adresse du serveur Ollama paramétrable (cours B, Docker).** `OllamaChat` appelle `ollama.chat`, dont le client est
  créé à l'import et configuré par `OLLAMA_HOST`. Dans un conteneur, l'adresse doit être un paramètre.
  Piste : injecter un `ollama.Client(host=...)` dans `OllamaChat`.
- **Dépendances de prod et d'expérimentation mélangées.** `pandas` (`scripts/benchmark.py`) et `tiktoken`
  (`experimentation/tokenizer.py`) sont dans `dependencies`, donc dans l'image, alors que ni `scripts/` ni
  `experimentation/` n'y sont copiés. Piste : les déplacer dans des groupes distincts (`bench`, `experimentation`).
- **Vulnérabilités de l'image de base.** Docker Scout signale des vulnérabilités « high » dans
  `python:3.11-slim-bookworm`. Piste : `docker scout cves lego-engine:dev`, puis une base plus récente ou plus réduite.
- **Ollama exposé sur 0.0.0.0.** Le prérequis du README le rend joignable depuis tout le réseau.
  Piste : `OLLAMA_HOST` sur l'adresse du pont Docker (`docker0`, souvent `172.17.0.1`), seule utile aux conteneurs.
- **Pas de healthcheck sur `db`.** `app` peut démarrer avant que Postgres accepte les connexions.
  Piste : `healthcheck` avec `pg_isready` sur `db`, et `depends_on: db: condition: service_healthy` sur `app`.
- **Publier l'image sur ghcr.io (CD, module 6).** La CI construit l'image mais ne la pousse nulle part.
  Piste : job de publication sur `main`, avec `packages: write` limité à ce job (le reste du workflow garde
  `contents: read`).

## Outillage

- **mypy ne vérifie pas le corps des fonctions non annotées.** mypy le signale par une note (« By default the bodies
  of untyped functions are not checked », `tests/test_benchmark.py:63`) : ce n'est pas un échec, mais un trou dans
  le contrôle. Piste : `check_untyped_defs = true` dans `[tool.mypy]`, puis corriger ce qu'il remonte.
- **Identité git par dossier.** L'email git global est professionnel ; ce projet est personnel.
  Piste : `includeIf "gitdir:~/perso/"` dans `~/.gitconfig`, vers un fichier qui définit l'identité personnelle.
