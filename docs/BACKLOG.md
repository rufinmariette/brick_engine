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

## Indexation et embeddings

- **Deux copies du catalogue (DuckDB et Postgres) : décider s'il faut tout mettre dans Postgres.** Les noms des pièces
  sont dans les deux bases, et rien ne les resynchronise après une nouvelle ingestion.
- **Reprise de l'indexation sans réencoder.** `indexer` encode chaque lot avant que `ON CONFLICT DO NOTHING` ignore
  les pièces déjà présentes : relancer le script réencode tout pour rien.
  Piste : lire les `part_num` déjà en base et ne passer à l'encodeur que les pièces absentes.
- **Enregistrer le modèle et la dimension avec l'index.** Rien n'indique avec quel modèle les vecteurs ont été
  produits : changer de modèle sans le dire rend les distances incomparables. Changer de modèle = nouvelle table.
  Piste : une table de métadonnées (nom du modèle, dimension, préfixes), vérifiée au lancement de l'indexation et de la recherche.
- **`CREATE TABLE IF NOT EXISTS` ne vérifie pas la dimension.** Si `pieces` existe en `vector(768)` et que
  l'encodeur en produit 384, la table est conservée et l'insertion échoue plus tard.
  Piste : comparer la dimension de la colonne (`atttypmod`) à `encodeur.dimension` avant d'insérer.
- **`maintenance_work_mem` pour la construction de l'index HNSW.** Avec la valeur par défaut, la construction de
  l'index sur tout le catalogue peut être lente (pgvector le signale dans les logs).
  Piste : `SET maintenance_work_mem` dans la session qui crée l'index, après mesure.
- **Texte encodé : ajouter la catégorie ?** Seul le nom est encodé. À décider par la mesure au cours D, pas à l'intuition.
- **Modèle e5 en F16 plutôt qu'en Q4.** Avec `qllama/multilingual-e5-small:q4_k_m`, deux textes différents donnaient
  le même vecteur. Piste : tester la variante F16 avant de comparer e5 à nomic.

## Recherche

Mesures sur les 40 requêtes de `requetes_recherche.jsonl` (rappel@5 / rappel@20 / MRR) : trigrammes 0,53 / 0,55 / 0,51 ;
vecteurs 0,43 / 0,45 / 0,49.

- **Les variantes imprimées noient les pièces de base.** 45 486 pièces sur 64 897 (70 %) ont un `part_num` en `pr` ou
  `pat`, et elles occupent souvent le top 5 vectoriel. Piste : les écarter par défaut, ou les regrouper avec leur pièce de base.
- **Les noms ne disent pas à quoi sert la pièce.** Les requêtes vagues échouent avec les deux stratégies (« sword »
  ne mène pas à « Bar 4L (Lightsaber Blade / Wand) »). Piste : enrichir le texte encodé (catégorie, synonymes, usage).
- **Le français échoue.** Piste : traduire la requête en anglais avec le LLM, ou un modèle d'embedding multilingue.
- **L'hybride seul gagnerait peu.** En prenant la meilleure des deux stratégies pour chaque requête, le rappel@5 ne
  monte qu'à 0,55 : 15 requêtes sur 40 sont à 0 partout. Traiter d'abord les trois points précédents.
- **Noter la bonne famille de pièce.** « tiny round dot » renvoie des variantes imprimées de la bonne pièce (`98138`),
  comptées comme fausses. Piste : une seconde métrique par pièce de base, appliquée à toutes les stratégies.
- **Mesure vectorielle du banc : utiliser la recherche exacte plutôt que l'index HNSW.** L'index est approximatif : le
  score mélange la qualité du modèle et les voisins manqués par l'index.
  Piste : désactiver l'index dans la session du banc (`SET enable_indexscan = off`), puis mesurer l'index à part.

## Outillage

- **mypy ne vérifie pas le corps des fonctions non annotées.** mypy le signale par une note (« By default the bodies
  of untyped functions are not checked », `tests/test_benchmark.py:63`) : ce n'est pas un échec, mais un trou dans
  le contrôle. Piste : `check_untyped_defs = true` dans `[tool.mypy]`, puis corriger ce qu'il remonte.
- **Identité git par dossier.** L'email git global est professionnel ; ce projet est personnel.
  Piste : `includeIf "gitdir:~/perso/"` dans `~/.gitconfig`, vers un fichier qui définit l'identité personnelle.
