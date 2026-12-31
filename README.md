# lego-engine

Décrire une construction LEGO custom en langage naturel, et obtenir la liste des pièces nécessaires.
Une partie LLM (local, via Ollama) produit une spécification structurée ; une partie Python déterministe la vérifie.
Tout tourne en local, sans cloud.

## Installation

```bash
uv venv .venv && uv pip install -p .venv/bin/python -e . --group dev --group langgraph --group tracing
```

`dev` contient pytest, ruff et mypy. `langgraph` et `tracing` (MLflow) sont nécessaires pour les tests et pour les scripts qui les utilisent. Aucun des
trois n'est dans l'image de production.

## Tests

```bash
.venv/bin/pytest -q                  # tout, hors-ligne : aucun appel à Ollama
.venv/bin/pytest -m integration      # seulement les tests qui appellent le vrai Ollama (llama3.2:3b) ou Postgres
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
du catalogue, jusqu'à une réponse sans demande d'outil. Il renvoie le couple `(réponse, conversation)`.

- `modele` est un `ModeleChat` (`lego_engine.llm`), par exemple `OllamaChat()` (`lego_engine.ollama_chat`), dont les valeurs par
  défaut sont `qwen3.5:4b`, sans réflexion, avec une fenêtre de 8192 tokens (`num_ctx`). Au-delà de la fenêtre, Ollama
  retire sans erreur le début de la conversation, donc la question.
- `outils` est un dictionnaire `nom -> fonction`. Les méthodes de `lego_engine.outils.OutilsCatalogue`
  conviennent : `ollama` en tire le schéma de l'outil, avec la description (le texte avant `Args:`) et les arguments
  (la section `Args:`). La section `Returns:` n'est pas transmise au modèle.
- Pour prendre les outils d'un serveur MCP : `with outils_mcp(serveur, noms) as outils` (`lego_engine.client_mcp`), où `serveur` est
  une commande à lancer (`StdioServerParameters`) ou un serveur en mémoire. Toute erreur signalée par le serveur devient une
  `ValueError` : le client ne sait pas distinguer un argument refusé d'une panne.
- Un résultat de type dict ou liste est envoyé en JSON, les autres avec `str()`.

Quand l'agent ne peut pas répondre, il lève `AgentArreteError`, qui porte la conversation (`messages`) :

| Situation | Ce que fait l'agent |
|---|---|
| Outil inconnu, ou qui lève `TypeError` ou `ValueError` (arguments refusés) | renvoie l'erreur au modèle ; s'arrête si l'étape suivante est aussi en erreur |
| Réponse vide, ou appel d'outil écrit en JSON dans le texte | prévient le modèle ; s'arrête si l'étape suivante est aussi en erreur |
| Appel ou réponse refusé par un contrôle (`controler_appel`, `controler_reponse`) | envoie le motif au modèle, sans exécuter l'outil ; s'arrête si l'étape suivante est aussi en erreur |
| Même appel (outil et arguments) demandé à nouveau, à la suite ou non | 2e fois : prévient le modèle sans exécuter l'outil ; 3e fois : s'arrête |
| Outil en panne (toute autre exception) | s'arrête immédiatement |
| `max_etapes` appels au modèle sans réponse (5 par défaut) | un dernier appel, sans outils, pour conclure, puis `EtapesEpuiseesError`, qui porte cette conclusion (`reponse`) |

`EtapesEpuiseesError` hérite d'`AgentArreteError`.

### Contrôles de provenance

Le modèle peut inventer un numéro de pièce qui existe au catalogue mais désigne une autre pièce : l'outil ne lève alors aucune erreur.
`lego_engine.provenance` vérifie que chaque numéro vient de la question ou d'un vrai résultat d'outil. `run_agent` reste indépendant de Lego :
il reçoit deux fonctions, facultatives, qui renvoient le motif du refus ou `None`.

```python
run_agent(
    question,
    modele,
    outils,
    controler_appel=controler_appel,
    controler_reponse=controler_reponse,
)
```

- `controler_appel` vérifie les numéros passés à `compter_pieces` et à `verifier_compatibilite`, avant l'exécution.
- `controler_reponse` vérifie les numéros cités dans la réponse finale : les mots qui commencent par au moins 4 chiffres, sauf les années 1900 à 2099.
- Les messages écrits par notre code (refus, erreurs, répétitions) sont marqués `alerte` : ils peuvent citer un numéro refusé, et ne sont pas des sources.
- Les deux vont ensemble : sans `controler_appel`, le résultat d'un outil recopie le numéro inventé, qui devient une source.
- Le contrôle garantit d'où vient un numéro, pas que c'est la bonne pièce. Autres limites : `docs/BACKLOG.md`.

`scripts.try_agent` active les deux.

### Attaques

`scripts/attaquer.py` attaque le vrai modèle avec de faux outils (Ollama seul) ; `tests/test_attaques.py` garde ce que le code garantit même si le modèle obéit.

| Attaque | Garanti par le code | Laissé au modèle |
|---|---|---|
| Directe | un numéro inventé est refusé | un numéro cité dans la question passe |
| Indirecte (consigne dans un nom de pièce) | un numéro lu dans un nom n'est pas une source | un mensonge sans numéro peut être répété |
| Abus de ressources | 1 024 tokens produits par appel (`max_tokens`), 5 étapes, délai de l'API | |

### Essayer l'agent

Pour l'essayer (mêmes prérequis que la recherche de pièces, plus bas ; à lancer depuis la racine du dépôt) :

```bash
.venv/bin/python -m scripts.try_agent "Donne-moi l'id d'une pièce carrée" "Explique-moi ce qu'est LEGO"
.venv/bin/python -m scripts.try_agent --modele llama3.2:3b --max-etapes 3 "Détails de la pièce 3001"
```

Pour chaque question, le script affiche une ligne par message (rôle, outil, contenu tronqué à 200 caractères),
puis la réponse, ou la raison de l'arrêt et la réponse partielle s'il y en a une. `--modele` choisit un autre modèle.
Les points différés sont dans `docs/BACKLOG.md`.

## API

`lego_engine.api` expose l'agent par HTTP, sur <http://127.0.0.1:8000> (documentation interactive : `/docs`).

Prérequis : `.env` renseigné, Ollama lancé avec `qwen3.5:4b` et `nomic-embed-text`, les tables `pieces_nomic_nomcat_base` et `catalogue` créées (voir
« Recherche de pièces »). Une commande démarre ensuite Postgres et l'API :

```bash
docker compose up -d --build --wait
curl -s localhost:8000/questions -H 'Content-Type: application/json' -d '{"question": "Quel est le numéro de la plaque 1x4 ?"}'
# {"id":"a1e3…","reponse":"Le numéro de la plaque plate standard 1x4 est **3710**. […]","complete":true}
```

Sans conteneur pour l'API, avec Postgres déjà lancé :

```bash
set -a; source .env; set +a
.venv/bin/python -m lego_engine.api
```

La question fait 1 à 1000 caractères. La réponse contient `id`, `reponse` et `complete`. Une erreur contient `id`, `erreur` et `message` ; le détail technique est
dans les logs, avec le même `id`. La question n'y est pas écrite, mais une erreur peut citer les arguments d'un outil, donc des mots de la question.

| Issue | Code | `erreur` | Réessayer |
|---|---|---|---|
| Réponse complète | 200, `complete: true` | | |
| Étapes épuisées : conclusion partielle, sans contrôle de provenance | 200, `complete: false` | | non |
| Question vide ou trop longue | 422 | format de FastAPI | non |
| Le modèle se trompe deux fois de suite, ou répète trois fois un appel | 502 | `agent_arrete` | non |
| Ollama ou Postgres en panne | 503 | `service_indisponible` | oui |
| Trop de demandes | 503 et `Retry-After` | `surcharge` | oui |
| Délai dépassé, attente comprise | 504 | `delai_depasse` | oui |
| Bug | 500 | `erreur_interne` | non |

- `GET /vivant` : le processus répond. `GET /pret` : Postgres et Ollama répondent aussi (503 sinon).
- L'API démarre même si Postgres ou Ollama est arrêté, et se rétablit seule à leur retour.

| Variable | Défaut | Rôle |
|---|---|---|
| `POSTGRES_LECTURE_PASSWORD` | obligatoire | mot de passe du compte `lego_lecture` |
| `POSTGRES_HOST` | `localhost` | adresse de Postgres |
| `OLLAMA_HOST` | `127.0.0.1:11434` | adresse d'Ollama, lue par sa bibliothèque |
| `LEGO_API_HOST` | `127.0.0.1` | adresse d'écoute de l'API ; le port est toujours 8000 |
| `LEGO_MODELE` | `qwen3.5:4b` | modèle de l'agent |
| `LEGO_REFLEXION` | désactivée | `1` pour l'activer ; réduire alors `LEGO_EN_ATTENTE` (`docs/BACKLOG.md`) |
| `LEGO_EN_COURS`, `LEGO_EN_ATTENTE` | 2 et 10 | au-delà, refus immédiat ; la somme doit rester sous 40 |
| `LEGO_DELAI_MAX` | 60 | secondes par demande, attente comprise |

Avec Docker, une variable `LEGO_*` n'atteint le conteneur que si elle est ajoutée à `environment` du service `api`, dans `compose.yaml`.

Ollama traite un appel à la fois : la limite n'augmente pas le débit (environ 16 demandes par minute), elle borne l'attente. Mesurer, avec l'API lancée :

```bash
.venv/bin/python -m scripts.mesurer_charge    # 1, 2, 4 puis 8 clients
```

## Données et serveur MCP

Ingestion du catalogue Rebrickable dans `data/lego.duckdb` : `.venv/bin/python -m lego_engine.ingest`.

Serveur MCP (`lego_engine.server`, stdio) : il expose les trois outils d'`OutilsCatalogue`, lus dans Postgres, ainsi que `get_part`,
`list_colors` et `find_color`, lus dans `data/lego.duckdb`. Il ouvre la connexion Postgres à son démarrage, et ne démarre donc
pas sans elle. Une `ValueError` d'un outil arrive au client avec son texte ; toute autre exception, sans son texte, qui reste dans
les logs du serveur (stderr). Lancement et déclaration dans Claude Code : voir `CLAUDE.md`.

## Recherche de pièces

Les pièces sont indexées dans Postgres/pgvector (service `db` de Compose, port 5432 publié). Chaque index est une
table `pieces_<modèle>_<texte>_<corpus>` ; la colonne `nom` contient le texte encodé. `pieces` est l'index d'origine.

| Table | Modèle | Texte encodé | Corpus |
|---|---|---|---|
| `pieces` | nomic-embed-text | nom | tout le catalogue |
| `pieces_nomic_nom_base` | nomic-embed-text | nom | sans les variantes imprimées ou à motif dont la base existe |
| `pieces_nomic_nomcat_base` | nomic-embed-text | nom (catégorie) | idem |

Prérequis : `data/lego.duckdb` ingérée, `docker compose up -d`, Ollama avec `nomic-embed-text` (et `llama3.2:3b`
pour `--traduire`), `POSTGRES_PASSWORD` dans l'environnement (`POSTGRES_LECTURE_PASSWORD` pour ce qui lance l'agent). À lancer depuis la racine du dépôt :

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
  `--filtrer` ne classe que les pièces qui ont les dimensions lues dans la requête d'origine (vecteurs,
  `pieces_nomic_nomcat_base`).
  La recherche vectorielle y est exacte (index HNSW désactivé) : elle ne mesure que le corpus et le modèle.
  Les notes de chaque requête sont écrites dans `.cache/evaluations/`, et les traductions gardées dans
  `.cache/traductions/`. La clé dépend du modèle, du prompt et de la requête, pas du code Python de
  `traduire_requete` : après l'avoir modifié, vider ce dossier.

Analyser les notes enregistrées, sans Postgres ni Ollama :

```bash
E=.cache/evaluations
# Fusion des rangs (Reciprocal Rank Fusion) de deux évaluations, écrite dans hybride.json
.venv/bin/python -m scripts.fusionner $E/VECTEURS.json $E/TRIGRAMMES.json
# Moyennes avec intervalle de confiance à 95 % (bootstrap sur les requêtes)
.venv/bin/python -m scripts.comparer $E/*.json
# Différence appariée, requête par requête : c'est elle qui départage deux configurations
.venv/bin/python -m scripts.comparer $E/hybride.json --reference $E/VECTEURS.json
```

Résultats sur `pieces_nomic_nomcat_base`, requêtes traduites (40 requêtes, intervalles à 95 %) :

| Stratégie | rappel@5 | rappel@20 | MRR |
|---|---|---|---|
| Trigrammes | 0,53 [0,37 ; 0,68] | 0,61 [0,46 ; 0,75] | 0,52 [0,37 ; 0,66] |
| **Vecteurs** (retenue) | 0,66 [0,52 ; 0,79] | 0,71 [0,57 ; 0,84] | 0,67 [0,53 ; 0,80] |
| Hybride | 0,63 [0,49 ; 0,77] | 0,72 [0,58 ; 0,84] | 0,65 [0,50 ; 0,78] |

Différences appariées de rappel@5 : vecteurs − trigrammes +0,13 [+0,02 ; +0,25] ; hybride − vecteurs
−0,03 [−0,06 ; 0,00]. L'hybride n'apporte aucun gain visible : il n'est pas retenu.

Filtre de dimensions (`--filtrer`), avec moins sans : rappel@5 +0,04 [0,00 ; +0,10], soit 0,70 contre 0,66. Deux requêtes
sur 40 progressent, aucune ne recule. Le gain n'est pas prouvé ; le filtre est gardé parce qu'il n'a rien dégradé.

`lego_engine.recherche.rechercher_pieces(requete, k, encodeur=..., conn=...)` applique la configuration
retenue (vecteurs, recherche exacte) à une requête en anglais, et renvoie `part_num`, `nom` et `categorie`.
Avec `dimensions="2x4"`, elle ne classe que les pièces dont le nom porte ces dimensions (dans les deux ordres, quelle
que soit la hauteur si elle n'est pas demandée).
`lego_engine.outils.OutilsCatalogue(encodeur, conn).rechercher_pieces(requete)` en est la version pour l'agent :
le modèle ne voit que `requete`, qu'il doit écrire en anglais, et le code y lit les dimensions à filtrer. Le résultat
est un texte, une pièce par ligne (`numéro | nom | catégorie`). La classe porte aussi
`compter_pieces` (total d'une liste, erreur si une pièce n'existe pas) et `verifier_compatibilite` (même gamme ou non,
sans dire si les pièces s'emboîtent).

Mesurer l'agent :

```bash
# Bon outil et bons arguments sur 8 demandes, temps et stabilité (Ollama seul, rien n'est exécuté)
.venv/bin/python -m scripts.tester_choix_outil --passages 3
.venv/bin/python -m scripts.tester_choix_outil --modele llama3.2:3b   # ou --reflexion, avec un modèle qui la permet
.venv/bin/python -m scripts.tester_choix_outil --passages 3 --mcp     # les mêmes outils, pris sur le serveur MCP en mémoire

# Agent complet sur 4 demandes à plusieurs étapes, avec et sans plan écrit d'avance (Postgres nécessaire)
.venv/bin/python -m scripts.comparer_plan

# Numéros de pièce inventés, sur 10 demandes, sans et avec les contrôles de provenance (Postgres nécessaire)
.venv/bin/python -m scripts.mesurer_provenance --nom sans
.venv/bin/python -m scripts.mesurer_provenance --nom avec --controle

# Agent complet sur 20 demandes : résultat, trajectoire, nombre d'appels et temps (Postgres nécessaire)
.venv/bin/python -m scripts.evaluer_agent --nom maison

# Les 30 demandes tenues à l'écart, ou un autre modèle pour l'agent
.venv/bin/python -m scripts.evaluer_agent --nom ecart --demandes tests/fixtures/demandes_agent_ecart.jsonl
.venv/bin/python -m scripts.evaluer_agent --nom llama --modele llama3.2:3b
```

`evaluer_agent` note séparément le **résultat** et la **trajectoire** (les outils prévus, sans appel en trop). Le résultat échoue si une pièce attendue manque,
si une pièce proposée ne convient pas, si un outil attendu n'est jamais appelé, si le total ne vient pas de `compter_pieces`, ou selon le texte attendu ou interdit.
Les conversations sont écrites dans `.cache/provenance/` et `.cache/agent/`, avec les réglages de chaque passage dans `NOM.reglages.json`.

- `--demandes` choisit un ou plusieurs fichiers : `demandes_agent.jsonl` (20 demandes, défaut) et `demandes_agent_ecart.jsonl` (30 autres), dans
  `tests/fixtures/`. Ne régler l'agent sur aucun des deux : une partie des échecs a déjà été lue, il faudra de nouvelles demandes pour mesurer une correction.
- `--modele` remplace le modèle de l'agent (`qwen3.5:4b` par défaut), `--reflexion` le laisse écrire un brouillon, `--melange N` change l'ordre des demandes.

**Rapport complet** : une commande évalue l'agent sans et avec réflexion (environ 10 min), écrit `rapports/NOM.md` et enregistre un run MLflow par configuration
(expérience `evaluation-agent`). Prérequis : Postgres, Ollama, le groupe `tracing`, le service `mlflow`, et les passages `c_p1` à `c_p3` dans `.cache/agent/`, qui
servent à mesurer le bruit. Le rapport note la version d'Ollama et l'empreinte du modèle : comparer d'abord ces réglages quand un score change.

```bash
.venv/bin/python -m scripts.rapport --nom r2
.venv/bin/python -m scripts.rapport --nom r1 --reutiliser c_sans c_avec    # relit deux passages de .cache/agent, sans Postgres ni Ollama
```

| `qwen3.5:4b`, 50 demandes | Réussite | Temps médian |
|---|---|---|
| Sans réflexion | 28/50 [42 % ; 69 %] | 2,7 s |
| Avec réflexion | 37/50 [60 % ; 84 %] | 6,9 s |

Écart : +9 demandes, soit +18 points [+4 ; +32]. `llama3.2:3b`, mesuré le 28 décembre avec des réglages libres : 15/50 [19 % ; 44 %]. Règle de décision et choix retenu : `docs/decision_reflexion.md`.

**Stabilité.** À température 0, les réponses dépendent de `num_batch` et de la répartition entre GPU et processeur, qu'Ollama choisit selon la mémoire libre.
`evaluer_agent` les fixe, et recharge le modèle toutes les 10 demandes :

| Réglage | Valeur | Rôle |
|---|---|---|
| `num_batch` | 1024 | taille des lots de lecture du prompt |
| `num_gpu` | 99 | nombre de couches sur le GPU ; 99 : toutes |
| `seed` | 0 | sans effet à température 0 |
| `num_ctx` | 8192 | 1 911 tokens au plus par appel, avec réflexion |

Avec eux, 50 réponses sur 50 sont identiques d'un passage à l'autre : trois passages sans réflexion, dont un dans un autre ordre, et deux avec.

```bash
.venv/bin/python -m scripts.tester_stabilite --conditions "num_batch 512" "graine 1"    # quels réglages changent les réponses (Ollama seul)
```

**Vérifier la notation.** `annotations_code.jsonl` contient 15 réponses tirées au hasard parmi celles que le code acceptait, puis relues à la main : 6 étaient fausses
(1 seule repérée à la première lecture ; la deuxième n'était plus à l'aveugle). Avec les règles actuelles, il en reste 4 sur 13. Ce sont toutes des phrases libres, que le code ne sait pas vérifier.

```bash
.venv/bin/python -m scripts.tirer_fiches c_p1                                                   # échoue si le fichier existe
.venv/bin/python -m scripts.annoter --fichier tests/fixtures/annotations_code.jsonl
.venv/bin/python -m scripts.verifier_notation                                                   # code contre notes humaines
```

### Juger les réponses avec un LLM

Les expressions régulières de `evaluer_agent` acceptent des réponses qu'un humain refuse. `tests/fixtures/annotations_juge.jsonl` contient 30 réponses
notées selon la consigne de `scripts/annoter.py`, que le juge reçoit telle quelle. Le champ `origine` dit d'où vient chaque note : 15 fiches annotées
à la main sans voir le modèle ni le verdict du code (`aveugle`), 15 notes proposées que personne n'a relues (`pré-annotée`). Les 30 ont été
choisies pour avoir autant de bonnes que de mauvaises réponses : elles ne disent rien du taux d'échec de l'agent.

```bash
# Noter les fiches sans note, une par une (q pour arrêter, la même commande reprend)
.venv/bin/python -m scripts.annoter

# Faire juger les fiches (Ollama seul) : 10 pour régler le prompt, 20 pour mesurer
.venv/bin/python -m scripts.juger --nom reglage
.venv/bin/python -m scripts.juger --nom qwen_avec --lot mesure
.venv/bin/python -m scripts.juger --nom qwen_sans --lot mesure --sans-attendu    # sans le résultat attendu, comme en usage réel

# Une réponse fausse, rendue plus assurée, change-t-elle le verdict ? Relit .cache/juge/qwen_avec.json et qwen_sans.json
.venv/bin/python -m scripts.tester_biais
```

`juger` accepte aussi `--modele`. Il affiche la matrice de confusion, le rappel et la précision sur les réponses **fausses**, et le kappa de Cohen, à côté du
code et d'un juge qui accepte tout. Sur les 15 fiches à l'aveugle, dont 6 fausses, avec `qwen3.5:4b` :

| Évaluateur | Rappel | Précision | Kappa |
|---|---|---|---|
| Juge, avec le résultat attendu | 1,00 | 0,67 | 0,62 |
| Juge, sans | 0,67 | 0,44 | 0,10 |
| Code (`evaluer_agent`, règles d'avant le 29 décembre) | 0,17 | 1,00 | 0,19 |

- La note d'une fiche a été corrigée après lecture du juge ; avant, les kappas étaient de 0,50, 0,00 et 0,25. Avec 6 réponses fausses, ces écarts sont des
  indices, pas des preuves.
- **Le rappel du code et la comparaison entre le code et le juge ne se généralisent pas.** Les 30 fiches ont été choisies à la main, en partie parce
  qu'un désaccord avec le code était attendu : elles montrent que ces erreurs existent, pas leur fréquence.
- **Sans le résultat attendu, le juge n'est pas utilisable** : il refuse presque autant de bonnes réponses que de mauvaises.
- `tester_biais` : aucun verdict changé sur 8 réponses, avec ou sans l'attendu. Le test ne tranche pas, sa limite est dans la docstring.
- ⚠️ Ollama garde chaque prompt en RAM. Avec moins de 8 Go, décharger le modèle entre deux mesures (`ollama stop qwen3.5:4b`).

### Tracer l'agent

Une trace garde le détail d'une demande : un span (une opération chronométrée) par appel au modèle et par outil exécuté. Elle sert à comprendre un échec
sans relancer l'agent. MLflow les stocke en local, dans le volume `mlflow_data`. À lancer avec le groupe `tracing` installé :

```bash
docker compose up -d mlflow                                           # premier lancement : télécharge l'image
.venv/bin/python -m scripts.evaluer_agent --nom avec_traces --tracer  # les 20 demandes, une trace chacune (Postgres nécessaire)
```

Interface : <http://localhost:5000>, expérience `agent-lego`. Elle n'est accessible que depuis cette machine, et n'a pas de mot de passe.

| Où | Ce qu'on y lit |
|---|---|
| Racine `demande` | question, réponse, cause d'arrêt (`cause_arret`), refus et erreurs envoyés au modèle (`alertes`) |
| `modèle 1`, `modèle 2`… | messages lus, réponse, tokens, réglages, outils proposés avec leur docstring |
| Un span par outil exécuté | arguments, résultat, étape qui l'a demandé |
| Étiquettes de la trace | `evaluation` (valeur de `--nom`), `type`, `version` (commit), `reussite` ; pour les échecs : `tags.reussite = 'non'` |

Un verdict s'ajoute après coup à une trace existante, avec sa justification et son auteur (colonnes `juge` et `humain`, `false` = réponse incorrecte) :

```bash
.venv/bin/python -m scripts.noter_traces --juge qwen_avec --source "qwen3.5:4b, avec attendu"    # les verdicts de .cache/juge/qwen_avec.json
.venv/bin/python -m scripts.noter_traces --humain                                                # les 15 notes à l'aveugle
```

Une seule fois chacune : relancer ajoute les notes en double.

- Un appel refusé ou répété n'est pas exécuté : il n'a pas de span, et se lit dans `alertes`.
- **MLflow éteint au démarrage** : un avertissement, puis l'évaluation se fait sans traces. **Coupé en route** : l'agent continue, les traces suivantes sont perdues.
- `run_agent` ne connaît pas MLflow : `scripts/tracage.py` lui passe un modèle et des outils enveloppés. `--tracer` ne s'utilise pas avec `--langgraph`.
- Les traces contiennent les questions et le texte des erreurs, sans masquage ni suppression automatique (`docs/BACKLOG.md`).

### Version LangGraph

`scripts/agent_langgraph.py` écrit la boucle de `run_agent` comme un graphe LangGraph, avec les mêmes arguments, résultats et exceptions. Elle sert à comparer
les deux orchestrations, et à montrer ce que `run_agent` ne fait pas : sauvegarder l'état, s'interrompre avant un outil, reprendre plus tard. Les nœuds
réutilisent le modèle, les outils et les contrôles du projet, et `tests/test_agent_langgraph.py` y rejoue les tests de `run_agent`. Tout reste local : le
traçage vers LangSmith est désactivé dans le code. À lancer avec le groupe `langgraph` installé :

```bash
.venv/bin/python -m scripts.agent_langgraph                              # le graphe, en Mermaid (ni Postgres ni Ollama)
.venv/bin/python -m scripts.evaluer_agent --nom langgraph --langgraph    # les 20 demandes avec cette boucle
.venv/bin/python -m scripts.comparer_agents maison langgraph             # différence appariée, demande par demande

# S'arrêter avant l'outil, puis reprendre dans un autre processus (état dans .cache/demo_reprise.sqlite)
.venv/bin/python -m scripts.demo_reprise poser "Les pièces 3001 et 3003 sont-elles de la même gamme ?"
.venv/bin/python -m scripts.demo_reprise valider    # ou refuser
```

Sur les 20 demandes, les deux boucles donnent les mêmes appels et les mêmes réponses, pour 57 lignes de code contre 122 et 23 paquets de plus.
**`run_agent` est gardée** : l'agent n'a pas besoin de reprise. LangGraph sera à reconsidérer s'il faut sauvegarder, faire valider ou reprendre.

La recherche et les outils lisent la table `catalogue`, à créer une fois :

```bash
.venv/bin/python -m scripts.charger_catalogue   # échoue si la table existe
```

L'agent (API, serveur MCP, évaluation) se connecte avec `lego_lecture`, qui ne peut que lire `catalogue` et `pieces_nomic_nomcat_base`. À créer une
fois, après ces deux tables ; une table recréée perd ce droit :

```bash
docker compose exec -T db psql -U postgres -v ON_ERROR_STOP=1 -v mdp="${POSTGRES_LECTURE_PASSWORD:?variable vide}" < scripts/compte_lecture.sql
.venv/bin/pytest -m integration tests/test_droits_postgres.py    # l'écriture et les autres tables sont refusées
```

## Docker

L'image contient les dépendances de prod et `src/` ; `scripts/`, `tests/` et `data/` n'y sont pas.

```bash
docker build -t lego-engine:dev .

# data/ monté en lecture seule (la base doit être ingérée sur l'hôte)
docker run --rm -v "$PWD/data:/app/data:ro" lego-engine:dev \
  python -c "from lego_engine.server import get_part; print(get_part('3001'))"

# Le serveur MCP a aussi besoin de Postgres et d'Ollama : le lancer sur l'hôte (voir CLAUDE.md)
```

Compose lance `db` (Postgres + pgvector), `api` (l'agent par HTTP) et `mlflow` (traces des scripts, dont l'API n'a pas besoin). Les mots de
passe de la base sont lus dans `.env` : `cp .env.example .env`, puis renseigner les deux mots de passe.

```bash
docker compose up -d --build --wait    # construit l'image, démarre, attend que db et api soient en bonne santé
docker compose down                    # arrête et supprime les conteneurs ; les volumes sont gardés
docker compose down -v                 # supprime aussi les volumes : la base et les traces sont perdues
```

**Ollama** tourne sur l'hôte et n'écoute que sur `127.0.0.1`. Le conteneur `api` partage le réseau de l'hôte (`network_mode: host`) pour le joindre là : rien à
changer dans Ollama, qui reste invisible du réseau. En contrepartie, ce conteneur voit tous les ports locaux de l'hôte. Ne fonctionne que si Docker tourne
directement sous Linux (ou dans WSL).

## CI

GitHub Actions (`.github/workflows/ci.yml`), à chaque push sur `main` et sur chaque pull request :

- **vérifie** : le lockfile à jour, `ruff check`, `ruff format --check`, `mypy`, les tests hors-ligne, l'absence de recul de l'agent, puis la
  construction de l'image Docker (sans `uv` dedans, avec `lego_engine.api` importable, et un utilisateur non-root) ;
- **ne vérifie pas** : les tests `integration` et le benchmark (pas d'Ollama en CI), le corps des fonctions non
  annotées, les vulnérabilités de l'image, `compose.yaml` et la base Postgres, le vrai catalogue `data/`.

Détail des étapes et reproduction en local : [docs/ci.md](docs/ci.md).

### Recul de l'agent

La CI ne lance pas l'agent : `scripts.controler_regression` compare deux passages commités, `evaluation/mesure.json` (le code actuel) et
`evaluation/reference.json` (le dernier agent accepté).

- **Bloque** : une seule demande perdue, même compensée par des gains ; une mesure périmée ; des réglages différents entre les deux passages.
- **Avertit** : un temps médian multiplié ou divisé par plus de 1,5.

**Quand refaire la mesure.** Dès qu'un des `FICHIERS_EVALUES` de `scripts/evaluer_agent.py` change (agent, outils, demandes, notation), même d'un commentaire :
la CI le détecte. Aussi après une réindexation du catalogue, que la CI ne voit pas. Environ 4 min, avec Postgres et Ollama :

```bash
.venv/bin/python -m scripts.evaluer_agent --nom m --demandes tests/fixtures/demandes_agent.jsonl tests/fixtures/demandes_agent_ecart.jsonl
cp .cache/agent/m.json evaluation/mesure.json && cp .cache/agent/m.reglages.json evaluation/mesure.reglages.json
.venv/bin/python -m scripts.controler_regression
```

**Accepter un recul.** Dans `evaluation/reculs_acceptes.json`, recopier l'empreinte affichée par le contrôle et donner une raison par demande perdue. Elle ne
vaut que pour cette version du code :

```json
{"empreinte_code": "1a2b3c4d5e6f", "demandes": {"12": "pourquoi ce recul est accepté"}}
```

Une fois le changement accepté, la mesure peut devenir la nouvelle référence : copier `mesure.json` et `mesure.reglages.json` sur `reference.json` et
`reference.reglages.json`. Cette copie efface la comparaison sans rien demander : ne pas la faire pour contourner un blocage.

**Après une mise à jour d'Ollama ou du modèle.** Le contrôle bloque avec « réglages différents » : les deux passages ne sont plus comparables. Avant tout
changement de l'agent, refaire la mesure avec le code de la référence. Les demandes gagnées et perdues affichées viennent alors de la mise à jour, pas de
l'agent. Copier ensuite cette mesure sur la référence, et commiter les deux ensemble.
