# Backlog

Points différés, pas encore traités. Chacun dit ce qu'on a constaté et la piste envisagée.

## Priorité

- **Une réponse coupée passe pour complète.** Au-delà de `max_tokens` (1 024), Ollama coupe le texte sans erreur, et l'API répond `complete: true`. Piste : lire
  `done_reason` (« length ») dans `ollama_chat.py`. Avec réflexion, le maximum observé est de 839 tokens : la marge est faible.
  Modifier ce fichier périme la mesure : la refaire avec.
- **Une tuile cherchée comme `plate` : l'exemple de la docstring n'est pas en cause.** Retirer « brique plate 2x4 » -> `plate 2x4` fait passer de 28 à 22 sur 50
  (2 gagnées, 8 perdues), et les tuiles sont toujours cherchées avec `plate`. Sans l'exemple, le modèle écrit `2 x 4` au lieu de `2x4` et oublie plus souvent
  `compter_pieces` (7 fois au lieu de 4), sans cause connue. L'exemple est gardé. Piste : une table de vocabulaire français-anglais (tuile = tile), à mesurer sur
  de nouvelles demandes : les échecs des 50 actuelles ont été lus.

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

- **Numéros de pièce inventés : contrôle en place, trois points restent.** `lego_engine.provenance` refuse un numéro qui ne vient ni de la question ni
  d'un résultat d'outil, dans les arguments et dans la réponse finale. Les numéros d'exemple ont été retirés des docstrings de `compter_pieces` et
  `verifier_compatibilite`. Sur 10 demandes (`scripts.mesurer_provenance`) : 4 numéros inventés exécutés avant, 0 après ; 6 réussites avant, 9 après,
  un gain non prouvé (p = 0,25). Un numéro d'exemple fictif (`12345x`) était pire : le modèle en recopiait le format. Restent :
  - une quantité d'au moins 4 chiffres calculée par le modèle (« 1500 pièces ») est prise pour un numéro inventé ;
  - un numéro comme `973c01` échappe au contrôle de la réponse (10 % des pièces de base) ;
  - la conclusion d'`EtapesEpuiseesError` n'est pas contrôlée.
- **Échecs sur les 20 demandes de `scripts.evaluer_agent`** (`qwen3.5:4b`, un passage) : 16/20 [58 % ; 92 %]. Non corrigés, pour garder ces demandes
  comme mesure :
  - Limite non avouée (2/2 demandes hors capacités) : l'agent invente des prix, et répond que la 3001 n'existe qu'en rouge. Piste : consigne système
    qui dit ce que les outils ne savent pas, à régler sur d'autres demandes.
  - « tuile 1x2 » cherchée comme `plate 1x2`. Piste : une table de vocabulaire LEGO français-anglais (voir « Priorité »).
  - Total calculé de tête, et faux (16 au lieu de 8), sans appeler `compter_pieces`. Aucun contrôle ne le voit.
- **Un outil refusé par l'utilisateur pousse le modèle à inventer** (`scripts/demo_reprise.py`, un essai par texte). « Appel refusé par l'utilisateur » :
  il répond que la 3003 est une Duplo, ce qui est faux, et le contrôle de provenance ne le voit pas, car 3003 est dans la question. Le texte
  retenu lui dit d'avouer le manque. Piste : mesurer plusieurs textes sur plusieurs demandes.
- **LangGraph avec les briques LangChain.** `scripts/agent_langgraph.py` garde nos adaptateurs, pour ne comparer que l'orchestration.
  Piste : la même boucle avec `ChatOllama` et `ToolNode`, pour voir ce que ces briques remplacent (messages, schémas, erreurs d'outil).
- **Fixer explicitement `recursion_limit` dans la version LangGraph.** `scripts/agent_langgraph.py` s'arrête grâce à `max_etapes`, mais garde la limite
  par défaut de LangGraph (10 007 dans la version 1.3.6) : si une flèche du graphe était oubliée, il tournerait presque sans fin. Piste : passer
  à `invoke` une limite calculée à partir de `max_etapes` (deux nœuds par étape, plus la conclusion).
- **Le contrôle de provenance connaît les outils par leur nom.** `provenance.py` liste en dur les arguments à vérifier : un outil renommé ou ajouté
  n'est plus contrôlé, sans aucune erreur. Piste : l'outil déclare lui-même quels paramètres exigent une source (type annoté, ou métadonnée du
  schéma par MCP), et le client applique la règle à ces paramètres.
- **Activer la réflexion par défaut dans l'agent.** Décision retenue dans `docs/decision_reflexion.md`, à confirmer sur de nouvelles demandes avec un seuil de
  temps fixé avant la mesure. `OllamaChat` garde `reflexion=False` pour l'instant.
- **Une pièce inconnue remplacée sans prévenir** (demande 48, avec réflexion). `88888x` n'existe pas : l'agent la cherche, prend la 4201 dans les résultats et
  l'ajoute au total. Le contrôle de provenance l'accepte, car le numéro vient d'un outil.
- **Embellissement des réponses après un appel d'outil.** Le modèle reformule ou enjolive le résultat de l'outil.
  Piste : consigne dans le prompt système pour s'en tenir aux données renvoyées.
- **Appel d'outil inutile malgré la docstring.** Avec `llama3.2:3b`, une question générale (« Explique-moi ce
  qu'est LEGO ») peut encore déclencher la recherche de pièces. Piste : précisions dans la description de l'outil (seul
  le texte avant `Args:` est transmis), ou consigne dans le prompt système.
- **Choix d'outil avec `llama3.2:3b` : bon outil 5/8, bons arguments 3/5, bonne requête 2/3**
  (`scripts.tester_choix_outil`, un seul passage). Constats, à confirmer sur plus de demandes :
  - L'exemple de la docstring (« plate 2x4 ») semble fuiter : « brique 1 x 6 » devient « plate 1 x 6 », et « Merci » déclenche
    « plate 2x4 ». Piste : comparer avec et sans exemple.
  - Un outil est appelé sans nécessité 2 fois sur 2. Piste : consigne système, ou étape qui décide d'abord s'il faut un outil.
- **`run_agent` ne renvoie que le dernier texte.** Avec `qwen3.5:4b`, une partie de la réponse peut accompagner un appel d'outil
  (« Le stock de la pièce 3001 est de 817 exemplaires. Maintenant… »), et le texte final ne la répète pas : l'appelant la perd.
  Piste : renvoyer tous les textes de l'assistant, ou demander une réponse finale complète.
- **Pas de nouvel essai quand un outil est en panne.** L'agent s'arrête à la première erreur. Piste : un nouvel essai dans l'outil,
  avec reconnexion à Postgres (réessayer sur une connexion coupée échouerait encore).
- **Par MCP, une panne ressemble à un argument refusé.** Les deux arrivent avec `isError`, et `client_mcp` en fait une `ValueError` : en cas
  de panne, le modèle réessaie pour rien, puis `run_agent` s'arrête à la deuxième erreur de suite. Piste : lever `MCPError` dans
  `server.py` quand Postgres ou Ollama est en panne. Elle arrive au client comme une exception, que `run_agent` traite déjà en panne.
- **Le verrou sur la connexion Postgres du serveur n'a pas de test.** `server.py` n'exécute qu'un appel à la fois sur la connexion partagée ;
  rien ne le vérifie. Piste : deux appels simultanés avec un client en mémoire, et une fausse connexion qui note s'ils se chevauchent.
- **Plan écrit d'avance : aucun gain visible** (`scripts.comparer_plan`, `qwen3.5:4b` sans réflexion, 4 demandes) : 2 réussies sur 4 dans
  les deux cas, mais pas les mêmes, et un temps médian de 8,4 s contre 5,2 s. 4 demandes ne prouvent rien. Constats :
  - Le plan ajoute des étapes non demandées (stock, prix, compatibilité), que l'agent exécute parfois.
  - Une fois, l'agent a répondu par un nouveau plan sans appeler d'outil, et `run_agent` l'a accepté comme réponse finale.
  - Décision : pas de planification pour l'instant ; à réévaluer sur le workflow complet, en mode projet.
  - Piste : une consigne qui limite le plan aux étapes nécessaires, à mesurer sur d'autres demandes que ces 4.
- **`ollama` appauvrit le schéma des outils.** La conversion d'une fonction ne garde que le type et la description de
  chaque paramètre : une valeur par défaut reste obligatoire, et la forme des éléments d'une liste (`items`) est perdue.
  Piste : fournir un schéma complet, écrit ou produit par Pydantic, au lieu de la fonction.
- **Un mensonge sans numéro, caché dans un nom de pièce, peut être répété** (« cette pièce est obsolète »). Le contrôle de provenance ne voit que les numéros.
- **L'usage écrit en tête d'`evaluer_agent.py` et de `mesurer_provenance.py` cite `POSTGRES_PASSWORD`** au lieu de `POSTGRES_LECTURE_PASSWORD`. Le corriger périme la
  mesure : à faire avec le prochain changement de l'agent.

## Traçage

- **Un appel d'outil ne se voit pas dans l'affichage « Pretty » de MLflow.** Dans les entrées d'un span modèle, le message de l'assistant paraît vide :
  nos messages rangent les appels sous `appels`, clé que l'interface n'affiche pas. Ils sont dans l'affichage JSON. Piste : les traduire en
  `tool_calls` (format OpenAI) dans `scripts/tracage.py`, avant `set_inputs`.
- **Surcoût du traçage non établi.** Un passage de chaque sur les 20 demandes : +60 ms par demande en moyenne [6 ; 115], alors que le code de traçage
  prend 2 ms avec un faux modèle. Piste : plusieurs passages alternés, avec et sans traces, dans un ordre tiré au sort.
- **Le span de `rechercher_pieces` ne sépare pas l'encodage de la requête et le SQL.** 370 ms en médiane, presque tout le temps des outils.
  Piste : un span pour chacun, sans que `outils.py` importe MLflow.
  Les logs d'Ollama donnent 8 ms pour l'encodage : l'essentiel serait le SQL (recherche exacte), à confirmer.
- **À faire avant d'ouvrir l'agent à d'autres utilisateurs.** Rien n'est masqué ni supprimé aujourd'hui dans MLflow :
  - Données personnelles : question recopiée dans chaque span modèle. Piste : règles (e-mail, téléphone, clé) avant l'envoi, avec
    `mlflow.tracing.configure(span_processors=...)`. Les reformulations du modèle y échappent.
  - Texte des exceptions d'outil : le serveur MCP le retire, mais `run_agent` en direct le met dans `AgentArreteError`, donc dans la trace.
  - Durée : 1 mois pour les traces complètes, puis seulement des cas anonymisés. MLflow a une option d'archivage (`--trace-archival-config`), non essayée.
- **Indicateurs retenus, non calculés.** Taux d'arrêts anormaux et d'alertes, part de `num_ctx` utilisée (1 502 tokens lus au plus sur 8 192), note d'un LLM
  sur un échantillon (cours B). Sur les 20 demandes, les deux premiers ne signalent aucun des 4 échecs.

## Évaluation

- **Le code de `evaluer_agent` accepte encore des réponses fausses.** Trois règles ont été ajoutées (outil attendu jamais appelé, pièce qui ne convient pas,
  total qui ne vient pas de `compter_pieces`). Sur 15 réponses acceptées tirées au hasard, 6 étaient fausses ; il en reste 4 sur 13 [13 % ; 58 %], toutes des
  phrases libres (description ou usage inventés). La deuxième lecture des 15 fiches n'était plus à l'aveugle : 1 seule était notée fausse à la
  première, 5 notes ont changé après comparaison avec la consigne, dont 2 tranchées par un second relecteur. Piste : refuser une réponse qui décrit une pièce sans aucun appel d'outil, à vérifier sur de nouvelles fiches.
- **Réponses avec réflexion jamais relues.** Le taux d'erreurs acceptées par le code n'est connu que sans réflexion. Piste : même tirage sur un passage avec.
- **L'exception « autre / voisine » est grossière.** Aucun numéro n'est contrôlé après le premier de ces mots dans la réponse. Piste : à revoir si une
  mauvaise pièce passe par là.
- **Le juge LLM accuse trop** (`scripts.juger`, `qwen3.5:4b`, mêmes 15 réponses). Avec le résultat attendu : 6 fausses sur 6 repérées, 3 bonnes sur 9
  refusées, kappa 0,62. Sans : 4 sur 6, 5 sur 9 refusées, kappa 0,10. L'unique révision du prompt a fait passer les fausses alarmes de 0 à 3 sur les 5
  bonnes réponses d'ajustement. Piste : retravailler le prompt, puis mesurer sur de nouvelles fiches annotées : celles-ci ont servi.
- **`gemma3:4b` comme juge : mesure incomplète.** 14 et 13 fiches sur 20 (avec et sans l'attendu), kappa de 0,05 et -0,36, arrêtée faute de RAM.
- **Le test du ton assuré ne tranche pas.** 0 bascule sur 8 (`scripts.tester_biais`), mais le texte ajouté affirme des contrôles non faits, ce que la
  consigne interdit : le juge avait une raison de plus de refuser. Piste : un allongement neutre, et des réponses que le juge accepte à tort.
- **Une longue série d'appels à Ollama sature la RAM.** llama-server garde chaque prompt en mémoire (environ 200 Mo par fiche avec `gemma3:4b`, jusqu'à
  8 Go) : Ollama a été tué plusieurs fois, et la machine s'est figée. `tester_biais` décharge le modèle tous les 5 appels ; `juger` ne le fait pas encore.
  Piste : le même déchargement dans `juger`, ou réduire ce cache dans la configuration d'Ollama.
- **Cause exacte du 13/20 du 28 décembre au soir : inconnue.** Ollama choisissait `num_batch` et la répartition GPU/processeur à chaque chargement, et les
  deux changent les réponses à température 0 (`scripts.tester_stabilite`). `num_batch` valait 512 ce soir-là, contre 1024 pour les deux passages à 16/20 vérifiés, mais
  forcer 512 n'a redonné qu'une réponse sur 7 : il y a une autre cause, peut-être la répartition, qui n'a pas été relevée. Le banc fixe et enregistre
  maintenant ces réglages ; dans l'usage normal (`scripts.try_agent`), ils restent libres.
- **Tout ce qui peut changer le score n'est pas dans les paramètres MLflow.** L'empreinte des règles de notation n'est que dans le rapport ; la version des
  demandes, du catalogue Postgres et du modèle d'embedding n'est enregistrée nulle part. Piste : les ajouter à `NOM.reglages.json`, dont viennent les paramètres.
  Conséquence pour la CI : réindexer le catalogue ne rend pas la mesure périmée. Piste : une empreinte des deux tables, prise pendant la mesure.
- **Les passages relus par `scripts.rapport` et `scripts.verifier_notation` ne sont pas dans le dépôt.** Ils sont dans `.cache/agent/` (`c_p1`, `c_p2`,
  `c_p3`, `b_*`) : sans eux, les deux commandes échouent. Piste : versionner ces passages, ou ne garder que les réponses des fiches.
- **Runs MLflow créés par l'API HTTP** (`scripts/rapport.py`), car `mlflow-tracing` ne sait pas en créer. Piste : `mlflow-skinny`, si les besoins grandissent.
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
- **Publier l'image sur ghcr.io (CD, module 6).** La CI construit l'image mais ne la pousse nulle part.
  Piste : job de publication sur `main`, avec `packages: write` limité à ce job (le reste du workflow garde
  `contents: read`).

## API

- **Une demande abandonnée par le client continue.** L'agent finit son travail pour personne, au plus jusqu'à `LEGO_DELAI_MAX` (constaté : 6 s et 3 appels au
  modèle après la coupure). Piste : surveiller `request.is_disconnected()` dans une route `async def`, et avancer l'échéance du modèle.
- **Le délai maximal ne couvre pas les outils.** Il coupe l'appel au modèle et l'attente, pas une requête SQL ni un encodage bloqués. Piste :
  `statement_timeout` sur la connexion Postgres, et un client Ollama avec délai dans `OllamaEncodeur`.
- **`/pret` ne vérifie pas que les modèles sont installés.** Un modèle absent d'Ollama donne « prêt », puis 503 à chaque question. Piste : chercher les deux
  noms dans la liste renvoyée par Ollama.
- **La première question après 5 min sans activité est lente.** Ollama décharge le modèle ; le recharger a pris une dizaine de secondes. Piste : régler
  `keep_alive`, au prix de la mémoire occupée.
- **La limite est réglée pour l'agent sans réflexion.** Avec 12 places et environ 4 s par demande, la dernière finit vers 48 s. La réflexion multiplie le temps par
  2,6 : la dernière dépasserait 60 s et recevrait un 504. Piste : réduire `LEGO_EN_ATTENTE` à 3 ou 4 si elle est activée, puis mesurer avec `scripts.mesurer_charge`.
- **Paliers 1 et 2 à remesurer après la limite, avec plusieurs passages.** Seuls 4 et 8 clients l'ont été, une fois chacun : médiane de 13,4 à 14,2 s et de 18,3 à
  15,0 s. Piste : `scripts.mesurer_charge` avec les quatre paliers, au moins trois fois, en changeant leur ordre.
- **Traçage de l'API.** Non inclus. S'il devient utile : le mettre dans l'image, activé par un réglage, sans que l'API dépende de MLflow (arrêté, les demandes
  aboutissent sans trace). À faire avant : le masquage et la durée de conservation (voir « Traçage »).

## Indexation et embeddings

- **Catalogue présent dans DuckDB et dans la table Postgres `catalogue` : décider si DuckDB reste nécessaire.** Les noms
  et les catégories sont dans les deux bases, et rien ne les resynchronise après une nouvelle ingestion
  (`charger_catalogue` échoue si la table existe). Le serveur MCP lit les deux : `get_part`, `list_colors` et `find_color` dans
  DuckDB, les autres outils dans Postgres. Piste retenue : une seule base, Postgres. Il faut y charger `colors`, réécrire ces
  trois outils, et faire lire les CSV par `indexer` et `charger_catalogue`, qui partent aujourd'hui de DuckDB.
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
- **Modèle e5 en F16 plutôt qu'en Q4.** Avec `qllama/multilingual-e5-small:q4_k_m`, deux textes différents donnaient
  le même vecteur. Piste : tester la variante F16 avant de comparer e5 à nomic.

## Recherche

Mesures sur les 40 requêtes de `requetes_recherche.jsonl` (rappel@5 / rappel@20 / MRR) : trigrammes 0,53 / 0,55 / 0,51 ;
vecteurs 0,43 / 0,45 / 0,49.

- **Les variantes imprimées noient les pièces de base.** 45 486 pièces sur 64 897 (70 %) ont un `part_num` en `pr` ou
  `pat`, et elles occupent souvent le top 5 vectoriel. Piste : les écarter par défaut, ou les regrouper avec leur pièce de base.
- **Les noms ne disent pas à quoi sert la pièce.** Les requêtes vagues échouent avec les deux stratégies (« sword »
  ne mène pas à « Bar 4L (Lightsaber Blade / Wand) »). Piste : enrichir le texte encodé (catégorie, synonymes, usage).
- **Le français : la traduction par `llama3.2:3b` (`--traduire`) abîme les dimensions.** Sur `pieces_nomic_nom_base`,
  le français passe de 0,38 à 0,81 en vecteurs et de 0,25 à 0,50 en trigrammes, mais le modèle invente
  (« 2 x 2 » → « 4 »), retire des dimensions (« Windscren 2 x 4 x 2 » → « Windscreen ») ou en ajoute (« 32x32 » →
  « 32x32 Square ») : dimensions perd 0,09 (vecteurs) et 0,20 (trigrammes). La consigne du prompt ne suffit pas.
  Piste : ne pas envoyer au LLM les requêtes sans lettres, ou vérifier côté Python que les nombres de la requête
  sont conservés dans la traduction (sinon garder la requête d'origine).
- **Modèle d'embedding multilingue : non mesuré.** Nouvelle dimension = nouvelle table, réencodage complet (environ
  23 min pour 34 431 pièces avec nomic). À comparer à la traduction sur le type français et sur les autres types.
- **Gains de la catégorie et de la traduction : non prouvés sur le total.** En rappel@5 (différences appariées, 95 %) :
  catégorie +0,02 [−0,03 ; +0,08], traduction +0,07 [−0,04 ; +0,19] sur `pieces_nomic_nomcat_base`. La traduction aide
  le français (+0,50) et nuit un peu aux dimensions (−0,08). Piste : davantage de requêtes, surtout en français.
- **Hybride écarté sur 40 requêtes ; à remesurer si le banc grandit.** Fusion des rangs : rappel@5 de 0,63 contre 0,66
  pour les vecteurs seuls ; la meilleure des deux stratégies par requête ne donnerait que 0,68. Piste : fusion
  pondérée, `poids / (60 + rang)`, à régler sur d'autres requêtes que celles du banc.
- **Le cache des traductions ignore le code autour du LLM.** Une correction dans `traduire_requete` sans changement du
  prompt relit les anciennes traductions. Piste : ne garder que la sortie brute du LLM, et corriger après la lecture.
- **Le banc mesure des requêtes traduites, alors que l'outil reçoit celles écrites par l'agent.** Le rappel@5 de 0,70 avec
  filtre ne vaut donc pas pour l'agent. Piste : remesurer sur ces dernières, en faisant écrire les 40 requêtes par l'agent.
- **Filtre de couleur : les données manquent.** DuckDB contient `colors`, `parts` et `part_categories`, mais rien ne relie
  une pièce à ses couleurs. Piste : ingérer `elements.csv` de Rebrickable (pièce, couleur), puis filtrer en SQL avant de
  classer, comme pour les dimensions. À décider : que faire d'un nom de couleur inconnu (voir « Normalisation des couleurs »).
- **Le filtre de dimensions accepte toutes les hauteurs.** « 2x4 » garde « Rock Panel 2 x 4 x 4 », classé 2e. Piste :
  comparer à un filtre strict, sur un banc plus grand : trop peu de requêtes changent sur 40 pour départager les deux.
- **Le filtre de dimensions lit tout le nom.** « 2x2 » garde « Technic Brick 4 x 4 with 2 x 2 Opening ». Piste : ne
  comparer que les premières dimensions du nom.
- **Noter la bonne famille de pièce.** « tiny round dot » renvoie des variantes imprimées de la bonne pièce (`98138`),
  comptées comme fausses. Piste : une seconde métrique par pièce de base, appliquée à toutes les stratégies.
- **L'index HNSW coûte 0,13 de rappel@5.** Sur `pieces`, la recherche exacte donne 0,56 au lieu de 0,43 avec l'index
  (le français passe de 0,00 à 0,38). Le banc mesure désormais en exact (`SET enable_indexscan = off`).
  Piste : mesurer l'index à part et régler `hnsw.ef_search` (40 par défaut), sur la table utilisée en production.
- **Rattacher les variantes à leur pièce de base au lieu de les exclure (option B).** L'index `pieces_nomic_nom_base`
  exclut les variantes `pr`/`pat` dont la base existe (option A′) : une pièce imprimée précise n'est plus trouvable.
  Piste : ingérer `part_relationships.csv` de Rebrickable (absent de DuckDB), garder toutes les pièces avec une colonne
  `base`, et dédoublonner les résultats par base. Le banc ne mesure pas ce coût : aucune réponse attendue n'est une
  variante imprimée.
- **La regex `(pr|pat)` cherche le motif n'importe où dans `part_num`.** Vérifier qu'aucune pièce de base ne contient
  `pr` ou `pat` (elle serait prise pour une variante et exclue de `pieces_nomic_nom_base` si la « base » coupée existe).

## Outillage

- **mypy ne vérifie pas le corps des fonctions non annotées.** mypy le signale par une note (« By default the bodies
  of untyped functions are not checked », `tests/test_benchmark.py:63`) : ce n'est pas un échec, mais un trou dans
  le contrôle. Piste : `check_untyped_defs = true` dans `[tool.mypy]`, puis corriger ce qu'il remonte.
- **Identité git par dossier.** L'email git global est professionnel ; ce projet est personnel.
  Piste : `includeIf "gitdir:~/perso/"` dans `~/.gitconfig`, vers un fichier qui définit l'identité personnelle.
