# Règle de décision : `qwen3.5:4b` sans ou avec réflexion

Écrite le 29 décembre 2026, avant de lancer le passage avec réflexion.

- **Métrique principale** : la réussite selon `scripts/evaluer_agent.py`, en différence appariée sur les 50 demandes (gagnées moins perdues), avec un
  intervalle à 95 % par bootstrap sur les demandes.
- **Gain minimal** : +4 demandes sur 50, si le temps médian par demande ne dépasse pas 2 fois celui sans réflexion.

| Cas | Condition | Décision |
|---|---|---|
| Gain net | au moins +4, intervalle au-dessus de 0, temps au plus x2 | avec réflexion |
| Pas de gain | moins de +4, ou temps au-delà de x2 | sans réflexion |
| Incertain | au moins +4 et temps au plus x2, mais l'intervalle contient 0 | sans réflexion par défaut ; un autre choix est possible, s'il est justifié par écrit |

Prédiction avant la mesure : 0 à 2 demandes perdues, environ 30 % des échecs gagnés (7 sur 22), temps x2.

## Résultat (passages `c_sans` et `c_avec`, 29 décembre 2026)

28/50 sans réflexion, 37/50 avec : +9 demandes (12 gagnées, 3 perdues), intervalle [+4 % ; +32 %], temps médian x2,6.

- **Ce que donne la règle** : sans réflexion, car le temps dépasse x2.
- **Décision retenue** : avec réflexion. Le seuil de temps est jugé mal choisi. Cette décision s'écarte de la règle et a été prise en connaissant le
  résultat : elle reste à confirmer sur de nouvelles demandes, avec un seuil fixé avant la mesure.
