"""Évalue l'agent sans et avec réflexion, écrit rapports/NOM.md et enregistre un run MLflow par configuration.

Usage : POSTGRES_LECTURE_PASSWORD=... .venv/bin/python -m scripts.rapport --nom r1 [--reutiliser c_sans c_avec]

Sans --reutiliser, lance les deux passages (environ 10 min) et les nomme NOM_sans et NOM_avec. Avec, relit deux passages
existants de .cache/agent, sans puis avec réflexion : ni Postgres ni Ollama ne sont nécessaires.
--bruit donne les passages d'une même configuration, à comparer entre eux.

MLflow (groupe `tracing`, service `mlflow` de compose.yaml) : expérience `evaluation-agent`. Le rapport est écrit avant
l'envoi : si MLflow est éteint, la commande échoue mais le rapport existe.
"""

import argparse
import hashlib
import inspect
import json
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import requests

from scripts.annoter import lire
from scripts.comparer import intervalle_bootstrap
from scripts.comparer_agents import p_mcnemar
from scripts.evaluer_agent import DEMANDES, SORTIE, intervalle_wilson, noter, relire
from scripts.tirer_fiches import FICHES
from scripts.tracage import ADRESSE, mlflow

RAPPORTS = Path("rapports")
EXPERIENCE = "evaluation-agent"
FICHIERS = [DEMANDES, DEMANDES.with_name("demandes_agent_ecart.jsonl")]
# docs/decision_reflexion.md
GAIN_MINIMAL = 4
RAPPORT_TEMPS_MAXIMAL = 2

Lignes = list[dict[str, Any]]


def decider(gain: int, bas: float, rapport_temps: float) -> str:
    """La règle de docs/decision_reflexion.md. `bas` est la borne basse de l'intervalle sur l'écart de réussite."""
    if gain < GAIN_MINIMAL or rapport_temps > RAPPORT_TEMPS_MAXIMAL:
        return "sans réflexion"
    if bas <= 0:
        return "incertain, sans réflexion par défaut"
    return "avec réflexion"


def reussites(lignes: Lignes) -> int:
    return sum(not ligne["raisons"] for ligne in lignes)


def temps_median(lignes: Lignes) -> float:
    return statistics.median(ligne["duree"] for ligne in lignes)


def proportion(k: int, n: int) -> str:
    bas, haut = intervalle_wilson(k, n)
    return f"{k}/{n} ({k / n:.0%}) [{bas:.0%} ; {haut:.0%}]"


def tableau(entetes: Sequence[str], rangees: Sequence[Sequence[Any]]) -> str:
    lignes = [entetes, ["---"] * len(entetes), *rangees]
    return "\n".join("| " + " | ".join(map(str, ligne)) + " |" for ligne in lignes)


def tokens(lignes: Lignes) -> tuple[float, int]:
    """Les tokens produits par demande (médiane), et le plus gros appel au modèle, prompt et réponse compris."""
    produits = [sum(p for _, p in ligne["tokens"]) for ligne in lignes]
    return statistics.median(produits), max(
        lus + p for ligne in lignes for lus, p in ligne["tokens"]
    )


def lire_reglages(passage: str) -> dict[str, Any]:
    return json.loads((SORTIE / f"{passage}.reglages.json").read_text("utf-8"))


def section_reglages(sans: dict[str, Any], avec: dict[str, Any]) -> str:
    rangees = [[cle, sans[cle], avec[cle]] for cle in sans]
    return tableau(["Réglage", "Sans réflexion", "Avec réflexion"], rangees)


def section_scores(sans: Lignes, avec: Lignes) -> str:
    rangees = [["**Total**", *(proportion(reussites(x), len(x)) for x in (sans, avec))]]
    for type_demande in dict.fromkeys(ligne["type"] for ligne in sans):
        groupes = [
            [ligne for ligne in x if ligne["type"] == type_demande]
            for x in (sans, avec)
        ]
        rangees.append(
            [type_demande, *(proportion(reussites(g), len(g)) for g in groupes)]
        )
    return tableau(["Type", "Sans réflexion", "Avec réflexion"], rangees)


def section_bruit(noms: list[str]) -> str:
    passages = [relire(nom) for nom in noms]
    par_demande = list(zip(*passages, strict=True))
    textes = sum(len({x["reponse"] for x in lignes}) > 1 for lignes in par_demande)
    verdicts = sum(
        len({not x["raisons"] for x in lignes}) > 1 for lignes in par_demande
    )
    return (
        f"Passages {', '.join(noms)}, sans réflexion : {textes} demandes sur {len(par_demande)} changent de texte, "
        f"{verdicts} de verdict. La stabilité avec réflexion se lit en comparant deux rapports."
    )


def section_comparaison(sans: Lignes, avec: Lignes) -> str:
    ecarts = np.array(
        [
            bool(a["raisons"]) - bool(b["raisons"])
            for a, b in zip(sans, avec, strict=True)
        ],
        dtype=int,
    )
    bas, haut = intervalle_bootstrap(ecarts)
    gagnees = [a["id"] for a, e in zip(sans, ecarts, strict=True) if e > 0]
    perdues = [a["id"] for a, e in zip(sans, ecarts, strict=True) if e < 0]
    rapport_temps = temps_median(avec) / temps_median(sans)
    (produits_sans, max_sans), (produits_avec, max_avec) = tokens(sans), tokens(avec)
    mesures = tableau(
        ["Mesure", "Sans", "Avec", "Écart"],
        [
            [
                "Réussite",
                reussites(sans),
                reussites(avec),
                f"{ecarts.sum():+d} ({ecarts.mean():+.0%}) [{bas:+.0%} ; {haut:+.0%}]",
            ],
            [
                "Temps médian",
                f"{temps_median(sans):.1f} s",
                f"{temps_median(avec):.1f} s",
                f"x{rapport_temps:.1f}",
            ],
            [
                "Tokens produits, médiane",
                f"{produits_sans:.0f}",
                f"{produits_avec:.0f}",
                f"x{produits_avec / produits_sans:.1f}",
            ],
            ["Plus gros appel, en tokens", max_sans, max_avec, ""],
        ],
    )
    return f"""{mesures}

- Demandes gagnées ({len(gagnees)}) : {", ".join(map(str, gagnees)) or "aucune"}.
- Demandes perdues ({len(perdues)}) : {", ".join(map(str, perdues)) or "aucune"}.
- Test exact de McNemar : p = {p_mcnemar(len(gagnees), len(perdues)):.2f}. Intervalle : bootstrap sur les demandes.
- **La règle écrite avant la mesure donne : {decider(int(ecarts.sum()), bas, rapport_temps)}.** Règle et décision retenue :
  `docs/decision_reflexion.md`."""


def section_echecs(sans: Lignes, avec: Lignes) -> str:
    rangees = []
    for a, b in zip(sans, avec, strict=True):
        if a["raisons"] or b["raisons"]:
            causes = [
                " ; ".join(x["raisons"]).replace("|", "/")[:160] or "ok" for x in (a, b)
            ]
            rangees.append([a["id"], a["demande"], *causes])
    return tableau(["N°", "Demande", "Sans réflexion", "Avec réflexion"], rangees)


def section_limites(nb_demandes: int) -> str:
    """Relit aussi le passage dont viennent les fiches, dans .cache/agent."""
    fiches = lire(FICHES)
    fausses = [f for f in fiches if not f["correcte"]]
    # Une note corrigée à la deuxième lecture garde la mention « note initiale » dans sa raison.
    a_l_aveugle = [f for f in fausses if "note initiale" not in f["raison"]]
    acceptees = []
    for fiche in fiches:
        if fiche["origine"] == "aveugle":
            passage = relire(fiche["passage"])
            ligne = next(x for x in passage if x["id"] == fiche["id"])
            if ligne["raisons"]:
                continue
        acceptees.append(fiche)
    restantes = sum(not f["correcte"] for f in acceptees)
    return f"""- **Le code accepte des réponses fausses.** {len(fiches)} réponses sans réflexion, tirées au hasard parmi les acceptées, ont été relues.
  Avant les dernières règles : {proportion(len(fausses), len(fiches))} fausses, dont {len(a_l_aveugle)} seulement repérée(s) à la première lecture, à l'aveugle.
  La deuxième lecture ne l'était plus. Après : {proportion(restantes, len(acceptees))}. Rien n'a été relu avec réflexion.
- **Le code ne vérifie pas les phrases libres** : une description ou un usage inventés passent, comme un emboîtement supposé.
- **Le score vaut pour ces réglages.** Avec ceux qu'Ollama avait choisis le 28 décembre au soir, 3 verdicts sur 50 étaient différents.
- **Une stabilité parfaite n'enlève rien à l'incertitude** : l'intervalle vient des {nb_demandes} demandes, pas des passages.
- Plusieurs échecs ont été lus en écrivant les règles de notation. Régler l'agent dessus demanderait de nouvelles demandes."""


def rediger(nom: str, passages: list[str], bruit: list[str]) -> str:
    sans, avec = (relire(passage) for passage in passages)
    # Le score change aussi quand les règles changent, sans que l'agent ait bougé.
    notation = hashlib.sha256(inspect.getsource(noter).encode()).hexdigest()[:8]
    return f"""# Évaluation de l'agent : {nom}

Passages `{passages[0]}` et `{passages[1]}`, notés le {time.strftime("%d/%m/%Y à %H:%M")}. Empreinte des règles de notation : `{notation}`.

## Réglages

{section_reglages(*(lire_reglages(passage) for passage in passages))}

## Réussite, avec un intervalle à 95 %

{section_scores(sans, avec)}

## Bruit entre passages

{section_bruit(bruit)}

## Sans ou avec réflexion

{section_comparaison(sans, avec)}

## Échecs et causes

{section_echecs(sans, avec)}

## Limites

{section_limites(len(sans))}
"""


def enregistrer_run(nom: str, passage: str, rapport: Path) -> None:
    """Un run MLflow : réglages, mesures, rapport joint. Par l'API HTTP, car mlflow-tracing ne sait pas créer de run."""
    mlflow.set_tracking_uri(ADRESSE)
    experience = mlflow.set_experiment(EXPERIENCE).experiment_id
    lignes = relire(passage)
    reglages = lire_reglages(passage)
    produits, plus_gros_appel = tokens(lignes)
    mesures = {
        "reussite": reussites(lignes) / len(lignes),
        "temps_median_s": temps_median(lignes),
        "tokens_produits_median": produits,
        "plus_gros_appel_tokens": plus_gros_appel,
    }
    maintenant = int(time.time() * 1000)

    def appeler(chemin: str, corps: dict[str, Any]) -> dict[str, Any]:
        url = f"{ADRESSE}/api/2.0/mlflow/runs/{chemin}"
        reponse = requests.post(url, json=corps, timeout=10)
        reponse.raise_for_status()
        return reponse.json()

    run = appeler(
        "create",
        {
            "experiment_id": experience,
            "run_name": f"{nom} : {passage}",
            "start_time": maintenant,
        },
    )["run"]["info"]
    appeler(
        "log-batch",
        {
            "run_id": run["run_id"],
            "params": [{"key": c, "value": str(v)} for c, v in reglages.items()],
            "metrics": [
                {"key": c, "value": v, "timestamp": maintenant}
                for c, v in mesures.items()
            ],
        },
    )
    dossier = run["artifact_uri"].removeprefix("mlflow-artifacts:/")
    requests.put(
        f"{ADRESSE}/api/2.0/mlflow-artifacts/artifacts/{dossier}/{rapport.name}",
        data=rapport.read_bytes(),
        timeout=10,
    ).raise_for_status()
    appeler(
        "update",
        {"run_id": run["run_id"], "status": "FINISHED", "end_time": maintenant},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nom", required=True)
    parser.add_argument("--reutiliser", nargs=2, metavar=("SANS", "AVEC"))
    parser.add_argument("--bruit", nargs="+", default=["c_p1", "c_p2", "c_p3"])
    args = parser.parse_args()
    passages = args.reutiliser or [f"{args.nom}_sans", f"{args.nom}_avec"]
    if not args.reutiliser:
        for passage, options in zip(passages, ([], ["--reflexion"]), strict=True):
            commande = [sys.executable, "-m", "scripts.evaluer_agent", "--nom", passage]
            demandes = ["--demandes", *map(str, FICHIERS)]
            subprocess.run([*commande, *demandes, *options], check=True)
    RAPPORTS.mkdir(exist_ok=True)
    rapport = RAPPORTS / f"{args.nom}.md"
    rapport.write_text(rediger(args.nom, passages, args.bruit), encoding="utf-8")
    print(f"\n{rapport}")
    for passage in passages:
        enregistrer_run(args.nom, passage, rapport)
    print(f"{ADRESSE}, expérience {EXPERIENCE}")


if __name__ == "__main__":
    main()
