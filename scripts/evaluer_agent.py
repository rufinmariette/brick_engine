"""Évalue l'agent complet sur un fichier de demandes : résultat, trajectoire, appels et temps.

Usage : POSTGRES_PASSWORD=... .venv/bin/python -m scripts.evaluer_agent --nom maison [--langgraph | --tracer]

--demandes choisit le fichier : demandes_agent.jsonl par défaut, ou demandes_agent_ecart.jsonl, un jeu tenu à l'écart
qui ne doit jamais servir à régler l'agent. Les deux sont dans tests/fixtures/.
--modele remplace le modèle par défaut de l'agent.

--langgraph évalue la boucle de scripts.agent_langgraph (groupe de dépendances `langgraph`) au lieu de run_agent.
--tracer enregistre une trace par demande dans MLflow (groupe `tracing`, service `mlflow` de compose.yaml).

Champs d'une demande : `outils`, les appels attendus ; `pieces`, une liste de numéros acceptés par pièce attendue ;
`present` et `absent`, les expressions régulières que la réponse doit contenir ou non.
Les conversations sont écrites dans .cache/agent/NOM.json.
"""

import argparse
import json
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict
from math import sqrt
from pathlib import Path
from typing import Any

from lego_engine.agent import AgentArreteError, EtapesEpuiseesError, run_agent
from lego_engine.llm import Message
from lego_engine.ollama_chat import MODELE_PAR_DEFAUT, OllamaChat
from lego_engine.provenance import controler_appel, controler_reponse
from lego_engine.server import ouvrir_outils
from scripts.mesurer_provenance import appels_demandes

DEMANDES = Path("tests/fixtures/demandes_agent.jsonl")
SORTIE = Path(".cache/agent")


def intervalle_wilson(reussites: int, n: int) -> tuple[float, float]:
    """L'intervalle à 95 % d'une proportion ; reste dans [0, 1] même avec peu de demandes."""
    z = 1.96
    p = reussites / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    marge = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - marge, centre + marge


def noter(
    demande: dict[str, Any], reponse: str, messages: list[Message], arret: str
) -> dict[str, Any]:
    """Les raisons de l'échec (aucune si la demande est réussie), et si la trajectoire est celle attendue.

    Trajectoire : les mêmes outils que prévu, autant de fois, sans ordre. Un appel refusé ou en erreur compte.
    """
    appels = appels_demandes(messages)
    utilise = " ".join([str(a.arguments) for a, _, execute in appels if execute])
    # « 1 500 » s'écrit aussi avec une espace, parfois insécable.
    texte = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", reponse)
    raisons = []
    if arret:
        raisons.append(f"arrêt : {arret}")
    for acceptes in demande["pieces"]:
        if not re.search(rf"\b({'|'.join(acceptes)})\b", f"{utilise} {reponse}"):
            raisons.append(f"pièce absente : {acceptes[0]}")
    if demande["present"] and not re.search(demande["present"], texte, re.IGNORECASE):
        raisons.append("texte attendu absent")
    if demande["absent"] and re.search(demande["absent"], texte, re.IGNORECASE):
        raisons.append("texte interdit présent")
    noms = [appel.nom for appel, _, _ in appels]
    if not demande["outils"] and noms and demande["type"] == "sans outil":
        raisons.append("outil appelé pour rien")
    return {
        "raisons": raisons,
        "trajectoire": sorted(noms) == sorted(demande["outils"]),
        "appels": len(noms),
    }


def version_du_code() -> str:
    """Le commit court, suivi de -dirty si des fichiers suivis ont changé depuis."""
    commande = ["git", "describe", "--always", "--dirty"]
    return subprocess.check_output(commande, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nom", required=True)
    parser.add_argument("--demandes", type=Path, default=DEMANDES)
    parser.add_argument("--modele", default=MODELE_PAR_DEFAUT)
    # Exclusives : le traçage enveloppe run_agent, pas la boucle LangGraph.
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--langgraph", action="store_true")
    options.add_argument("--tracer", action="store_true")
    args = parser.parse_args()
    boucle = run_agent
    if args.langgraph:
        # Importé ici : évaluer run_agent ne demande pas LangGraph.
        from scripts.agent_langgraph import run_agent_langgraph

        boucle = run_agent_langgraph
    tracer = False
    if args.tracer:
        # Importé ici : évaluer sans traces ne demande pas MLflow.
        from scripts.tracage import connecter, etiqueter, run_agent_trace

        tracer = connecter()
        if tracer:
            boucle = run_agent_trace
    version = version_du_code()
    demandes = [
        json.loads(ligne)
        for ligne in args.demandes.read_text(encoding="utf-8").splitlines()
    ]
    modele = OllamaChat(args.modele)
    lignes = []
    with ouvrir_outils() as catalogue:
        outils: dict[str, Callable[..., Any]] = {
            "rechercher_pieces": catalogue.rechercher_pieces,
            "compter_pieces": catalogue.compter_pieces,
            "verifier_compatibilite": catalogue.verifier_compatibilite,
        }
        # Non mesuré : charge les deux modèles en mémoire.
        modele.repondre([{"role": "user", "content": "ok"}], temperature=0)
        catalogue.rechercher_pieces("brick")
        for demande in demandes:
            debut = time.perf_counter()
            arret = ""
            try:
                reponse, messages = boucle(
                    demande["demande"],
                    modele,
                    outils,
                    controler_appel=controler_appel,
                    controler_reponse=controler_reponse,
                )
            except AgentArreteError as e:
                reponse = e.reponse if isinstance(e, EtapesEpuiseesError) else ""
                messages, arret = e.messages, str(e)
            duree = time.perf_counter() - debut
            note = noter(demande, reponse, messages, arret)
            if tracer:
                etiqueter(
                    {
                        "evaluation": args.nom,
                        "type": demande["type"],
                        "version": version,
                        "reussite": "non" if note["raisons"] else "oui",
                    }
                )
            lignes.append(
                {**demande, **note, "duree": duree, "reponse": reponse}
                | {"messages": messages}
            )
            print(
                f"{demande['id']:>2} {demande['type']:<15} {'ÉCHEC' if note['raisons'] else 'ok':<6}"
                f"trajectoire {'ok ' if note['trajectoire'] else 'NON'} {note['appels']} appels {duree:4.1f} s  "
                f"{' ; '.join(note['raisons'])[:150]}",
                flush=True,
            )

    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / f"{args.nom}.json").write_text(
        json.dumps(lignes, ensure_ascii=False, indent=1, default=asdict),
        encoding="utf-8",
    )
    print()
    for type_demande in dict.fromkeys(ligne["type"] for ligne in lignes):
        groupe = [ligne for ligne in lignes if ligne["type"] == type_demande]
        print(
            f"{type_demande:<15} réussite {sum(not g['raisons'] for g in groupe)}/{len(groupe)}, "
            f"trajectoire {sum(g['trajectoire'] for g in groupe)}/{len(groupe)}"
        )
    reussites = sum(not ligne["raisons"] for ligne in lignes)
    bas, haut = intervalle_wilson(reussites, len(lignes))
    print(f"réussite    {reussites}/{len(lignes)} [{bas:.0%} ; {haut:.0%}]")
    print(f"trajectoire {sum(ligne['trajectoire'] for ligne in lignes)}/{len(lignes)}")
    print(f"appels      {sum(ligne['appels'] for ligne in lignes)}")
    durees = [ligne["duree"] for ligne in lignes]
    print(
        f"temps       médian {statistics.median(durees):.1f} s, max {max(durees):.1f} s"
    )


if __name__ == "__main__":
    main()
