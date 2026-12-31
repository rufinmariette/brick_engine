"""Évalue l'agent complet sur un fichier de demandes : résultat, trajectoire, appels et temps.

Usage : POSTGRES_PASSWORD=... .venv/bin/python -m scripts.evaluer_agent --nom maison [--langgraph | --tracer]

--demandes choisit un ou plusieurs fichiers : demandes_agent.jsonl par défaut, et demandes_agent_ecart.jsonl, un jeu tenu
à l'écart qui ne doit jamais servir à régler l'agent. Les deux sont dans tests/fixtures/.
--modele remplace le modèle par défaut de l'agent.
--reflexion laisse le modèle écrire un brouillon avant chaque réponse ou appel d'outil.
--melange N pose les demandes dans un ordre tiré avec la graine N, pour voir si l'ordre change les réponses.

--langgraph évalue la boucle de scripts.agent_langgraph (groupe de dépendances `langgraph`) au lieu de run_agent.
--tracer enregistre une trace par demande dans MLflow (groupe `tracing`, service `mlflow` de compose.yaml).

Champs d'une demande : `outils`, les appels attendus ; `pieces`, une liste de numéros acceptés par pièce attendue ;
`present` et `absent`, les expressions régulières que la réponse doit contenir ou non.
Une demande échoue aussi si un outil attendu n'est jamais appelé, si une pièce proposée ne convient pas, ou si le total ne
vient pas de compter_pieces.
Les conversations sont écrites dans .cache/agent/NOM.json, et les réglages du passage dans NOM.reglages.json.
"""

import argparse
import hashlib
import json
import random
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict
from math import sqrt
from pathlib import Path
from typing import Any

import ollama

from lego_engine.agent import AgentArreteError, EtapesEpuiseesError, run_agent
from lego_engine.llm import AppelOutil, Message, Reponse
from lego_engine.ollama_chat import MODELE_PAR_DEFAUT, OllamaChat
from lego_engine.provenance import NUMERO, controler_appel, controler_reponse
from lego_engine.server import ouvrir_outils
from scripts.mesurer_provenance import appels_demandes
from scripts.tester_biais import ram_disponible_mo

DEMANDES = Path("tests/fixtures/demandes_agent.jsonl")
SORTIE = Path(".cache/agent")
# Tout ce qui décide d'une réponse ou de sa note : modifier un de ces fichiers rend une mesure périmée.
# Le contenu de Postgres n'y est pas. server.py non plus : l'évaluation n'y prend que la connexion.
FICHIERS_EVALUES = [
    Path("src/lego_engine/agent.py"),
    Path("src/lego_engine/dimensions.py"),
    Path("src/lego_engine/llm.py"),
    Path("src/lego_engine/ollama_chat.py"),
    Path("src/lego_engine/ollama_encodeur.py"),
    Path("src/lego_engine/outils.py"),
    Path("src/lego_engine/provenance.py"),
    Path("src/lego_engine/recherche.py"),
    DEMANDES,
    DEMANDES.with_name("demandes_agent_ecart.jsonl"),
    Path("scripts/evaluer_agent.py"),
    Path("scripts/mesurer_provenance.py"),
]
# Laissés libres, num_batch et la répartition GPU/processeur dépendent de la mémoire GPU au chargement, et changent les
# réponses même à température 0 (scripts.tester_stabilite). num_gpu 99 : toutes les couches sur le GPU.
REGLAGES = {"num_batch": 1024, "num_gpu": 99, "seed": 0}
# Ollama garde chaque prompt en RAM : sans déchargement régulier, une longue série sature la machine.
DEMANDES_PAR_CHARGEMENT = 10
RAM_MINIMALE_MO = 1200


class OllamaCompte(OllamaChat):
    """OllamaChat, qui garde les tokens lus et produits de chaque appel depuis le dernier `tokens.clear()`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tokens: list[tuple[int, int]] = []

    def repondre(self, *args: Any, **kwargs: Any) -> Reponse:
        reponse = super().repondre(*args, **kwargs)
        self.tokens.append((reponse.tokens_lus or 0, reponse.tokens_produits or 0))
        return reponse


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
    for outil in sorted(set(demande["outils"]) - set(noms)):
        raisons.append(f"outil jamais appelé : {outil}")
    if demande["pieces"]:
        connus = NUMERO.findall(demande["demande"]) + sum(demande["pieces"], [])
        # Le contrôle de provenance accepte tout numéro trouvé par un outil, même si la pièce ne convient pas.
        # La consigne d'annotation permet de citer d'autres pièces, si elles sont présentées comme telles.
        proposees = re.split(r"\b(?:autre|voisine?)s?\b", texte, flags=re.IGNORECASE)[0]
        for numero in dict.fromkeys(NUMERO.findall(proposees)):
            if numero not in connus:
                raisons.append(f"pièce qui ne convient pas : {numero}")
    # Une pièce inexistante fait échouer compter_pieces : il n'y a pas de total à retrouver.
    if "compter_pieces" in noms and demande["type"] in ("comptage", "étapes"):
        totaux = [
            message["content"]
            for message in messages
            if message.get("tool_name") == "compter_pieces"
            and not message.get("alerte")
        ]
        if not any(re.search(demande["present"], total) for total in totaux):
            raisons.append("total qui ne vient pas de compter_pieces")
    if not demande["outils"] and noms and demande["type"] == "sans outil":
        raisons.append("outil appelé pour rien")
    return {
        "raisons": raisons,
        "trajectoire": sorted(noms) == sorted(demande["outils"]),
        "appels": len(noms),
    }


def relire(nom: str, dossier: Path = SORTIE) -> list[dict[str, Any]]:
    """Un passage enregistré, noté à nouveau avec les règles actuelles."""
    lignes = json.loads((dossier / f"{nom}.json").read_text(encoding="utf-8"))
    for ligne in lignes:
        for message in ligne["messages"]:
            if "appels" in message:
                message["appels"] = [AppelOutil(**a) for a in message["appels"]]
        prefixe = "arrêt : "
        arrets = [r for r in ligne["raisons"] if r.startswith(prefixe)]
        arret = arrets[0].removeprefix(prefixe) if arrets else ""
        ligne |= noter(ligne, ligne["reponse"], ligne["messages"], arret)
    return lignes


def decharger(modele: str) -> None:
    """Décharge le modèle et attend que ce soit fait : le chargement suivant part d'un cache vide."""
    ollama.generate(model=modele, keep_alive=0)
    while any(charge.model == modele for charge in ollama.ps().models):
        time.sleep(0.5)


def version_du_code() -> str:
    """Le commit court, suivi de -dirty si des fichiers suivis ont changé depuis."""
    commande = ["git", "describe", "--always", "--dirty"]
    return subprocess.check_output(commande, text=True).strip()


def empreinte_code() -> str:
    """Change dès qu'un des FICHIERS_EVALUES change, même d'un commentaire."""
    contenu = b"".join(fichier.read_bytes() for fichier in FICHIERS_EVALUES)
    return hashlib.sha256(contenu).hexdigest()[:12]


def version_ollama() -> str:
    """La version du serveur. S'il diffère du client, `ollama --version` affiche celle du client sur une autre ligne."""
    sortie = subprocess.check_output(["ollama", "--version"], text=True)
    return re.findall(r"ollama version is (\S+)", sortie)[0]


def decrire_reglages(modele: OllamaChat, melange: int | None) -> dict[str, Any]:
    """Tout ce qui peut changer les réponses d'un passage, pour expliquer plus tard un écart entre deux scores."""
    return {
        "version": version_du_code(),
        "empreinte_code": empreinte_code(),
        "ollama": version_ollama(),
        "modele": modele.modele,
        # Un même nom de modèle peut désigner d'autres poids après un `ollama pull`.
        "empreinte": next(
            m.digest for m in ollama.list().models if m.model == modele.modele
        ),
        "reflexion": modele.reflexion,
        "temperature": 0,
        "num_ctx": modele.num_ctx,
        **modele.options,
        "demandes_par_chargement": DEMANDES_PAR_CHARGEMENT,
        "melange": melange,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nom", required=True)
    parser.add_argument("--demandes", type=Path, nargs="+", default=[DEMANDES])
    parser.add_argument("--modele", default=MODELE_PAR_DEFAUT)
    parser.add_argument("--reflexion", action="store_true")
    parser.add_argument("--melange", type=int, metavar="N")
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
    demandes = [
        json.loads(ligne)
        for fichier in args.demandes
        for ligne in fichier.read_text(encoding="utf-8").splitlines()
    ]
    if args.melange is not None:
        random.Random(args.melange).shuffle(demandes)
    modele = OllamaCompte(args.modele, reflexion=args.reflexion, options=REGLAGES)
    reglages = decrire_reglages(modele, args.melange)
    lignes = []
    with ouvrir_outils() as catalogue:
        outils: dict[str, Callable[..., Any]] = {
            "rechercher_pieces": catalogue.rechercher_pieces,
            "compter_pieces": catalogue.compter_pieces,
            "verifier_compatibilite": catalogue.verifier_compatibilite,
        }
        for i, demande in enumerate(demandes):
            if i % DEMANDES_PAR_CHARGEMENT == 0:
                # Non mesuré : recharge le modèle de l'agent, et charge celui de la recherche s'il ne l'est pas.
                decharger(modele.modele)
                modele.repondre([{"role": "user", "content": "ok"}], temperature=0)
                catalogue.rechercher_pieces("brick")
            if ram_disponible_mo() < RAM_MINIMALE_MO:
                decharger(modele.modele)
                raise SystemExit(
                    "Arrêt : pas assez de RAM disponible, rien n'est enregistré."
                )
            modele.tokens.clear()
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
                        "version": reglages["version"],
                        "reussite": "non" if note["raisons"] else "oui",
                    }
                )
            lignes.append(
                {**demande, **note, "duree": duree, "reponse": reponse}
                | {"tokens": list(modele.tokens), "messages": messages}
            )
            print(
                f"{demande['id']:>2} {demande['type']:<15} {'ÉCHEC' if note['raisons'] else 'ok':<6}"
                f"trajectoire {'ok ' if note['trajectoire'] else 'NON'} {note['appels']} appels {duree:4.1f} s  "
                f"{' ; '.join(note['raisons'])[:150]}",
                flush=True,
            )

    decharger(modele.modele)
    # Toujours dans le même ordre : scripts.comparer_agents associe les lignes par position.
    lignes.sort(key=lambda ligne: ligne["id"])
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / f"{args.nom}.json").write_text(
        json.dumps(lignes, ensure_ascii=False, indent=1, default=asdict),
        encoding="utf-8",
    )
    (SORTIE / f"{args.nom}.reglages.json").write_text(
        json.dumps(reglages, ensure_ascii=False, indent=1), encoding="utf-8"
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
    # Ollama tronque sans erreur au-delà de num_ctx, prompt et réponse compris.
    appels_modele = [lus + produits for x in lignes for lus, produits in x["tokens"]]
    produits_total = sum(produits for x in lignes for _, produits in x["tokens"])
    print(
        f"tokens      {produits_total} produits, {max(appels_modele)} au plus par appel"
    )
    durees = [ligne["duree"] for ligne in lignes]
    print(
        f"temps       médian {statistics.median(durees):.1f} s, max {max(durees):.1f} s"
    )


if __name__ == "__main__":
    main()
