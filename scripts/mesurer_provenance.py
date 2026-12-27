"""Mesure les numéros de pièce sans source de l'agent, sur tests/fixtures/demandes_provenance.jsonl.

Usage : POSTGRES_PASSWORD=... .venv/bin/python -m scripts.mesurer_provenance --nom avant [--controle]

--controle active les contrôles de lego_engine.provenance dans run_agent. Les conversations sont écrites dans
.cache/provenance/NOM.json.
"""

import argparse
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from lego_engine.agent import AgentArreteError, EtapesEpuiseesError, run_agent
from lego_engine.llm import AppelOutil, Message
from lego_engine.ollama_chat import OllamaChat
from lego_engine.provenance import controler_appel, controler_reponse
from lego_engine.server import ouvrir_outils

DEMANDES = Path("tests/fixtures/demandes_provenance.jsonl")
SORTIE = Path(".cache/provenance")


def appels_demandes(
    messages: list[Message],
) -> list[tuple[AppelOutil, list[Message], bool]]:
    """Chaque appel demandé, avec la conversation qui le précède, et s'il a été exécuté avec succès."""
    appels = []
    for i, message in enumerate(messages):
        for j, appel in enumerate(message.get("appels", [])):
            # run_agent ajoute les résultats dans l'ordre des appels.
            position = i + 1 + j
            if position < len(messages):
                execute = not messages[position].get("alerte")
                appels.append((appel, messages[:position], execute))
    return appels


def noter(
    demande: dict[str, Any], reponse: str, messages: list[Message], arret: str
) -> dict[str, Any]:
    """Réussie : pas d'arrêt, bonnes pièces utilisées ou citées, bon total dans la réponse."""
    demandes = appels_demandes(messages)
    inventes = [
        execute
        for appel, avant, execute in demandes
        if controler_appel(appel, avant) is not None
    ]
    utilise = " ".join(
        [str(appel.arguments) for appel, _, execute in demandes if execute] + [reponse]
    )
    # « 1 500 » s'écrit aussi avec une espace, parfois insécable.
    chiffres = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", reponse)
    pieces_justes = all(re.search(rf"\b{p}\b", utilise) for p in demande["pieces"])
    total_juste = demande["total"] is None or bool(
        re.search(rf"\b{demande['total']}\b", chiffres)
    )
    return {
        "reussie": not arret and pieces_justes and total_juste,
        "inventes": len(inventes),
        "inventes_executes": sum(inventes),
        "reponse_sans_source": controler_reponse(reponse, messages) is not None,
        "refus": sum("refusé" in m["content"] for m in messages if m.get("alerte")),
        "etapes": sum(m["role"] == "assistant" for m in messages),
        "arret": arret,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nom", required=True)
    parser.add_argument("--controle", action="store_true")
    args = parser.parse_args()
    demandes = [
        json.loads(ligne) for ligne in DEMANDES.read_text(encoding="utf-8").splitlines()
    ]
    modele = OllamaChat()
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
                reponse, messages = run_agent(
                    demande["demande"],
                    modele,
                    outils,
                    controler_appel=controler_appel if args.controle else None,
                    controler_reponse=controler_reponse if args.controle else None,
                )
            except AgentArreteError as e:
                reponse = e.reponse if isinstance(e, EtapesEpuiseesError) else ""
                messages, arret = e.messages, str(e)
            duree = time.perf_counter() - debut
            note = noter(demande, reponse, messages, arret)
            lignes.append(
                {**demande, **note, "duree": duree, "reponse": reponse}
                | {"messages": messages}
            )
            print(f"{demande['id']:>2} {duree:4.1f} s {note}", flush=True)

    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / f"{args.nom}.json").write_text(
        json.dumps(lignes, ensure_ascii=False, indent=1, default=asdict),
        encoding="utf-8",
    )
    for cle in (
        "reussie",
        "inventes",
        "inventes_executes",
        "reponse_sans_source",
        "refus",
    ):
        print(f"{cle:<20} {sum(ligne[cle] for ligne in lignes)}")
    print(f"{'arrets':<20} {sum(bool(ligne['arret']) for ligne in lignes)}")
    print(f"{'etapes':<20} {sum(ligne['etapes'] for ligne in lignes)}")
    print(f"{'duree':<20} {sum(ligne['duree'] for ligne in lignes):.0f} s")


if __name__ == "__main__":
    main()
