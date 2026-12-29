"""Quels réglages d'Ollama changent les réponses du modèle, à température 0 et à entrée identique ?

Usage : .venv/bin/python -m scripts.tester_stabilite [--conditions "num_batch 512" "graine 1"]
Ollama seul, sans Postgres. Le témoin est toujours lancé.

Rejoue des appels enregistrés dans .cache/agent/maison.json (scripts.evaluer_agent) : pour chaque demande, le premier
appel au modèle et le dernier, avec les messages d'origine. Une condition change une seule chose par rapport au témoin,
et recharge le modèle. Le premier appel d'une demande précède toujours le dernier, comme dans l'agent : Ollama reprend le
dernier là où il a arrêté la lecture du premier. « derniers seuls » mesure l'effet de cette reprise.
Limite : ces demandes ont été prises parce que leur réponse avait déjà changé. Le test dit quels réglages agissent, pas
quelle part des demandes est touchée en général.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import ollama

from lego_engine.llm import AppelOutil, Message, Reponse
from lego_engine.ollama_chat import MODELE_PAR_DEFAUT, OllamaChat
from lego_engine.outils import OutilsCatalogue
from scripts.evaluer_agent import RAM_MINIMALE_MO, REGLAGES, decharger
from scripts.tester_biais import ram_disponible_mo

CONVERSATIONS = Path(".cache/agent/maison.json")
SORTIE = Path(".cache/stabilite.json")
DEMANDES = [2, 4, 7, 8, 11, 14]

ORDRE = [f"{i} {appel}" for i in DEMANDES for appel in ("premier", "dernier")]
# nom -> (réglages, appels dans l'ordre où ils sont faits)
CONDITIONS: dict[str, tuple[dict[str, int], list[str]]] = {
    "témoin": (REGLAGES, ORDRE),
    "témoin relancé": (REGLAGES, ORDRE),
    "num_batch 512": ({**REGLAGES, "num_batch": 512}, ORDRE),
    "demandes inversées": (
        REGLAGES,
        [f"{i} {appel}" for i in DEMANDES[::-1] for appel in ("premier", "dernier")],
    ),
    "derniers seuls": (REGLAGES, [f"{i} dernier" for i in DEMANDES]),
    "graine 1": ({**REGLAGES, "seed": 1}, ORDRE),
    "processeur en partie": ({**REGLAGES, "num_gpu": 24}, ORDRE),
}


def appels_a_rejouer() -> dict[str, list[Message]]:
    """Les messages lus par le modèle au premier et au dernier appel de chaque demande."""
    appels = {}
    for ligne in json.loads(CONVERSATIONS.read_text(encoding="utf-8")):
        if ligne["id"] not in DEMANDES:
            continue
        messages = ligne["messages"]
        for message in messages:
            if "appels" in message:
                message["appels"] = [AppelOutil(**a) for a in message["appels"]]
        reponses = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        appels[f"{ligne['id']} premier"] = messages[: reponses[0]]
        appels[f"{ligne['id']} dernier"] = messages[: reponses[-1]]
    return appels


def part_gpu() -> float:
    """La part du modèle en mémoire GPU, comme la colonne PROCESSOR de `ollama ps`."""
    charge = ollama.ps().models[0]
    return (charge.size_vram or 0) / (charge.size or 1)


def rejouer(
    appels: dict[str, list[Message]], options: dict[str, int], outils: list[Any]
) -> dict[str, Reponse]:
    modele = OllamaChat(options=options)
    reponses = {}
    for nom, messages in appels.items():
        if ram_disponible_mo() < RAM_MINIMALE_MO:
            decharger(MODELE_PAR_DEFAUT)
            raise SystemExit("Arrêt : pas assez de RAM disponible.")
        reponses[nom] = modele.repondre(messages, temperature=0, outils=outils)
    return reponses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    args = parser.parse_args()
    # Ni encodeur ni connexion : le modèle ne lit que la signature et la docstring, et rien n'est exécuté.
    catalogue = OutilsCatalogue(None, None)  # type: ignore[arg-type]
    outils = [
        catalogue.rechercher_pieces,
        catalogue.compter_pieces,
        catalogue.verifier_compatibilite,
    ]
    appels = appels_a_rejouer()
    resultats: dict[str, dict[str, Reponse]] = {}
    for condition in ["témoin", *(c for c in args.conditions if c != "témoin")]:
        options, noms = CONDITIONS[condition]
        decharger(MODELE_PAR_DEFAUT)
        debut = time.perf_counter()
        resultats[condition] = rejouer(
            {nom: appels[nom] for nom in noms}, options, outils
        )
        duree = time.perf_counter() - debut
        temoin = resultats["témoin"]
        # Texte et appels d'outils ; les nombres de tokens ne comptent pas.
        changes = [
            nom
            for nom, reponse in resultats[condition].items()
            if (reponse.texte, reponse.appels)
            != (temoin[nom].texte, temoin[nom].appels)
        ]
        print(
            f"{condition:<21} {len(changes):>2}/{len(noms)} changés, GPU {part_gpu():.0%}, "
            f"{duree:.0f} s, RAM {ram_disponible_mo()} Mo  {', '.join(changes)}",
            flush=True,
        )
    decharger(MODELE_PAR_DEFAUT)
    SORTIE.write_text(
        json.dumps(resultats, ensure_ascii=False, indent=1, default=vars),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
