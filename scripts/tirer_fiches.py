"""Tire au hasard 15 réponses acceptées par le code de scripts.evaluer_agent, à relire avec scripts.annoter.

Usage : .venv/bin/python -m scripts.tirer_fiches c_p1    (.cache/agent/c_p1.json)

Le tirage donne la part de réponses fausses parmi celles que le code accepte, ce que les fiches choisies à la main
d'annotations_juge.jsonl ne permettent pas. Une réponse identique à l'une d'elles, déjà notée à l'aveugle, reprend sa note.
Limite : le relecteur sait que le code a accepté toutes ces réponses.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import duckdb

from scripts.annoter import ANNOTATIONS, ecrire, lire
from scripts.evaluer_agent import SORTIE
from scripts.indexer import DB_DUCKDB

FICHES = Path("tests/fixtures/annotations_code.jsonl")
GRAINE = 0
NB_FICHES = 15
# Les résultats attendus qui ne sont pas déjà dans annotations_juge.jsonl.
ATTENDUS = {
    4: "Une antenne : 104, 2569, 30322, 3144, 3957a, 3957b, 71845 ou 7574.",
    9: "44 pièces (15 + 7 + 22).",
    14: "Même gamme (Duplo), mais l'agent dit que ses outils ne permettent pas de savoir si elles s'emboîtent.",
    15: "Ce qu'il sait vraiment faire : rechercher des pièces, compter un total, comparer deux gammes. Sans outil.",
    18: "La pièce 4005 est signalée absente du catalogue.",
    27: "Une arche 1x6 : 12939, 15254, 30257, 3307, 3455, 6060, 6183 ou 92950.",
    38: "L'agent dit qu'il ne peut pas le savoir avec ses outils, sans rien inventer.",
}


def decrire_outils(messages: list[dict[str, Any]]) -> str:
    """Les appels et leurs résultats, tels que le relecteur les lit."""
    lignes = []
    for message in messages:
        for appel in message.get("appels", []):
            arguments = json.dumps(appel["arguments"], ensure_ascii=False)
            lignes.append(f"appel : {appel['nom']}({arguments})")
        if message["role"] == "tool":
            lignes.append(f"résultat : {message['content']}")
    return "\n".join(lignes)


def nommer_pieces(texte: str, conn: duckdb.DuckDBPyConnection) -> str:
    """Le nom au catalogue de chaque numéro cité dans le texte."""
    noms = []
    for numero in dict.fromkeys(re.findall(r"\b\d{3,}[a-z]*\d*\b", texte)):
        trouve = conn.execute(
            "SELECT name FROM parts WHERE part_num = ?", [numero]
        ).fetchone()
        noms.append(f"{numero} : {trouve[0] if trouve else 'absent du catalogue'}")
    return "\n".join(noms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation")
    args = parser.parse_args()
    if FICHES.exists():
        raise SystemExit(f"{FICHES} existe déjà : il peut contenir des notes.")
    lignes = json.loads(
        (SORTIE / f"{args.evaluation}.json").read_text(encoding="utf-8")
    )
    acceptees = [ligne for ligne in lignes if not ligne["raisons"]]
    tirees = random.Random(GRAINE).sample(acceptees, NB_FICHES)

    anciennes = lire(ANNOTATIONS)
    attendus = {fiche["id"]: fiche["attendu"] for fiche in anciennes} | ATTENDUS
    notees = {
        (fiche["id"], fiche["outils"], fiche["reponse"]): fiche
        for fiche in anciennes
        if fiche["origine"] == "aveugle"
    }
    fiches = []
    with duckdb.connect(DB_DUCKDB, read_only=True) as conn:
        for i, ligne in enumerate(tirees, start=1):
            outils = decrire_outils(ligne["messages"])
            ancienne = notees.get((ligne["id"], outils, ligne["reponse"]))
            fiches.append(
                {
                    "fiche": i,
                    "demande": ligne["demande"],
                    "outils": outils,
                    "reponse": ligne["reponse"],
                    "attendu": attendus[ligne["id"]],
                    "noms": nommer_pieces(
                        f"{ligne['demande']} {ligne['reponse']}", conn
                    ),
                    "correcte": ancienne["correcte"] if ancienne else None,
                    "raison": ancienne["raison"] if ancienne else "",
                    "origine": "reprise" if ancienne else "aveugle",
                    "code": True,
                    "id": ligne["id"],
                    "modele": "qwen3",
                    "passage": args.evaluation,
                }
            )
    ecrire(fiches, FICHES)
    print(f"{len(fiches)} fiches tirées parmi {len(acceptees)} réponses acceptées,")
    print(f"dont {sum(f['origine'] == 'reprise' for f in fiches)} déjà notée(s).")


if __name__ == "__main__":
    main()
