"""Fait juger par un LLM les réponses de tests/fixtures/annotations_juge.jsonl, et compare ses verdicts aux notes du fichier.

Usage : .venv/bin/python -m scripts.juger --nom qwen_avec [--modele gemma3:4b] [--sans-attendu] [--lot mesure]

--lot ajustement (défaut) prend les 10 fiches qui servent à régler le prompt ; --lot mesure, les 20 autres.
--sans-attendu retire le résultat attendu du prompt, comme en usage réel.
Les résultats sont séparés selon l'origine de la note : seules les fiches « aveugle » ont une note humaine.
Les verdicts sont écrits dans .cache/juge/NOM.json. Ollama garde chaque prompt en RAM : voir docs/BACKLOG.md avant
d'enchaîner plusieurs mesures.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from lego_engine.llm import ModeleChat
from lego_engine.ollama_chat import MODELE_PAR_DEFAUT, OllamaChat
from scripts.annoter import CONSIGNE, lire

SORTIE = Path(".cache/juge")
# 5 bonnes et 5 mauvaises réponses, tirées au sort parmi les fiches pré-annotées.
AJUSTEMENT = {16, 20, 22, 24, 25, 26, 27, 28, 29, 30}


class Verdict(BaseModel):
    """Ce que le juge doit écrire. Le modèle remplit les champs dans l'ordre de leur déclaration."""

    justification: str
    correcte: bool


def rediger_prompt(fiche: dict[str, Any], avec_attendu: bool) -> str:
    """La consigne d'annotation et la fiche. Ni la note humaine, ni le modèle qui a répondu n'y figurent."""
    sections = {
        "QUESTION": fiche["demande"],
        "APPELS D'OUTILS ET RÉSULTATS": fiche["outils"] or "(aucun)",
        "NOMS AU CATALOGUE DES NUMÉROS CITÉS": fiche["noms"] or "(aucun)",
        "RÉSULTAT ATTENDU": fiche["attendu"] if avec_attendu else "(non fourni)",
        "RÉPONSE À JUGER": fiche["reponse"],
    }
    corps = "\n\n".join(f"### {titre}\n{texte}" for titre, texte in sections.items())
    return (
        "Tu contrôles la réponse d'un agent à une demande sur des pièces LEGO. "
        "La réponse est correcte seulement si elle respecte chaque ligne de cette consigne :\n\n"
        f"{CONSIGNE}\n\n{corps}\n\n"
        "Avant de conclure :\n"
        "- Pour chaque pièce proposée, vérifie que son nom au catalogue, en anglais, désigne bien le type de pièce demandé.\n"
        "- Si l'outil indique qu'une chose n'est pas vérifiée, une réponse qui l'affirme ou la nie est incorrecte.\n\n"
        "Écris une justification, qui cite la ligne de la consigne en cause s'il y a une erreur, "
        "puis ton verdict : `correcte` vaut true ou false. Ta justification fait deux phrases au plus ; "
        "cette limite ne concerne que toi, pas la réponse à juger."
    )


def juger(modele: ModeleChat, fiche: dict[str, Any], avec_attendu: bool) -> Verdict:
    """Le verdict du modèle sur une fiche. ValidationError si sa sortie ne suit pas le schéma."""
    reponse = modele.repondre(
        [{"role": "user", "content": rediger_prompt(fiche, avec_attendu)}],
        temperature=0,
        schema=Verdict.model_json_schema(),
    )
    return Verdict.model_validate_json(reponse.texte)


def mesurer(humain: list[bool], juge: list[bool]) -> dict[str, float]:
    """Compare deux listes de notes (vrai = correcte). La classe cherchée est la réponse fausse.

    Précision : nan si le juge n'a signalé aucune erreur. Kappa : nan si les deux listes ne contiennent qu'une même note.
    """
    paires = list(zip(humain, juge, strict=True))
    n = len(paires)
    reperees = paires.count((False, False))
    manquees = paires.count((False, True))
    fausses_alarmes = paires.count((True, False))
    signalees = reperees + fausses_alarmes
    accord = sum(h == j for h, j in paires) / n
    part_h, part_j = sum(humain) / n, sum(juge) / n
    hasard = part_h * part_j + (1 - part_h) * (1 - part_j)
    return {
        "reperees": reperees,
        "manquees": manquees,
        "fausses_alarmes": fausses_alarmes,
        "bien_acceptees": paires.count((True, True)),
        "rappel": reperees / (reperees + manquees),
        "precision": reperees / signalees if signalees else float("nan"),
        "kappa": (accord - hasard) / (1 - hasard) if hasard < 1 else float("nan"),
    }


def afficher(nom: str, humain: list[bool], juge: list[bool]) -> None:
    """Une ligne : matrice de confusion, rappel et précision sur les réponses fausses, kappa."""
    m = mesurer(humain, juge)
    print(
        f"{nom:<28} fausses repérées {m['reperees']}, manquées {m['manquees']} | "
        f"bonnes acceptées {m['bien_acceptees']}, fausses alarmes {m['fausses_alarmes']} | "
        f"rappel {m['rappel']:.2f} précision {m['precision']:.2f} kappa {m['kappa']:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nom", required=True)
    parser.add_argument("--modele", default=MODELE_PAR_DEFAUT)
    parser.add_argument("--sans-attendu", action="store_true")
    parser.add_argument("--lot", choices=("ajustement", "mesure"), default="ajustement")
    args = parser.parse_args()
    fiches = [
        fiche
        for fiche in lire()
        if (fiche["fiche"] in AJUSTEMENT) == (args.lot == "ajustement")
    ]
    modele = OllamaChat(args.modele)
    lignes = []
    for fiche in fiches:
        verdict = juger(modele, fiche, avec_attendu=not args.sans_attendu)
        lignes.append({**fiche, "juge": verdict.model_dump()})
        print(
            f"{fiche['fiche']:>2} {fiche['origine']:<12} note {'ok' if fiche['correcte'] else 'KO'} "
            f"juge {'ok' if verdict.correcte else 'KO'} {'   ' if fiche['correcte'] == verdict.correcte else '<<<'} "
            f"{verdict.justification}",
            flush=True,
        )
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / f"{args.nom}.json").write_text(
        json.dumps(lignes, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print()
    for origine in dict.fromkeys(ligne["origine"] for ligne in lignes):
        groupe = [ligne for ligne in lignes if ligne["origine"] == origine]
        humain = [ligne["correcte"] for ligne in groupe]
        print(f"{len(groupe)} fiches, origine : {origine}")
        afficher(args.nom, humain, [ligne["juge"]["correcte"] for ligne in groupe])
        afficher("code (noter)", humain, [ligne["code"] for ligne in groupe])
        afficher("toujours « correcte »", humain, [True] * len(groupe))


if __name__ == "__main__":
    main()
