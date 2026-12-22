"""Mesure si le modèle choisit le bon outil et les bons arguments, sur tests/fixtures/demandes_outils.jsonl.

Usage : .venv/bin/python -m scripts.tester_choix_outil

Seule la première réponse du modèle est notée, et aucun outil n'est exécuté : Ollama suffit, sans Postgres.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lego_engine.dimensions import extraire_dimensions
from lego_engine.llm import AppelOutil
from lego_engine.ollama_chat import OllamaChat
from lego_engine.outils import OutilsCatalogue

DEMANDES = Path("tests/fixtures/demandes_outils.jsonl")
MODELE_CHAT = "llama3.2:3b"
PARAMETRES = {
    "rechercher_pieces": {"requete", "dimensions"},
    "compter_pieces": {"pieces"},
    "verifier_compatibilite": {"part_num_1", "part_num_2"},
}


def normaliser(appel: AppelOutil) -> dict[str, Any] | None:
    """Les arguments sous la forme du fichier de demandes ; None s'ils sont mal formés. `requete` est notée à part."""
    arguments = appel.arguments
    if not set(arguments) <= PARAMETRES[appel.nom]:
        return None
    try:
        if appel.nom == "rechercher_pieces":
            dimensions = arguments.get("dimensions") or None
            return {
                "dimensions": dimensions
                and (extraire_dimensions(dimensions) or dimensions)
            }
        if appel.nom == "compter_pieces":
            return {
                "pieces": {
                    str(p["part_num"]): int(p["quantite"]) for p in arguments["pieces"]
                }
            }
        return {"part_nums": sorted([arguments["part_num_1"], arguments["part_num_2"]])}
    except (TypeError, KeyError, ValueError):
        return None


def noter(demande: dict[str, Any], appels: list[AppelOutil]) -> dict[str, bool | None]:
    """Bon outil, bons arguments, bonne requête ; None quand la question ne se pose pas."""
    noms = [appel.nom for appel in appels]
    attendu = [demande["outil"]] if demande["outil"] else []
    note: dict[str, bool | None] = {
        "outil": noms == attendu,
        "arguments": None,
        "requete": None,
    }
    if not attendu or noms != attendu:
        return note
    note["arguments"] = normaliser(appels[0]) == demande["arguments"]
    if demande["outil"] == "rechercher_pieces":
        requete = str(appels[0].arguments.get("requete", "")).lower()
        note["requete"] = (
            all(mot in requete for mot in demande["mots"])
            and extraire_dimensions(requete) == demande["arguments"]["dimensions"]
        )
    return note


def main() -> None:
    # Ni encodeur ni connexion : le modèle ne lit que la signature et la docstring, et rien n'est exécuté.
    catalogue = OutilsCatalogue(None, None)  # type: ignore[arg-type]
    outils: list[Callable[..., Any]] = [
        catalogue.rechercher_pieces,
        catalogue.compter_pieces,
        catalogue.verifier_compatibilite,
    ]
    modele = OllamaChat(MODELE_CHAT)
    notes = []
    for ligne in DEMANDES.read_text(encoding="utf-8").splitlines():
        demande = json.loads(ligne)
        reponse = modele.repondre(
            [{"role": "user", "content": demande["demande"]}],
            temperature=0,
            outils=outils,
        )
        note = noter(demande, reponse.appels)
        notes.append(note)
        print(f"\n{demande['id']}. {demande['demande']}")
        for appel in reponse.appels:
            print(f"   {appel.nom}({json.dumps(appel.arguments, ensure_ascii=False)})")
        if not reponse.appels:
            print(f"   aucun outil : {reponse.texte[:150]!r}")
        print(f"   {note}")
    print()
    for critere in ("outil", "arguments", "requete"):
        valeurs = [n[critere] for n in notes if n[critere] is not None]
        print(f"{critere:<10} {sum(map(bool, valeurs))}/{len(valeurs)}")


if __name__ == "__main__":
    main()
