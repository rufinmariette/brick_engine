"""Bloque un recul de l'agent, à partir de passages commités : ni Ollama ni Postgres ne sont nécessaires.

Usage : .venv/bin/python -m scripts.controler_regression

Compare evaluation/mesure.json, le passage fait avec le code actuel, à evaluation/reference.json. Les notes sont
recalculées depuis les conversations.
Bloque : une mesure périmée, des réglages différents, une demande perdue. Avertit : un temps médian très différent.

Accepter un recul : dans evaluation/reculs_acceptes.json, recopier l'empreinte affichée et donner une raison par demande,
par exemple {"empreinte_code": "1a2b3c", "demandes": {"12": "raison"}}. Elle ne vaut que pour cette empreinte.
"""

import json
import statistics
from pathlib import Path
from typing import Any

from scripts.evaluer_agent import empreinte_code, relire

DOSSIER = Path("evaluation")
RAPPORT_TEMPS_MAXIMAL = 1.5
# Les seuls réglages qui ont le droit de changer entre la référence et la mesure.
REGLAGES_LIBRES = {"version", "empreinte_code"}

Lignes = list[dict[str, Any]]


def demandes_reussies(lignes: Lignes) -> set[int]:
    return {ligne["id"] for ligne in lignes if not ligne["raisons"]}


def demandes_bloquantes(
    reference: Lignes, mesure: Lignes, acceptees: set[int]
) -> set[int]:
    """Les demandes perdues que personne n'a acceptées.

    Perdue : réussie dans la référence, et pas dans la mesure. Les demandes gagnées ne compensent rien.
    """
    reussies_ref = demandes_reussies(reference)
    reussies_mes = demandes_reussies(mesure)
    return reussies_ref - reussies_mes - acceptees


def lire_acceptees(acceptation: dict[str, Any], empreinte: str) -> set[int]:
    """Les demandes dont le recul est accepté avec une raison, pour cette version du code seulement."""
    if acceptation["empreinte_code"] != empreinte:
        return set()
    return {int(n) for n, raison in acceptation["demandes"].items() if raison}


def controler(
    reference: Lignes,
    mesure: Lignes,
    reglages_reference: dict[str, Any],
    reglages_mesure: dict[str, Any],
    acceptation: dict[str, Any],
    empreinte: str,
) -> tuple[list[str], list[str]]:
    """Les raisons de bloquer, et les avertissements. `empreinte` est celle du code actuel."""
    if reglages_mesure["empreinte_code"] != empreinte:
        return [
            "mesure périmée : le code évalué a changé depuis, il faut remesurer"
        ], []
    blocages = []
    differents = [
        cle
        for cle in reglages_reference
        if cle not in REGLAGES_LIBRES
        and reglages_reference[cle] != reglages_mesure[cle]
    ]
    if differents:
        blocages.append(
            f"réglages différents ({', '.join(differents)}) : refaire la référence"
        )
    if [x["id"] for x in reference] != [x["id"] for x in mesure]:
        blocages.append("la mesure et la référence n'ont pas les mêmes demandes")
    acceptees = lire_acceptees(acceptation, empreinte)
    perdues = demandes_bloquantes(reference, mesure, acceptees)
    if perdues:
        blocages.append(f"demandes perdues : {sorted(perdues)}")
    avertissements = []
    temps_reference, temps_mesure = (
        statistics.median(x["duree"] for x in lignes) for lignes in (reference, mesure)
    )
    rapport = temps_mesure / temps_reference
    if not 1 / RAPPORT_TEMPS_MAXIMAL <= rapport <= RAPPORT_TEMPS_MAXIMAL:
        avertissements.append(f"temps médian multiplié par {rapport:.1f}")
    return blocages, avertissements


def lire_json(nom: str) -> dict[str, Any]:
    return json.loads((DOSSIER / f"{nom}.json").read_text(encoding="utf-8"))


def main() -> None:
    reference, mesure = relire("reference", DOSSIER), relire("mesure", DOSSIER)
    empreinte = empreinte_code()
    avant, apres = demandes_reussies(reference), demandes_reussies(mesure)
    print(f"empreinte du code : {empreinte}")
    print(f"réussite : {len(avant)} -> {len(apres)} sur {len(mesure)}")
    print(f"gagnées  : {sorted(apres - avant)}")
    print(f"perdues  : {sorted(avant - apres)}")
    blocages, avertissements = controler(
        reference,
        mesure,
        lire_json("reference.reglages"),
        lire_json("mesure.reglages"),
        lire_json("reculs_acceptes"),
        empreinte,
    )
    # « ::error:: » et « ::warning:: » : GitHub affiche ces lignes en tête de la page du job.
    for texte in avertissements:
        print(f"::warning::{texte}")
    for texte in blocages:
        print(f"::error::{texte}")
    if blocages:
        raise SystemExit(1)
    print("Aucun recul non accepté.")


if __name__ == "__main__":
    main()
