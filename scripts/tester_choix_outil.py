"""Mesure si le modèle choisit le bon outil et les bons arguments, sur tests/fixtures/demandes_outils.jsonl.

Usage : .venv/bin/python -m scripts.tester_choix_outil --passages 3 [--mcp]

Seule la première réponse du modèle est notée, et aucun outil n'est exécuté : Ollama suffit, sans Postgres.
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import ollama

from lego_engine.client_mcp import outils_mcp
from lego_engine.dimensions import extraire_dimensions
from lego_engine.llm import AppelOutil
from lego_engine.ollama_chat import MODELE_PAR_DEFAUT, OllamaChat, traduire_outils
from lego_engine.outils import OutilsCatalogue
from lego_engine.server import creer_serveur

DEMANDES = Path("tests/fixtures/demandes_outils.jsonl")
PARAMETRES = {
    "rechercher_pieces": {"requete"},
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
            # Les dimensions sur lesquelles l'outil filtrera.
            return {"dimensions": extraire_dimensions(arguments["requete"])}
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


def demandes_instables(passages: list[list[list[AppelOutil]]]) -> int:
    """Le nombre de demandes dont les appels (outil et arguments) changent d'un passage à l'autre.

    passages[p][d] est la liste des appels du passage p pour la demande d.
    """
    instables = 0
    for occurrences in zip(*passages, strict=True):
        if any(appels != occurrences[0] for appels in occurrences):
            instables += 1
    return instables


def tokens_des_outils(modele: OllamaChat, outils: Sequence[Callable[..., Any]]) -> int:
    """Le coût des schémas : l'écart de taille du prompt avec et sans outils."""
    tailles = []
    for tools in (traduire_outils(outils), []):
        reponse = ollama.chat(
            modele.modele,
            messages=[{"role": "user", "content": "ok"}],
            tools=tools,
            think=modele.reflexion,
            options={"num_ctx": modele.num_ctx, "num_predict": 1},
        )
        tailles.append(reponse.prompt_eval_count or 0)
    return tailles[0] - tailles[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modele", default=MODELE_PAR_DEFAUT)
    parser.add_argument(
        "--reflexion", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--passages", type=int, default=1)
    parser.add_argument(
        "--mcp", action="store_true", help="passer par le serveur MCP, en mémoire"
    )
    args = parser.parse_args()

    # Ni encodeur ni connexion : le modèle ne lit que la signature et la docstring, et rien n'est exécuté.
    catalogue = OutilsCatalogue(None, None)  # type: ignore[arg-type]
    source = (
        outils_mcp(creer_serveur(catalogue), list(PARAMETRES))
        if args.mcp
        else nullcontext({nom: getattr(catalogue, nom) for nom in PARAMETRES})
    )
    with source as outils:
        mesurer(args, list(outils.values()))


def mesurer(args: argparse.Namespace, outils: list[Callable[..., Any]]) -> None:
    modele = OllamaChat(args.modele, reflexion=args.reflexion)
    demandes = [
        json.loads(ligne) for ligne in DEMANDES.read_text(encoding="utf-8").splitlines()
    ]
    # Appel non mesuré : il charge le modèle en mémoire.
    modele.repondre([{"role": "user", "content": "ok"}], temperature=0, outils=outils)

    notes: list[list[dict[str, bool | None]]] = []
    appels: list[list[list[AppelOutil]]] = []
    durees = []
    vides = 0
    for passage in range(args.passages):
        print(f"\n--- Passage {passage + 1} ---")
        notes.append([])
        appels.append([])
        for demande in demandes:
            debut = time.perf_counter()
            reponse = modele.repondre(
                [{"role": "user", "content": demande["demande"]}],
                temperature=0,
                outils=outils,
            )
            durees.append(time.perf_counter() - debut)
            note = noter(demande, reponse.appels)
            notes[-1].append(note)
            appels[-1].append(reponse.appels)
            print(f"{demande['id']}. {demande['demande']}  ({durees[-1]:.1f} s)")
            for appel in reponse.appels:
                print(
                    f"   {appel.nom}({json.dumps(appel.arguments, ensure_ascii=False)})"
                )
            if not reponse.appels:
                # Une réponse vide n'est pas une abstention, même si noter la compte juste.
                vides += not reponse.texte.strip()
                print(f"   aucun outil : {reponse.texte[:150]!r}")
            print(f"   {note}", flush=True)

    print(f"\n{args.modele}, réflexion : {args.reflexion}, MCP : {args.mcp}")
    for critere in ("outil", "arguments", "requete"):
        scores = []
        for notes_passage in notes:
            valeurs = [n[critere] for n in notes_passage if n[critere] is not None]
            scores.append(f"{sum(map(bool, valeurs))}/{len(valeurs)}")
        print(f"{critere:<10} {'  '.join(scores)}")
    print(f"tokens des outils  {tokens_des_outils(modele, outils)}")
    print(f"réponses vides     {vides}/{len(durees)}")
    print(f"temps médian       {statistics.median(durees):.1f} s")
    print(f"temps maximal      {max(durees):.1f} s")
    print(f"demandes instables {demandes_instables(appels)}/{len(demandes)}")


if __name__ == "__main__":
    main()
