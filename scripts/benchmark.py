"""Banc d'essai : chaque version de prompt sur chaque cas, avec cache disque."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from lego_engine.extraction import ReponseInvalideError, generate_reply
from lego_engine.ollama_chat import OllamaChat
from lego_engine.scoring import POIDS, notes_par_champ, score
from lego_engine.specification import Specification

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "tests" / "fixtures" / "cases.jsonl"
PROMPTS = ROOT / "src/lego_engine/prompts"
CACHE = ROOT / ".cache" / "bench"


def charger_cas() -> list[dict]:
    lignes = CASES.read_text(encoding="utf-8").splitlines()
    return [json.loads(ligne) for ligne in lignes if ligne.strip()]


def empreinte_schema() -> str:
    """Empreinte du schéma imposé au modèle (schema=). Les règles du validateur n'y figurent pas : --no-cache."""
    brut = json.dumps(Specification.model_json_schema(), sort_keys=True)
    return hashlib.sha256(brut.encode("utf-8")).hexdigest()


def cle_cache(modele: str, version: str, description: str, max_attempts: int) -> str:
    # Le texte du prompt (et non son nom) entre dans la clé : modifier v2.txt invalide son cache.
    # Le schéma aussi : retirer un champ de Specification ne doit pas faire relire une ancienne réponse.
    prompt = (PROMPTS / f"{version}.txt").read_text(encoding="utf-8")
    brut = json.dumps(
        [modele, prompt, description, max_attempts, empreinte_schema()],
        ensure_ascii=False,
    )
    return hashlib.sha256(brut.encode("utf-8")).hexdigest()


def executer(
    modele: str,
    version: str,
    cas: dict,
    max_attempts: int = 3,
    utiliser_cache: bool = True,
) -> dict:
    """Un appel, ou son résultat en cache. Une erreur réseau n'est PAS attrapée : elle arrête le banc.

    Avec utiliser_cache=False, le résultat enregistré est ignoré, puis remplacé par le nouveau.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    fichier = (
        CACHE / f"{cle_cache(modele, version, cas['description'], max_attempts)}.json"
    )
    if utiliser_cache and fichier.exists():
        return json.loads(fichier.read_text(encoding="utf-8"))
    debut = time.perf_counter()
    try:
        spec, essais = generate_reply(
            cas["description"],
            OllamaChat(modele),
            prompt_version=version,
            max_attempts=max_attempts,
        )
        resultat = {"spec": spec.model_dump(), "tentatives": essais}
    except ReponseInvalideError as erreur:
        # On garde le texte brut de la dernière réponse : c'est lui qui explique pourquoi la validation a échoué.
        resultat = {
            "spec": None,
            "tentatives": max_attempts,
            "reponse_brute": erreur.reponse_brute,
        }
    resultat["duree_s"] = time.perf_counter() - debut
    fichier.write_text(json.dumps(resultat, ensure_ascii=False), encoding="utf-8")
    return resultat


def message_validation(reponse_brute: str | None) -> str:
    """Le message de validation d'une réponse brute, sous la forme « champ: message » que le modèle reçoit à la reprise."""
    if reponse_brute is None:
        return "(inconnu)"
    try:
        Specification.model_validate_json(reponse_brute)
    except ValidationError as e:
        return " ; ".join(
            f"{'.'.join(str(partie) for partie in erreur['loc'])}: {erreur['msg']}"
            for erreur in e.errors()
        )
    return "(la réponse est valide avec le validateur actuel)"


CHAMPS_TEXTE = ("couleurs", "particularites", "alertes")


def aligner_a_gauche(largeur: int):
    """Formateur pandas : complète un texte avec des espaces à droite, jusqu'à la largeur de sa colonne."""
    return lambda texte: f"{texte:<{largeur}}"


def texte_champ(spec, nom: str) -> str:
    """Le contenu d'un champ sur une ligne, pour comparer l'obtenu et l'attendu à l'œil (None : réponse en échec)."""
    if spec is None:
        return "(échec)"
    if nom == "couleurs":
        valeurs = [
            f"{c.partie}={c.couleur}" if c.partie else c.couleur for c in spec.couleurs
        ]
    else:
        valeurs = getattr(spec, nom)
    return " | ".join(valeurs) or "-"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modele", default="llama3.2:3b")
    parser.add_argument("--versions", nargs="+", default=["v4"])
    parser.add_argument(
        "--holdout", action="store_true", help="inclure les cas réservés"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="ignorer le cache et le réécrire"
    )
    args = parser.parse_args()

    cas_utilises = [c for c in charger_cas() if args.holdout or not c["holdout"]]
    lignes = []
    echecs = []
    comparaisons = []
    for version in args.versions:
        for cas in cas_utilises:
            r = executer(args.modele, version, cas, utiliser_cache=not args.no_cache)
            if r["spec"] is None:
                # Les échecs enregistrés avant l'ajout de reponse_brute n'ont pas cette clé.
                brute = r.get("reponse_brute")
                echecs.append(
                    {
                        "version": version,
                        "id": cas["id"],
                        "erreur": message_validation(brute),
                        "reponse_brute": brute
                        or "(non enregistrée : vider .cache/bench/)",
                    }
                )
            spec = Specification(**r["spec"]) if r["spec"] else None
            attendu = Specification(**cas["attendu"])
            plages = cas.get(
                "plages_mm"
            )  # description vague : une plage acceptable, pas une valeur exacte
            notes = score(spec, attendu, plages)
            # Pas de note par champ si la réponse a échoué : nan, que mean() ignore. La précision se lit
            # alors sur les cas valides seulement, et la fiabilité (niveau1) est mesurée à part.
            champs = notes_par_champ(spec, attendu, plages) if spec is not None else {}
            lignes.append(
                {
                    "version": version,
                    "id": cas["id"],
                    "tentatives": r["tentatives"],
                    "premier_coup": r["spec"] is not None and r["tentatives"] == 1,
                    "duree_s": r["duree_s"],
                    **notes,
                    **{f"champ_{nom}": champs.get(nom, float("nan")) for nom in POIDS},
                }
            )
            comparaison = {
                "version": version,
                "id": cas["id"],
                "écarts": ", ".join(
                    nom for nom in CHAMPS_TEXTE if champs.get(nom, 0.0) < 1
                )
                or "-",
            }
            for nom in CHAMPS_TEXTE:
                comparaison[f"{nom} obtenu"] = texte_champ(spec, nom)
                comparaison[f"{nom} attendu"] = texte_champ(attendu, nom)
            comparaisons.append(comparaison)

    df = pd.DataFrame(lignes)
    print(
        df.groupby("version")
        .agg(
            n=("id", "count"),
            niveau1=("niveau1", "mean"),
            niveau2=("niveau2", "mean"),
            niveau3=("niveau3", "mean"),
            premier_coup=("premier_coup", "mean"),
            tentatives=("tentatives", "mean"),
            duree_s=("duree_s", "mean"),
        )
        .round(2)
    )

    print("\nNote moyenne par champ (cas valides uniquement) :")
    colonnes = [f"champ_{nom}" for nom in POIDS]
    par_champ = df.groupby("version")[colonnes].mean().round(2).T
    par_champ.index = [nom.removeprefix("champ_") for nom in par_champ.index]
    print(par_champ.to_string())
    valides = (
        df[df["niveau1"]]
        .groupby("version")["id"]
        .count()
        .reindex(par_champ.columns, fill_value=0)
    )
    totaux = df.groupby("version")["id"].count()
    print(
        "Cas valides : "
        + " · ".join(f"{v} {valides[v]}/{totaux[v]}" for v in par_champ.columns)
    )

    print(
        "\nObtenu / attendu par cas (colonne « écarts » : champs dont la note est inférieure à 1) :"
    )
    tableau = pd.DataFrame(comparaisons)
    # pandas aligne les textes à droite : on les aligne à gauche, pour que obtenu et attendu se lisent en colonnes.
    gauche = {
        col: aligner_a_gauche(tableau[col].str.len().max())
        for col in tableau.columns
        if not pd.api.types.is_numeric_dtype(tableau[col])
    }
    print(
        tableau.to_string(
            index=False, max_colwidth=None, justify="left", formatters=gauche
        )
    )

    if echecs:
        print(f"\nRéponses en échec ({len(echecs)}) :")
        # Pas de troncature : la fin de la réponse (les alertes) est justement ce qu'on cherche à lire.
        print(pd.DataFrame(echecs).to_string(index=False, max_colwidth=None))


if __name__ == "__main__":
    main()
