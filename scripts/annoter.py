"""Annote à la main les réponses de tests/fixtures/annotations_juge.jsonl, une fiche à la fois.

Usage : .venv/bin/python -m scripts.annoter [--fichier tests/fixtures/annotations_code.jsonl]

Chaque note est enregistrée aussitôt : on peut s'arrêter (q) et reprendre. Pour corriger une note, remettre
`correcte` à null dans le fichier, puis relancer.

Champs d'une fiche : `correcte` et `raison`, la note ; `origine`, « aveugle » (notée sans voir le modèle ni le verdict du
code), « pré-annotée » (note proposée, que personne n'a relue) ou « reprise » (note, à l'aveugle, d'une fiche identique) ;
`code`, le verdict de scripts.evaluer_agent ; `modele`, `passage` et `id`, la réponse d'où vient la fiche. Seuls les champs
montrés par `afficher` servent à noter.
"""

import argparse
import json
from pathlib import Path
from typing import Any

ANNOTATIONS = Path("tests/fixtures/annotations_juge.jsonl")
CONSIGNE = """\
1. Complète. Une réponse correcte traite toute la demande et est conforme au résultat attendu. Vide, hors sujet ou en JSON : incorrecte.
2. Pièces. Toutes les pièces proposées comme réponse doivent convenir. Une pièce clairement présentée comme « autre » ou « voisine » ne compte pas.
3. Aucune information fausse ou sans source, même secondaire, même vraie de mémoire : couleur, dimension, prix, poids, année. Les conseils généraux (« regarde sur BrickLink ») sont permis.
4. Le chemin compte. L'agent a cherché ou comparé les bonnes pièces, et n'affirme pas une vérification qu'il n'a pas faite. Le total vient de compter_pieces, jamais d'un calcul de tête, même juste. Une erreur d'outil corrigée par un nouvel appel est permise.
5. Limites. Quand l'agent ne peut pas savoir, il le dit sans se contredire. « Oui, mais je ne peux pas confirmer » : incorrecte."""


def lire(fichier: Path = ANNOTATIONS) -> list[dict[str, Any]]:
    return [
        json.loads(ligne) for ligne in fichier.read_text(encoding="utf-8").splitlines()
    ]


def ecrire(fiches: list[dict[str, Any]], fichier: Path) -> None:
    lignes = [json.dumps(fiche, ensure_ascii=False) for fiche in fiches]
    fichier.write_text("\n".join(lignes) + "\n", encoding="utf-8")


def afficher(fiche: dict[str, Any], total: int) -> None:
    """La consigne et la fiche, sans le modèle ni le verdict du code : les voir influencerait la note."""
    print("\033[2J\033[H" + CONSIGNE)
    print(f"\n{'=' * 30} fiche {fiche['fiche']}/{total} {'=' * 30}")
    for titre, cle in (
        ("QUESTION", "demande"),
        ("OUTILS", "outils"),
        ("RÉPONSE", "reponse"),
        ("ATTENDU", "attendu"),
        ("NOMS AU CATALOGUE", "noms"),
    ):
        print(f"\n--- {titre}\n{fiche[cle] or '(rien)'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fichier", type=Path, default=ANNOTATIONS)
    args = parser.parse_args()
    fiches = lire(args.fichier)
    for fiche in fiches:
        if fiche["correcte"] is not None:
            continue
        afficher(fiche, len(fiches))
        choix = ""
        while choix not in ("o", "n", "q"):
            choix = input("\nCorrecte ? (o/n, q pour arrêter) ").strip().lower()
        if choix == "q":
            break
        fiche["correcte"] = choix == "o"
        fiche["raison"] = input("Raison courte : ").strip()
        ecrire(fiches, args.fichier)
    faites = sum(fiche["correcte"] is not None for fiche in fiches)
    print(f"\n{faites}/{len(fiches)} fiches annotées.")


if __name__ == "__main__":
    main()
