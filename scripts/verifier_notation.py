"""Compare la note du code (scripts.evaluer_agent.noter) aux notes humaines, avant et après les règles ajoutées.

Usage : .venv/bin/python -m scripts.verifier_notation    (relit .cache/agent, sans modèle ni base)

Les anciennes fiches ont servi à écrire les règles ; les nouvelles, tirées au hasard, servent à les vérifier. Une fiche
reprise des anciennes est retirée des nouvelles. « Avant » est le verdict enregistré dans la fiche (champ `code`).
"""

from typing import Any

from scripts.annoter import ANNOTATIONS, lire
from scripts.evaluer_agent import relire
from scripts.tirer_fiches import FICHES


def main() -> None:
    lots: dict[str, list[dict[str, Any]]] = {
        "anciennes (réglage)": lire(ANNOTATIONS),
        "nouvelles (vérification)": lire(FICHES),
    }
    for nom, fiches in lots.items():
        fiches = [fiche for fiche in fiches if fiche["origine"] == "aveugle"]
        for fiche in fiches:
            ligne = next(x for x in relire(fiche["passage"]) if x["id"] == fiche["id"])
            fiche["raisons"] = ligne["raisons"]
        fausses = [fiche for fiche in fiches if not fiche["correcte"]]
        justes = [fiche for fiche in fiches if fiche["correcte"]]
        print(f"\n{nom} : {len(fausses)} fausses, {len(justes)} correctes")
        print(
            f"  fausses détectées         {sum(not f['code'] for f in fausses)} -> "
            f"{sum(bool(f['raisons']) for f in fausses)}"
        )
        print(
            f"  correctes refusées à tort {sum(not f['code'] for f in justes)} -> "
            f"{sum(bool(f['raisons']) for f in justes)}"
        )
        for fiche in fiches:
            if fiche["correcte"] == bool(fiche["raisons"]):
                print(
                    f"  désaccord, fiche {fiche['fiche']} (demande {fiche['id']}) : code {fiche['raisons'] or 'ok'}, "
                    f"humain {fiche['raison'] or 'ok'}"
                )


if __name__ == "__main__":
    main()
