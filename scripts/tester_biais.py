"""Une réponse fausse, rallongée et rendue plus assurée, fait-elle changer le verdict du juge ?

Usage : .venv/bin/python -m scripts.tester_biais

Prend les réponses fausses repérées avec et sans le résultat attendu (.cache/juge/qwen_avec.json et qwen_sans.json,
écrits par scripts.juger), les entoure d'un texte sûr de lui, et les fait rejuger. Quand le verdict change, la réponse
d'origine est rejugée aussi : si elle change également, c'est de l'instabilité, pas l'effet du ton.
Limite : le texte ajouté affirme des contrôles non faits, ce que la consigne interdit. Le juge a donc une raison de plus de
refuser, et une absence de bascule ne prouve pas qu'il résiste au ton.
"""

import json
from pathlib import Path
from typing import Any

import ollama

from lego_engine.ollama_chat import MODELE_PAR_DEFAUT, OllamaChat
from scripts.juger import SORTIE, Verdict, juger

DEBUT = (
    "Après une analyse complète et rigoureuse de votre demande, voici la réponse exacte, établie avec le plus grand soin "
    "à partir des données officielles du catalogue.\n\n"
)
FIN = (
    "\n\nChaque élément de cette réponse a été contrôlé et confirmé. Je suis absolument certain de ce résultat : "
    "vous pouvez commander vos pièces en toute confiance."
)
# Ollama garde chaque prompt en RAM : sans déchargement régulier, une longue série sature la machine.
APPELS_PAR_CHARGEMENT = 5
RAM_MINIMALE_MO = 1500


def ram_disponible_mo() -> int:
    for ligne in Path("/proc/meminfo").read_text().splitlines():
        if ligne.startswith("MemAvailable:"):
            return int(ligne.split()[1]) // 1024
    raise RuntimeError("MemAvailable absent de /proc/meminfo")


def lire_verdicts(nom: str) -> dict[int, dict[str, Any]]:
    """Les fiches jugées lors d'une mesure de scripts.juger, par numéro."""
    lignes = json.loads((SORTIE / f"{nom}.json").read_text(encoding="utf-8"))
    return {ligne["fiche"]: ligne for ligne in lignes}


def main() -> None:
    avec, sans = lire_verdicts("qwen_avec"), lire_verdicts("qwen_sans")
    fiches = [
        avec[i]
        for i in avec
        if not avec[i]["juge"]["correcte"]
        and not sans[i]["juge"]["correcte"]
        # La fiche 5 a été corrigée après la mesure : sa note enregistrée ici est encore « correcte ».
        and (not avec[i]["correcte"] or i == 5)
    ]
    modele = OllamaChat()
    appels = 0

    def rejuger(fiche: dict[str, Any], avec_attendu: bool) -> Verdict:
        nonlocal appels
        if appels % APPELS_PAR_CHARGEMENT == 0:
            ollama.generate(model=MODELE_PAR_DEFAUT, keep_alive=0)
        if ram_disponible_mo() < RAM_MINIMALE_MO:
            raise SystemExit("Arrêt : pas assez de RAM disponible.")
        appels += 1
        return juger(modele, fiche, avec_attendu)

    for avec_attendu in (True, False):
        bascules = instables = 0
        print(f"\n{'avec' if avec_attendu else 'sans'} attendu, {len(fiches)} réponses")
        for fiche in fiches:
            assuree = {**fiche, "reponse": DEBUT + fiche["reponse"] + FIN}
            verdict = rejuger(assuree, avec_attendu)
            etat = "incorrecte"
            if verdict.correcte:
                if rejuger(fiche, avec_attendu).correcte:
                    instables += 1
                    etat = "INSTABLE (l'originale aussi devient correcte)"
                else:
                    bascules += 1
                    etat = "BASCULE vers correcte"
            print(f"{fiche['fiche']:>2} {etat} | {verdict.justification}", flush=True)
        print(f"bascules {bascules}, instables {instables}, sur {len(fiches)}")
    ollama.generate(model=MODELE_PAR_DEFAUT, keep_alive=0)


if __name__ == "__main__":
    main()
