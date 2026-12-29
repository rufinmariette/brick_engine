"""Compare deux évaluations de scripts.evaluer_agent, demande par demande.

Usage : .venv/bin/python -m scripts.comparer_agents maison langgraph
"""

import argparse
from math import comb
from typing import Any

import numpy as np

from scripts.comparer import intervalle_bootstrap
from scripts.evaluer_agent import relire


def p_mcnemar(gagnees: int, perdues: int) -> float:
    """Test exact : si les deux agents se valent, une demande qui change va dans un sens ou l'autre à pile ou face."""
    n = gagnees + perdues
    queue = sum(comb(n, k) for k in range(min(gagnees, perdues) + 1)) / 2**n
    return min(1.0, 2 * queue)


def appels(ligne: dict[str, Any]) -> list[Any]:
    """Les appels d'outils (nom et arguments), dans l'ordre."""
    return [appel for m in ligne["messages"] for appel in m.get("appels", [])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("autre")
    args = parser.parse_args()
    # Notés à nouveau : deux passages d'avant et d'après un changement des règles restent comparables.
    reference, autre = relire(args.reference), relire(args.autre)
    paires = list(zip(reference, autre, strict=True))
    ecarts = np.array([(not b["raisons"]) - (not a["raisons"]) for a, b in paires])
    gagnees, perdues = int((ecarts > 0).sum()), int((ecarts < 0).sum())
    bas, haut = intervalle_bootstrap(ecarts)
    print(f"{args.autre} moins {args.reference}, {len(paires)} demandes")
    print(
        f"réussite            {ecarts.mean():+.2f} [{bas:+.2f} ; {haut:+.2f}], "
        f"{gagnees} gagnées, {perdues} perdues, p = {p_mcnemar(gagnees, perdues):.2f}"
    )
    print(
        f"mêmes appels        {sum(appels(a) == appels(b) for a, b in paires)}/{len(paires)}"
    )
    print(
        f"mêmes réponses      {sum(a['reponse'] == b['reponse'] for a, b in paires)}/{len(paires)}"
    )
    durees = np.array([b["duree"] - a["duree"] for a, b in paires])
    print(f"temps, écart médian {np.median(durees):+.2f} s")
    for a, b in paires:
        if appels(a) != appels(b) or bool(a["raisons"]) != bool(b["raisons"]):
            print(
                f"  demande {a['id']} : {a['raisons'] or 'ok'} -> {b['raisons'] or 'ok'}"
            )


if __name__ == "__main__":
    main()
