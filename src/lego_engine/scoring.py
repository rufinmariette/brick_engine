"""Notation d'une Specification obtenue contre la Specification attendue, en trois niveaux.

Les textes libres (objet.nom, autres_particularites, texte des alertes, partie des couleurs) sont ignorés.
"""

POIDS = {
    "categorie": 0.25,
    "longueur": 0.10,
    "largeur": 0.10,
    "hauteur": 0.10,
    "couleurs": 0.20,
    "pieces_cible": 0.03,
    "pieces_min": 0.01,
    "pieces_max": 0.01,
    "particularites": 0.10,
    "creux": 0.05,
    "alertes": 0.05,
}

UNITES_EN_MM = {"mm": 1, "cm": 10, "m": 1000}
TOLERANCE_RELATIVE = 0.05
TOLERANCE_MIN_MM = 1.0


def _en_mm(dimension):
    """Retourne la dimension en millimètres (float), ou None si la dimension est None.

    dimension a les attributs .valeur et .unite ; UNITES_EN_MM donne le facteur de conversion.
    """
    return UNITES_EN_MM[dimension.unite] * dimension.valeur




def _dimension_ok(obtenue, attendue, plage=None):
    """Dit si la dimension obtenue est juste, les deux étant des dimensions (ou None).

    - Les deux None : juste. Un seul None : faux.
    - Si plage ([min, max] en mm) est donnée : juste quand la valeur obtenue, en mm, tombe dedans
      (bornes comprises). La tolérance ne s'applique alors pas.
    - Sinon : juste quand l'écart en mm est au plus max(TOLERANCE_RELATIVE * attendue, TOLERANCE_MIN_MM).
    """
    if obtenue is None and attendue is None:
        return True
    if obtenue is None or attendue is None:
        return False
    if plage:
        return plage[0] <= _en_mm(obtenue) <= plage[1]
    else:
        tolerance = max(TOLERANCE_RELATIVE * _en_mm(attendue), TOLERANCE_MIN_MM)
        return abs(_en_mm(obtenue) - _en_mm(attendue)) <= tolerance






def _note_ensemble(obtenus, attendus):
    """Note entre 0 et 1 pour deux listes de textes comparées comme des ensembles.

    Recouvrement de Jaccard : |intersection| / |union|, casse ignorée. Deux ensembles vides : 1.0.
    """
    if not obtenus and not attendus:
        return 1.0
    obtenus = [partie.lower() for partie in obtenus]
    attendus = [partie.lower() for partie in attendus]
    communs = set(obtenus) & set(attendus)
    union = set(obtenus) | set(attendus)
    return len(communs) / len(union)




def notes_par_champ(spec, attendu, plages_mm):
    """Retourne une note entre 0 et 1 pour chaque clé de POIDS.

    - categorie, creux, pieces_cible, pieces_min, pieces_max : 1.0 si égaux, sinon 0.0.
    - longueur, largeur, hauteur : _dimension_ok, avec plages_mm.get(nom) (plages_mm peut valoir None).
    - couleurs : _note_ensemble sur les noms de couleur (pas sur la partie).
    - particularites : _note_ensemble.
    - alertes : 1.0 si spec et attendu ont tous deux des alertes ou tous deux aucune (le texte est ignoré).
    """
    plages_mm = plages_mm or {}
    notes = {}
    for champ in POIDS:
        if champ == "categorie":
            notes[champ] = 1.0 if spec.objet.categorie == attendu.objet.categorie else 0.0
        elif champ == "creux":
            notes[champ] = 1.0 if spec.creux == attendu.creux else 0.0  # bool
        elif champ == "pieces_cible":
            notes[champ] = 1.0 if spec.pieces_cible == attendu.pieces_cible else 0.0  # int
        elif champ == "pieces_min":
            notes[champ] = 1.0 if spec.pieces_min == attendu.pieces_min else 0.0  # int
        elif champ == "pieces_max":
            notes[champ] = 1.0 if spec.pieces_max == attendu.pieces_max else 0.0  # int
        elif champ == "longueur":
            notes[champ] = 1.0 if _dimension_ok(spec.longueur, attendu.longueur, plages_mm.get("longueur")) else 0.0
        elif champ == "largeur":
            notes[champ] = 1.0 if _dimension_ok(spec.largeur, attendu.largeur, plages_mm.get("largeur")) else 0.0
        elif champ == "hauteur":
            notes[champ] = 1.0 if _dimension_ok(spec.hauteur, attendu.hauteur, plages_mm.get("hauteur")) else 0.0
        elif champ == "couleurs":
            notes[champ] = _note_ensemble([couleur.couleur for couleur in spec.couleurs], [couleur.couleur for couleur in attendu.couleurs])
        elif champ == "particularites":
            notes[champ] = _note_ensemble(spec.particularites, attendu.particularites)
        elif champ == "alertes":
            notes[champ] = 1.0 if (not spec.alertes and not attendu.alertes) or (spec.alertes and attendu.alertes) else 0.0
    return notes



def score(spec, attendu, plages_mm=None):
    """Retourne {"niveau1": bool, "niveau2": float, "niveau3": bool}.

    spec vaut None si toutes les tentatives ont échoué.
    - niveau1 : la réponse est valide (spec n'est pas None).
    - niveau2 : somme des notes de notes_par_champ pondérées par POIDS ; 0.0 si spec est None.
    - niveau3 : la réponse est exacte, c'est-à-dire que toutes les notes valent 1.0.
      Évite de tester `niveau2 == 1` : une somme de flottants peut valoir 0.9999999.
    """
    # TODO(human): assembler les trois niveaux à partir de notes_par_champ et de POIDS.
    notes = notes_par_champ(spec, attendu, plages_mm) if spec is not None else {}
    niv1 = spec is not None
    niv2 = sum(POIDS[champ] * note for champ, note in notes.items())
    niv3 = all(note == 1.0 for note in notes.values()) and niv1
    return {"niveau1": niv1, "niveau2": niv2, "niveau3": niv3}
