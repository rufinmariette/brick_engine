def valider_couleurs(con, noms):
    """Lève ValueError si un nom ne correspond pas exactement (casse ignorée) à une couleur du catalogue."""
    connus = {
        row[0] for row in con.execute("SELECT UPPER(name) FROM colors").fetchall()
    }
    inconnus = [nom for nom in noms if nom.upper() not in connus]
    if inconnus:
        raise ValueError(f"Couleur(s) inconnue(s) du catalogue : {', '.join(inconnus)}")
