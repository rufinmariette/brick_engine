import os

import duckdb
import tiktoken

from lego_engine.catalogue import list_colors


def _connect():
    # Le chemin vient de l'environnement : un client MCP lance le serveur depuis un dossier imprévisible.
    return duckdb.connect(os.environ.get("LEGO_DB", "data/lego.duckdb"), read_only=True)


con = _connect()


enc = tiktoken.get_encoding("cl100k_base")

input_texts = [
    # "Je cherche à mettre en place un agent qui transforme une description de structure 3D en langage naturel en découpage sous forme de pièces LEGO",
    # "I am trying to set up an agent that transforms a natural language 3D structure description into a LEGO pieces model",
    # "3001a",
    # "003381",
    # "Brick 2 x 2",
    #     """[
    #   { "part_num": "3001", "name": "Brick 2 x 4", "part_cat_id": 11, "part_material": "Plastic" },
    #   { "part_num": "3003", "name": "Brick 2 x 2", "part_cat_id": 11, "part_material": "Plastic" },
    #   { "part_num": "3022", "name": "Plate 2 x 2", "part_cat_id": 14, "part_material": "Plastic" }
    # ]""",
    # """[{"part_num":"3001","name":"Brick 2 x 4","part_cat_id":11,"part_material":"Plastic"},"""
    #   """{"part_num":"3003","name":"Brick 2 x 2","part_cat_id":11,"part_material":"Plastic"},"""
    #   """{"part_num":"3022","name":"Plate 2 x 2","part_cat_id":14,"part_material":"Plastic"}""",
    # """3001,Brick 2 x 4,11,Plastic"""
    #   """3003,Brick 2 x 2,11,Plastic"""
    #   """3022,Plate 2 x 2,14,Plastic""",
    str(list_colors(con, transparent=False)),
    """Tu es un assistant de conception de sets LEGO. Tu traduis une demande en langage naturel en une liste de caractéristiques.

Réponds uniquement avec un objet JSON valide, sans aucun texte autour. La demande à analyser est entre les balises <demande>.

Format :
{
  "objet": {"categorie": "maison | tour | pont | vehicule | animal | autre", "nom": "texte libre"},
  "longueur": {"valeur": nombre, "unite": "mm | cm | m"} ou null,
  "largeur": même format ou null,
  "hauteur": même format ou null,
  "couleurs": [{"partie": "texte ou null", "couleur": "nom de couleur LEGO, en anglais"}],
  "pieces_cible": entier ou null,
  "pieces_min": entier ou null,
  "pieces_max": entier ou null,
  "creux": true, false ou null,
  "particularites": [valeurs parmi "toit_pointu", "sommet_crenele", "fenetres", "porte", "arche", "cheminee"],
  "autres_particularites": [textes libres],
  "valeurs_inferees": [noms des champs ci-dessus que tu as déduits sans qu'ils soient dits],
  "alertes": [textes courts]
}

Règles :
- Recopie fidèlement ce que dit l'utilisateur, sans modifier ses valeurs.
- Si une dimension ou une couleur manque mais se déduit d'un indice du texte (par exemple « petit » ou « grand »), déduis une valeur plausible et ajoute le champ à valeurs_inferees.
- N'invente jamais un nombre de pièces : sans indication, mets null.
- Si une information n'est ni dite ni déductible d'un indice, mets null.
- Si deux informations se contredisent, ne choisis pas : garde ce qui est dit et décris la contradiction dans alertes. Fais de même pour une ambiguïté.
- Ignore ce qui n'a pas de rapport avec la construction (âge, anecdotes, politesses).

Exemple 1
<demande>Une cabane de 20 cm de long, 15 cm de large et 15 cm de haut, murs marron, toit vert, avec deux fenêtres et une porte. Pas plus de 350 pièces.</demande>
{"objet":{"categorie":"maison","nom":"cabane"},"longueur":{"valeur":20,"unite":"cm"},"largeur":{"valeur":15,"unite":"cm"},"hauteur":{"valeur":15,"unite":"cm"},"couleurs":[{"partie":"murs","couleur":"Brown"},{"partie":"toit","couleur":"Green"}],"pieces_cible":null,"pieces_min":null,"pieces_max":350,"creux":null,"particularites":["fenetres","porte"],"autres_particularites":[],"valeurs_inferees":[],"alertes":[]}

Exemple 2
<demande>Un petit bateau de pêche rouge et blanc.</demande>
{"objet":{"categorie":"vehicule","nom":"bateau de pêche"},"longueur":{"valeur":25,"unite":"cm"},"largeur":{"valeur":10,"unite":"cm"},"hauteur":{"valeur":12,"unite":"cm"},"couleurs":[{"partie":null,"couleur":"Red"},{"partie":null,"couleur":"White"}],"pieces_cible":null,"pieces_min":null,"pieces_max":null,"creux":null,"particularites":[],"autres_particularites":[],"valeurs_inferees":["longueur","largeur","hauteur"],"alertes":["répartition du rouge et du blanc entre les parties non précisée"]}""",
]

if __name__ == "__main__":
    for text in input_texts:
        tokens = enc.encode(text)
        print(text[:100])
        print(f"{len(tokens)} tokens")
        print("\n")
