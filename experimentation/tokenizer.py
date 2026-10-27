import tiktoken
from src.lego_engine.catalogue import list_colors, list_colors_simple
import os
import duckdb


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
  str(list_colors_simple(con, transparent=False)),
  str(list_colors(con, transparent=False))
]

if __name__ == "__main__":
    for text in input_texts:
        tokens = enc.encode(text)
        print(text)
        print(f"{len(tokens)} tokens")
        print("\n")