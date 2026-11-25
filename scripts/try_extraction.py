"""Extrait la spécification d'une demande d'exemple, avec le vrai modèle.

Usage : .venv/bin/python -m scripts.try_extraction
"""

from lego_engine.extraction import generate_reply
from lego_engine.ollama_chat import OllamaChat

if __name__ == "__main__":
    result, tries = generate_reply(
        "Un pont qui enjambe 30 cm, assez solide pour supporter une petite voiture.",
        OllamaChat("llama3.2:3b"),
        prompt_version="v4",
    )
    print(result)
    print(tries)
