"""Extrait une Specification d'une demande en texte libre, avec un modèle de conversation."""

from pathlib import Path

from pydantic import ValidationError

from lego_engine.llm import Message, ModeleChat
from lego_engine.specification import Specification


class ReponseInvalideError(Exception):
    def __init__(self, message, reponse_brute=None):
        super().__init__(message)
        # Le texte exact de la dernière réponse du modèle : sans lui, un échec ne peut pas être analysé.
        self.reponse_brute = reponse_brute


FILE_PATH = Path(__file__).parent


def generate_reply(
    message: str, modele: ModeleChat, prompt_version: str = "v1", max_attempts=3
) -> tuple[Specification, int]:
    if max_attempts < 1:
        raise ValueError("max_attempts doit être positif")
    with open(
        FILE_PATH / f"prompts/{prompt_version}.txt", "r", encoding="utf-8"
    ) as file:
        system_prompt = file.read()
    messages: list[Message] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "<demande>" + message + "</demande>"},
    ]

    tries = 0
    while tries < max_attempts:
        tries += 1
        try:
            reponse = modele.repondre(
                messages, temperature=0, schema=Specification.model_json_schema()
            )
            spec = Specification.model_validate_json(reponse.texte)
            return spec, tries
        except ValidationError as e:
            if tries == max_attempts:
                raise ReponseInvalideError(
                    f"Réponse invalide après {max_attempts} essais", reponse.texte
                ) from e
            messages.append({"role": "assistant", "content": reponse.texte})
            errors = "\n".join(
                f"{'.'.join(str(partie) for partie in error['loc'])}: {error['msg']}"
                for error in e.errors()
            )
            messages.append(
                {
                    "role": "user",
                    "content": f"Cela a donné l'exception {errors}. Corrige et réponds uniquement avec le JSON complet corrigé.",
                }
            )
    # Inatteignable : la dernière tentative retourne ou lève ReponseInvalideError. Dit à mypy que la boucle ne s'arrête pas là.
    raise AssertionError("generate_reply a quitté la boucle sans résultat ni erreur")
