import ollama
from typing import Literal
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, model_validator, ValidationError

class ReponseInvalideError(Exception):
    pass

Unite = Literal["mm", "cm", "m"]
Categorie = Literal["maison", "tour", "pont", "vehicule", "animal", "autre"]
Particularite = Literal["toit_pointu", "sommet_crenele", "fenetres", "porte", "arche", "cheminee"]
Champ = Literal[
    "objet", "longueur", "largeur", "hauteur", "couleurs",
    "pieces_cible", "pieces_min", "pieces_max", "creux", "particularites",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Objet(_Strict):
    categorie: Categorie
    nom: str


class Dimension(_Strict):
    valeur: float = Field(gt=0)
    unite: Unite


class Couleur(_Strict):
    partie: str | None
    couleur: str


class Specification(_Strict):
    objet: Objet
    longueur: Dimension | None
    largeur: Dimension | None
    hauteur: Dimension | None
    couleurs: list[Couleur]
    pieces_cible: int | None = Field(gt=0)
    pieces_min: int | None = Field(gt=0)
    pieces_max: int | None = Field(gt=0)
    creux: bool | None
    particularites: list[Particularite]
    autres_particularites: list[str]
    valeurs_inferees: list[Champ]
    alertes: list[str]

    @model_validator(mode="after")
    def _check_coherence(self):
        # On lève plutôt que de corriger : une valeur incohérente doit se voir, pas être réparée en silence.
        if self.pieces_min is not None and self.pieces_max is not None and self.pieces_min > self.pieces_max:
            raise ValueError(f"pieces_min ({self.pieces_min}) doit être inférieur ou égal à pieces_max ({self.pieces_max})")
        if self.pieces_cible is not None:
            if self.pieces_min is not None and self.pieces_cible < self.pieces_min:
                raise ValueError(f"pieces_cible doit être supérieur ou égal à pieces_min ({self.pieces_min})")
            if self.pieces_max is not None and self.pieces_cible > self.pieces_max:
                raise ValueError(f"pieces_cible doit être inférieur ou égal à pieces_max ({self.pieces_max})")
        if len(set(self.valeurs_inferees)) != len(self.valeurs_inferees):
            raise ValueError("valeurs_inferees ne doit pas contenir de doublon")
        if self.valeurs_inferees:
            for champ in self.valeurs_inferees:
                if getattr(self, champ) in (None, []):
                    raise ValueError("Une valeur vide ne peut pas etre inférée")
        return self

FILE_PATH = Path(__file__).parent

def generate_reply(message: str, prompt_version: str = "v1", model="llama3.2:3b", chat=ollama.chat, max_attempts=3) -> tuple[Specification, int]:
    if max_attempts < 1:
        raise ValueError("max_attempts doit être positif")
    with open(FILE_PATH/f"prompts/{prompt_version}.txt", "r", encoding="utf-8") as file:
        system_prompt = file.read()
    messages = [{'role': 'system', 'content':system_prompt},
                {'role': 'user', 'content': "<demande>"+message+"</demande>"}]
    
    tries=0
    while tries < max_attempts:
        tries+=1
        try:
            response = chat(model, messages=messages, options={"temperature": 0}, format=Specification.model_json_schema())
            spec=Specification.model_validate_json(response.message.content)
            return spec, tries
        except ValidationError as e: 
            if tries == max_attempts:
                raise ReponseInvalideError(f"Réponse invalide après {max_attempts} essais") from e
            messages.append({'role': 'assistant', 'content': response.message.content})
            errors="\n".join(f"{'.'.join(str(partie) for partie in error['loc'])}: {error['msg']}" for error in e.errors())
            messages.append({'role': 'user', 'content': f"Cela a donné l'exception {errors}. Corrige et réponds uniquement avec le JSON complet corrigé."})


if __name__ == "__main__":
    result, tries =generate_reply("Un pont qui enjambe 30 cm, assez solide pour supporter une petite voiture.", prompt_version="v2")
    print(result)
    print(tries)