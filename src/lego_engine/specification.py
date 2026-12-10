"""Ce que l'utilisateur veut construire, sous forme validée. Domaine : n'importe ni modèle de langage ni base."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Unite = Literal["mm", "cm", "m"]
Categorie = Literal["maison", "tour", "pont", "vehicule", "animal", "autre"]
Particularite = Literal[
    "toit_pointu", "sommet_crenele", "fenetres", "porte", "arche", "cheminee"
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
    alertes: list[str]

    @model_validator(mode="after")
    def _check_coherence(self):
        # On lève plutôt que de corriger : une valeur incohérente doit se voir, pas être réparée en silence.
        if (
            self.pieces_min is not None
            and self.pieces_max is not None
            and self.pieces_min > self.pieces_max
        ):
            raise ValueError(
                f"pieces_min ({self.pieces_min}) doit être inférieur ou égal à pieces_max ({self.pieces_max})"
            )
        if self.pieces_cible is not None:
            if self.pieces_min is not None and self.pieces_cible < self.pieces_min:
                raise ValueError(
                    f"pieces_cible doit être supérieur ou égal à pieces_min ({self.pieces_min})"
                )
            if self.pieces_max is not None and self.pieces_cible > self.pieces_max:
                raise ValueError(
                    f"pieces_cible doit être inférieur ou égal à pieces_max ({self.pieces_max})"
                )
        return self
