"""Traduction d'une requête de recherche en anglais, la langue des noms du catalogue."""

from pydantic import BaseModel

from lego_engine.llm import Message, ModeleChat


class Requete(BaseModel):
    """La réponse attendue du modèle : la requête en anglais."""

    requete: str


def traduire_requete(modele: ModeleChat, requete: str) -> str:
    """La requête traduite en anglais ; renvoyée telle quelle si elle est déjà en anglais."""
    prompt = (
        """Tu es un traducteur vers l'anglais. Si la requête est en anglais, n'y touche pas, sinon, traduis la. Ne dis rien de plus que la réponse\n"""
        """Ne touche pas aux dimensions (exemple : "2x4")\n"""
        """Exemple : Input : 'House', Ta réponse : {"requete": "House"}. Requête : 'Voiture', ta réponse : {"requete": "Car"}\n"""
        """A toi : requete :"""
    )
    question = prompt + requete
    messages: list[Message] = [{"role": "user", "content": question}]
    reponse = modele.repondre(
        messages=messages, temperature=0, schema=Requete.model_json_schema()
    )
    return Requete.model_validate_json(reponse.texte).requete
