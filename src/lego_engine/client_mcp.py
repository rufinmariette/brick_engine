"""Adaptateur client MCP : les outils d'un serveur, sous la forme qu'attend run_agent. Le seul module qui connaît le client MCP."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from anyio.from_thread import BlockingPortal, start_blocking_portal
from mcp import Client, StdioServerParameters, Tool
from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent


class OutilMCP:
    """Un outil du serveur, qu'on appelle comme une fonction.

    `schema` remplace la signature et la docstring, que l'objet n'a pas : c'est ce que le modèle lira.
    """

    def __init__(self, outil: Tool, client: Client, portail: BlockingPortal) -> None:
        self.nom = outil.name
        self.schema = {
            "type": "function",
            "function": {
                "name": outil.name,
                "description": outil.description,
                "parameters": outil.input_schema,
            },
        }
        self._client = client
        self._portail = portail

    def __call__(self, **arguments: Any) -> str:
        """Le texte renvoyé par le serveur. ValueError s'il signale une erreur : argument refusé ou panne, il ne dit pas laquelle."""
        resultat = self._portail.call(self._client.call_tool, self.nom, arguments)
        texte = "\n".join(
            bloc.text for bloc in resultat.content if isinstance(bloc, TextContent)
        )
        if resultat.is_error:
            raise ValueError(texte)
        return texte


@contextmanager
def outils_mcp(
    serveur: MCPServer | StdioServerParameters, noms: Sequence[str]
) -> Iterator[dict[str, OutilMCP]]:
    """Se connecte au serveur et donne les outils demandés, sous la forme nom -> outil. Déconnecte à la sortie du with.

    `serveur` est une commande à lancer (stdio) ou, sans sous-processus, un serveur en mémoire.
    """
    # Le client MCP est asynchrone et run_agent ne l'est pas : le portail exécute le client dans un autre thread.
    with (
        start_blocking_portal() as portail,
        portail.wrap_async_context_manager(Client(serveur)) as client,
    ):
        outils = {o.name: o for o in portail.call(client.list_tools).tools}
        yield {nom: OutilMCP(outils[nom], client, portail) for nom in noms}
