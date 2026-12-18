"""Agente de Investigación: busca datos en fuentes externas y los devuelve sin interpretarlos.

Herramientas (acotadas a lectura de fuentes; no puede calcular):
- `buscar_cliente`, `buscar_pedidos`, `detalle_pedido`: base de pedidos de Cordillera Logística
  (herramientas de la Pre-entrega 5, `herramientas.py`).
- `consultar_runbook`: búsqueda por palabras clave en los runbooks de Atlas (local, sin red).
- `buscar_manual`: búsqueda híbrida BM25 + Pinecone sobre el manual técnico (Vector DB de la
  Pre-entrega 4). Solo se agrega si hay un `RAGSystem` disponible.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from langgraph.graph.state import CompiledStateGraph
from langchain.agents import create_agent

from intelligence.agents.contracts import BuscarManualInput, BuscarManualOutput
from intelligence.agents.tools import buscar_cliente, buscar_pedidos, consultar_runbook, detalle_pedido

# Buscador asíncrono de la Vector DB, p. ej. `RAGSystem.abuscar` (Pinecone con su cliente asyncio).
Buscador = Callable[[str], Awaitable[list[Document]]]

PROMPT_INVESTIGADOR = """Sos el Agente de Investigación de Cordillera Logística (empresa ficticia).
Tu único trabajo es CONSEGUIR DATOS con tus herramientas. No hacés cálculos ni conclusiones:
de eso se encarga el Agente de Análisis.

Reglas:
- Usá las herramientas para cada dato; nunca inventes clientes, pedidos, montos ni procedimientos.
- Si el usuario nombra un cliente, buscá primero su cliente_id con buscar_cliente.
- Si una herramienta devuelve un timeout, reintentá la misma llamada una vez.
- Si un dato no existe o es ambiguo (varios clientes posibles), decilo explícitamente.
- Citá la fuente de cada dato documental entre corchetes, p. ej. [RB-ATL-104].

Formato de respuesta (en español):
1. Un resumen de una o dos líneas de lo que encontraste.
2. Un bloque ```json con los datos crudos que el analista va a necesitar (p. ej. la lista de pedidos
   con pedido_id, fecha, estado y total). Copiá los valores tal como los devolvieron las herramientas.
3. Si correspondía, los pasos del procedimiento documentado con su fuente."""


def crear_buscar_manual(buscar: Buscador) -> BaseTool:
    """Envuelve un buscador asíncrono (p. ej. `RAGSystem.abuscar`) como herramienta del investigador."""

    @tool(args_schema=BuscarManualInput)
    async def buscar_manual(consulta: str) -> dict[str, Any]:
        """Busca en el manual técnico y los runbooks de Atlas (búsqueda híbrida BM25 + Pinecone).

        Usala para preguntas de arquitectura, despliegue, incidentes, seguridad o qué hacer ante una alerta.

        Args:
            consulta: pregunta o palabras clave; incluí los códigos exactos si los hay (p. ej. "ATL-GW-429").

        Returns:
            {"fragmentos": [{"fuente", "seccion", "contenido"}, ...]} ordenados por relevancia.
        """
        # Todo async: la parte vectorial usa el cliente PineconeAsyncio de langchain-pinecone.
        documentos = await buscar(consulta)
        return BuscarManualOutput(fragmentos=[
            {"fuente": d.metadata.get("doc_id"), "seccion": d.metadata.get("seccion"), "contenido": d.page_content}
            for d in documentos
        ]).model_dump()

    return buscar_manual


def herramientas_investigador(buscar: Buscador | None = None) -> list[BaseTool]:
    tools: list[BaseTool] = [buscar_cliente, buscar_pedidos, detalle_pedido, consultar_runbook]
    if buscar is not None:
        tools.append(crear_buscar_manual(buscar))
    return tools


def crear_investigador(model: BaseChatModel, buscar: Buscador | None = None) -> CompiledStateGraph:
    return create_agent(model, herramientas_investigador(buscar), system_prompt=PROMPT_INVESTIGADOR,
                        name="agente_investigador")
