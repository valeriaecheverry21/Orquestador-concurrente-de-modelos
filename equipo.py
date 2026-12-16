"""Sistema multi-agente: un supervisor que delega en dos especialistas.

Reutiliza lo construido en las pre-entregas anteriores:
- el grafo ReAct de `agente.py` (pre-entrega 5), una instancia por agente;
- las herramientas de pedidos de `herramientas.py` (pre-entrega 5);
- el recuperador híbrido BM25 + Pinecone de `rag_system.py` (pre-entrega 4).

Cada especialista se expone al supervisor como una herramienta. El `run_name` de cada agente contiene
"agente", que es lo que usa OpenInference para clasificar el span como AGENT en Phoenix.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, tool
from langgraph.graph.state import CompiledStateGraph

from agente import build_graph, texto
from herramientas import buscar_cliente, buscar_pedidos, detalle_pedido
from rag_system import RAGSystem

LIMITE_PASOS = 16

PROMPT_SUPERVISOR = """Coordinás el soporte de Cordillera Logística (empresa ficticia) y respondés en español.

Tenés dos especialistas:
- delegar_operaciones: clientes, pedidos, montos, estados y códigos de envío.
- delegar_documentacion: manual técnico y runbooks de la plataforma Atlas.

Cómo trabajar:
- Delegá cada parte de la pregunta en el especialista que corresponda. Si las partes son independientes,
  delegá en los dos a la vez. Cada tarea tiene que entenderse sola: el especialista no ve la conversación.
- Respondé solo con lo que devuelven los especialistas, citando entre corchetes las fuentes que informen.
- Si un especialista no encontró algo o falló, decilo de forma explícita. No completes con conocimiento propio.
- Sé breve."""

PROMPT_OPERACIONES = """Sos el especialista en pedidos de Cordillera Logística (empresa ficticia).
Usá las herramientas para cualquier dato de clientes o pedidos; nunca inventes números ni ids.
Si una herramienta devuelve un timeout, reintentá la misma llamada una vez.
Respondé en español, breve, con los números exactos. Montos en pesos con punto de miles ($14.500)."""

PROMPT_DOCUMENTACION = """Sos el especialista en la documentación técnica de Atlas.
Buscá siempre en el manual con buscar_manual antes de responder y usá solo lo que digan los fragmentos.
Citá la fuente de cada dato entre corchetes, p. ej. [RB-ATL-102].
Si los fragmentos no contienen la respuesta, decí que la documentación no lo cubre.
Si la herramienta falla, informá el error: no respondas de memoria. Respondé en español y breve."""


def crear_buscar_manual(rag: RAGSystem) -> BaseTool:
    @tool
    async def buscar_manual(consulta: str) -> dict[str, Any]:
        """Busca en el manual técnico y los runbooks de Atlas (búsqueda híbrida BM25 + Pinecone).

        Args:
            consulta: pregunta o palabras clave; incluí los códigos exactos (p. ej. "ATL-GW-429").

        Returns:
            {"fragmentos": [{"fuente", "seccion", "contenido"}, ...]} ordenados por relevancia.
        """
        # El SDK de Pinecone es síncrono: en un hilo aparte no bloquea a los otros agentes.
        documentos = await asyncio.to_thread(rag.buscar, consulta)
        return {"fragmentos": [
            {"fuente": d.metadata.get("doc_id"), "seccion": d.metadata.get("seccion"), "contenido": d.page_content}
            for d in documentos
        ]}

    return buscar_manual


async def _ejecutar(grafo: CompiledStateGraph, tarea: str, nombre: str) -> str:
    estado = await grafo.ainvoke({"messages": [HumanMessage(tarea)]},
                                 {"run_name": nombre, "recursion_limit": LIMITE_PASOS})
    return texto(estado["messages"][-1])


def build_equipo(model: BaseChatModel, rag: RAGSystem) -> CompiledStateGraph:
    """Compila el supervisor con sus dos especialistas."""
    operaciones = build_graph(model, tools=[buscar_cliente, buscar_pedidos, detalle_pedido],
                              system_prompt=PROMPT_OPERACIONES)
    documentacion = build_graph(model, tools=[crear_buscar_manual(rag)], system_prompt=PROMPT_DOCUMENTACION)

    @tool
    async def delegar_operaciones(tarea: str) -> str:
        """Delega en el especialista de pedidos: clientes, pedidos, montos, estados y envíos.

        Args:
            tarea: instrucción completa y autocontenida, con los nombres de cliente tal como los dio el usuario.
        """
        return await _ejecutar(operaciones, tarea, "agente_operaciones")

    @tool
    async def delegar_documentacion(tarea: str) -> str:
        """Delega en el especialista de documentación: manual técnico, alertas y runbooks de Atlas.

        Args:
            tarea: pregunta completa y autocontenida, con los códigos de alerta exactos si los hay.
        """
        return await _ejecutar(documentacion, tarea, "agente_documentacion")

    return build_graph(model, tools=[delegar_operaciones, delegar_documentacion], system_prompt=PROMPT_SUPERVISOR)


async def consultar(equipo: CompiledStateGraph, pregunta: str) -> str:
    return await _ejecutar(equipo, pregunta, "agente_supervisor")
