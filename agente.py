"""Agente ReAct con LangGraph y memoria persistente en SQLite (Pre-entrega 5).

Grafo:

    START ──> agente ──(tools_condition)──> herramientas ──> agente ──> ... ──> END

- `agente`: el LLM con las herramientas enlazadas (`bind_tools`). Decide solo si llama a una
  herramienta o si responde; no hay rutas if/else escritas a mano.
- `herramientas`: `ToolNode` que ejecuta las llamadas pedidas. Si una herramienta lanza una
  excepción, la devuelve como `ToolMessage` de error y el ciclo vuelve al modelo, que puede
  reintentar o pedir aclaraciones.
- `tools_condition`: arista condicional; va a `herramientas` si el último mensaje tiene
  `tool_calls` y a `END` si no.
- Checkpointer `AsyncSqliteSaver`: guarda el estado después de cada paso, indexado por `thread_id`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from herramientas import HERRAMIENTAS

RECURSION_LIMIT = 10  # techo de pasos por turno (cada vuelta modelo + herramientas son 2 pasos)
MAX_TOKENS_CONTEXTO = 6000  # tokens aproximados del historial que se le envían al modelo
DB_CHECKPOINTS = Path(os.getenv("AGENTE_DB", Path(__file__).resolve().parent / "checkpoints.sqlite"))

SYSTEM_PROMPT = """Sos el asistente de operaciones de Cordillera Logística (empresa ficticia).
Respondés en español, de forma breve y con los números exactos que devuelven las herramientas.

Cómo trabajar:
- Para cualquier dato de clientes o pedidos usá las herramientas; nunca inventes números ni ids.
- Si necesitás varios datos, encadená herramientas (p. ej. buscar_cliente y luego buscar_pedidos).
- Si una herramienta devuelve un error transitorio (timeout), reintentá la misma llamada una vez.
- Si devuelve un error por un dato inválido, corregí el argumento y reintentá; si no podés
  corregirlo, o el resultado es ambiguo (varios clientes posibles), preguntale al usuario.
- Usá el historial de la conversación: si el usuario dice "¿y el último?" o "ese cliente",
  se refiere a lo que se habló antes.
- Montos en pesos con separador de miles con punto (p. ej. $14.500)."""


class AgentState(MessagesState):
    """Estado del agente. Hereda `messages`, que usa el reducer `add_messages`.

    El reducer no reemplaza la lista: cada nodo devuelve solo los mensajes nuevos y LangGraph los
    agrega (append) al historial guardado. Por eso el estado crece en cada turno y el nodo del
    modelo recorta lo que envía al LLM (ver `_contexto`).
    """

    pasos_modelo: int  # cuántas veces se llamó al LLM en este hilo (métrica simple)


def _contexto(
    mensajes: Sequence[BaseMessage], max_tokens: int, system_prompt: str = SYSTEM_PROMPT
) -> list[BaseMessage]:
    """Recorta el historial que se envía al LLM para que no crezca sin límite.

    Conserva los mensajes más recientes y empieza siempre en un mensaje del usuario, así nunca
    queda un ToolMessage sin el AIMessage que lo pidió. El estado guardado no se modifica.
    """
    recortados = trim_messages(
        mensajes,
        max_tokens=max_tokens,
        token_counter="approximate",
        strategy="last",
        start_on="human",
        allow_partial=False,
    )
    return [SystemMessage(system_prompt), *recortados]


def build_graph(
    model: BaseChatModel,
    *,
    tools: Sequence[BaseTool] = HERRAMIENTAS,
    checkpointer: BaseCheckpointSaver | None = None,
    max_tokens_contexto: int = MAX_TOKENS_CONTEXTO,
    system_prompt: str = SYSTEM_PROMPT,
) -> CompiledStateGraph:
    """Construye y compila el StateGraph del agente."""
    modelo_con_herramientas = model.bind_tools(list(tools))

    async def agente(state: AgentState) -> dict[str, Any]:
        respuesta = await modelo_con_herramientas.ainvoke(
            _contexto(state["messages"], max_tokens_contexto, system_prompt)
        )
        return {"messages": [respuesta], "pasos_modelo": state.get("pasos_modelo", 0) + 1}

    grafo = StateGraph(AgentState)
    grafo.add_node("agente", agente)
    # handle_tool_errors=True: cualquier excepción de una herramienta vuelve al modelo como texto.
    grafo.add_node("herramientas", ToolNode(list(tools), handle_tool_errors=True))
    grafo.add_edge(START, "agente")
    grafo.add_conditional_edges("agente", tools_condition, {"tools": "herramientas", END: END})
    grafo.add_edge("herramientas", "agente")
    return grafo.compile(checkpointer=checkpointer)


@asynccontextmanager
async def agente_persistente(
    model: BaseChatModel | None = None, db_path: Path | str = DB_CHECKPOINTS
) -> AsyncIterator[CompiledStateGraph]:
    """Abre el checkpointer SQLite y entrega el grafo compilado. La conexión se cierra al salir."""
    if model is None:
        from chain import build_model  # reutiliza la configuración de .env de las pre-entregas previas

        model = build_model()
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        yield build_graph(model, checkpointer=checkpointer)


def config_hilo(thread_id: str, recursion_limit: int = RECURSION_LIMIT) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}


async def preguntar(
    graph: CompiledStateGraph, pregunta: str, thread_id: str, *, recursion_limit: int = RECURSION_LIMIT
) -> str:
    """Envía un mensaje del usuario al hilo `thread_id` y devuelve la respuesta final del agente."""
    config = config_hilo(thread_id, recursion_limit)
    try:
        estado = await graph.ainvoke({"messages": [HumanMessage(pregunta)]}, config)
    except GraphRecursionError:
        return await cerrar_turno_cortado(graph, config, recursion_limit)
    return texto(estado["messages"][-1])


async def cerrar_turno_cortado(graph: CompiledStateGraph, config: RunnableConfig, limite: int) -> str:
    """Deja el hilo consistente cuando se alcanza el recursion_limit.

    Si el corte ocurrió justo después de que el modelo pidiera herramientas, el historial guardado
    termina en un AIMessage con tool_calls sin respuesta, y los proveedores rechazan ese historial en
    el turno siguiente. Se agregan ToolMessages de cancelación y un mensaje final del agente.
    """
    aviso = f"No pude terminar el razonamiento en {limite} pasos. ¿Podés reformular la pregunta o darme más datos?"
    snapshot = await graph.aget_state(config)
    ultimo = snapshot.values["messages"][-1] if snapshot.values.get("messages") else None
    nuevos: list[BaseMessage] = []
    if isinstance(ultimo, AIMessage):
        nuevos += [
            ToolMessage("Cancelada: se alcanzó el límite de pasos.", tool_call_id=c["id"], name=c["name"], status="error")
            for c in ultimo.tool_calls
        ]
    nuevos.append(AIMessage(aviso))
    # as_node="agente": tools_condition ve un AIMessage sin tool_calls y el hilo queda en END.
    await graph.aupdate_state(config, {"messages": nuevos}, as_node="agente")
    return aviso


def texto(mensaje: BaseMessage) -> str:
    """Texto plano de un mensaje (Anthropic devuelve el contenido como lista de bloques)."""
    return str(mensaje.text)
