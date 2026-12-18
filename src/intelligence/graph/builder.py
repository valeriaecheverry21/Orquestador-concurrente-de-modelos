"""El orquestador multi-agente del Módulo 6, preparado para producción.

    START → clasificar → supervisor ─┬─> investigador ─┐
                                     ├─> analista ─────┤ (vuelven al supervisor)
                                     ├─> aprobacion_humana  (costo: tokens > presupuesto)
                                     └─> sintesis ─┬─> END
                                                   └─> aprobacion_humana ─┬─> ejecutar_accion → END
                                                       (acción crítica)   └─> END (rechazada)

Qué cambia respecto de `graph.py` (Pre-entrega 6), sin tocar sus agentes:

- **Checkpointer de Redis** (`AsyncRedisSaver`): LangGraph guarda el estado después de cada nodo bajo el
  `thread_id`, que es la **conversación**. Cada mensaje del usuario es un job que corre un turno del grafo
  sobre ese hilo, así que la conversación sobrevive a un reinicio del servidor. Eso también permite pausar
  en `aprobacion_humana` y reanudar horas después, en otro proceso, y retomar un job cortado por una caída.
- **`clasificar`**: primer nodo de cada turno. Abre el turno (reinicia la memoria de trabajo, ver
  `state.py`) y detecta si la consulta pide una acción con efectos secundarios (ver `hitl.py`).
- **Tokens por nodo**: cada nodo con LLM se envuelve con `get_usage_metadata_callback()` y suma sus tokens
  al estado (`tokens`, `tokens_por_nodo`). El presupuesto de costo se controla con ese total.
- **Puntos de interrupción**: `aprobacion_humana` llama a `interrupt()` (ver `hitl.py`).
"""

from __future__ import annotations

import operator
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from intelligence.graph.state import texto
from intelligence.agents import crear_analista, crear_investigador, crear_supervisor
from intelligence.agents.researcher import Buscador
from intelligence.agents.supervisor import consulta_usuario
from intelligence.graph.orchestrator import _nodo_especialista, crear_sintesis
from intelligence.graph.state import OrquestadorState

from intelligence.graph.hitl import Accion, Ejecutor, crear_nodo_aprobacion, crear_nodo_ejecucion, detectar_accion

LIMITE_PASOS = 40  # red de seguridad del grafo (el supervisor del M6 corta antes, en 6 decisiones)


def _sumar_dicts(a: dict[str, int] | None, b: dict[str, int] | None) -> dict[str, int]:
    if b is None:  # nuevo turno: se reinicia el conteo por nodo
        return {}
    total = dict(a or {})
    for k, v in (b or {}).items():
        total[k] = total.get(k, 0) + v
    return total


class ApiState(OrquestadorState):
    accion: Accion | None
    tokens: Annotated[int, operator.add]  # acumulado de toda la conversación
    tokens_inicio_turno: int  # valor de `tokens` al empezar el turno: el presupuesto se mide por turno
    tokens_por_nodo: Annotated[dict[str, int], _sumar_dicts]  # del turno actual
    job_id: str  # job que está ejecutando el turno actual (para retomar tras una caída)
    costo_aprobado: bool
    aprobaciones: Annotated[list[dict[str, Any]], operator.add]
    resultado_accion: dict[str, Any] | None


class FallaSimulada(RuntimeError):
    """Se lanza a pedido (`simular_falla=true`) para probar el paso a FAILED."""


# --------------------------------------------------------------------------- nodos


def tokens_del_turno(state: dict[str, Any]) -> int:
    return state.get("tokens", 0) - state.get("tokens_inicio_turno", 0)


async def clasificar(state: ApiState, config: RunnableConfig) -> dict[str, Any]:
    """Abre un turno: reinicia la memoria de trabajo y clasifica la consulta."""
    configurable = config.get("configurable", {})
    if configurable.get("simular_falla"):
        raise FallaSimulada("Falla simulada a pedido del cliente (simular_falla=true)")
    return {
        "turno": state.get("turno", 0) + 1,
        "job_id": configurable.get("job_id") or configurable["thread_id"],
        # None reinicia los reducers por_turno / _sumar_dicts (ver state.py)
        "contribuciones": None, "decisiones": None, "advertencias": None, "tokens_por_nodo": None,
        "tokens_inicio_turno": state.get("tokens", 0),
        "pasos": 0, "task_completed": False, "instruccion_actual": "", "costo_aprobado": False,
        "resultado_accion": None, "accion": detectar_accion(consulta_usuario(state)),
    }


def contar_tokens(nombre: str, nodo: Callable[..., Any]) -> Callable[..., Any]:
    """Envuelve un nodo y suma al estado los tokens de todas las llamadas al LLM hechas dentro.

    `get_usage_metadata_callback` usa una ContextVar: cada job corre en su propia tarea de asyncio, así
    que los conteos de jobs concurrentes no se mezclan.
    """

    async def envuelto(state: ApiState) -> dict[str, Any]:
        with get_usage_metadata_callback() as uso:
            salida = await nodo(state)
        usados = sum(u.get("total_tokens", 0) for u in uso.usage_metadata.values())
        return {**salida, "tokens": usados, "tokens_por_nodo": {nombre: usados}}

    envuelto.__name__ = nombre
    return envuelto


# --------------------------------------------------------------------------- aristas


def crear_enrutador(presupuesto: int) -> Callable[[ApiState], str]:
    def enrutar(state: ApiState) -> Literal["investigador", "analista", "sintesis", "aprobacion_humana"]:
        destino = state["next_agent"]
        if destino != "sintesis" and tokens_del_turno(state) > presupuesto and not state.get("costo_aprobado"):
            return "aprobacion_humana"
        return destino

    return enrutar


def despues_de_sintesis(state: ApiState) -> Literal["aprobacion_humana", "__end__"]:
    accion = state.get("accion")
    return "aprobacion_humana" if accion and accion["existe"] else END


# --------------------------------------------------------------------------- grafo


def build_grafo_api(
    model: BaseChatModel,
    *,
    checkpointer: BaseCheckpointSaver | None,
    ejecutor: Ejecutor,
    presupuesto_tokens: int,
    buscar_manual: Buscador | None = None,
    modelo_supervisor: BaseChatModel | None = None,
) -> CompiledStateGraph:
    g = StateGraph(ApiState)
    g.add_node("clasificar", clasificar)
    g.add_node("supervisor", contar_tokens("supervisor", crear_supervisor(modelo_supervisor or model)))
    g.add_node("investigador", contar_tokens(
        "investigador", _nodo_especialista("investigador", crear_investigador(model, buscar_manual))))
    g.add_node("analista", contar_tokens("analista", _nodo_especialista("analista", crear_analista(model))))
    g.add_node("sintesis", contar_tokens("sintesis", crear_sintesis(model)))
    g.add_node("aprobacion_humana", crear_nodo_aprobacion(presupuesto_tokens))
    g.add_node("ejecutar_accion", crear_nodo_ejecucion(ejecutor))

    g.add_edge(START, "clasificar")
    g.add_edge("clasificar", "supervisor")
    g.add_conditional_edges("supervisor", crear_enrutador(presupuesto_tokens))
    g.add_edge("investigador", "supervisor")
    g.add_edge("analista", "supervisor")
    g.add_conditional_edges("sintesis", despues_de_sintesis)
    g.add_edge("ejecutar_accion", END)
    return g.compile(checkpointer=checkpointer, name="orquestador_api")


def entrada(consulta: str, job_id: str) -> dict[str, Any]:
    """Entrada de un turno: el mensaje nuevo y el job que lo ejecuta. `clasificar` inicializa el resto.

    El id del mensaje depende del job: si el turno se reintenta, `add_messages` reemplaza el mensaje en vez
    de duplicarlo en la conversación.
    """
    return {"messages": [HumanMessage(consulta, id=f"consulta-{job_id}")], "job_id": job_id}


def config_job(thread_id: str, *, job_id: str | None = None, **extra: Any) -> RunnableConfig:
    """`thread_id` = conversación: con él LangGraph encuentra sus checkpoints en Redis. `job_id` = turno."""
    return {"configurable": {"thread_id": thread_id, "job_id": job_id or thread_id, **extra},
            "recursion_limit": LIMITE_PASOS, "run_name": "orquestador_api"}


@asynccontextmanager
async def redis_checkpointer(redis_url: str, ttl_dias: int) -> AsyncIterator[BaseCheckpointSaver]:
    """`AsyncRedisSaver` (langgraph-checkpoint-redis). Necesita Redis 8+ (módulos JSON y Search)."""
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    ttl = {"default_ttl": ttl_dias * 24 * 60, "refresh_on_read": True}  # minutos
    async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
        await saver.asetup()  # crea los índices la primera vez; después no hace nada
        yield saver


def resumen_estado(values: dict[str, Any]) -> dict[str, Any]:
    """Lo que la API devuelve como resultado de un job terminado."""
    mensajes = values.get("messages", [])
    final = next((m for m in reversed(mensajes) if getattr(m, "name", None) == "sintesis"), None)
    return {
        "turno": values.get("turno", 1),
        "respuesta": texto(final) if final is not None else None,
        "accion": values.get("accion"),
        "resultado_accion": values.get("resultado_accion"),
        "aprobaciones": [a for a in values.get("aprobaciones", []) if a.get("turno", 1) == values.get("turno", 1)],
        "advertencias": values.get("advertencias", []),
        "tokens": tokens_del_turno(values),
        "tokens_conversacion": values.get("tokens", 0),
        "tokens_por_nodo": values.get("tokens_por_nodo", {}),
        "decisiones": [{"paso": d["paso"], "siguiente": d["siguiente"], "forzada": d["forzada"], "razon": d["razon"]}
                       for d in values.get("decisiones", [])],
        "aportes": [{"agente": c["agente"], "iteracion": c["iteracion"], "herramientas": c["herramientas"], "ok": c["ok"]}
                    for c in values.get("contribuciones", [])],
    }
