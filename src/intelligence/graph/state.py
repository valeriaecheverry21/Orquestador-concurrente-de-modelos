"""Estado compartido del orquestador multi-agente (Pre-entrega 6).

`OrquestadorState` hereda de `MessagesState` (campo `messages` con el reducer `add_messages`) y suma
los campos que necesita la supervisión:

- `contribuciones`: registro de qué agente aportó qué. Usa `operator.add` como reducer, así cada nodo
  devuelve solo su aporte nuevo y LangGraph lo agrega a la lista; nada se pisa ni se pierde aunque un
  especialista se ejecute más de una vez (refinamiento).
- `decisiones`: bitácora del supervisor (a quién derivó, con qué instrucción, por qué y cómo evaluó
  la rúbrica). Sirve para auditar el flujo y para la demo.
- `next_agent` / `instruccion_actual`: lo que el supervisor decidió en el último paso. La arista
  condicional lee `next_agent` y el especialista lee SOLO `instruccion_actual` (no todo el historial).
- `pasos` / `task_completed`: contador para la condición de parada y bandera de fin.

Conversaciones de varios turnos (el `thread_id` del checkpointer es la conversación):

- **Memoria de la conversación**, persiste entre turnos: `messages` y `historial` (pregunta y respuesta
  final de cada turno). Con eso el supervisor resuelve referencias como "¿y el otro cliente?".
- **Memoria de trabajo del turno**, se reinicia al empezar cada turno: `contribuciones`, `decisiones` y
  `advertencias` usan el reducer `por_turno`, que acumula dentro del turno y vuelve a `[]` cuando un nodo
  devuelve `None`. Así los topes del supervisor (2 intervenciones por especialista, 6 decisiones) se
  cuentan por turno y no por conversación.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage

from langgraph.graph import MessagesState

Especialista = Literal["investigador", "analista"]
Destino = Literal["investigador", "analista", "sintesis"]

ESPECIALISTAS: tuple[Especialista, ...] = ("investigador", "analista")


class Contribucion(TypedDict):
    """Un aporte de un especialista: quién, en qué vuelta, qué se le pidió y qué devolvió."""

    agente: Especialista
    iteracion: int  # 1 = primer aporte de ese agente, 2 = primer refinamiento, ...
    instruccion: str  # la instrucción exacta que recibió del supervisor
    resultado: str  # la respuesta final del especialista
    herramientas: list[str]  # herramientas que llamó, en orden
    ok: bool  # False si el especialista no pudo terminar (error o límite de pasos)


class Rubrica(TypedDict):
    """Evaluación del supervisor antes de cada decisión (ver `PROMPT_SUPERVISOR`)."""

    datos_completos: bool
    calculos_verificados: bool
    sin_contradicciones: bool
    observaciones: str


class Decision(TypedDict):
    paso: int
    siguiente: Destino
    instruccion: str
    razon: str
    rubrica: Rubrica
    forzada: bool  # True si el código anuló la elección del LLM (límite de pasos o de revisiones)


def por_turno(actual: list[Any] | None, nuevo: list[Any] | None) -> list[Any]:
    """Reducer de la memoria de trabajo: suma dentro del turno; `None` la reinicia (nuevo turno)."""
    if nuevo is None:
        return []
    return [*(actual or []), *nuevo]


class Turno(TypedDict):
    """Un intercambio ya cerrado de la conversación."""

    turno: int
    consulta: str
    respuesta: str


class OrquestadorState(MessagesState):
    """Estado del grafo. `messages` (heredado) guarda la consulta, los aportes y la respuesta final."""

    next_agent: Destino
    instruccion_actual: str
    contribuciones: Annotated[list[Contribucion], por_turno]
    decisiones: Annotated[list[Decision], por_turno]
    advertencias: Annotated[list[str], por_turno]
    pasos: int
    task_completed: bool
    turno: int  # 1 en el primer intercambio de la conversación
    historial: Annotated[list[Turno], operator.add]


MAX_TURNOS_CONTEXTO = 3  # turnos anteriores que ven el supervisor y la síntesis
MAX_CARACTERES_RESPUESTA = 800  # cada respuesta previa se recorta: contexto acotado también entre turnos


def contexto_conversacion(state: dict[str, Any]) -> str:
    """Resumen de los últimos turnos (pregunta y respuesta), o "" si es el primer intercambio."""
    previos = state.get("historial", [])[-MAX_TURNOS_CONTEXTO:]
    bloques = []
    for t in previos:
        respuesta = t["respuesta"]
        if len(respuesta) > MAX_CARACTERES_RESPUESTA:
            respuesta = respuesta[:MAX_CARACTERES_RESPUESTA] + "…"
        bloques.append(f"[turno {t['turno']}] USUARIO: {t['consulta']}\n[turno {t['turno']}] RESPUESTA: {respuesta}")
    return "\n\n".join(bloques)


def ultimo_aporte(contribuciones: list[Contribucion], agente: Especialista) -> Contribucion | None:
    """El aporte más reciente de un agente: un refinamiento reemplaza a la versión anterior."""
    return next((c for c in reversed(contribuciones) if c["agente"] == agente), None)


def veces(contribuciones: list[Contribucion], agente: Especialista) -> int:
    return sum(c["agente"] == agente for c in contribuciones)


def texto(mensaje: BaseMessage) -> str:
    """Texto plano de un mensaje (Anthropic devuelve el contenido como lista de bloques)."""
    return str(mensaje.text)
