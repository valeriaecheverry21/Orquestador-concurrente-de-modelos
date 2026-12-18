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
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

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


class OrquestadorState(MessagesState):
    """Estado del grafo. `messages` (heredado) guarda la consulta, los aportes y la respuesta final."""

    next_agent: Destino
    instruccion_actual: str
    contribuciones: Annotated[list[Contribucion], operator.add]
    decisiones: Annotated[list[Decision], operator.add]
    advertencias: Annotated[list[str], operator.add]
    pasos: int
    task_completed: bool


def ultimo_aporte(contribuciones: list[Contribucion], agente: Especialista) -> Contribucion | None:
    """El aporte más reciente de un agente: un refinamiento reemplaza a la versión anterior."""
    return next((c for c in reversed(contribuciones) if c["agente"] == agente), None)


def veces(contribuciones: list[Contribucion], agente: Especialista) -> int:
    return sum(c["agente"] == agente for c in contribuciones)


def texto(mensaje: BaseMessage) -> str:
    """Texto plano de un mensaje (Anthropic devuelve el contenido como lista de bloques)."""
    return str(mensaje.text)
