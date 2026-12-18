"""Supervisor: el router del grafo. Decide quién interviene ahora o si ya se puede cerrar.

El LLM devuelve una `DecisionLLM` estructurada (Pydantic → tool calling), así la salida siempre es uno
de los nombres de nodo válidos y no hace falta parsear texto libre. Antes de elegir, completa una
rúbrica de suficiencia (datos completos, cálculos verificados, sin contradicciones).

Encima del LLM hay reglas en código que no dependen de que el modelo "se porte bien":
- `MAX_PASOS`: tope de decisiones del supervisor. Al alcanzarlo se va a la síntesis sí o sí.
- `MAX_ITERACIONES`: tope de intervenciones por especialista (1 aporte + 1 refinamiento). Si el LLM
  pide una tercera, se fuerza la síntesis con una advertencia.
- Si el LLM cierra con la rúbrica incompleta, o falla la llamada, se cierra igual pero la síntesis
  recibe una advertencia y se la informa al usuario.
Eso evita el "supervisor infinito".
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from intelligence.graph.state import (ESPECIALISTAS, Contribucion, Decision, Destino, OrquestadorState, Rubrica,
                                      contexto_conversacion, veces)

logger = logging.getLogger("orquestador")

MAX_PASOS = 6
MAX_ITERACIONES = 2

PROMPT_SUPERVISOR = """Sos el Supervisor de un equipo de análisis de Cordillera Logística (empresa ficticia).
Dada la consulta del usuario y los aportes que ya hicieron los especialistas, decidís quién debe
intervenir ahora o si es momento de finalizar.

Especialistas:
- investigador: consigue datos de fuentes (base de clientes y pedidos, runbooks y manual técnico de Atlas).
  No calcula.
- analista: hace cálculos, estadísticas, porcentajes y valida los datos. No tiene acceso a las fuentes:
  solo ve tu instrucción y el último aporte del investigador.

Rúbrica de suficiencia (evaluala ANTES de decidir, con lo que hay hasta ahora):
1. datos_completos: el investigador trajo TODOS los datos que la consulta necesita, con valores concretos.
   Si la consulta no requiere datos, es true.
2. calculos_verificados: todo número derivado (sumas, promedios, porcentajes, conteos) lo calculó el
   analista con sus herramientas. Si la consulta no requiere cálculos, es true.
3. sin_contradicciones: los aportes no se contradicen y ninguno dice "FALTAN DATOS:" o "CONFLICTO:"
   sin resolver.

Cómo decidir:
- Si datos_completos es false → investigador, indicando exactamente qué datos faltan.
- Si los datos están pero calculos_verificados es false → analista, con la lista de cálculos a hacer.
- Si el analista reportó FALTAN DATOS o CONFLICTO → investigador para refinar, citando el problema.
- Si las tres condiciones son true → FINISH. No pidas refinamientos "por las dudas".
- Cada especialista puede intervenir como máximo {max_iter} veces: no pidas refinamientos menores.

La instrucción tiene que entenderse sola: el especialista no ve la conversación ni los otros aportes
(salvo el analista, que ve el último aporte del investigador). Escribila en español.

Si hay CONVERSACIÓN PREVIA, la consulta puede referirse a ella ("¿y el otro cliente?", "ese pedido"):
resolvé la referencia y escribí en la instrucción los nombres, ids y datos concretos. Los datos de turnos
anteriores sirven de contexto, pero si la consulta necesita números hay que pedirlos y calcularlos de nuevo."""


class RubricaLLM(BaseModel):
    datos_completos: bool = Field(description="El investigador trajo todos los datos que la consulta necesita.")
    calculos_verificados: bool = Field(description="Todo número derivado lo calculó el analista con herramientas.")
    sin_contradicciones: bool = Field(description="No hay contradicciones ni FALTAN DATOS/CONFLICTO sin resolver.")
    observaciones: str = Field(description="Una frase: qué falta o por qué está completo.")


class DecisionLLM(BaseModel):
    """Decisión del supervisor."""

    rubrica: RubricaLLM
    siguiente: Literal["investigador", "analista", "FINISH"] = Field(
        description="Quién interviene ahora, o FINISH si la rúbrica está completa.")
    instruccion: str = Field(description="Instrucción autocontenida para el especialista (vacía si FINISH).")
    razon: str = Field(description="Por qué se elige ese siguiente paso, en una frase.")


def consulta_usuario(state: OrquestadorState) -> str:
    humanos = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    return str(humanos[-1].text) if humanos else ""


def _resumen_aportes(contribuciones: list[Contribucion]) -> str:
    if not contribuciones:
        return "(todavía ningún especialista intervino)"
    bloques = []
    for c in contribuciones:
        estado = "" if c["ok"] else " [NO TERMINÓ]"
        bloques.append(
            f"[{c['agente']} #{c['iteracion']}]{estado}\n"
            f"Instrucción recibida: {c['instruccion']}\n"
            f"Herramientas usadas: {', '.join(c['herramientas']) or 'ninguna'}\n"
            f"Resultado:\n{c['resultado']}"
        )
    return "\n\n".join(bloques)


def mensajes_supervisor(state: OrquestadorState) -> list[BaseMessage]:
    """Contexto acotado del supervisor: la consulta, los aportes y el presupuesto. Nada de ToolMessages."""
    contribuciones = state.get("contribuciones", [])
    paso = state.get("pasos", 0) + 1
    presupuesto = ", ".join(f"{a}: {veces(contribuciones, a)}/{MAX_ITERACIONES}" for a in ESPECIALISTAS)
    previa = contexto_conversacion(state)
    cuerpo = (
        (f"CONVERSACIÓN PREVIA:\n{previa}\n\n" if previa else "")
        + f"CONSULTA DEL USUARIO:\n{consulta_usuario(state)}\n\n"
        f"APORTES HASTA AHORA:\n{_resumen_aportes(contribuciones)}\n\n"
        f"PRESUPUESTO: decisión {paso} de {MAX_PASOS}; intervenciones usadas → {presupuesto}."
    )
    return [SystemMessage(PROMPT_SUPERVISOR.format(max_iter=MAX_ITERACIONES)), HumanMessage(cuerpo)]


def crear_supervisor(model: BaseChatModel) -> Callable[[OrquestadorState], Awaitable[dict[str, Any]]]:
    # Los Claude actuales no admiten forzar una tool para la salida estructurada: se usa json_schema.
    opciones = {"method": "json_schema"} if getattr(model, "_llm_type", "") == "anthropic-chat" else {}
    decisor = model.with_structured_output(DecisionLLM, **opciones).with_retry(stop_after_attempt=3)  # 503/429 transitorios

    async def supervisor(state: OrquestadorState) -> dict[str, Any]:
        contribuciones = state.get("contribuciones", [])
        paso = state.get("pasos", 0) + 1
        advertencias: list[str] = []
        forzada = False

        if paso > MAX_PASOS:
            llm = None
            advertencias.append(f"Se alcanzó el tope de {MAX_PASOS} decisiones del supervisor.")
        else:
            try:
                llm = await decisor.ainvoke(mensajes_supervisor(state))
            except Exception as e:  # noqa: BLE001 - cualquier falla del LLM termina en una síntesis segura
                logger.warning("El supervisor falló: %s", e)
                llm = None
                advertencias.append(f"El supervisor no pudo decidir ({type(e).__name__}); se cierra con lo disponible.")

        if llm is None:
            forzada = True
            rubrica: Rubrica = {"datos_completos": False, "calculos_verificados": False,
                                "sin_contradicciones": False, "observaciones": advertencias[-1]}
            siguiente: Destino = "sintesis"
            instruccion, razon = "", advertencias[-1]
        else:
            rubrica = llm.rubrica.model_dump()  # type: ignore[assignment]
            instruccion, razon = llm.instruccion.strip(), llm.razon
            siguiente = "sintesis" if llm.siguiente == "FINISH" else llm.siguiente
            if siguiente != "sintesis" and veces(contribuciones, siguiente) >= MAX_ITERACIONES:
                forzada = True
                advertencias.append(
                    f"El supervisor pidió otra intervención de '{siguiente}' pero ya usó sus {MAX_ITERACIONES} "
                    f"intervenciones. Pendiente: {razon}")
                siguiente = "sintesis"
            elif siguiente == "sintesis" and not all(
                    rubrica[k] for k in ("datos_completos", "calculos_verificados", "sin_contradicciones")):
                advertencias.append(f"Se cerró con la rúbrica incompleta: {rubrica['observaciones']}")
            if siguiente != "sintesis" and not instruccion:
                instruccion = consulta_usuario(state)  # nunca mandar a un especialista sin instrucción

        decision: Decision = {"paso": paso, "siguiente": siguiente, "instruccion": instruccion,
                              "razon": razon, "rubrica": rubrica, "forzada": forzada}
        logger.info("Supervisor paso %d → %s%s", paso, siguiente, " (forzada)" if forzada else "")
        return {"next_agent": siguiente, "instruccion_actual": instruccion, "pasos": paso,
                "decisiones": [decision], "advertencias": advertencias}

    return supervisor
