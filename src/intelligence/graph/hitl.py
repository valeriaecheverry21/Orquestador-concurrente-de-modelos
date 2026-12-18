"""Human-in-the-loop: qué tareas son críticas, el nodo que pausa el grafo y el endpoint que lo reanuda.

Una tarea es crítica en dos casos:

1. **Herramienta con efectos secundarios**: la consulta pide ejecutar una acción sobre un pedido
   ("reembolsá el pedido PED-2041", "cancelar el pedido PED-2093"). El equipo investiga y redacta la
   respuesta, pero la acción (`ejecutar_accion`) solo corre si una persona la aprueba. La pausa es
   obligatoria: no hay camino en el grafo que llegue a `ejecutar_accion` sin pasar por la aprobación.
2. **Costo alto**: la tarea ya consumió más tokens que `APP_PRESUPUESTO_TOKENS` y el supervisor quiere
   seguir delegando. Se pide permiso antes de gastar más; si se rechaza, se cierra con lo disponible.

`interrupt()` guarda el estado en el checkpointer (Redis) y corta la ejecución. El worker marca el job
como WAITING_APPROVAL y libera el worker: la tarea no ocupa nada mientras espera. `POST /tasks/{id}/approve`
encola la reanudación, que corre `Command(resume=decision)` sobre el mismo `thread_id`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

from fastapi import APIRouter, HTTPException, Request
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from intelligence.graph.state import texto
from intelligence.agents.tools import _base, _total

TipoAccion = Literal["reembolso", "cancelacion"]
Motivo = Literal["accion", "costo"]


class Accion(TypedDict):
    tipo: TipoAccion
    pedido_id: str
    existe: bool
    monto: int | None
    cliente: str | None
    estado_pedido: str | None


# Verbo de acción seguido de un id de pedido en la misma oración. Exige el id a propósito: "pedidos no
# cancelados" es una consulta, no una orden, y no debe pausar nada.
_PATRON_ACCION = re.compile(
    r"\b(?P<verbo>reembols\w*|devolv\w*|cancel\w*|anul\w*)\b[^.?!\n]{0,40}?\b(?P<pedido>PED-\d{4})\b",
    re.IGNORECASE,
)


def detectar_accion(consulta: str) -> Accion | None:
    """Devuelve la acción con efectos secundarios que pide la consulta, o None si es solo una consulta."""
    m = _PATRON_ACCION.search(consulta)
    if m is None:
        return None
    verbo = m.group("verbo").lower()
    tipo: TipoAccion = "cancelacion" if verbo.startswith(("cancel", "anul")) else "reembolso"
    pedido_id = m.group("pedido").upper()
    base = _base()
    pedido = next((p for p in base["pedidos"] if p["pedido_id"] == pedido_id), None)
    if pedido is None:
        return {"tipo": tipo, "pedido_id": pedido_id, "existe": False, "monto": None, "cliente": None,
                "estado_pedido": None}
    cliente = next((c["nombre"] for c in base["clientes"] if c["cliente_id"] == pedido["cliente_id"]), None)
    return {"tipo": tipo, "pedido_id": pedido_id, "existe": True, "monto": _total(pedido), "cliente": cliente,
            "estado_pedido": pedido["estado"]}


def _pesos(monto: int | None) -> str:
    return "$?" if monto is None else "$" + f"{monto:,}".replace(",", ".")


# --------------------------------------------------------------------------- nodo del grafo


class Decision(BaseModel):
    """Lo que manda la persona que revisa. También es el valor con el que se reanuda el `interrupt`."""

    aprobado: bool
    comentario: str = Field(default="", max_length=500)
    revisor: str = Field(default="anonimo", max_length=80)


def solicitud(state: dict[str, Any], presupuesto: int) -> dict[str, Any]:
    """Arma lo que ve el revisor: por qué se pausó y qué se va a hacer si aprueba."""
    if state.get("task_completed"):
        accion: Accion = state["accion"]
        verbo = "reembolsar" if accion["tipo"] == "reembolso" else "cancelar"
        return {
            "motivo": "accion",
            "mensaje": (f"El sistema va a {verbo} el pedido {accion['pedido_id']} de {accion['cliente']} "
                        f"por {_pesos(accion['monto'])} (estado actual: {accion['estado_pedido']}). "
                        "Es una acción con efectos secundarios: necesita aprobación."),
            "accion": accion,
            "respuesta_propuesta": texto(state["messages"][-1]) if state.get("messages") else "",
        }
    return {
        "motivo": "costo",
        "mensaje": (f"La tarea ya usó {state.get('tokens', 0)} tokens y superó el presupuesto de {presupuesto}. "
                    f"El supervisor quiere delegar en '{state['next_agent']}'. ¿Se autoriza seguir?"),
        "tokens": state.get("tokens", 0),
        "presupuesto": presupuesto,
        "siguiente": state["next_agent"],
        "instruccion": state.get("instruccion_actual", ""),
    }


def crear_nodo_aprobacion(presupuesto: int) -> Callable[..., Awaitable[Command]]:
    async def aprobacion_humana(state: dict[str, Any]) -> Command[
            Literal["investigador", "analista", "sintesis", "ejecutar_accion", "__end__"]]:
        pedido = solicitud(state, presupuesto)
        # Al reanudar, el nodo se ejecuta otra vez desde el principio e interrupt() devuelve la decisión.
        # Por eso todo lo anterior a esta línea no tiene efectos secundarios.
        decision = Decision.model_validate(interrupt(pedido))
        registro = {"motivo": pedido["motivo"], "aprobado": decision.aprobado, "comentario": decision.comentario,
                    "revisor": decision.revisor, "fecha": datetime.now(UTC).isoformat(timespec="seconds")}

        if pedido["motivo"] == "accion":
            if decision.aprobado:
                return Command(goto="ejecutar_accion", update={"aprobaciones": [registro]})
            rechazo = {"estado": "rechazada", "accion": state["accion"], "motivo": decision.comentario}
            aviso = AIMessage(f"La acción sobre {state['accion']['pedido_id']} NO se ejecutó: el revisor la rechazó.",
                              name="aprobacion_humana")
            return Command(goto=END, update={"aprobaciones": [registro], "resultado_accion": rechazo,
                                             "messages": [aviso]})

        if decision.aprobado:
            return Command(goto=state["next_agent"], update={"aprobaciones": [registro], "costo_aprobado": True})
        aviso = f"El revisor no autorizó seguir gastando tokens ({state.get('tokens', 0)} usados); se cierra con lo disponible."
        return Command(goto="sintesis", update={"aprobaciones": [registro], "advertencias": [aviso]})

    return aprobacion_humana


Ejecutor = Callable[[Accion, dict[str, Any], str], Awaitable[dict[str, Any]]]


def crear_nodo_ejecucion(ejecutor: Ejecutor) -> Callable[..., Awaitable[dict[str, Any]]]:
    """Nodo con efectos secundarios: solo se llega acá desde `aprobacion_humana` con aprobado=True."""

    async def ejecutar_accion(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
        job_id = config["configurable"]["thread_id"]
        resultado = await ejecutor(state["accion"], state["aprobaciones"][-1], job_id)
        aviso = AIMessage(f"Acción ejecutada: {state['accion']['tipo']} de {state['accion']['pedido_id']} "
                          f"({resultado['estado']}).", name="ejecutar_accion")
        return {"resultado_accion": resultado, "messages": [aviso]}

    return ejecutar_accion


def crear_ejecutor_redis(redis: Any) -> Ejecutor:
    """Ejecuta la acción registrándola en Redis (simula el sistema de pagos / pedidos).

    Idempotente por job: si el worker se cae justo después de ejecutar y el grafo repite el nodo,
    `SET NX` evita un segundo reembolso y se devuelve el registro original.
    """

    async def ejecutar(accion: Accion, aprobacion: dict[str, Any], job_id: str) -> dict[str, Any]:
        clave = f"acciones:{job_id}"
        registro = {"estado": "ejecutada", "accion": accion, "aprobado_por": aprobacion["revisor"],
                    "fecha": datetime.now(UTC).isoformat(timespec="seconds"), "registro": clave}
        if await redis.set(clave, json.dumps(registro, ensure_ascii=False), nx=True):
            await redis.rpush("acciones:log", json.dumps({"job_id": job_id, **registro}, ensure_ascii=False))
            return registro
        return {**json.loads(await redis.get(clave)), "estado": "ya_ejecutada"}

    return ejecutar


# --------------------------------------------------------------------------- endpoint

router = APIRouter(tags=["human-in-the-loop"])


@router.post("/tasks/{job_id}/approve", status_code=202)
async def aprobar(job_id: str, decision: Decision, request: Request) -> dict[str, Any]:
    """Aprueba o rechaza una tarea pausada. No espera al grafo: encola la reanudación y vuelve enseguida."""
    jobs = request.app.state.jobs
    resultado = await jobs.reanudar(job_id, decision.model_dump())
    if resultado == "no_existe":
        raise HTTPException(404, "job_id no encontrado")
    if resultado == "no_espera":
        raise HTTPException(409, "La tarea no está esperando aprobación")
    return {"job_id": job_id, "status": "PENDING", "decision": decision.model_dump()}
