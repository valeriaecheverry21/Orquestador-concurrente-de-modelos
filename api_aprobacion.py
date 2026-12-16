"""Reembolsos con aprobación humana: el grafo se pausa si el monto es crítico.

CHECKPOINTER=memoria (por defecto) guarda el estado en el proceso: se pierde al
reiniciar. CHECKPOINTER=redis lo guarda en Redis y sobrevive al reinicio.
"""
import os
from contextlib import asynccontextmanager
from typing import TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.redis import RedisSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

load_dotenv()
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379")
MONTO_CRITICO = 1000  # por encima de este monto decide una persona


class Reembolso(TypedDict, total=False):
    monto: float
    aprobado: bool
    resultado: str


class Decision(BaseModel):
    aprobado: bool


def es_critico(state: Reembolso) -> str:
    return "revision" if state["monto"] > MONTO_CRITICO else "reembolsar"


def revision(state: Reembolso) -> Reembolso:
    # interrupt guarda el estado en el checkpointer y detiene el grafo. Al
    # reanudar, el nodo se ejecuta de nuevo y interrupt devuelve la decisión.
    return {"aprobado": interrupt({"monto": state["monto"]})}


def segun_decision(state: Reembolso) -> str:
    return "reembolsar" if state["aprobado"] else "rechazar"


def reembolsar(state: Reembolso) -> Reembolso:
    return {"resultado": f"Reembolso de ${state['monto']:g} procesado"}


def rechazar(state: Reembolso) -> Reembolso:
    return {"resultado": "Reembolso rechazado por el revisor"}


def build_graph(checkpointer):
    g = StateGraph(Reembolso)
    g.add_node("revision", revision)
    g.add_node("reembolsar", reembolsar)
    g.add_node("rechazar", rechazar)
    g.add_conditional_edges(START, es_critico, ["revision", "reembolsar"])
    g.add_conditional_edges("revision", segun_decision, ["reembolsar", "rechazar"])
    g.add_edge("reembolsar", END)
    g.add_edge("rechazar", END)
    return g.compile(checkpointer=checkpointer)


@asynccontextmanager
async def lifespan(app: FastAPI):
    tipo = os.getenv("CHECKPOINTER", "memoria")
    if tipo == "redis":
        with RedisSaver.from_conn_string(REDIS_URL) as saver:
            saver.setup()  # crea los índices la primera vez
            app.state.graph = build_graph(saver)
            yield
    elif tipo == "memoria":
        app.state.graph = build_graph(MemorySaver())
        yield
    else:
        raise ValueError(f"CHECKPOINTER inválido: {tipo!r} (usar 'memoria' o 'redis')")


app = FastAPI(lifespan=lifespan)


def config(task_id: str) -> dict:
    # El thread_id identifica la tarea: con él se recupera su estado guardado.
    return {"configurable": {"thread_id": task_id}}


def leer_tarea(task_id: str) -> dict | None:
    snapshot = app.state.graph.get_state(config(task_id))
    if not snapshot.values:
        return None
    estado = "esperando_aprobacion" if snapshot.next else "completado"
    return {"task_id": task_id, "estado": estado, "monto": snapshot.values["monto"],
            "resultado": snapshot.values.get("resultado")}


@app.post("/tasks/{task_id}/start")
def start_task(task_id: str, monto: float):
    if leer_tarea(task_id):
        raise HTTPException(409, "La tarea ya existe")
    app.state.graph.invoke({"monto": monto}, config(task_id))
    return leer_tarea(task_id)


@app.get("/tasks/{task_id}")
def get_task(task_id: str):
    tarea = leer_tarea(task_id)
    if tarea is None:
        raise HTTPException(404, "Tarea no encontrada")
    return tarea


@app.post("/tasks/{task_id}/approve")
def approve_task(task_id: str, decision: Decision):
    if get_task(task_id)["estado"] != "esperando_aprobacion":
        raise HTTPException(409, "La tarea no está esperando aprobación")
    app.state.graph.invoke(Command(resume=decision.aprobado), config(task_id))
    return leer_tarea(task_id)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
