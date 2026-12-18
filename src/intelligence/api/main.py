"""API REST del Atlas Intelligence.

    POST /conversations                      crea una conversación (y opcionalmente encola el primer turno)
    POST /conversations/{id}/messages        encola un turno nuevo (202; 409 si hay uno en curso)
    GET  /conversations/{id}                 datos e historial (leído del checkpointer en Redis)
    GET  /conversations                      últimas conversaciones
    POST /tasks                              consulta suelta: un job de un solo turno (202)
    GET  /tasks/{job_id}                     estado: PENDING | RUNNING | WAITING_APPROVAL | DONE | FAILED
    GET  /tasks                              últimos jobs
    POST /tasks/{job_id}/approve             aprobación humana de una tarea pausada (202)
    GET  /health                             Redis, workers y observabilidad
    GET  /ui/                                interfaz web (estática, usa los mismos endpoints)

Levantar:  uvicorn intelligence.api.main:app --port 8000      (docs interactivas en /docs)

Todas las entradas y salidas pasan por modelos Pydantic (`api/schemas.py`): FastAPI rechaza un pedido
inválido con 422 y valida cada respuesta contra su `response_model`. Los endpoints solo hablan con Redis
mediante `redis.asyncio`; ninguno ejecuta el grafo, así que el event loop queda libre. El grafo lo
ejecutan los workers (tareas de asyncio en este proceso, o un proceso aparte con `python -m intelligence.worker`).
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from redis.exceptions import RedisError

from intelligence.api.schemas import (AprobacionAceptada, Conversacion, ConversacionCreada, ConversacionDetalle,
                                      ConversacionRequest, DecisionRequest, ErrorResponse, Health, Job, JobAceptado,
                                      JobResumen, MensajeRequest, TaskRequest, TurnoConversacion)
from intelligence.config import settings
from intelligence.conversations import ConversacionStore
from intelligence.graph.builder import config_job
from intelligence.observability import tracing as observability
from intelligence.observability.instrumentation import PHOENIX_URL
from intelligence.worker import recursos

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("api")

INTERFAZ = Path(__file__).parent / "static"
NO_ENCONTRADO = {404: {"model": ErrorResponse, "description": "No existe (o expiró)"}}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with recursos() as r:
        app.state.jobs = r.jobs
        app.state.redis = r.redis
        app.state.grafo = r.grafo
        app.state.conversaciones = ConversacionStore(r.redis, r.jobs, ttl_dias=settings.ttl_dias)
        tareas = await r.worker.iniciar(settings.workers) if settings.workers_en_api else []
        app.state.workers = len(tareas)
        logger.info("API lista: %d workers en este proceso", len(tareas))
        try:
            yield
        finally:
            for t in tareas:
                t.cancel()
            with suppress(asyncio.CancelledError):
                await asyncio.gather(*tareas)


app = FastAPI(title="Atlas Intelligence: orquestación multiagente con aprobación humana", version="1.0.0", lifespan=lifespan,
              description="Encola consultas y conversaciones que resuelve un equipo de agentes (LangGraph) con "
                          "RAG híbrido sobre Pinecone. Estado y checkpoints en Redis; trazas en Arize Phoenix.")


@app.exception_handler(RedisError)
async def redis_caido(_: Request, exc: RedisError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": f"Redis no disponible: {exc}"})


def _aceptado(job: dict[str, Any]) -> JobAceptado:
    return JobAceptado(job_id=job["job_id"], status=job["status"], status_url=f"/tasks/{job['job_id']}",
                       conversation_id=job.get("conversation_id") or None)


# --------------------------------------------------------------------------- conversaciones


@app.post("/conversations", status_code=201, response_model=ConversacionCreada, tags=["conversaciones"])
async def crear_conversacion(body: ConversacionRequest, request: Request) -> ConversacionCreada:
    """Crea una conversación. Si trae `mensaje`, encola también el primer turno."""
    convs: ConversacionStore = request.app.state.conversaciones
    conv = await convs.crear()
    job = None
    if body.mensaje:
        _, nuevo = await convs.enviar(conv["conversation_id"], body.mensaje)
        job = _aceptado(nuevo)  # type: ignore[arg-type]
        conv = await convs.get(conv["conversation_id"])
    return ConversacionCreada(conversacion=Conversacion.model_validate(conv), job=job)


@app.post("/conversations/{conversation_id}/messages", status_code=202, response_model=JobAceptado,
          tags=["conversaciones"],
          responses={**NO_ENCONTRADO, 409: {"model": ErrorResponse, "description": "Hay un turno en curso"}})
async def enviar_mensaje(conversation_id: str, body: MensajeRequest, request: Request) -> JobAceptado:
    """Encola un turno. El grafo corre sobre el `thread_id` de la conversación, así que recuerda lo anterior."""
    resultado, job = await request.app.state.conversaciones.enviar(conversation_id, body.mensaje,
                                                                   simular_falla=body.simular_falla)
    if resultado == "no_existe":
        raise HTTPException(404, "conversation_id no encontrado")
    if resultado == "ocupada":
        raise HTTPException(409, f"La conversación tiene un turno en curso (job {job['job_id']}, {job['status']}). "
                                 "Esperá a que termine o aprobalo si está esperando aprobación.")
    return _aceptado(job)  # type: ignore[arg-type]


@app.get("/conversations/{conversation_id}", response_model=ConversacionDetalle, tags=["conversaciones"],
         responses=NO_ENCONTRADO)
async def ver_conversacion(conversation_id: str, request: Request) -> ConversacionDetalle:
    """Datos de la conversación y sus turnos cerrados, leídos del checkpointer (persisten tras reiniciar)."""
    conv = await request.app.state.conversaciones.get(conversation_id)
    if conv is None:
        raise HTTPException(404, "conversation_id no encontrado")
    estado = await request.app.state.grafo.aget_state(config_job(conversation_id))
    historial = [TurnoConversacion.model_validate(t) for t in estado.values.get("historial", [])]
    return ConversacionDetalle(**conv, historial=historial)


@app.get("/conversations", response_model=list[Conversacion], tags=["conversaciones"])
async def listar_conversaciones(request: Request, limite: int = Query(20, ge=1, le=200)) -> list[Conversacion]:
    return [Conversacion.model_validate(c) for c in await request.app.state.conversaciones.listar(limite)]


# --------------------------------------------------------------------------- tareas sueltas y aprobación


@app.post("/tasks", status_code=202, response_model=JobAceptado, tags=["tareas"])
async def crear_tarea(body: TaskRequest, request: Request) -> JobAceptado:
    """Encola la tarea y devuelve el job_id enseguida. El resultado se consulta con GET /tasks/{job_id}."""
    return _aceptado(await request.app.state.jobs.crear(body.consulta, simular_falla=body.simular_falla))


@app.get("/tasks/{job_id}", response_model=Job, tags=["tareas"], responses=NO_ENCONTRADO)
async def estado_tarea(job_id: str, request: Request) -> Job:
    job = await request.app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job_id no encontrado")
    return Job.model_validate(job)


@app.get("/tasks", response_model=list[JobResumen], tags=["tareas"])
async def listar_tareas(request: Request, limite: int = Query(20, ge=1, le=200)) -> list[JobResumen]:
    return [JobResumen.model_validate(j) for j in await request.app.state.jobs.listar(limite)]


@app.post("/tasks/{job_id}/approve", status_code=202, response_model=AprobacionAceptada,
          tags=["human-in-the-loop"],
          responses={**NO_ENCONTRADO, 409: {"model": ErrorResponse, "description": "No espera aprobación"}})
async def aprobar(job_id: str, decision: DecisionRequest, request: Request) -> AprobacionAceptada:
    """Aprueba o rechaza una tarea pausada. No espera al grafo: encola la reanudación y vuelve enseguida."""
    resultado = await request.app.state.jobs.reanudar(job_id, decision.model_dump())
    if resultado == "no_existe":
        raise HTTPException(404, "job_id no encontrado")
    if resultado == "no_espera":
        raise HTTPException(409, "La tarea no está esperando aprobación")
    return AprobacionAceptada(job_id=job_id, status="PENDING", decision=decision)


@app.get("/health", response_model=Health, tags=["operación"])
async def health(request: Request) -> Health:
    await request.app.state.redis.ping()
    return Health(redis="ok", workers=request.app.state.workers, observabilidad=observability.activo(),
                  pendientes=await request.app.state.redis.llen("jobs:queue"),
                  phoenix_url=(settings.phoenix_url_publica or PHOENIX_URL) if observability.activo() else None)


@app.get("/", include_in_schema=False)
async def raiz() -> RedirectResponse:
    return RedirectResponse("/ui/")


app.mount("/ui", StaticFiles(directory=INTERFAZ, html=True), name="interfaz")
