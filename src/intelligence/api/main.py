"""API REST del orquestador multi-agente (Pre-entrega 7).

    POST /tasks                  encola la consulta y devuelve job_id (202, no espera al grafo)
    GET  /tasks/{job_id}         estado: PENDING | RUNNING | WAITING_APPROVAL | DONE | FAILED
    GET  /tasks                  últimos jobs
    POST /tasks/{job_id}/approve aprobación humana (ver intelligence/graph/hitl.py)
    GET  /health                 Redis, workers y observabilidad

Levantar:  uvicorn intelligence.api.main:app --port 8000      (docs interactivas en /docs)

Los endpoints solo hablan con Redis mediante `redis.asyncio`: ninguno ejecuta el grafo ni hace E/S
bloqueante, así que el event loop queda libre aunque haya varias tareas corriendo. El grafo lo ejecutan
los workers (tareas de asyncio en este mismo proceso, o un proceso aparte con `python -m intelligence.worker`).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from redis.exceptions import RedisError

from intelligence.observability import tracing as observability
from intelligence.config import settings
from intelligence.graph.hitl import router as hitl_router
from intelligence.worker import recursos

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with recursos() as r:
        app.state.jobs = r.jobs
        app.state.redis = r.redis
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


app = FastAPI(title="Orquestador multi-agente: API de producción", version="1.0.0", lifespan=lifespan)
app.include_router(hitl_router)


@app.exception_handler(RedisError)
async def redis_caido(_: Request, exc: RedisError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": f"Redis no disponible: {exc}"})


class TaskRequest(BaseModel):
    consulta: str = Field(min_length=3, max_length=4000, examples=[
        "Para Distribuidora Andina: ¿cuánto suman sus pedidos no cancelados y cuál es el promedio?"])
    simular_falla: bool = Field(default=False, description="Hace fallar el grafo para probar el estado FAILED.")


@app.post("/tasks", status_code=202)
async def crear_tarea(body: TaskRequest, request: Request) -> dict[str, Any]:
    """Encola la tarea y devuelve el job_id enseguida. El resultado se consulta con GET /tasks/{job_id}."""
    job = await request.app.state.jobs.crear(body.consulta, simular_falla=body.simular_falla)
    return {"job_id": job["job_id"], "status": job["status"], "status_url": f"/tasks/{job['job_id']}"}


@app.get("/tasks/{job_id}")
async def estado_tarea(job_id: str, request: Request) -> dict[str, Any]:
    job = await request.app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job_id no encontrado")
    return job


@app.get("/tasks")
async def listar_tareas(request: Request, limite: int = Query(20, ge=1, le=200)) -> list[dict[str, Any]]:
    return await request.app.state.jobs.listar(limite)


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    await request.app.state.redis.ping()
    return {"redis": "ok", "workers": request.app.state.workers, "observabilidad": observability.activo(),
            "pendientes": await request.app.state.redis.llen("jobs:queue")}
