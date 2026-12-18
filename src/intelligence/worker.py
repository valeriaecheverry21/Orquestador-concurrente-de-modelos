"""Cola de tareas y workers sobre Redis.

Claves en Redis:

| Clave | Tipo | Contenido |
|---|---|---|
| `job:{id}` | hash | status, consulta, fechas, intentos, progreso, result / interrupt / error (JSON) |
| `jobs:index` | zset | ids por fecha de creación (para `GET /tasks`) |
| `jobs:queue` | list | mensajes `{"job_id", "tipo": "start" | "resume", "decision"}` en orden FIFO |
| `jobs:processing:{worker}` | list | mensajes que ese proceso está ejecutando (cola confiable) |
| `checkpoint:*` | JSON | checkpoints de LangGraph (`AsyncRedisSaver`), uno por paso del grafo |

Ciclo de vida de un job:

    PENDING ──worker──> RUNNING ──┬──> DONE
       ^                          ├──> FAILED  (excepción, timeout)
       │                          └──> WAITING_APPROVAL ──POST /approve──┘ (vuelve a PENDING)

- **No bloquea**: todo es `redis.asyncio` y `ainvoke` del grafo; `BLMOVE` espera sin bloquear el event loop.
- **Cola confiable**: `BLMOVE` pasa el mensaje de `jobs:queue` a `jobs:processing:{worker}` en una sola
  operación y solo se borra al terminar. Si el proceso se cae, al arrancar devuelve esos mensajes a la cola
  y el grafo retoma desde el último checkpoint (no desde cero).
- **Errores**: cualquier excepción (o el timeout) deja el job en FAILED con el tipo y el mensaje, así el
  cliente que hace polling siempre ve un estado final.

Se puede correr aparte de la API: `python -m intelligence.worker` (con `APP_WORKERS_EN_API=false` en la API).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from redis import asyncio as aioredis
from redis.exceptions import RedisError, WatchError

from intelligence.observability import tracing as observability
from intelligence.config import Settings, settings
from intelligence.graph.builder import build_grafo_api, config_job, entrada, redis_checkpointer, resumen_estado
from intelligence.graph.hitl import crear_ejecutor_redis

logger = logging.getLogger("api.worker")

Status = Literal["PENDING", "RUNNING", "WAITING_APPROVAL", "DONE", "FAILED"]
CAMPOS_JSON = ("result", "interrupt", "error", "decision")


def ahora() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------- estado de los jobs


class JobStore:
    """Estado de los jobs y cola, todo en Redis."""

    COLA = "jobs:queue"
    INDICE = "jobs:index"

    def __init__(self, redis: aioredis.Redis, *, ttl_dias: int = 7, consumidor: str | None = None) -> None:
        self.redis = redis
        self.ttl = ttl_dias * 86_400
        self.consumidor = consumidor or os.getenv("APP_WORKER_ID") or socket.gethostname()
        self.en_proceso = f"jobs:processing:{self.consumidor}"

    @staticmethod
    def clave(job_id: str) -> str:
        return f"job:{job_id}"

    async def crear(self, consulta: str, *, simular_falla: bool = False) -> dict[str, Any]:
        job_id = str(uuid.uuid4())
        momento = ahora()
        job = {"job_id": job_id, "status": "PENDING", "consulta": consulta, "simular_falla": int(simular_falla),
               "created_at": momento, "updated_at": momento, "intentos": 0, "progreso": "en cola"}
        # Transacción: el estado existe antes de que algún worker pueda leer el mensaje de la cola.
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(self.clave(job_id), mapping=job)
            pipe.expire(self.clave(job_id), self.ttl)
            pipe.zadd(self.INDICE, {job_id: datetime.now(UTC).timestamp()})
            pipe.rpush(self.COLA, json.dumps({"job_id": job_id, "tipo": "start"}))
            await pipe.execute()
        return job

    async def get(self, job_id: str) -> dict[str, Any] | None:
        datos = await self.redis.hgetall(self.clave(job_id))
        if not datos:
            return None
        for campo in CAMPOS_JSON:
            if datos.get(campo):
                datos[campo] = json.loads(datos[campo])
        datos["intentos"] = int(datos.get("intentos", 0))
        datos["simular_falla"] = datos.get("simular_falla") == "1"
        return datos

    async def actualizar(self, job_id: str, **campos: Any) -> None:
        valores = {k: json.dumps(v, ensure_ascii=False, default=str) if k in CAMPOS_JSON else v
                   for k, v in campos.items()}
        await self.redis.hset(self.clave(job_id), mapping={**valores, "updated_at": ahora()})

    async def listar(self, limite: int = 20) -> list[dict[str, Any]]:
        ids = await self.redis.zrevrange(self.INDICE, 0, limite - 1)
        jobs = [await self.get(i) for i in ids]
        return [{k: j.get(k) for k in ("job_id", "status", "consulta", "created_at", "updated_at", "progreso")}
                for j in jobs if j]

    async def reanudar(self, job_id: str, decision: dict[str, Any]) -> Literal["ok", "no_existe", "no_espera"]:
        """WAITING_APPROVAL → PENDING + mensaje de reanudación, de forma atómica.

        WATCH/MULTI: si llegan dos aprobaciones a la vez, solo una encola la reanudación.
        """
        clave = self.clave(job_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(clave)
                    status = await pipe.hget(clave, "status")
                    if status is None:
                        return "no_existe"
                    if status != "WAITING_APPROVAL":
                        return "no_espera"
                    pipe.multi()
                    pipe.hset(clave, mapping={"status": "PENDING", "progreso": "reanudación en cola",
                                              "decision": json.dumps(decision, ensure_ascii=False),
                                              "updated_at": ahora()})
                    pipe.rpush(self.COLA, json.dumps({"job_id": job_id, "tipo": "resume", "decision": decision}))
                    await pipe.execute()
                    return "ok"
                except WatchError:
                    continue  # otro cliente cambió el job entre el WATCH y el EXEC: se vuelve a leer

    # ---- cola confiable

    async def tomar(self, timeout: float) -> str | None:
        return await self.redis.blmove(self.COLA, self.en_proceso, timeout, "LEFT", "RIGHT")

    async def confirmar(self, mensaje: str) -> None:
        await self.redis.lrem(self.en_proceso, 1, mensaje)

    async def recuperar(self) -> int:
        """Devuelve a la cola los mensajes que este consumidor no llegó a terminar (caída del proceso)."""
        n = 0
        while await self.redis.lmove(self.en_proceso, self.COLA, "RIGHT", "LEFT"):
            n += 1
        return n


# --------------------------------------------------------------------------- worker


@dataclass
class Worker:
    jobs: JobStore
    grafo: CompiledStateGraph
    timeout_s: float

    async def procesar(self, mensaje: dict[str, Any]) -> Status | None:
        job_id, tipo = mensaje["job_id"], mensaje["tipo"]
        job = await self.jobs.get(job_id)
        if job is None:  # expiró o fue borrado
            return None
        await self.jobs.actualizar(job_id, status="RUNNING", started_at=ahora(), intentos=job["intentos"] + 1,
                                   progreso="iniciando")
        status: Status
        try:
            async with observability.traza_job(job_id, tipo, mensaje.get("decision") or job["consulta"],
                                               {"consulta": job["consulta"]}) as span:
                status, campos = await asyncio.wait_for(self._ejecutar(job, mensaje), self.timeout_s)
                observability.registrar_resultado(span, status, campos.get("result") or campos.get("interrupt"))
            await self.jobs.actualizar(job_id, status=status, finished_at=ahora(), **campos)
        except asyncio.CancelledError:
            # Apagado del proceso: el mensaje queda en jobs:processing y se retoma al volver a arrancar.
            with suppress(Exception):
                await self.jobs.actualizar(job_id, status="PENDING", progreso="interrumpido; se retoma al reiniciar")
            raise
        except Exception as e:  # noqa: BLE001 - toda falla tiene que terminar en FAILED, nunca en RUNNING
            status = "FAILED"
            detalle = "TimeoutError" if isinstance(e, TimeoutError) else type(e).__name__
            mensaje_error = f"Se superaron {self.timeout_s:g} s" if isinstance(e, TimeoutError) else str(e)
            logger.exception("Job %s falló", job_id)
            await self.jobs.actualizar(job_id, status=status, finished_at=ahora(), progreso="falló",
                                       error={"tipo": detalle, "mensaje": mensaje_error})
        return status

    async def _ejecutar(self, job: dict[str, Any], mensaje: dict[str, Any]) -> tuple[Status, dict[str, Any]]:
        job_id = job["job_id"]
        config = config_job(job_id, simular_falla=job["simular_falla"])
        if mensaje["tipo"] == "resume":
            entrada_grafo: Any = Command(resume=mensaje["decision"])
        else:
            previo = await self.grafo.aget_state(config)
            # Si ya hay checkpoints, el worker se cayó a mitad de camino: con None, LangGraph sigue desde
            # el último paso guardado en Redis en lugar de empezar de cero.
            entrada_grafo = None if previo.values else entrada(job["consulta"])

        async for evento in self.grafo.astream(entrada_grafo, config, stream_mode="updates"):
            nodos = [n for n in evento if not n.startswith("__")]
            if nodos:
                await self.jobs.actualizar(job_id, progreso=f"terminó {', '.join(nodos)}")

        estado = await self.grafo.aget_state(config)
        if estado.interrupts:
            pedido = estado.interrupts[0].value
            return "WAITING_APPROVAL", {"interrupt": pedido, "progreso": f"esperando aprobación ({pedido['motivo']})"}
        return "DONE", {"result": resumen_estado(estado.values), "progreso": "terminado"}

    async def bucle(self, n: int) -> None:
        logger.info("Worker %d escuchando %s", n, JobStore.COLA)
        while True:
            try:
                crudo = await self.jobs.tomar(timeout=2)
            except RedisError as e:
                logger.warning("Redis no disponible (%s); reintento en 2 s", e)
                await asyncio.sleep(2)
                continue
            tarea = asyncio.current_task()
            if tarea is not None and tarea.cancelling():
                # Algunos clientes devuelven None en vez de propagar la cancelación de BLMOVE.
                if crudo is not None:
                    await self.jobs.redis.lmove(self.jobs.en_proceso, JobStore.COLA, "RIGHT", "LEFT")
                raise asyncio.CancelledError
            if crudo is None:
                continue
            try:
                await self.procesar(json.loads(crudo))
            finally:
                with suppress(RedisError):
                    await self.jobs.confirmar(crudo)

    async def iniciar(self, cantidad: int) -> list[asyncio.Task[None]]:
        if recuperados := await self.jobs.recuperar():
            logger.warning("Se recuperaron %d jobs que quedaron a medias", recuperados)
        return [asyncio.create_task(self.bucle(i), name=f"worker-{i}") for i in range(cantidad)]


# --------------------------------------------------------------------------- recursos compartidos


@dataclass
class Recursos:
    redis: aioredis.Redis
    jobs: JobStore
    grafo: CompiledStateGraph
    worker: Worker


def modelo_con_tope(modelo: Any, rpm: float) -> Any:
    """Limita las llamadas por minuto al LLM (token bucket de LangChain, sin bloquear el event loop).

    Es un único limitador para todo el proceso: los 5 workers comparten la cuota del proveedor y, en vez
    de recibir 429 y fallar, esperan su turno.
    """
    if rpm > 0:
        from langchain_core.rate_limiters import InMemoryRateLimiter

        modelo.rate_limiter = InMemoryRateLimiter(requests_per_second=rpm / 60, check_every_n_seconds=0.2,
                                                  max_bucket_size=1)
    return modelo


@asynccontextmanager
async def recursos(cfg: Settings = settings) -> AsyncIterator[Recursos]:
    """Redis, checkpointer, LLM, grafo y observabilidad: lo que comparten la API y el worker."""
    from intelligence.llm.chains import build_model
    from intelligence.graph.orchestrator import conectar_rag

    if cfg.observabilidad:
        observability.iniciar()
    # socket_timeout=None: BLMOVE espera hasta 2 s y no debe cortarse por timeout de lectura.
    redis = aioredis.from_url(cfg.redis_url, decode_responses=True, socket_timeout=None)
    rag = None
    try:
        await redis.ping()
        # Conexión async con Pinecone (PineconeAsyncio): descarga el corpus BM25 sin bloquear el event loop.
        rag = await conectar_rag() if cfg.usar_pinecone else None
        buscar = rag.abuscar if rag is not None else None
        async with redis_checkpointer(cfg.redis_url, cfg.ttl_dias) as checkpointer:
            grafo = build_grafo_api(modelo_con_tope(build_model(cfg.llm_provider), cfg.llm_rpm), checkpointer=checkpointer,
                                    ejecutor=crear_ejecutor_redis(redis), presupuesto_tokens=cfg.presupuesto_tokens,
                                    buscar_manual=buscar)
            jobs = JobStore(redis, ttl_dias=cfg.ttl_dias)
            yield Recursos(redis, jobs, grafo, Worker(jobs, grafo, cfg.job_timeout_s))
    finally:
        observability.cerrar()
        if rag is not None:
            await rag.aclose()
        await redis.aclose()


async def _main() -> None:
    async with recursos() as r:
        tareas = await r.worker.iniciar(settings.workers)
        logger.info("%d workers en marcha (Ctrl+C para salir)", len(tareas))
        await asyncio.gather(*tareas)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with suppress(KeyboardInterrupt):
        asyncio.run(_main())
