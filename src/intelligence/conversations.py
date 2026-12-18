"""Conversaciones de varios turnos sobre Redis.

Una conversación es un `thread_id` del checkpointer de LangGraph. Cada mensaje del usuario crea un job
(un turno) que el worker ejecuta sobre ese hilo, así que el estado de la conversación vive en los
checkpoints de Redis y **sobrevive a un reinicio del servidor**: no hay memoria en el proceso.

| Clave | Tipo | Contenido |
|---|---|---|
| `conv:{id}` | hash | `conversation_id`, `titulo`, `turnos` (mensajes enviados), `job_activo`, fechas |
| `convs:index` | zset | ids por fecha de creación |

**Un turno por vez.** Dos turnos simultáneos sobre el mismo hilo se pisarían el estado. `enviar` usa
WATCH/MULTI sobre `conv:{id}`: si el último job de la conversación sigue en curso (PENDING, RUNNING o
WAITING_APPROVAL), el mensaje se rechaza y la API responde 409.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from redis import asyncio as aioredis
from redis.exceptions import WatchError

from intelligence.worker import JobStore, ahora

EN_CURSO = ("PENDING", "RUNNING", "WAITING_APPROVAL")
MAX_TITULO = 80

ResultadoEnvio = Literal["ok", "no_existe", "ocupada"]


class ConversacionStore:
    INDICE = "convs:index"

    def __init__(self, redis: aioredis.Redis, jobs: JobStore, *, ttl_dias: int = 7) -> None:
        self.redis = redis
        self.jobs = jobs
        self.ttl = ttl_dias * 86_400

    @staticmethod
    def clave(conversation_id: str) -> str:
        return f"conv:{conversation_id}"

    async def crear(self) -> dict[str, Any]:
        conversation_id = str(uuid.uuid4())
        momento = ahora()
        conv = {"conversation_id": conversation_id, "titulo": "", "turnos": 0, "job_activo": "",
                "created_at": momento, "updated_at": momento}
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(self.clave(conversation_id), mapping=conv)
            pipe.expire(self.clave(conversation_id), self.ttl)
            pipe.zadd(self.INDICE, {conversation_id: datetime.now(UTC).timestamp()})
            await pipe.execute()
        return await self.get(conversation_id)  # type: ignore[return-value]

    async def get(self, conversation_id: str) -> dict[str, Any] | None:
        datos = await self.redis.hgetall(self.clave(conversation_id))
        if not datos:
            return None
        datos["turnos"] = int(datos.get("turnos", 0))
        datos["job_activo"] = datos.get("job_activo") or None
        datos["titulo"] = datos.get("titulo") or None
        return datos

    async def listar(self, limite: int = 20) -> list[dict[str, Any]]:
        ids = await self.redis.zrevrange(self.INDICE, 0, limite - 1)
        return [c for i in ids if (c := await self.get(i)) is not None]

    async def enviar(self, conversation_id: str, mensaje: str, *,
                     simular_falla: bool = False) -> tuple[ResultadoEnvio, dict[str, Any] | None]:
        """Encola un turno nuevo. Devuelve ("ok", job), ("no_existe", None) u ("ocupada", job en curso)."""
        clave = self.clave(conversation_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(clave)
                    conv = await pipe.hgetall(clave)
                    if not conv:
                        return "no_existe", None
                    if activo := conv.get("job_activo"):
                        previo = await self.jobs.get(activo)
                        if previo is not None and previo["status"] in EN_CURSO:
                            return "ocupada", previo
                    job = self.jobs.nuevo(mensaje, simular_falla=simular_falla, conversation_id=conversation_id)
                    pipe.multi()
                    self.jobs.encolar(pipe, job)
                    pipe.hset(clave, mapping={"job_activo": job["job_id"], "updated_at": ahora(),
                                              **({} if conv.get("titulo") else {"titulo": mensaje[:MAX_TITULO]})})
                    pipe.hincrby(clave, "turnos", 1)
                    pipe.expire(clave, self.ttl)  # la conversación vive mientras se use
                    await pipe.execute()
                    return "ok", job
                except WatchError:
                    continue  # otro mensaje llegó entre el WATCH y el EXEC: se vuelve a evaluar
