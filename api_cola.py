import asyncio
import uuid
import json
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from redis import asyncio as aioredis
from redis.exceptions import RedisError
from pydantic import BaseModel

load_dotenv()

# Configuración de Redis
# 127.0.0.1 y no localhost: en Windows, localhost prueba primero IPv6 y puede
# sumar 2 segundos a cada conexión nueva.
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379")
QUEUE_NAME = "tasks_queue"
STATUS_PREFIX = "status:"

app = FastAPI()
# socket_timeout=None: redis-py 8 corta las lecturas a los 5 segundos, y eso
# mataría al worker mientras espera en blpop con timeout=0.
redis_client = aioredis.from_url(REDIS_URL, decode_responses=True, socket_timeout=None)


class TaskRequest(BaseModel):
    query: str


@app.post("/process", status_code=202)
async def create_task(request: TaskRequest):
    """Encola la tarea y devuelve el job_id sin esperar a que se procese."""
    job_id = str(uuid.uuid4())
    job = {"status": "pending", "query": request.query, "result": None}

    # Transacción: el estado y la cola se escriben juntos, así el worker nunca
    # recibe un job_id que todavía no tiene estado.
    async with redis_client.pipeline(transaction=True) as pipe:
        pipe.set(STATUS_PREFIX + job_id, json.dumps(job))
        pipe.rpush(QUEUE_NAME, job_id)
        await pipe.execute()

    return {"job_id": job_id, "status": "pending"}


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    """Devuelve el estado de la tarea y, si terminó, su resultado."""
    data = await redis_client.get(STATUS_PREFIX + job_id)
    if data is None:
        raise HTTPException(status_code=404, detail="job_id no encontrado")
    return json.loads(data)


async def run_graph(query: str) -> str:
    """Simula LangGraph. Para usar el agente real: await graph.ainvoke(...)."""
    await asyncio.sleep(5)
    return f"Respuesta simulada para: {query}"


async def process_job(job_id: str):
    key = STATUS_PREFIX + job_id
    data = await redis_client.get(key)
    if data is None:
        return
    job = json.loads(data)

    job["status"] = "processing"
    await redis_client.set(key, json.dumps(job))

    try:
        job["result"] = await run_graph(job["query"])
        job["status"] = "completed"
    except Exception as exc:
        # Una tarea que falla queda registrada y no detiene al worker.
        job["status"] = "failed"
        job["error"] = str(exc)
    await redis_client.set(key, json.dumps(job))


async def task_worker():
    """Consume la cola en orden de llegada (rpush + blpop = FIFO)."""
    print("Worker iniciado...")
    while True:
        try:
            # timeout=0 espera sin límite, pero no bloquea el event loop:
            # la API sigue respondiendo. Devuelve (nombre_de_cola, valor).
            _, job_id = await redis_client.blpop(QUEUE_NAME, timeout=0)
            await process_job(job_id)
        except RedisError as exc:
            print(f"Redis no disponible, reintento en 2 s: {exc}")
            await asyncio.sleep(2)


# El worker arranca junto con la API, en el mismo event loop que usa uvicorn
@app.on_event("startup")
async def start_worker():
    asyncio.create_task(task_worker())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
