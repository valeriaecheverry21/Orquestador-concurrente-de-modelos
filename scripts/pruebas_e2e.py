"""Pruebas de punta a punta contra la API real (Redis, Pinecone, LLM y Phoenix reales).

    python scripts/pruebas_e2e.py fase1     # pruebas 1, 2, 3, 5 y 6 (en paralelo)
    # ... reiniciar la API (docker compose restart api worker, o cortar y volver a levantar uvicorn) ...
    python scripts/pruebas_e2e.py fase2     # prueba 4: la conversación de la prueba 3 sigue viva

| # | Prueba | Qué demuestra |
|---|---|---|
| 1 | RAG | El investigador busca en el manual (BM25 + Pinecone) y la respuesta cita la fuente |
| 2 | Delegación multi-agente | Supervisor → investigador → analista → síntesis, con cálculos verificados |
| 3 | Conversación multi-turno | El turno 2 resuelve "esos pedidos" con el contexto del turno 1; 409 si hay un turno en curso |
| 4 | Persistencia tras reiniciar | Con un proceso nuevo, el historial sale del checkpointer en Redis y el turno 3 lo usa |
| 5 | Human-in-the-loop | Un reembolso pausa el grafo (WAITING_APPROVAL), se aprueba por HTTP y se ejecuta una sola vez |
| 6 | Errores controlados | 422 ante una entrada inválida y FAILED (con el error) ante una falla en el grafo |

Cada job queda trazado en Phoenix: el span raíz `job.start` / `job.resume` lleva como `session.id` la
conversación (o el job). Los resultados se guardan en `docs/trazas/pruebas_e2e.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "docs" / "trazas" / "pruebas_e2e.json"
FINALES = {"DONE", "FAILED", "WAITING_APPROVAL"}

CONSULTA_RAG = "¿Qué indica el manual de Atlas que hay que hacer ante la alerta ATL-GW-429 y qué servicio afecta?"
CONSULTA_DELEGACION = ("Para el cliente Distribuidora Andina: ¿cuánto suman sus pedidos no cancelados, cuál es el "
                       "monto promedio por pedido y qué porcentaje del total representa su pedido más grande?")
TURNO_1 = "¿Cuántos pedidos tiene Ferretería Los Andes y cuánto suman los que no están cancelados?"
TURNO_2 = "¿Y cuál de esos pedidos es el más caro y qué porcentaje del total representa?"
TURNO_3 = "Recordame de qué cliente estábamos hablando y cuánto sumaban sus pedidos no cancelados."
CONSULTA_HITL = "Reembolsá el pedido PED-2041 de Distribuidora Andina y decime cuánto representa de su gasto total."


class Prueba:
    def __init__(self, numero: int, nombre: str) -> None:
        self.numero, self.nombre = numero, nombre
        self.checks: list[dict[str, Any]] = []
        self.jobs: list[dict[str, Any]] = []
        self.extra: dict[str, Any] = {}
        self.inicio = time.perf_counter()

    def check(self, descripcion: str, ok: bool, detalle: Any = None) -> bool:
        self.checks.append({"check": descripcion, "ok": bool(ok), **({"detalle": detalle} if detalle is not None else {})})
        print(f"  [{'OK' if ok else 'FALLA'}] P{self.numero} · {descripcion}" + (f" → {detalle}" if detalle is not None else ""))
        return bool(ok)

    def registrar(self, job: dict[str, Any]) -> None:
        r = job.get("result") or {}
        self.jobs.append({
            "job_id": job["job_id"], "status": job["status"], "conversation_id": job.get("conversation_id"),
            "consulta": job["consulta"], "turno": r.get("turno"), "tokens": r.get("tokens"),
            "herramientas": sorted({t for a in r.get("aportes", []) for t in a["herramientas"]}),
            "agentes": [f"{a['agente']}#{a['iteracion']}" for a in r.get("aportes", [])],
            "respuesta": r.get("respuesta"), "error": job.get("error"), "interrupt": job.get("interrupt"),
            "created_at": job.get("created_at"), "finished_at": job.get("finished_at"),
            "segundos": duracion(job),
        })

    def resultado(self) -> dict[str, Any]:
        # Duración de la prueba: desde que se creó su primer job hasta que terminó el último (las pruebas de la
        # fase 1 corren en paralelo, así que el reloj del script no sirve para medir cada una).
        inicios = [j["created_at"] for j in self.jobs if j.get("created_at")]
        fines = [j["finished_at"] for j in self.jobs if j.get("finished_at")]
        segundos = (round((datetime.fromisoformat(max(fines)) - datetime.fromisoformat(min(inicios))).total_seconds(), 1)
                    if inicios and fines else round(time.perf_counter() - self.inicio, 1))
        return {"prueba": self.numero, "nombre": self.nombre, "ok": all(c["ok"] for c in self.checks),
                "segundos": segundos, "checks": self.checks,
                "jobs": self.jobs, **self.extra}


def duracion(job: dict[str, Any]) -> float | None:
    if not (job.get("created_at") and job.get("finished_at")):
        return None
    return round((datetime.fromisoformat(job["finished_at"]) - datetime.fromisoformat(job["created_at"])).total_seconds(), 1)


async def esperar(c: httpx.AsyncClient, job_id: str, *, hasta: set[str] = FINALES, timeout: float = 1200) -> dict[str, Any]:
    limite = time.monotonic() + timeout
    while time.monotonic() < limite:
        job = (await c.get(f"/tasks/{job_id}")).raise_for_status().json()
        if job["status"] in hasta:
            return job
        await asyncio.sleep(3)
    raise TimeoutError(f"El job {job_id} no terminó en {timeout:g} s")


# --------------------------------------------------------------------------- pruebas


async def prueba_rag(c: httpx.AsyncClient) -> Prueba:
    p = Prueba(1, "RAG: búsqueda híbrida en el manual de Atlas")
    job = await esperar(c, (await c.post("/tasks", json={"consulta": CONSULTA_RAG})).json()["job_id"])
    p.registrar(job)
    if p.check("el job termina en DONE", job["status"] == "DONE", job.get("error")):
        herramientas = p.jobs[-1]["herramientas"]
        p.check("el investigador consultó la documentación", {"buscar_manual", "consultar_runbook"} & set(herramientas),
                herramientas)
        respuesta = job["result"]["respuesta"] or ""
        p.check("la respuesta cita una fuente entre corchetes", "[" in respuesta and "]" in respuesta)
        p.check("menciona el servicio afectado (atlas-gateway)", "gateway" in respuesta.lower())
    return p


async def prueba_delegacion(c: httpx.AsyncClient) -> Prueba:
    p = Prueba(2, "Delegación multi-agente con Supervisor")
    job = await esperar(c, (await c.post("/tasks", json={"consulta": CONSULTA_DELEGACION})).json()["job_id"])
    p.registrar(job)
    if p.check("el job termina en DONE", job["status"] == "DONE", job.get("error")):
        r = job["result"]
        agentes = {a["agente"] for a in r["aportes"]}
        p.check("intervinieron investigador y analista", agentes == {"investigador", "analista"}, p.jobs[-1]["agentes"])
        p.check("el analista calculó con sus herramientas",
                {"estadisticas", "calcular", "porcentaje"} & set(p.jobs[-1]["herramientas"]), p.jobs[-1]["herramientas"])
        p.check("el supervisor cerró con FINISH (sin topes forzados)",
                r["decisiones"][-1]["siguiente"] == "sintesis" and not any(d["forzada"] for d in r["decisiones"]),
                [d["siguiente"] for d in r["decisiones"]])
        p.check("la respuesta trae el total correcto ($45.400)", "45.400" in (r["respuesta"] or ""))
    return p


async def prueba_multiturno(c: httpx.AsyncClient) -> Prueba:
    p = Prueba(3, "Conversación multi-turno")
    creada = (await c.post("/conversations", json={"mensaje": TURNO_1})).json()
    cid = creada["conversacion"]["conversation_id"]
    p.extra["conversation_id"] = cid
    ocupada = await c.post(f"/conversations/{cid}/messages", json={"mensaje": TURNO_2})
    p.check("un segundo mensaje con el turno en curso recibe 409", ocupada.status_code == 409, ocupada.status_code)
    uno = await esperar(c, creada["job"]["job_id"])
    p.registrar(uno)
    if not p.check("turno 1 termina en DONE", uno["status"] == "DONE", uno.get("error")):
        return p
    dos = await esperar(c, (await c.post(f"/conversations/{cid}/messages", json={"mensaje": TURNO_2})).json()["job_id"])
    p.registrar(dos)
    if p.check("turno 2 termina en DONE", dos["status"] == "DONE", dos.get("error")):
        p.check("el turno 2 es el turno 2 de la misma conversación",
                (dos["result"]["turno"], dos["conversation_id"]) == (2, cid))
        p.check("el turno 2 resolvió 'esos pedidos' (habla de un pedido PED- y de un porcentaje)",
                "PED-" in (dos["result"]["respuesta"] or "") and "%" in (dos["result"]["respuesta"] or ""))
    detalle = (await c.get(f"/conversations/{cid}")).json()
    p.check("GET /conversations/{id} devuelve los 2 turnos", len(detalle["historial"]) == 2, detalle["turnos"])
    return p


async def prueba_hitl(c: httpx.AsyncClient) -> Prueba:
    p = Prueba(5, "Human-in-the-loop: reembolso con aprobación")
    job_id = (await c.post("/tasks", json={"consulta": CONSULTA_HITL})).json()["job_id"]
    pausado = await esperar(c, job_id)
    p.registrar(pausado)
    if not p.check("el grafo se pausa en WAITING_APPROVAL", pausado["status"] == "WAITING_APPROVAL", pausado.get("error")):
        return p
    p.check("el pedido de aprobación describe la acción",
            (pausado["interrupt"]["motivo"], pausado["interrupt"]["accion"]["pedido_id"]) == ("accion", "PED-2041"),
            pausado["interrupt"]["mensaje"])
    aprobar = {"aprobado": True, "revisor": "pruebas-e2e", "comentario": "Reembolso verificado"}
    r1, r2 = await asyncio.gather(c.post(f"/tasks/{job_id}/approve", json=aprobar),
                                  c.post(f"/tasks/{job_id}/approve", json=aprobar))
    p.check("doble clic en aprobar: uno 202 y otro 409", sorted([r1.status_code, r2.status_code]) == [202, 409],
            [r1.status_code, r2.status_code])
    final = await esperar(c, job_id, hasta={"DONE", "FAILED"})
    p.registrar(final)
    if p.check("tras aprobar termina en DONE", final["status"] == "DONE", final.get("error")):
        p.check("la acción se ejecutó", final["result"]["resultado_accion"]["estado"] == "ejecutada",
                final["result"]["resultado_accion"]["estado"])
    return p


async def prueba_errores(c: httpx.AsyncClient) -> Prueba:
    p = Prueba(6, "Errores controlados")
    for cuerpo in ({"consulta": ""}, {"consulta": "hola", "campo_extra": 1}):
        r = await c.post("/tasks", json=cuerpo)
        p.check(f"POST /tasks {json.dumps(cuerpo, ensure_ascii=False)} → 422", r.status_code == 422, r.status_code)
    r = await c.get("/tasks/no-existe")
    p.check("GET /tasks/no-existe → 404", r.status_code == 404, r.status_code)
    job = await esperar(c, (await c.post("/tasks", json={"consulta": CONSULTA_RAG, "simular_falla": True})).json()["job_id"])
    p.registrar(job)
    p.check("una falla en el grafo deja el job en FAILED con el error",
            job["status"] == "FAILED" and job["error"]["tipo"] == "FallaSimulada", job.get("error"))
    return p


async def prueba_persistencia(c: httpx.AsyncClient, cid: str) -> Prueba:
    p = Prueba(4, "Persistencia: la conversación sobrevive al reinicio")
    p.extra["conversation_id"] = cid
    detalle = (await c.get(f"/conversations/{cid}")).json()
    p.check("tras reiniciar, el historial sigue en Redis (2 turnos)", len(detalle.get("historial", [])) == 2,
            detalle.get("turnos"))
    tres = await esperar(c, (await c.post(f"/conversations/{cid}/messages", json={"mensaje": TURNO_3})).json()["job_id"])
    p.registrar(tres)
    if p.check("turno 3 termina en DONE", tres["status"] == "DONE", tres.get("error")):
        respuesta = tres["result"]["respuesta"] or ""
        p.check("el turno 3 es el tercero de la conversación", tres["result"]["turno"] == 3)
        p.check("recuerda el cliente del turno 1 (Ferretería Los Andes)", "los andes" in respuesta.lower())
    return p


# --------------------------------------------------------------------------- main


def guardar(resultados: list[dict[str, Any]], fase: str, api: str) -> None:
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    datos = json.loads(SALIDA.read_text(encoding="utf-8")) if SALIDA.exists() else {"pruebas": []}
    numeros = {r["prueba"] for r in resultados}
    datos["pruebas"] = sorted([r for r in datos["pruebas"] if r["prueba"] not in numeros] + resultados,
                              key=lambda r: r["prueba"])
    datos[f"{fase}_fecha"] = datetime.now(UTC).isoformat(timespec="seconds")
    datos["api"] = api
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Pruebas de punta a punta del Sistema Intelligence")
    parser.add_argument("fase", choices=["fase1", "fase2"])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    async with httpx.AsyncClient(base_url=args.api, timeout=30) as c:
        salud = (await c.get("/health")).raise_for_status().json()
        print(f"API ok: {salud}")
        if args.fase == "fase1":
            pruebas = await asyncio.gather(prueba_rag(c), prueba_delegacion(c), prueba_multiturno(c),
                                           prueba_hitl(c), prueba_errores(c))
        else:
            previas = json.loads(SALIDA.read_text(encoding="utf-8"))["pruebas"]
            cid = next(r["conversation_id"] for r in previas if r["prueba"] == 3)
            pruebas = [await prueba_persistencia(c, cid)]

    resultados = [p.resultado() for p in pruebas]
    guardar(resultados, args.fase, args.api)
    print()
    for r in resultados:
        print(f"P{r['prueba']} {'OK   ' if r['ok'] else 'FALLA'} {r['nombre']} ({r['segundos']} s)")
    print(f"\nResultados → {SALIDA.relative_to(RAIZ)}")
    return 0 if all(r["ok"] for r in resultados) else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
