"""Prueba de carga: 5 peticiones concurrentes contra la API y polling hasta que terminen.

    python scripts/prueba_carga.py                  # API en http://127.0.0.1:8000
    python scripts/prueba_carga.py --sin-aprobar    # deja la tarea crítica esperando aprobación

Las 5 consultas se envían a la vez (asyncio.gather). Una de ellas pide un reembolso: el grafo se pausa
en `aprobacion_humana` y el script la aprueba por HTTP, como lo haría una persona desde un panel.
Al final imprime la latencia de punta a punta (p50 / p95, medida por el cliente) y guarda los job_id en
`docs/trazas/carga_api.json`; `scripts/metricas_phoenix.py` usa ese archivo para leer las trazas de Phoenix.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

SALIDA = Path(__file__).resolve().parent.parent / "docs" / "trazas" / "carga_api.json"

CONSULTAS = [
    "Para el cliente Distribuidora Andina: ¿cuánto suman sus pedidos no cancelados y cuál es el monto promedio por pedido?",
    "¿Qué pedidos de Ferretería Los Andes están demorados y qué indica el runbook de Atlas para un envío demorado?",
    "¿Cuántos pedidos tiene cada estado para el cliente 103 y qué porcentaje del total gastado representa su pedido más caro?",
    "La API de Atlas devuelve la alerta ATL-GW-429: ¿qué significa y cuáles son los pasos del runbook para resolverla?",
    "Reembolsá el pedido PED-2041 de Distribuidora Andina e informá qué porcentaje de su gasto total representa.",
]
FINALES = {"DONE", "FAILED"}


def percentil(valores: list[float], p: float) -> float:
    orden = sorted(valores)
    return orden[max(math.ceil(p / 100 * len(orden)) - 1, 0)]


async def una_tarea(cliente: httpx.AsyncClient, i: int, consulta: str, aprobar: bool) -> dict[str, Any]:
    inicio = time.perf_counter()
    r = await cliente.post("/tasks", json={"consulta": consulta})
    r.raise_for_status()
    job_id = r.json()["job_id"]
    encolado_ms = (time.perf_counter() - inicio) * 1000
    print(f"[{i}] {job_id} encolado en {encolado_ms:.0f} ms")

    espera, aprobada, ultimo = 0.5, False, None
    while True:
        await asyncio.sleep(espera)
        espera = min(espera * 1.5, 3)  # backoff: no saturar la API con polling
        job = (await cliente.get(f"/tasks/{job_id}")).json()
        if job["status"] != ultimo:
            print(f"[{i}] {job['status']:<17} {job.get('progreso', '')}")
            ultimo = job["status"]
        if job["status"] == "WAITING_APPROVAL" and not aprobada:
            print(f"[{i}] pide aprobación: {job['interrupt']['mensaje']}")
            if not aprobar:
                break
            await cliente.post(f"/tasks/{job_id}/approve",
                               json={"aprobado": True, "revisor": "prueba-carga", "comentario": "aprobado por el script"})
            aprobada = True
        if job["status"] in FINALES:
            break

    total_s = time.perf_counter() - inicio
    resultado = job.get("result") or {}
    return {"i": i, "job_id": job_id, "consulta": consulta, "status": job["status"], "latencia_s": round(total_s, 2),
            "encolado_ms": round(encolado_ms, 1), "tokens": resultado.get("tokens"),
            "tokens_por_nodo": resultado.get("tokens_por_nodo"), "hitl": aprobada, "error": job.get("error")}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--sin-aprobar", action="store_true")
    args = parser.parse_args()

    async with httpx.AsyncClient(base_url=args.url, timeout=30) as cliente:
        (await cliente.get("/health")).raise_for_status()
        inicio = datetime.now(UTC)
        resultados = await asyncio.gather(*(una_tarea(cliente, i, c, not args.sin_aprobar)
                                            for i, c in enumerate(CONSULTAS, 1)))

    latencias = [r["latencia_s"] for r in resultados if r["status"] == "DONE"]
    print("\n#  status  latencia  tokens  job_id")
    for r in resultados:
        print(f"{r['i']}  {r['status']:<6}  {r['latencia_s']:>6.1f} s  {r['tokens'] or '-':>6}  {r['job_id']}"
              f"{'  (HITL)' if r['hitl'] else ''}")
    if latencias:
        print(f"\nLatencia de punta a punta (cliente, incluye la espera en cola y la aprobación): "
              f"p50 {percentil(latencias, 50):.1f} s · p95 {percentil(latencias, 95):.1f} s · max {max(latencias):.1f} s")
    print(f"Encolar (POST /tasks): max {max(r['encolado_ms'] for r in resultados):.0f} ms")

    SALIDA.parent.mkdir(exist_ok=True)
    SALIDA.write_text(json.dumps({"inicio": inicio.isoformat(), "url": args.url, "jobs": resultados},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {SALIDA}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
