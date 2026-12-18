"""Lee de Phoenix las trazas de la prueba de carga y resume latencia, costo y tokens por nodo.

    python scripts/metricas_phoenix.py      # usa los job_id de trazas/carga_api.json

Es el respaldo numérico de las capturas del dashboard: se calcula con los mismos spans que muestra Phoenix.
- Latencia por ejecución: duración del span raíz `job.start` / `job.resume` (lo que tarda el grafo, sin la
  espera en cola ni el tiempo que la tarea estuvo esperando aprobación humana).
- Costo: tokens de entrada y salida de cada span LLM × el precio del modelo (los mismos precios que usa
  Phoenix en su tabla de costos). Por job se suman sus ejecuciones.
- Por nodo del grafo (supervisor, investigador, analista, sintesis): tokens y latencia media.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("PHOENIX_PROYECTO", "intelligence-system")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from intelligence.observability.analysis import leer_spans, ms, percentil, tokens  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
CARGA = RAIZ / "docs" / "trazas" / "carga_api.json"
SALIDA = RAIZ / "docs" / "trazas" / "carga_phoenix.json"
NODOS = ("clasificar", "supervisor", "investigador", "analista", "sintesis", "aprobacion_humana", "ejecutar_accion")
# USD por token (entrada, salida). Mismos valores que el manifiesto de costos de Phoenix 23 (fuente: litellm).
PRECIOS = {
    "gemini-3.5-flash-lite": (0.30e-6, 2.50e-6),
    "gemini-3.8-flash": (0.75e-6, 3.75e-6),
    "gpt-4o-mini": (0.15e-6, 0.60e-6),
    "claude-opus-5-5": (4e-6, 20e-6),
}


def precio(modelo: str) -> tuple[float, float] | None:
    return next((p for nombre, p in PRECIOS.items() if modelo.startswith(nombre)), None)


def nodo_de(span: dict[str, Any], por_id: dict[str, dict[str, Any]]) -> str | None:
    """El nodo del grafo principal del que cuelga un span (el ancestro más alto con nombre de nodo)."""
    encontrado = None
    while span is not None:
        if span["name"] in NODOS:
            encontrado = span["name"]
        span = por_id.get(span.get("parent_id"))
    return encontrado


def main() -> None:
    carga = json.loads(CARGA.read_text(encoding="utf-8"))
    ids = {j["job_id"] for j in carga["jobs"]}
    spans = leer_spans()
    raices = [s for s in spans if s["name"].startswith("job.") and s["attributes"].get("session.id") in ids]
    trazas = {s["context"]["trace_id"]: s for s in raices}
    del_run = [s for s in spans if s["context"]["trace_id"] in trazas]
    por_id = {s["context"]["span_id"]: s for s in del_run}

    por_job: dict[str, dict[str, Any]] = defaultdict(lambda: {"latencia_ms": 0.0, "costo_usd": 0.0, "entrada": 0,
                                                              "salida": 0, "llamadas_llm": 0, "ejecuciones": 0})
    por_nodo: dict[str, dict[str, Any]] = defaultdict(lambda: {"tokens": 0, "costo_usd": 0.0, "duraciones": []})
    sin_precio: set[str] = set()
    for raiz in raices:
        j = por_job[raiz["attributes"]["session.id"]]
        j["latencia_ms"] += ms(raiz)
        j["ejecuciones"] += 1
    for s in del_run:
        raiz = trazas[s["context"]["trace_id"]]
        j = por_job[raiz["attributes"]["session.id"]]
        if s["name"] in NODOS and por_id.get(s.get("parent_id"), {}).get("name") == "orquestador_api":
            por_nodo[s["name"]]["duraciones"].append(ms(s))
        if s["span_kind"] != "LLM":
            continue
        t = tokens(s)
        modelo = str(s["attributes"].get("llm.model_name") or "?")
        p = precio(modelo)
        costo = (t["entrada"] * p[0] + t["salida"] * p[1]) if p else 0.0
        if p is None:
            sin_precio.add(modelo)
        j["entrada"] += t["entrada"]
        j["salida"] += t["salida"]
        j["llamadas_llm"] += 1
        j["costo_usd"] += costo
        nodo = nodo_de(s, por_id) or "?"
        por_nodo[nodo]["tokens"] += t["entrada"] + t["salida"]
        por_nodo[nodo]["costo_usd"] += costo

    latencias = [j["latencia_ms"] for j in por_job.values()]
    costos = [j["costo_usd"] for j in por_job.values()]
    resumen = {
        "jobs": len(por_job), "trazas": len(trazas),
        "latencia_ms": {"p50": round(percentil(latencias, 50)), "p95": round(percentil(latencias, 95)),
                        "max": round(max(latencias))} if latencias else {},
        "costo_usd": {"total": round(sum(costos), 6), "promedio_por_ejecucion": round(sum(costos) / len(costos), 6)}
        if costos else {},
    }
    nodos = {n: {"tokens": d["tokens"], "costo_usd": round(d["costo_usd"], 6), "veces": len(d["duraciones"]),
                 "latencia_media_ms": round(sum(d["duraciones"]) / len(d["duraciones"])) if d["duraciones"] else None,
                 "latencia_total_ms": round(sum(d["duraciones"]))}
             for n, d in sorted(por_nodo.items(), key=lambda kv: -kv[1]["tokens"])}

    print(f"{resumen['jobs']} jobs, {resumen['trazas']} trazas (proyecto {os.environ['PHOENIX_PROYECTO']})\n")
    print("job_id                                 latencia   tokens in/out   costo USD")
    for job_id, j in por_job.items():
        print(f"{job_id}  {j['latencia_ms'] / 1000:>6.1f} s  {j['entrada']:>7}/{j['salida']:<6}  {j['costo_usd']:.5f}"
              f"{'  (2 ejecuciones: HITL)' if j['ejecuciones'] > 1 else ''}")
    print(f"\nLatencia por ejecución: p50 {resumen['latencia_ms']['p50'] / 1000:.1f} s · "
          f"p95 {resumen['latencia_ms']['p95'] / 1000:.1f} s")
    print(f"Costo: {resumen['costo_usd']['promedio_por_ejecucion']:.5f} USD por job · total {resumen['costo_usd']['total']:.5f} USD")
    print("\nnodo               tokens   costo USD   veces   latencia media   latencia total")
    for n, d in nodos.items():
        media = f"{d['latencia_media_ms'] / 1000:.1f} s" if d["latencia_media_ms"] is not None else "-"
        print(f"{n:<17} {d['tokens']:>7}   {d['costo_usd']:.5f}   {d['veces']:>5}   {media:>14}   "
              f"{d['latencia_total_ms'] / 1000:>12.1f} s")
    if sin_precio:
        print(f"\nModelos sin precio en este script (costo 0): {', '.join(sorted(sin_precio))}")

    SALIDA.write_text(json.dumps({"resumen": resumen, "por_job": por_job, "por_nodo": nodos},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {SALIDA}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
