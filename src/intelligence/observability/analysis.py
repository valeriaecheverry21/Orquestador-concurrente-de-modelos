"""Lee las trazas de Phoenix y calcula latencia, tokens y costo por consulta.

    python analizar_trazas.py     # imprime el resumen y escribe trazas/analisis.json

Criterios:
- El "trabajo" de LLM o de Pinecone es la suma de sus llamadas HTTP. Si dos agentes trabajan en paralelo,
  esa suma puede superar la duración de la consulta.
- red = total - tiempo informado por el servidor. Pinecone no lo informa en /embed: queda sin separar.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from intelligence.observability.instrumentation import PHOENIX_URL, PROYECTO

from intelligence.paths import DOCS_DIR  # noqa: E402

SALIDA = DOCS_DIR / "trazas" / "analisis.json"
# USD por millón de tokens (entrada, salida con razonamiento incluido), plan pago estándar.
# https://ai.google.dev/gemini-api/docs/pricing, consultado el 2026-12-14.
PRECIOS = {"gemini-3.5-flash-lite": (0.30, 2.50), "gemini-3.8-flash": (0.75, 3.75)}


def leer_spans() -> list[dict[str, Any]]:
    spans, cursor = [], None
    while True:
        r = httpx.get(f"{PHOENIX_URL}/v1/projects/{PROYECTO}/spans",
                      params={"limit": 500, **({"cursor": cursor} if cursor else {})}, timeout=60)
        r.raise_for_status()
        cuerpo = r.json()
        spans += cuerpo["data"]
        cursor = cuerpo.get("next_cursor")
        if not cursor:
            return spans


def ms(span: dict[str, Any]) -> float:
    inicio, fin = (datetime.fromisoformat(span[k].replace("Z", "+00:00")) for k in ("start_time", "end_time"))
    return (fin - inicio).total_seconds() * 1000


def percentil(valores: list[float], p: float) -> float:
    """Percentil por rango más cercano (sin interpolar: con pocas muestras es lo más honesto)."""
    orden = sorted(valores)
    return orden[max(math.ceil(p / 100 * len(orden)) - 1, 0)]


def resumen(valores: list[float]) -> dict[str, float]:
    if not valores:
        return {"n": 0}
    return {"n": len(valores), "media": round(sum(valores) / len(valores)), "p50": round(percentil(valores, 50)),
            "p95": round(percentil(valores, 95)), "max": round(max(valores))}


def tokens(span: dict[str, Any]) -> dict[str, int]:
    a = span["attributes"]
    return {"entrada": int(a.get("llm.token_count.prompt") or 0), "salida": int(a.get("llm.token_count.completion") or 0),
            "razonamiento": int(a.get("llm.token_count.completion_details.reasoning") or 0)}


def costo(t: dict[str, int], modelo: str) -> float:
    entrada, salida = PRECIOS[modelo]
    return (t["entrada"] * entrada + t["salida"] * salida) / 1e6


def agente_de(span: dict[str, Any], por_id: dict[str, dict[str, Any]]) -> str:
    while span.get("parent_id") in por_id:
        span = por_id[span["parent_id"]]
        if span["name"].startswith("agente_"):
            return span["name"]
    return "?"


def http_de(spans: list[dict[str, Any]], prueba: Any) -> dict[str, Any]:
    # urllib3 anida los reintentos: el primer intento contiene a los demás y sumarlos a todos contaría doble.
    ids_http = {s["context"]["span_id"] for s in spans if s["name"].startswith("HTTP")}
    todos = [s for s in spans if s["name"].startswith("HTTP") and prueba(s)]
    elegidos = [s for s in todos if s.get("parent_id") not in ids_http]
    con_servidor = [s for s in elegidos if s["attributes"].get("latencia.servidor_ms") is not None]
    return {
        "llamadas": len(todos),
        "errores": sum(s["status_code"] == "ERROR" or int(s["attributes"].get("http.response.status_code") or 0) >= 400
                       for s in todos),
        "total_ms": round(sum(ms(s) for s in elegidos)),
        "servidor_ms": round(sum(s["attributes"]["latencia.servidor_ms"] for s in con_servidor)),
        "red_ms": round(sum(s["attributes"]["latencia.red_ms"] for s in con_servidor)),
        "sin_desglose_ms": round(sum(ms(s) for s in elegidos if s not in con_servidor)),
    }


def es_llm(s: dict[str, Any]) -> bool:
    return "googleapis" in s["name"] or "openai" in s["name"] or "anthropic" in s["name"]


def analizar(spans: list[dict[str, Any]]) -> dict[str, Any]:
    por_id = {s["context"]["span_id"]: s for s in spans}
    trazas = defaultdict(list)
    for s in spans:
        trazas[s["context"]["trace_id"]].append(s)

    consultas, llamadas = [], []
    for traza_id, grupo in trazas.items():
        raiz = next(s for s in grupo if not s.get("parent_id"))
        meta = {"consulta_id": int(raiz["attributes"]["metadata.consulta_id"]), "tipo": raiz["attributes"]["metadata.tipo"]}
        por_agente: dict[str, dict[str, Any]] = {}
        total = {"entrada": 0, "salida": 0, "razonamiento": 0}
        for s in (s for s in grupo if s["span_kind"] == "LLM"):
            t, modelo, agente = tokens(s), s["attributes"].get("llm.model_name"), agente_de(s, por_id)
            total = {k: total[k] + t[k] for k in total}
            fila = por_agente.setdefault(agente, {"llamadas": 0, "entrada": 0, "salida": 0, "usd": 0.0})
            fila["llamadas"] += 1
            fila["entrada"] += t["entrada"]
            fila["salida"] += t["salida"]
            fila["usd"] = round(fila["usd"] + costo(t, modelo), 6)
            llamadas.append({"consulta": meta["consulta_id"], "agente": agente, "ms": round(ms(s)), **t,
                             "usd": round(costo(t, modelo), 6)})
        lento = max((s for s in grupo if s["span_kind"] in ("LLM", "RETRIEVER", "EMBEDDING")), key=ms)
        consultas.append({
            "id": meta["consulta_id"], "tipo": meta["tipo"], "traza": traza_id, "duracion_ms": round(ms(raiz)),
            "tokens": total, "usd": round(sum(f["usd"] for f in por_agente.values()), 6), "por_agente": por_agente,
            "http_llm": http_de(grupo, es_llm),
            "http_embed": http_de(grupo, lambda s: "/embed" in s["name"]),
            "http_query": http_de(grupo, lambda s: "/query" in s["name"]),
            "span_mas_lento": {"nombre": lento["name"], "tipo": lento["span_kind"], "ms": round(ms(lento)),
                               "agente": agente_de(lento, por_id)},
            "errores": [{"span": s["name"], "tipo": s["span_kind"], "mensaje": (s.get("status_message") or "")[:160]}
                        for s in grupo if s["status_code"] == "ERROR"],
        })
    consultas.sort(key=lambda c: c["id"])
    http_ok = [s for s in spans if s["name"].startswith("HTTP") and s["attributes"].get("latencia.servidor_ms") is not None]
    return {
        "modelo": next((s["attributes"].get("llm.model_name") for s in spans if s["span_kind"] == "LLM"), None),
        "spans": len(spans),
        "consultas": consultas,
        "llamada_llm_mayor": max(llamadas, key=lambda x: x["entrada"] + x["salida"]),
        "llamada_llm_mas_lenta": max(llamadas, key=lambda x: x["ms"]),
        "latencia_ms": {
            "llm": resumen([ms(s) for s in spans if s["span_kind"] == "LLM"]),
            "recuperacion_hibrida": resumen([ms(s) for s in spans if s["name"] == "EnsembleRetriever" and s["status_code"] == "OK"]),
            "bm25": resumen([ms(s) for s in spans if s["name"] == "BM25Retriever"]),
            "pinecone.embed": resumen([ms(s) for s in spans if s["name"] == "pinecone.embed"]),
            "pinecone.query": resumen([ms(s) for s in spans if s["name"] == "pinecone.query" and s["status_code"] == "OK"]),
            "llm_servidor": resumen([s["attributes"]["latencia.servidor_ms"] for s in http_ok if es_llm(s)]),
            "llm_red": resumen([s["attributes"]["latencia.red_ms"] for s in http_ok if es_llm(s)]),
            "query_servidor": resumen([s["attributes"]["latencia.servidor_ms"] for s in http_ok if "/query" in s["name"]]),
            "query_red": resumen([s["attributes"]["latencia.red_ms"] for s in http_ok if "/query" in s["name"]]),
        },
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    datos = analizar(leer_spans())
    SALIDA.parent.mkdir(exist_ok=True)
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(datos, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
