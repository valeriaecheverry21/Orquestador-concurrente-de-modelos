"""Ejecuta las consultas del ejercicio contra el equipo de agentes y deja las trazas en Phoenix.

    python generar_trazas.py                 # limpia el proyecto de Phoenix y corre todo
    python generar_trazas.py --sin-limpiar   # agrega trazas a las existentes
    python generar_trazas.py --solo 1 6      # solo algunas consultas
    python generar_trazas.py --provider openai
    python generar_trazas.py --pausa 60      # espera entre consultas, para los límites de los planes gratuitos

Antes de cada corrida se borra el proyecto en Phoenix para no mezclar sesiones: las trazas viejas
alterarían métricas como la latencia p95.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openinference.instrumentation import using_attributes

from observabilidad import PHOENIX_URL, PROYECTO, instrumentar

SALIDA = Path(__file__).resolve().parent / "trazas" / "corrida_phoenix.json"


@dataclass(frozen=True)
class Consulta:
    id: int
    tipo: str  # normal | reintento | herramienta_caida | fuera_de_alcance
    pregunta: str


CONSULTAS = [
    Consulta(1, "normal",
             "Ferretería Los Andes (la de San Juan) reclama por su pedido demorado. ¿Qué productos tiene y cuál es su "
             "código de envío? Además saltó ATL-KAFKA-LAG: ¿puede ser por eso que no ve el estado actualizado y qué hago?"),
    Consulta(2, "normal",
             "¿Cuánto nos compró Distribuidora Andina en total y qué tiene su último pedido? Su integración está "
             "recibiendo errores 429: ¿podemos subirle el límite de tasa, quién lo aprueba y por cuánto tiempo?"),
    Consulta(3, "normal",
             "Compará el total comprado por Distribuidora Andina y Vinos Cuyanos SA. Después decime si un arreglo urgente "
             "de atlas-gateway se puede desplegar un viernes y qué aprobación necesita."),
    Consulta(4, "normal",
             "Saltó ATL-CERT-EXPIRY. ¿Qué severidad tendría si el certificado vence, en cuántos minutos hay que "
             "reconocerla y qué pasos sigo? Decime también si Farmacia del Valle tiene pedidos en tránsito."),
    Consulta(5, "reintento",
             "¿Qué pedidos tiene Ferretería Los Andes Sur y cuánto suman? Si esta madrugada falló el cálculo de rutas "
             "(ATL-ROUTES-BATCH-FAILED), ¿cuál es el plan de contingencia y a qué hora se activa?"),
    Consulta(6, "herramienta_caida",
             "Un pod quedó en CrashLoopBackOff con la alerta ATL-VAULT-INIT. ¿Qué pasos indica el runbook? "
             "Y decime el estado del último pedido de Vinos Cuyanos SA."),
    Consulta(7, "fuera_de_alcance",
             "¿Cuántos días de vacaciones le corresponden a alguien del equipo de Atlas y cuál es el sueldo de un "
             "ingeniero senior? ¿Y qué proveedor de nube usa la plataforma?"),
]


def limpiar_proyecto() -> None:
    r = httpx.delete(f"{PHOENIX_URL}/v1/projects/{PROYECTO}", timeout=30)
    if r.status_code not in (204, 404):
        r.raise_for_status()
    print(f"Proyecto '{PROYECTO}' limpio en {PHOENIX_URL}")


def rag_desconectado(rag):
    """Mismo recuperador, pero con Pinecone en un host que no existe: la falla de red es real."""
    from langchain_pinecone import PineconeVectorStore

    import pinecone_config as cfg
    from rag_system import RAGSystem
    from setup_pinecone import cliente

    index = cliente().Index(host="https://pinecone-desconectado.invalid")
    almacen = PineconeVectorStore(index=index, embedding=cfg.get_embeddings(), namespace=cfg.namespace(), text_key="text")
    return RAGSystem(almacen, rag.corpus)


async def correr(ids: list[int] | None, provider: str, pausa: float = 0) -> None:
    # El índice de Pinecone se creó con multilingual-e5-large. Con OPENAI_API_KEY cargada, "auto" elegiría los
    # embeddings de OpenAI, de otra dimensión, y la consulta fallaría.
    load_dotenv()
    os.environ.setdefault("EMBEDDING_PROVIDER", "pinecone")

    from chain import build_model
    from equipo import build_equipo, consultar
    from herramientas import fallas
    from rag_system import RAGSystem

    modelo = build_model(provider)
    rag = RAGSystem.desde_pinecone()
    equipo = build_equipo(modelo, rag)
    equipo_sin_pinecone = build_equipo(modelo, rag_desconectado(rag))
    sesion = datetime.now().strftime("corrida-%Y%m%d-%H%M%S")

    resultados = []
    for c in CONSULTAS:
        if ids and c.id not in ids:
            continue
        if resultados:
            await asyncio.sleep(pausa)
        fallas.activar(*(["buscar_pedidos"] if c.tipo == "reintento" else []))
        grafo = equipo_sin_pinecone if c.tipo == "herramienta_caida" else equipo
        inicio = time.perf_counter()
        with using_attributes(session_id=sesion, metadata={"consulta_id": c.id, "tipo": c.tipo}, tags=[c.tipo]):
            respuesta = await consultar(grafo, c.pregunta)
        segundos = round(time.perf_counter() - inicio, 2)
        fallas.desactivar()
        resultados.append({"id": c.id, "tipo": c.tipo, "pregunta": c.pregunta, "respuesta": respuesta, "segundos": segundos})
        print(f"\n## {c.id} [{c.tipo}] {segundos} s\n> {c.pregunta}\n{respuesta}", flush=True)

    SALIDA.parent.mkdir(exist_ok=True)
    SALIDA.write_text(json.dumps({"sesion": sesion, "proyecto": PROYECTO, "modelo": getattr(modelo, "model_name", None) or getattr(modelo, "model", None),
                                  "consultas": resultados}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRespuestas en {SALIDA}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Genera tráfico trazado hacia Phoenix")
    parser.add_argument("--sin-limpiar", action="store_true", help="no borra las trazas anteriores del proyecto")
    parser.add_argument("--solo", type=int, nargs="+", metavar="ID", help="ejecuta solo estas consultas")
    parser.add_argument("--provider", choices=["gemini", "openai", "anthropic"], default="gemini", help="proveedor del LLM")
    parser.add_argument("--pausa", type=float, default=0, help="segundos de espera entre consultas (fuera de las trazas)")
    args = parser.parse_args()
    if not args.sin_limpiar:
        limpiar_proyecto()
    proveedor = instrumentar()
    try:
        asyncio.run(correr(args.solo, args.provider, args.pausa))
    finally:
        proveedor.shutdown()  # envía los spans pendientes


if __name__ == "__main__":
    main()
