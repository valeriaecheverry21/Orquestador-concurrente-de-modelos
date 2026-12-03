"""Ejecuta el agente ReAct y guarda la traza del razonamiento (Pre-entrega 5).

    python run_agent.py demo                    # escenario completo -> trazas/traza_react.{json,log}
    python run_agent.py --provider openai demo  # elegir proveedor (por defecto LLM_PROVIDER de .env)
    python run_agent.py chat --thread mi-hilo   # conversación interactiva con memoria persistente

El escenario `demo` muestra:
  1. Razonamiento multi-paso: buscar_cliente -> buscar_pedidos en una sola pregunta.
  2. Memoria del hilo: "¿y el último?" se resuelve con el contexto anterior.
  3. Ciclo de retorno: detalle_pedido falla (timeout simulado) y el agente reintenta.
  4. Aclaración: un nombre con error de tipeo da dos candidatos y el agente pregunta cuál.
  5. Persistencia real: se cierra la conexión SQLite, se abre otra y el hilo se recuerda.
  6. Aislamiento: otro thread_id no ve esa conversación.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from agente import DB_CHECKPOINTS, RECURSION_LIMIT, agente_persistente, cerrar_turno_cortado, config_hilo, texto
from chain import build_model
from herramientas import fallas

DIR_TRAZAS = Path(__file__).resolve().parent / "trazas"


def _contenido_tool(mensaje: ToolMessage) -> Any:
    try:
        return json.loads(str(mensaje.content))
    except json.JSONDecodeError:
        return str(mensaje.content)


def _eventos(nodo: str, mensajes: list[BaseMessage]) -> list[dict[str, Any]]:
    """Convierte la actualización de un nodo en eventos de la traza ReAct."""
    eventos: list[dict[str, Any]] = []
    for m in mensajes:
        if isinstance(m, AIMessage):
            razonamiento = texto(m).strip() or None
            if m.tool_calls:
                eventos.append({
                    "nodo": nodo,
                    "tipo": "accion",
                    "razonamiento": razonamiento,
                    "herramientas": [{"nombre": c["name"], "argumentos": c["args"], "id": c["id"]} for c in m.tool_calls],
                    "tokens": m.usage_metadata,
                })
            else:
                eventos.append({"nodo": nodo, "tipo": "respuesta_final", "texto": razonamiento, "tokens": m.usage_metadata})
        elif isinstance(m, ToolMessage):
            eventos.append({
                "nodo": nodo,
                "tipo": "observacion",
                "herramienta": m.name,
                "estado": m.status,
                "resultado": _contenido_tool(m),
            })
    return eventos


async def turno_con_traza(graph: CompiledStateGraph, pregunta: str, thread_id: str) -> dict[str, Any]:
    """Ejecuta un turno con `astream(stream_mode="updates")` para registrar cada paso del ciclo."""
    config = config_hilo(thread_id)
    eventos: list[dict[str, Any]] = []
    inicio = datetime.now()
    try:
        async for actualizacion in graph.astream({"messages": [HumanMessage(pregunta)]}, config, stream_mode="updates"):
            for nodo, cambios in actualizacion.items():
                eventos += _eventos(nodo, (cambios or {}).get("messages", []))
    except GraphRecursionError:
        aviso = await cerrar_turno_cortado(graph, config, RECURSION_LIMIT)
        eventos.append({"nodo": "limite", "tipo": "respuesta_final", "texto": aviso, "tokens": None})

    estado = await graph.aget_state(config)
    respuesta = next((e["texto"] for e in reversed(eventos) if e["tipo"] == "respuesta_final"), None)
    return {
        "thread_id": thread_id,
        "usuario": pregunta,
        "eventos": eventos,
        "respuesta": respuesta,
        "llamadas_a_herramientas": sum(len(e["herramientas"]) for e in eventos if e["tipo"] == "accion"),
        "mensajes_en_el_hilo": len(estado.values["messages"]),
        "segundos": round((datetime.now() - inicio).total_seconds(), 2),
    }


def _a_log(turno: dict[str, Any], titulo: str) -> str:
    lineas = [f"## {titulo}  [thread_id={turno['thread_id']}]", f'Usuario: "{turno["usuario"]}"']
    for e in turno["eventos"]:
        if e["tipo"] == "accion":
            if e["razonamiento"]:
                lineas.append(f"→ El agente razona: {e['razonamiento']}")
            for h in e["herramientas"]:
                args = ", ".join(f"{k}={v!r}" for k, v in h["argumentos"].items())
                lineas.append(f"→ El agente decide usar la herramienta: {h['nombre']}({args})")
        elif e["tipo"] == "observacion":
            resultado = json.dumps(e["resultado"], ensure_ascii=False)
            marca = " [ERROR]" if e["estado"] == "error" else ""
            lineas.append(f"→ La herramienta {e['herramienta']} devuelve{marca}: {resultado}")
        else:
            lineas.append("→ El agente razona: ya tiene lo que necesita → responde.")
            lineas.append(f'Respuesta: "{e["texto"]}"')
    lineas.append(f"(herramientas llamadas: {turno['llamadas_a_herramientas']} · mensajes en el hilo: "
                  f"{turno['mensajes_en_el_hilo']} · {turno['segundos']} s)")
    return "\n".join(lineas)


async def demo(db_path: Path, provider: str | None = None) -> None:
    sello = datetime.now().strftime("%Y%m%d-%H%M%S")
    hilo, otro_hilo = f"demo-pedidos-{sello}", f"otro-usuario-{sello}"
    turnos: list[tuple[str, dict[str, Any]]] = []

    async def correr(graph: CompiledStateGraph, titulo: str, pregunta: str, thread_id: str) -> None:
        turno = await turno_con_traza(graph, pregunta, thread_id)
        turnos.append((titulo, turno))
        print(_a_log(turno, titulo), end="\n\n", flush=True)

    modelo = build_model(provider)
    fallas.desactivar()
    async with agente_persistente(modelo, db_path=db_path) as graph:
        await correr(graph, "Turno 1 · razonamiento multi-paso",
                     "¿Cuántos pedidos tuvo Distribuidora Andina y cuál fue el total?", hilo)
        fallas.activar("detalle_pedido")  # la próxima llamada a detalle_pedido falla una vez
        await correr(graph, "Turno 2 · memoria del hilo + reintento ante un error", "¿y el último?", hilo)
        fallas.desactivar()
        await correr(graph, "Turno 3 · información ambigua → pide aclaración",
                     "¿Y cuántos pedidos tiene Ferreteria Los Andez?", hilo)
        await correr(graph, "Turno 4 · el usuario aclara", "La de San Juan.", hilo)

    # Conexión nueva al mismo archivo SQLite: simula reiniciar el proceso.
    async with agente_persistente(modelo, db_path=db_path) as graph:
        await correr(graph, "Turno 5 · tras reabrir el checkpointer (mismo thread_id)",
                     "Recordame qué clientes consultamos y cuánto suma cada uno.", hilo)
        await correr(graph, "Turno 6 · otro thread_id (sin memoria compartida)", "¿y el último?", otro_hilo)

    DIR_TRAZAS.mkdir(exist_ok=True)
    traza = {
        "generado": datetime.now().isoformat(timespec="seconds"),
        "modelo": getattr(modelo, "model_name", None) or getattr(modelo, "model", None),
        "recursion_limit": RECURSION_LIMIT,
        "checkpointer": f"AsyncSqliteSaver ({db_path.name})",
        "turnos": [{"titulo": t, **turno} for t, turno in turnos],
    }
    (DIR_TRAZAS / "traza_react.json").write_text(json.dumps(traza, ensure_ascii=False, indent=2), encoding="utf-8")
    encabezado = (f"# Traza ReAct · modelo {traza['modelo']} · recursion_limit={RECURSION_LIMIT} · "
                  f"{traza['checkpointer']} · {traza['generado']}\n\n")
    (DIR_TRAZAS / "traza_react.log").write_text(
        encabezado + "\n\n".join(_a_log(turno, t) for t, turno in turnos) + "\n", encoding="utf-8"
    )
    print(f"Traza guardada en {DIR_TRAZAS / 'traza_react.json'} y {DIR_TRAZAS / 'traza_react.log'}")


async def chat(thread_id: str, db_path: Path, provider: str | None = None) -> None:
    async with agente_persistente(build_model(provider), db_path=db_path) as graph:
        previos = (await graph.aget_state(config_hilo(thread_id))).values.get("messages", [])
        print(f"Hilo '{thread_id}' ({len(previos)} mensajes previos). Escribí 'salir' para terminar.")
        while True:
            try:
                pregunta = (await asyncio.to_thread(input, "\nVos: ")).strip()
            except EOFError:
                break
            if pregunta.lower() in {"salir", "exit", "quit"}:
                break
            if pregunta:
                turno = await turno_con_traza(graph, pregunta, thread_id)
                print(_a_log(turno, "turno"))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Agente ReAct con memoria persistente (LangGraph + SQLite)")
    sub = parser.add_subparsers(dest="modo", required=True)
    sub.add_parser("demo", help="ejecuta el escenario y guarda la traza en trazas/")
    p_chat = sub.add_parser("chat", help="conversación interactiva")
    p_chat.add_argument("--thread", default="sesion-1", help="thread_id de la conversación")
    parser.add_argument("--provider", choices=["openai", "anthropic"], default=None,
                        help="proveedor del LLM (por defecto LLM_PROVIDER de .env)")
    parser.add_argument("--db", type=Path, default=Path(os.getenv("AGENTE_DB", DB_CHECKPOINTS)))
    args = parser.parse_args()
    asyncio.run(demo(args.db, args.provider) if args.modo == "demo" else chat(args.thread, args.db, args.provider))


if __name__ == "__main__":
    main()
