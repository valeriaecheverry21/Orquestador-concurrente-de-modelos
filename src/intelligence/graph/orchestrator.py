"""Orquestador multi-agente jerárquico con LangGraph (Pre-entrega 6).

    START → supervisor ─┬─> investigador ─┐
                        ├─> analista ─────┤ (vuelven al supervisor)
                        └─> sintesis → END

- `supervisor`: decide el siguiente nodo (ver `agents/supervisor.py`). La arista condicional
  `enrutar` devuelve un `Literal` con los nombres de nodo.
- `investigador` / `analista`: agentes ReAct (`create_react_agent`) con herramientas acotadas. Cada uno
  recibe SOLO la instrucción del supervisor y el contexto mínimo que necesita (ver `_entrada`), no el
  historial completo. Su resultado se registra en `contribuciones` con autor e iteración.
- `sintesis`: redacta la respuesta final usando únicamente el último aporte de cada especialista.

Uso:
    python -m intelligence.graph.orchestrator "¿consulta?"        # corre el flujo mostrando cada paso
    python -m intelligence.graph.orchestrator --diagrama         # escribe docs/grafo.mmd y docs/grafo.png
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from intelligence.graph.state import texto
from intelligence.agents import crear_analista, crear_investigador, crear_supervisor
from intelligence.agents.researcher import Buscador
from intelligence.rag.retriever import RAGSystem
from intelligence.agents.supervisor import consulta_usuario
from intelligence.graph.state import (Contribucion, Destino, Especialista, OrquestadorState, Turno, contexto_conversacion,
                                      ultimo_aporte, veces)

logger = logging.getLogger("orquestador")

LIMITE_PASOS_ESPECIALISTA = 14  # recursion_limit de cada agente ReAct (≈ 6 llamadas a herramientas)
LIMITE_PASOS_GRAFO = 30  # red de seguridad del grafo principal (el supervisor corta antes)
from intelligence.paths import DOCS_DIR as DOCS  # noqa: E402

CONSULTA_DEMO = (
    "Para el cliente Distribuidora Andina: ¿cuánto suman sus pedidos no cancelados, cuál es el monto "
    "promedio por pedido y qué porcentaje del total representa su pedido más grande? Si tiene pedidos "
    "demorados, ¿qué indica el runbook de Atlas para un envío demorado?"
)

PROMPT_SINTESIS = """Sos el redactor final de un equipo de análisis de Cordillera Logística (empresa ficticia).
Escribí la respuesta al usuario en español usando SOLO los aportes de los especialistas:
- los números, tal cual los calculó el analista (no recalcules ni redondees distinto);
- los datos y procedimientos, tal cual los trajo el investigador, con sus fuentes entre corchetes.
Si hay advertencias o algo quedó sin resolver, decilo explícitamente al final. No agregues datos propios.
Sé claro y breve (viñetas si ayuda). Montos en pesos con punto de miles ($14.500)."""


# --------------------------------------------------------------------------- especialistas


def _entrada(agente: Especialista, state: OrquestadorState) -> str:
    """Arma el mensaje para un especialista: instrucción + solo el contexto que necesita."""
    contribuciones = state.get("contribuciones", [])
    partes = [f"INSTRUCCIÓN DEL SUPERVISOR:\n{state['instruccion_actual']}"]
    if agente == "analista":
        datos = ultimo_aporte(contribuciones, "investigador")
        partes.append("DATOS DEL INVESTIGADOR:\n" + (datos["resultado"] if datos else "(no hay datos todavía)"))
    previo = ultimo_aporte(contribuciones, agente)
    if previo:  # refinamiento: el especialista ve su propio aporte anterior para corregirlo o completarlo
        partes.append(f"TU APORTE ANTERIOR (refinalo según la instrucción):\n{previo['resultado']}")
    return "\n\n".join(partes)


def _nodo_especialista(agente: Especialista, react: CompiledStateGraph) -> Callable[..., Any]:
    async def nodo(state: OrquestadorState) -> dict[str, Any]:
        instruccion = state["instruccion_actual"]
        herramientas: list[str] = []
        try:
            salida = await react.ainvoke({"messages": [HumanMessage(_entrada(agente, state))]},
                                         {"recursion_limit": LIMITE_PASOS_ESPECIALISTA, "run_name": f"agente_{agente}"})
            herramientas = [c["name"] for m in salida["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]
            resultado, ok = texto(salida["messages"][-1]), True
        except GraphRecursionError:
            resultado, ok = f"No pude terminar en {LIMITE_PASOS_ESPECIALISTA} pasos.", False
        except Exception as e:  # noqa: BLE001 - el supervisor decide qué hacer con un especialista caído
            logger.warning("Falló el %s: %s", agente, e)
            resultado, ok = f"Error al ejecutar el {agente}: {type(e).__name__}: {e}", False

        aporte: Contribucion = {"agente": agente, "iteracion": veces(state.get("contribuciones", []), agente) + 1,
                                "instruccion": instruccion, "resultado": resultado,
                                "herramientas": herramientas, "ok": ok}
        return {"contribuciones": [aporte], "messages": [AIMessage(resultado, name=agente)]}

    nodo.__name__ = agente
    return nodo


# --------------------------------------------------------------------------- síntesis y ruteo


def crear_sintesis(model: BaseChatModel) -> Callable[..., Any]:
    async def sintesis(state: OrquestadorState) -> dict[str, Any]:
        contribuciones = state.get("contribuciones", [])
        consulta = consulta_usuario(state)
        previa = contexto_conversacion(state)
        bloques = ([f"CONVERSACIÓN PREVIA (solo para entender referencias):\n{previa}"] if previa else []) + [
            f"CONSULTA DEL USUARIO:\n{consulta}"]
        for agente in ("investigador", "analista"):
            aporte = ultimo_aporte(contribuciones, agente)  # type: ignore[arg-type]
            bloques.append(f"APORTE DEL {agente.upper()}:\n" + (aporte["resultado"] if aporte else "(no intervino)"))
        accion = state.get("accion")  # solo en el grafo de la API (ver graph/hitl.py)
        if accion and accion.get("existe"):
            monto = f" por ${accion['monto']:,}".replace(",", ".") if accion.get("monto") is not None else ""
            bloques.append(
                f"ACCIÓN PEDIDA: {accion['tipo']} del pedido {accion['pedido_id']}{monto}. No la ejecutás vos ni el "
                "equipo: queda PENDIENTE de aprobación humana y el sistema la ejecuta solo si una persona la aprueba. "
                "No digas que se hizo ni que no se pudo hacer (aunque los manuales no describan el procedimiento). "
                "Respondé el resto de la consulta y aclará en una línea que la acción queda pendiente de aprobación.")
        if state.get("advertencias"):
            bloques.append("ADVERTENCIAS:\n" + "\n".join(f"- {a}" for a in state["advertencias"]))
        respuesta = texto(await model.ainvoke([SystemMessage(PROMPT_SINTESIS), HumanMessage("\n\n".join(bloques))]))
        turno: Turno = {"turno": state.get("turno") or 1, "consulta": consulta, "respuesta": respuesta}
        return {"messages": [AIMessage(respuesta, name="sintesis")], "task_completed": True, "historial": [turno]}

    return sintesis


def enrutar(state: OrquestadorState) -> Destino:
    """Arista condicional del supervisor: mapea su decisión al nombre del nodo siguiente."""
    return state["next_agent"]


def build_orquestador(
    model: BaseChatModel,
    *,
    buscar_manual: Buscador | None = None,
    modelo_supervisor: BaseChatModel | None = None,
) -> CompiledStateGraph:
    """Compila el grafo. `buscar_manual` (opcional) conecta el investigador con la Vector DB."""
    grafo = StateGraph(OrquestadorState)
    grafo.add_node("supervisor", crear_supervisor(modelo_supervisor or model))
    grafo.add_node("investigador", _nodo_especialista("investigador", crear_investigador(model, buscar_manual)))
    grafo.add_node("analista", _nodo_especialista("analista", crear_analista(model)))
    grafo.add_node("sintesis", crear_sintesis(model))

    grafo.add_edge(START, "supervisor")
    grafo.add_conditional_edges("supervisor", enrutar)  # destinos inferidos del Literal de `enrutar`
    grafo.add_edge("investigador", "supervisor")
    grafo.add_edge("analista", "supervisor")
    grafo.add_edge("sintesis", END)
    return grafo.compile(name="orquestador")


def estado_inicial(consulta: str) -> dict[str, Any]:
    return {"messages": [HumanMessage(consulta)], "contribuciones": [], "decisiones": [], "advertencias": [],
            "pasos": 0, "task_completed": False, "instruccion_actual": "", "turno": 1, "historial": []}


async def ejecutar(grafo: CompiledStateGraph, consulta: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Corre el grafo y emite (nodo, actualización) a medida que cada nodo termina."""
    async for evento in grafo.astream(estado_inicial(consulta), {"recursion_limit": LIMITE_PASOS_GRAFO},
                                      stream_mode="updates"):
        for nodo, actualizacion in evento.items():
            yield nodo, actualizacion or {}


# --------------------------------------------------------------------------- CLI


async def conectar_rag() -> RAGSystem | None:
    """Conecta (async) con la Vector DB si hay credenciales; si no, el investigador usa solo las fuentes
    locales (base de pedidos y runbooks). Quien la abre la cierra con `await rag.aclose()`."""
    from dotenv import load_dotenv

    load_dotenv()
    if not os.getenv("PINECONE_API_KEY") or os.getenv("ORQUESTADOR_SIN_PINECONE"):
        return None
    try:
        return await RAGSystem.adesde_pinecone()
    except Exception as e:  # noqa: BLE001
        logger.warning("Sin Pinecone (%s): el investigador usa solo fuentes locales.", e)
        return None


def describir(nodo: str, actualizacion: dict[str, Any]) -> str:
    if nodo == "supervisor":
        d = actualizacion["decisiones"][-1]
        r = d["rubrica"]
        marcas = " ".join(f"{k}={'✔' if r[k] else '✘'}" for k in ("datos_completos", "calculos_verificados", "sin_contradicciones"))
        linea = f"[supervisor #{d['paso']}] → {d['siguiente']}{' (forzada)' if d['forzada'] else ''}\n  rúbrica: {marcas}\n  razón: {d['razon']}"
        if d["instruccion"]:
            linea += f"\n  instrucción: {d['instruccion']}"
        return linea
    if nodo in ("investigador", "analista"):
        c = actualizacion["contribuciones"][-1]
        return (f"[{nodo} #{c['iteracion']}] herramientas: {', '.join(c['herramientas']) or 'ninguna'}\n"
                f"{c['resultado']}")
    return f"[{nodo}]\n{texto(actualizacion['messages'][-1])}"


def exportar_diagrama(grafo: CompiledStateGraph, destino: Path = DOCS) -> None:
    destino.mkdir(exist_ok=True)
    dibujo = grafo.get_graph()
    (destino / "grafo.mmd").write_text(dibujo.draw_mermaid(), encoding="utf-8")
    print(f"Mermaid → {destino / 'grafo.mmd'}")
    try:
        (destino / "grafo.png").write_bytes(dibujo.draw_mermaid_png())  # usa la API pública de mermaid.ink
        print(f"PNG → {destino / 'grafo.png'}")
    except Exception as e:  # noqa: BLE001
        print(f"No se pudo generar el PNG ({e}); el .mmd se puede pegar en https://mermaid.live")


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Orquestador multi-agente (Pre-entrega 6)")
    parser.add_argument("consulta", nargs="?", default=CONSULTA_DEMO)
    parser.add_argument("--diagrama", action="store_true", help="exporta docs/grafo.mmd y docs/grafo.png y sale")
    parser.add_argument("--provider", choices=["anthropic", "openai", "gemini"], help="por defecto LLM_PROVIDER de .env")
    parser.add_argument("--json", type=Path, help="guarda contribuciones y decisiones en este archivo")
    args = parser.parse_args()

    from intelligence.llm.chains import build_model  # carga .env y reutiliza la configuración de las pre-entregas previas

    if args.diagrama:
        exportar_diagrama(build_orquestador(build_model(args.provider)))
        return

    rag = await conectar_rag()
    grafo = build_orquestador(build_model(args.provider), buscar_manual=rag.abuscar if rag else None)
    print(f"CONSULTA: {args.consulta}\n")
    final: dict[str, Any] = {"contribuciones": [], "decisiones": [], "advertencias": []}
    try:
        async for nodo, actualizacion in ejecutar(grafo, args.consulta):
            print(describir(nodo, actualizacion), end="\n\n", flush=True)
            for clave in final:
                final[clave] += actualizacion.get(clave, [])
    finally:
        if rag is not None:
            await rag.aclose()
    if args.json:
        args.json.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # consola de Windows
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(_main())
