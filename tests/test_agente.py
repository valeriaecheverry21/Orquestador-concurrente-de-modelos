"""Pruebas sin red del agente de la Pre-entrega 5.

El LLM se reemplaza por un modelo guionado (`ModeloGuionado`) que devuelve AIMessages fijos, con o
sin tool_calls. Las herramientas y el grafo son los reales, y el checkpointer es un AsyncSqliteSaver
sobre un archivo temporal.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun  # noqa: E402
from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

import herramientas as h  # noqa: E402
from agente import agente_persistente, build_graph, config_hilo, preguntar  # noqa: E402


class ModeloGuionado(BaseChatModel):
    """Chat model falso: devuelve las respuestas en orden y guarda los mensajes que recibió."""

    respuestas: list[AIMessage]
    recibidos: list[list[BaseMessage]] = []
    herramientas_enlazadas: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "guionado"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ModeloGuionado":
        self.herramientas_enlazadas = [t.name for t in tools]
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None,
                  run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        self.recibidos.append(list(messages))
        n = len(self.recibidos)
        guion = self.respuestas[min(n, len(self.respuestas)) - 1]
        # copia con id nuevo: si se repite una respuesta, add_messages la reemplazaría en vez de agregarla
        llamadas = [{**c, "id": f"{c['id']}-{n}"} if guion is self.respuestas[-1] and n > len(self.respuestas) else c
                    for c in guion.tool_calls]
        respuesta = AIMessage(content=guion.content, tool_calls=llamadas)
        return ChatResult(generations=[ChatGeneration(message=respuesta)])

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None,
                         run_manager: AsyncCallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop)


def llamada(nombre: str, args: dict[str, Any], id_: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": nombre, "args": args, "id": id_, "type": "tool_call"}])


def modelo(*respuestas: AIMessage) -> ModeloGuionado:
    return ModeloGuionado(respuestas=list(respuestas), recibidos=[])


def tool_messages(estado: dict[str, Any]) -> list[ToolMessage]:
    return [m for m in estado["messages"] if isinstance(m, ToolMessage)]


class TestHerramientas(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        h.fallas.desactivar()

    async def test_cliente_102_como_en_la_consigna(self) -> None:
        r = await h.buscar_pedidos.ainvoke({"cliente_id": 102})
        self.assertEqual((r["pedidos"], r["total"]), (3, 14500))
        self.assertEqual(r["detalle"][-1]["pedido_id"], "PED-2098")  # el más reciente va último

    async def test_total_excluye_cancelados(self) -> None:
        r = await h.buscar_pedidos.ainvoke({"cliente_id": 101})
        self.assertEqual((r["pedidos"], r["cancelados"]), (4, 1))
        self.assertEqual(r["total"], 12800 + 12500 + 20100)

    async def test_buscar_cliente_ambiguo_y_con_sugerencias(self) -> None:
        ambiguo = await h.buscar_cliente.ainvoke({"nombre": "ferreteria los andes"})
        self.assertEqual([c["cliente_id"] for c in ambiguo["coincidencias"]], [102])  # match exacto gana
        varios = await h.buscar_cliente.ainvoke({"nombre": "Ferretería"})
        self.assertEqual(len(varios["coincidencias"]), 2)
        tipeo = await h.buscar_cliente.ainvoke({"nombre": "Ferreteria Los Andez"})
        self.assertEqual(tipeo["coincidencias"], [])
        self.assertIn("Ferretería Los Andes", tipeo["sugerencias"])

    async def test_errores_de_argumento(self) -> None:
        with self.assertRaises(ValueError):
            await h.buscar_pedidos.ainvoke({"cliente_id": 999})
        with self.assertRaises(ValueError):
            await h.detalle_pedido.ainvoke({"pedido_id": "PED-0000"})
        self.assertEqual((await h.detalle_pedido.ainvoke({"pedido_id": "2098"}))["total"], 4000)

    async def test_falla_simulada_solo_la_primera_vez(self) -> None:
        h.fallas.activar("detalle_pedido")
        with self.assertRaises(ConnectionError):
            await h.detalle_pedido.ainvoke({"pedido_id": "PED-2098"})
        self.assertEqual((await h.detalle_pedido.ainvoke({"pedido_id": "PED-2098"}))["estado"], "demorado")

    async def test_runbook(self) -> None:
        r = await h.consultar_runbook.ainvoke({"consulta": "ATL-KAFKA-LAG"})
        self.assertEqual(r["resultados"][0]["id"], "RB-ATL-101")

    def test_docstrings_descriptivos(self) -> None:
        for herramienta in h.HERRAMIENTAS:
            self.assertGreater(len(herramienta.description), 200, herramienta.name)


class TestAgente(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        h.fallas.desactivar()
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "checkpoints.sqlite"

    async def asyncTearDown(self) -> None:
        h.fallas.desactivar()
        self.tmp.cleanup()

    async def test_multipaso_dos_herramientas(self) -> None:
        m = modelo(
            llamada("buscar_cliente", {"nombre": "Ferretería Los Andes"}, "c1"),
            llamada("buscar_pedidos", {"cliente_id": 102}, "c2"),
            AIMessage("El cliente 102 tuvo 3 pedidos por un total de $14.500."),
        )
        graph = build_graph(m)
        estado = await graph.ainvoke({"messages": [HumanMessage("¿Cuántos pedidos tuvo Ferretería Los Andes?")]},
                                     {"recursion_limit": 10})
        tools = tool_messages(estado)
        self.assertEqual([t.name for t in tools], ["buscar_cliente", "buscar_pedidos"])
        self.assertIn('"total": 14500', tools[1].content)
        self.assertEqual(len(m.recibidos), 3)  # el modelo decidió 3 veces: tool, tool, responder
        self.assertEqual(m.herramientas_enlazadas, [t.name for t in h.HERRAMIENTAS])

    async def test_error_de_herramienta_vuelve_al_modelo_y_reintenta(self) -> None:
        h.fallas.activar("detalle_pedido")
        m = modelo(
            llamada("detalle_pedido", {"pedido_id": "PED-2098"}, "c1"),
            llamada("detalle_pedido", {"pedido_id": "PED-2098"}, "c2"),
            AIMessage("El PED-2098 está demorado."),
        )
        estado = await build_graph(m).ainvoke({"messages": [HumanMessage("¿y el PED-2098?")]}, {"recursion_limit": 10})
        primero, segundo = tool_messages(estado)
        self.assertEqual(primero.status, "error")
        self.assertIn("Timeout", primero.content)
        self.assertEqual(segundo.status, "success")
        # el modelo vio el error antes de decidir el reintento
        self.assertIsInstance(m.recibidos[1][-1], ToolMessage)

    async def test_memoria_persistente_por_thread_id(self) -> None:
        m = modelo(
            llamada("buscar_pedidos", {"cliente_id": 102}, "c1"),
            AIMessage("3 pedidos, $14.500."),
            AIMessage("El último fue el PED-2098."),
            AIMessage("¿De qué cliente hablás?"),
        )
        async with agente_persistente(m, db_path=self.db) as graph:
            await preguntar(graph, "¿Pedidos del cliente 102?", "hilo-a")
        # conexión nueva al mismo archivo: el hilo sigue ahí
        async with agente_persistente(m, db_path=self.db) as graph:
            await preguntar(graph, "¿y el último?", "hilo-a")
            vistos = m.recibidos[-1]
            self.assertTrue(any("14500" in str(x.content) for x in vistos if isinstance(x, ToolMessage)))
            await preguntar(graph, "¿y el último?", "hilo-b")
            self.assertEqual(len([x for x in m.recibidos[-1] if isinstance(x, HumanMessage)]), 1)
            estado_a = await graph.aget_state(config_hilo("hilo-a"))
            self.assertEqual(len(estado_a.values["messages"]), 6)  # humano, ai, tool, ai, humano, ai
            self.assertEqual(estado_a.values["pasos_modelo"], 3)

    async def test_recursion_limit_corta_el_bucle_y_deja_el_hilo_valido(self) -> None:
        bucle = modelo(llamada("buscar_pedidos", {"cliente_id": 102}, "loop"))  # nunca deja de pedir herramientas
        async with agente_persistente(bucle, db_path=self.db) as graph:
            respuesta = await preguntar(graph, "algo", "hilo-loop", recursion_limit=6)
            self.assertIn("6 pasos", respuesta)
            self.assertLessEqual(len(bucle.recibidos), 3)
            mensajes = (await graph.aget_state(config_hilo("hilo-loop"))).values["messages"]
            pedidos = {c["id"] for x in mensajes if isinstance(x, AIMessage) for c in x.tool_calls}
            respondidos = {x.tool_call_id for x in mensajes if isinstance(x, ToolMessage)}
            self.assertLessEqual(pedidos, respondidos)  # ningún tool_call queda sin respuesta
            self.assertEqual(mensajes[-1].content, respuesta)

    async def test_contexto_recortado_no_rompe_pares_tool(self) -> None:
        m = modelo(AIMessage("ok"))
        graph = build_graph(m, max_tokens_contexto=60)
        historial: list[BaseMessage] = []
        for i in range(5):
            historial += [HumanMessage(f"pregunta {i} " * 5), llamada("buscar_pedidos", {"cliente_id": 102}, f"t{i}"),
                          ToolMessage("x" * 40, tool_call_id=f"t{i}", name="buscar_pedidos"), AIMessage(f"resp {i}")]
        await graph.ainvoke({"messages": [*historial, HumanMessage("final")]})
        enviados = m.recibidos[-1]
        self.assertLess(len(enviados), len(historial))
        self.assertIsInstance(enviados[1], HumanMessage)  # tras el system prompt arranca un humano


if __name__ == "__main__":
    unittest.main()
