"""Pruebas sin red del orquestador multi-agente (Pre-entrega 6).

El LLM se reemplaza por modelos guionados: uno para el supervisor (salida estructurada) y otro para
los especialistas y la síntesis. Las herramientas, los agentes ReAct y el grafo son los reales.
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from intelligence.agents.analyst import calcular, estadisticas, evaluar, porcentaje, validar_pedidos  # noqa: E402
from intelligence.agents.supervisor import MAX_ITERACIONES, DecisionLLM, RubricaLLM  # noqa: E402
from intelligence.graph.orchestrator import build_orquestador, enrutar, estado_inicial  # noqa: E402
from tests.fakes import ModeloGuionado, llamada  # noqa: E402


class SupervisorGuionado(ModeloGuionado):
    """Modelo falso para el supervisor: `with_structured_output` devuelve las decisiones en orden."""

    decisiones: list[DecisionLLM] = []
    vistos: list[str] = []

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RunnableLambda:
        def decidir(mensajes: list[Any]) -> DecisionLLM:
            self.vistos.append(str(mensajes[-1].content))
            if not self.decisiones:
                raise RuntimeError("guion agotado")
            return self.decisiones.pop(0)

        return RunnableLambda(decidir)


def decision(siguiente: str, instruccion: str = "", completa: bool = False) -> DecisionLLM:
    return DecisionLLM(
        rubrica=RubricaLLM(datos_completos=completa, calculos_verificados=completa,
                           sin_contradicciones=True, observaciones="ok" if completa else "faltan datos"),
        siguiente=siguiente, instruccion=instruccion, razon=f"ir a {siguiente}")


def correr(grafo: Any, consulta: str = "¿Cuánto gastó Distribuidora Andina?") -> dict[str, Any]:
    return asyncio.run(grafo.ainvoke(estado_inicial(consulta), {"recursion_limit": 30}))


class TestHerramientasAnalista(unittest.TestCase):
    def test_calculadora_segura(self) -> None:
        self.assertEqual(evaluar("(12800 + 9600) / 2"), 11200)
        self.assertEqual(calcular.invoke({"expresion": "round(10/3, 2)"})["resultado"], 3.33)
        for peligrosa in ("__import__('os').system('dir')", "open('x')", "2 ** 10000", "a + 1"):
            with self.assertRaises(ValueError, msg=peligrosa):
                evaluar(peligrosa)

    def test_estadisticas_y_porcentaje(self) -> None:
        r = estadisticas.invoke({"valores": [10, 20, 30]})
        self.assertEqual((r["suma"], r["promedio"], r["mediana"]), (60, 20, 20))
        self.assertEqual(porcentaje.invoke({"parte": 25, "total": 200})["porcentaje"], 12.5)

    def test_validar_pedidos(self) -> None:
        ok = [{"pedido_id": "PED-2041", "fecha": "2026-08-14", "estado": "entregado", "total": 12800}]
        self.assertTrue(validar_pedidos.invoke({"pedidos_json": json.dumps(ok)})["valido"])
        malo = [{"pedido_id": "2041", "fecha": "2026-08-14", "estado": "perdido", "total": -1}]
        r = validar_pedidos.invoke({"pedidos_json": json.dumps(malo)})
        self.assertFalse(r["valido"])
        self.assertEqual(len(r["errores"]), 3)


class TestOrquestador(unittest.TestCase):
    def test_flujo_investigador_analista_sintesis(self) -> None:
        supervisor = SupervisorGuionado(respuestas=[AIMessage("")], vistos=[], decisiones=[
            decision("investigador", "Traé los pedidos de Distribuidora Andina."),
            decision("analista", "Sumá los totales no cancelados."),
            decision("FINISH", completa=True),
        ])
        especialistas = ModeloGuionado(recibidos=[], respuestas=[
            # investigador (agente ReAct real con herramientas reales)
            llamada("buscar_cliente", {"nombre": "Distribuidora Andina"}, "i1"),
            llamada("buscar_pedidos", {"cliente_id": 101}, "i2"),
            AIMessage('Pedidos de Distribuidora Andina: ```json [{"total": 12800}, {"total": 9600}] ```'),
            # analista
            llamada("calcular", {"expresion": "12800 + 9600"}, "a1"),
            AIMessage("Total no cancelado: $22.400"),
            # síntesis
            AIMessage("Distribuidora Andina gastó $22.400."),
        ])
        estado = correr(build_orquestador(especialistas, modelo_supervisor=supervisor))

        self.assertTrue(estado["task_completed"])
        self.assertEqual([d["siguiente"] for d in estado["decisiones"]], ["investigador", "analista", "sintesis"])
        self.assertEqual([(c["agente"], c["iteracion"]) for c in estado["contribuciones"]],
                         [("investigador", 1), ("analista", 1)])
        self.assertEqual(estado["contribuciones"][0]["herramientas"], ["buscar_cliente", "buscar_pedidos"])
        self.assertEqual(estado["contribuciones"][1]["herramientas"], ["calcular"])
        self.assertEqual(estado["advertencias"], [])
        final = estado["messages"][-1]
        self.assertEqual((final.name, final.text), ("sintesis", "Distribuidora Andina gastó $22.400."))
        # el supervisor vio el aporte del investigador antes de derivar al analista
        self.assertIn("Pedidos de Distribuidora Andina", supervisor.vistos[1])

    def test_contexto_acotado_de_los_especialistas(self) -> None:
        supervisor = SupervisorGuionado(respuestas=[AIMessage("")], vistos=[], decisiones=[
            decision("investigador", "Instrucción para investigar."),
            decision("analista", "Instrucción para analizar."),
            decision("FINISH", completa=True),
        ])
        especialistas = ModeloGuionado(recibidos=[], respuestas=[
            AIMessage("DATO-DEL-INVESTIGADOR"), AIMessage("resultado del analista"), AIMessage("final"),
        ])
        correr(build_orquestador(especialistas, modelo_supervisor=supervisor), "CONSULTA-ORIGINAL")

        def humano(llamada_n: int) -> str:
            return next(str(m.content) for m in especialistas.recibidos[llamada_n] if isinstance(m, HumanMessage))

        investigador, analista = humano(0), humano(1)
        self.assertIn("Instrucción para investigar.", investigador)
        self.assertNotIn("CONSULTA-ORIGINAL", investigador)  # solo recibe la instrucción, no el historial
        self.assertIn("Instrucción para analizar.", analista)
        self.assertIn("DATO-DEL-INVESTIGADOR", analista)  # el analista recibe los datos del investigador
        self.assertNotIn("CONSULTA-ORIGINAL", analista)
        self.assertEqual(len(especialistas.recibidos[1]), 2)  # system prompt + un único mensaje humano

    def test_refinamiento_y_tope_de_iteraciones(self) -> None:
        """El supervisor insiste con el investigador: a la tercera vez el código fuerza la síntesis."""
        supervisor = SupervisorGuionado(respuestas=[AIMessage("")], vistos=[], decisiones=[
            decision("investigador", "Buscá los datos."),
            decision("investigador", "Te faltó la fecha, refiná."),
            decision("investigador", "Refiná otra vez."),
        ])
        especialistas = ModeloGuionado(recibidos=[], respuestas=[
            AIMessage("versión 1"), AIMessage("versión 2"), AIMessage("síntesis con advertencia"),
        ])
        estado = correr(build_orquestador(especialistas, modelo_supervisor=supervisor))

        self.assertEqual([c["iteracion"] for c in estado["contribuciones"]], list(range(1, MAX_ITERACIONES + 1)))
        ultima = estado["decisiones"][-1]
        self.assertEqual((ultima["siguiente"], ultima["forzada"]), ("sintesis", True))
        self.assertEqual(len(estado["advertencias"]), 1)
        # el refinamiento incluye el aporte anterior del mismo agente
        refinamiento = next(str(m.content) for m in especialistas.recibidos[1] if isinstance(m, HumanMessage))
        self.assertIn("TU APORTE ANTERIOR", refinamiento)
        self.assertIn("versión 1", refinamiento)
        # la síntesis recibe la última versión y la advertencia
        sintesis = str(especialistas.recibidos[-1][-1].content)
        self.assertIn("versión 2", sintesis)
        self.assertNotIn("versión 1", sintesis)
        self.assertIn("ADVERTENCIAS", sintesis)

    def test_supervisor_caido_cierra_con_advertencia(self) -> None:
        supervisor = SupervisorGuionado(respuestas=[AIMessage("")], vistos=[], decisiones=[])
        especialistas = ModeloGuionado(recibidos=[], respuestas=[AIMessage("No pude completar la tarea.")])
        estado = correr(build_orquestador(especialistas, modelo_supervisor=supervisor))
        self.assertTrue(estado["task_completed"])
        self.assertTrue(estado["decisiones"][0]["forzada"])
        self.assertIn("no pudo decidir", estado["advertencias"][0])

    def test_finish_con_rubrica_incompleta_queda_advertido(self) -> None:
        supervisor = SupervisorGuionado(respuestas=[AIMessage("")], vistos=[], decisiones=[decision("FINISH")])
        especialistas = ModeloGuionado(recibidos=[], respuestas=[AIMessage("final")])
        estado = correr(build_orquestador(especialistas, modelo_supervisor=supervisor))
        self.assertIn("rúbrica incompleta", estado["advertencias"][0])

    def test_grafo_y_ruteo(self) -> None:
        grafo = build_orquestador(ModeloGuionado(respuestas=[AIMessage("")]),
                                  modelo_supervisor=SupervisorGuionado(respuestas=[AIMessage("")]))
        aristas = {(a.source, a.target, a.conditional) for a in grafo.get_graph().edges}
        for destino in ("investigador", "analista", "sintesis"):
            self.assertIn(("supervisor", destino, True), aristas)
        self.assertIn(("investigador", "supervisor", False), aristas)
        self.assertIn(("sintesis", "__end__", False), aristas)
        self.assertEqual(enrutar({"next_agent": "analista"}), "analista")  # type: ignore[typeddict-item]


if __name__ == "__main__":
    unittest.main()
