"""Pruebas sin red del equipo multi-agente y de la jerarquía de spans que llega a Phoenix."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

from equipo import build_equipo, consultar  # noqa: E402
from observabilidad import instrumentar, servidor_ms  # noqa: E402
from rag_system import RAGSystem  # noqa: E402
from tests.test_agente import ModeloGuionado, llamada  # noqa: E402

EXPORTADOR = InMemorySpanExporter()
PROVEEDOR = instrumentar(EXPORTADOR)


def rag_local() -> RAGSystem:
    docs = [Document(id="1", page_content="La alerta ATL-GW-429 indica exceso de tasa.", metadata={"doc_id": "RB-ATL-102"})]
    almacen = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    almacen.add_documents(docs, ids=["1"])
    return RAGSystem(almacen, docs)


class TestEquipo(unittest.TestCase):
    def setUp(self) -> None:
        PROVEEDOR.force_flush()  # descarta spans pendientes de otros tests del mismo proceso
        EXPORTADOR.clear()

    def test_jerarquia_supervisor_especialista_herramienta_retriever(self) -> None:
        modelo = ModeloGuionado(recibidos=[], respuestas=[
            llamada("delegar_documentacion", {"tarea": "¿Qué es ATL-GW-429?"}, "a"),
            llamada("buscar_manual", {"consulta": "ATL-GW-429"}, "b"),
            AIMessage("Exceso de tasa [RB-ATL-102]."),
            AIMessage("Es un exceso de tasa [RB-ATL-102]."),
        ])
        respuesta = asyncio.run(consultar(build_equipo(modelo, rag_local()), "¿Qué es ATL-GW-429?"))
        self.assertIn("RB-ATL-102", respuesta)

        PROVEEDOR.force_flush()
        spans = {s.context.span_id: s for s in EXPORTADOR.get_finished_spans()}
        self.assertEqual(len({s.context.trace_id for s in spans.values()}), 1, "todo tiene que quedar en una sola traza")

        retriever = next(s for s in spans.values() if s.name == "VectorStoreRetriever")
        ancestros, actual = [], retriever
        while actual.parent:
            actual = spans[actual.parent.span_id]
            ancestros.append(actual.name)
        orden = [n for n in ancestros if n in {"buscar_manual", "agente_documentacion", "delegar_documentacion", "agente_supervisor"}]
        self.assertEqual(orden, ["buscar_manual", "agente_documentacion", "delegar_documentacion", "agente_supervisor"])
        tipos = {s.name: s.attributes["openinference.span.kind"] for s in spans.values()}
        self.assertEqual(tipos["agente_supervisor"], "AGENT")
        self.assertEqual(tipos["agente_documentacion"], "AGENT")
        self.assertEqual(tipos["buscar_manual"], "TOOL")
        self.assertEqual(tipos["ModeloGuionado"], "LLM")

    def test_servidor_ms(self) -> None:
        self.assertEqual(servidor_ms({"openai-processing-ms": "812"}), 812.0)
        self.assertEqual(servidor_ms({"x-envoy-upstream-service-time": "45"}), 45.0)
        self.assertEqual(servidor_ms({"server-timing": "x-originResponse;dur=1234"}), 1234.0)
        self.assertEqual(servidor_ms({"server-timing": "gfet4t7; dur=950"}), 950.0)
        self.assertIsNone(servidor_ms({"server-timing": "x-originResponse;dur="}))


if __name__ == "__main__":
    unittest.main()
