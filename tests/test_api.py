"""Pruebas sin red de la API de producción (Pre-entrega 7).

Redis se reemplaza por `fakeredis` y el LLM por modelos guionados. El grafo, los agentes, las
herramientas, el worker, el JobStore y el HITL son los reales. El checkpointer es `InMemorySaver`
porque `AsyncRedisSaver` necesita los módulos JSON y Search de Redis 8, que fakeredis no implementa;
la API real usa `AsyncRedisSaver` (ver `intelligence/graph/builder.py`).
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import fakeredis  # noqa: E402
import httpx  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from intelligence.graph.builder import build_grafo_api  # noqa: E402
from intelligence.graph.hitl import crear_ejecutor_redis, detectar_accion  # noqa: E402
from intelligence.worker import JobStore, Worker  # noqa: E402
from tests.fakes import ModeloGuionado, llamada  # noqa: E402
from tests.test_orquestador import SupervisorGuionado, decision  # noqa: E402

CONSULTA = "¿Cuánto gastó Distribuidora Andina?"
REEMBOLSO = "Reembolsá el pedido PED-2041 de Distribuidora Andina y decime cuánto representa de su gasto."


class ModeloConUso(ModeloGuionado):
    """Como ModeloGuionado, pero cada respuesta informa 100 tokens (como lo hacen los proveedores reales)."""

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        mensaje = super()._generate(messages, stop).generations[0].message
        mensaje.usage_metadata = {"input_tokens": 80, "output_tokens": 20, "total_tokens": 100}
        mensaje.response_metadata = {"model_name": "guionado-1"}
        return ChatResult(generations=[ChatGeneration(message=mensaje)])


class ModeloLento(ModeloGuionado):
    async def _agenerate(self, *args: Any, **kwargs: Any) -> ChatResult:
        await asyncio.sleep(5)
        return self._generate(*args)


def flujo_completo() -> tuple[SupervisorGuionado, ModeloConUso]:
    supervisor = SupervisorGuionado(respuestas=[AIMessage("")], vistos=[], decisiones=[
        decision("investigador", "Traé los pedidos de Distribuidora Andina."),
        decision("analista", "Sumá los totales."),
        decision("FINISH", completa=True),
    ])
    especialistas = ModeloConUso(recibidos=[], respuestas=[
        llamada("buscar_cliente", {"nombre": "Distribuidora Andina"}, "i1"),
        AIMessage('Datos: ```json [{"total": 12800}, {"total": 9600}] ```'),
        AIMessage("Total: $22.400"),
        AIMessage("Distribuidora Andina gastó $22.400."),
    ])
    return supervisor, especialistas


class JobStoreFake(JobStore):
    """fakeredis bloquea el event loop si hay varios BLMOVE esperando a la vez (Redis real no): en las
    pruebas se toma con LMOVE no bloqueante + sondeo. El resto del JobStore es el real."""

    async def tomar(self, timeout: float) -> str | None:
        limite = asyncio.get_running_loop().time() + timeout
        while (crudo := await self.redis.lmove(self.COLA, self.en_proceso, "LEFT", "RIGHT")) is None:
            if asyncio.get_running_loop().time() >= limite:
                return None
            await asyncio.sleep(0.02)
        return crudo


class Entorno:
    """Redis falso + grafo + worker, como los arma `intelligence.worker.recursos()`."""

    def __init__(self, supervisor: Any, modelo: Any, *, presupuesto: int = 1_000_000, timeout: float = 30) -> None:
        self.redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        self.grafo = build_grafo_api(modelo, modelo_supervisor=supervisor, checkpointer=InMemorySaver(),
                                     ejecutor=crear_ejecutor_redis(self.redis), presupuesto_tokens=presupuesto)
        self.jobs = JobStoreFake(self.redis, consumidor="test")
        self.worker = Worker(self.jobs, self.grafo, timeout)

    async def procesar_siguiente(self) -> dict[str, Any]:
        """Lo que hace un ciclo de `Worker.bucle`: toma un mensaje, lo ejecuta y lo confirma."""
        crudo = await self.jobs.tomar(timeout=1)
        assert crudo is not None, "la cola estaba vacía"
        mensaje = json.loads(crudo)
        await self.worker.procesar(mensaje)
        await self.jobs.confirmar(crudo)
        return await self.jobs.get(mensaje["job_id"])


class TestDeteccionDeAccionesCriticas(unittest.TestCase):
    def test_detecta_acciones_con_efectos_secundarios(self) -> None:
        accion = detectar_accion(REEMBOLSO)
        self.assertEqual((accion["tipo"], accion["pedido_id"], accion["monto"], accion["cliente"]),
                         ("reembolso", "PED-2041", 12800, "Distribuidora Andina"))
        self.assertEqual(detectar_accion("Por favor cancelá el pedido ped-2077")["tipo"], "cancelacion")
        self.assertFalse(detectar_accion("Cancelar PED-9999")["existe"])

    def test_las_consultas_no_son_criticas(self) -> None:
        for consulta in ("¿Cuánto suman los pedidos no cancelados de Distribuidora Andina?",
                         "¿Qué estado tiene el pedido PED-2041?",
                         "¿Cuántos reembolsos hubo este mes?"):
            self.assertIsNone(detectar_accion(consulta), consulta)


class TestWorker(unittest.IsolatedAsyncioTestCase):
    async def test_job_completo_pasa_por_pending_running_done(self) -> None:
        e = Entorno(*flujo_completo())
        job = await e.jobs.crear(CONSULTA)
        self.assertEqual((await e.jobs.get(job["job_id"]))["status"], "PENDING")

        final = await e.procesar_siguiente()
        self.assertEqual(final["status"], "DONE")
        self.assertEqual(final["intentos"], 1)
        self.assertEqual(final["result"]["respuesta"], "Distribuidora Andina gastó $22.400.")
        self.assertIsNone(final["result"]["accion"])
        # 4 llamadas al LLM de los especialistas y la síntesis, 100 tokens cada una
        self.assertEqual(final["result"]["tokens"], 400)
        self.assertEqual(final["result"]["tokens_por_nodo"], {"supervisor": 0, "investigador": 200,
                                                             "analista": 100, "sintesis": 100})
        self.assertEqual(await e.redis.llen("jobs:processing:test"), 0)

    async def test_una_excepcion_deja_el_job_en_failed(self) -> None:
        e = Entorno(*flujo_completo())
        job = await e.jobs.crear(CONSULTA, simular_falla=True)
        final = await e.procesar_siguiente()
        self.assertEqual(final["status"], "FAILED")
        self.assertEqual(final["error"]["tipo"], "FallaSimulada")
        self.assertIn("finished_at", final)
        # el worker sigue vivo: el siguiente job se procesa normalmente
        await e.jobs.crear(CONSULTA)
        self.assertEqual((await e.procesar_siguiente())["status"], "DONE")
        self.assertEqual((await e.jobs.get(job["job_id"]))["status"], "FAILED")

    async def test_timeout_deja_el_job_en_failed(self) -> None:
        supervisor, _ = flujo_completo()
        e = Entorno(supervisor, ModeloLento(recibidos=[], respuestas=[AIMessage("tarde")]), timeout=0.2)
        await e.jobs.crear(CONSULTA)
        final = await e.procesar_siguiente()
        self.assertEqual((final["status"], final["error"]["tipo"]), ("FAILED", "TimeoutError"))

    async def test_recupera_los_mensajes_de_un_worker_caido(self) -> None:
        e = Entorno(*flujo_completo())
        job = await e.jobs.crear(CONSULTA)
        await e.jobs.tomar(timeout=1)  # el worker lo tomó y "se cayó" antes de confirmarlo
        self.assertEqual(await e.redis.llen(JobStore.COLA), 0)
        self.assertEqual(await e.jobs.recuperar(), 1)
        self.assertEqual(json.loads(await e.redis.lindex(JobStore.COLA, 0))["job_id"], job["job_id"])

    async def test_cinco_jobs_concurrentes(self) -> None:
        """Cinco workers en paralelo sobre la misma cola: cada job termina con su propia respuesta."""
        supervisor = SupervisorGuionado(respuestas=[AIMessage("")], vistos=[],
                                        decisiones=[decision("FINISH", completa=True) for _ in range(5)])
        e = Entorno(supervisor, ModeloConUso(recibidos=[], respuestas=[AIMessage("respuesta")]))
        ids = [(await e.jobs.crear(f"consulta {i}"))["job_id"] for i in range(5)]
        tareas = await e.worker.iniciar(5)
        try:
            async with asyncio.timeout(10):
                while [(await e.jobs.get(i))["status"] for i in ids] != ["DONE"] * 5:
                    await asyncio.sleep(0.05)
        finally:
            for t in tareas:
                t.cancel()
        for i in ids:
            self.assertEqual((await e.jobs.get(i))["result"]["tokens"], 100)  # sin mezclar conteos entre jobs


class TestHumanInTheLoop(unittest.IsolatedAsyncioTestCase):
    def entorno(self) -> Entorno:
        return Entorno(*flujo_completo())

    async def test_accion_critica_espera_aprobacion_y_se_ejecuta(self) -> None:
        e = self.entorno()
        job_id = (await e.jobs.crear(REEMBOLSO))["job_id"]
        pausado = await e.procesar_siguiente()
        self.assertEqual(pausado["status"], "WAITING_APPROVAL")
        self.assertEqual(pausado["interrupt"]["motivo"], "accion")
        self.assertIn("$12.800", pausado["interrupt"]["mensaje"])
        self.assertEqual(pausado["interrupt"]["respuesta_propuesta"], "Distribuidora Andina gastó $22.400.")
        self.assertIsNone(await e.redis.get(f"acciones:{job_id}"))  # nada se ejecutó todavía

        self.assertEqual(await e.jobs.reanudar(job_id, {"aprobado": True, "revisor": "ana"}), "ok")
        self.assertEqual(await e.jobs.reanudar(job_id, {"aprobado": True}), "no_espera")  # doble clic
        final = await e.procesar_siguiente()
        self.assertEqual(final["status"], "DONE")
        self.assertEqual(final["result"]["resultado_accion"]["estado"], "ejecutada")
        self.assertEqual(final["result"]["aprobaciones"][0]["revisor"], "ana")
        self.assertEqual(json.loads(await e.redis.get(f"acciones:{job_id}"))["aprobado_por"], "ana")
        self.assertEqual(await e.redis.llen("acciones:log"), 1)

    async def test_accion_rechazada_no_se_ejecuta(self) -> None:
        e = self.entorno()
        job_id = (await e.jobs.crear(REEMBOLSO))["job_id"]
        await e.procesar_siguiente()
        await e.jobs.reanudar(job_id, {"aprobado": False, "comentario": "monto sin verificar"})
        final = await e.procesar_siguiente()
        self.assertEqual(final["status"], "DONE")
        self.assertEqual(final["result"]["resultado_accion"]["estado"], "rechazada")
        self.assertIsNone(await e.redis.get(f"acciones:{job_id}"))

    async def test_presupuesto_de_tokens_superado_pide_aprobacion(self) -> None:
        supervisor, especialistas = flujo_completo()
        e = Entorno(supervisor, especialistas, presupuesto=150)
        job_id = (await e.jobs.crear(CONSULTA))["job_id"]
        pausado = await e.procesar_siguiente()  # el investigador gastó 200 tokens > 150
        self.assertEqual(pausado["status"], "WAITING_APPROVAL")
        self.assertEqual((pausado["interrupt"]["motivo"], pausado["interrupt"]["siguiente"]), ("costo", "analista"))

        await e.jobs.reanudar(job_id, {"aprobado": True})
        final = await e.procesar_siguiente()
        self.assertEqual(final["status"], "DONE")
        self.assertEqual([a["agente"] for a in final["result"]["aportes"]], ["investigador", "analista"])

    async def test_presupuesto_rechazado_cierra_con_lo_disponible(self) -> None:
        supervisor, especialistas = flujo_completo()
        e = Entorno(supervisor, especialistas, presupuesto=150)
        job_id = (await e.jobs.crear(CONSULTA))["job_id"]
        await e.procesar_siguiente()
        await e.jobs.reanudar(job_id, {"aprobado": False})
        final = await e.procesar_siguiente()
        self.assertEqual(final["status"], "DONE")
        self.assertEqual([a["agente"] for a in final["result"]["aportes"]], ["investigador"])  # no llegó al analista
        self.assertIn("no autorizó", final["result"]["advertencias"][0])


class TestEndpoints(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        from intelligence.api.main import app

        self.e = Entorno(*flujo_completo())
        app.state.jobs, app.state.redis, app.state.workers = self.e.jobs, self.e.redis, 0
        # ASGITransport no ejecuta el lifespan: la app usa el Redis falso de arriba.
        self.cliente = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def asyncTearDown(self) -> None:
        await self.cliente.aclose()

    async def test_post_encola_y_devuelve_job_id_sin_esperar(self) -> None:
        r = await self.cliente.post("/tasks", json={"consulta": CONSULTA})
        self.assertEqual(r.status_code, 202)
        job_id = r.json()["job_id"]
        self.assertEqual((await self.cliente.get(f"/tasks/{job_id}")).json()["status"], "PENDING")
        self.assertEqual(await self.e.redis.llen(JobStore.COLA), 1)

    async def test_flujo_de_aprobacion_por_http(self) -> None:
        job_id = (await self.cliente.post("/tasks", json={"consulta": REEMBOLSO})).json()["job_id"]
        r = await self.cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": True})
        self.assertEqual(r.status_code, 409)  # todavía no está esperando aprobación
        await self.e.procesar_siguiente()
        r = await self.cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": True, "revisor": "ana"})
        self.assertEqual((r.status_code, r.json()["status"]), (202, "PENDING"))
        await self.e.procesar_siguiente()
        job = (await self.cliente.get(f"/tasks/{job_id}")).json()
        self.assertEqual((job["status"], job["result"]["resultado_accion"]["estado"]), ("DONE", "ejecutada"))

    async def test_errores(self) -> None:
        self.assertEqual((await self.cliente.get("/tasks/no-existe")).status_code, 404)
        self.assertEqual((await self.cliente.post("/tasks/no-existe/approve", json={"aprobado": True})).status_code, 404)
        self.assertEqual((await self.cliente.post("/tasks", json={"consulta": ""})).status_code, 422)
        listado = (await self.cliente.get("/tasks")).json()
        self.assertEqual(listado, [])


if __name__ == "__main__":
    unittest.main()
