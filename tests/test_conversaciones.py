"""Pruebas sin red del Paso 3: conversaciones de varios turnos y contratos Pydantic.

Redis es fakeredis y el checkpointer un `InMemorySaver` (fakeredis no trae los módulos JSON/Search que
necesita `AsyncRedisSaver`). Para simular un reinicio del servidor se vuelven a crear el grafo, el worker y
los stores desde cero sobre el mismo Redis y el mismo checkpointer: no queda ningún estado en memoria del
proceso, igual que al reiniciar contra el Redis real.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import fakeredis  # noqa: E402
import httpx  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from pydantic import ValidationError  # noqa: E402

import intelligence.agents.tools as h  # noqa: E402
from intelligence.agents.analyst import estadisticas  # noqa: E402
from intelligence.api.schemas import Job  # noqa: E402
from intelligence.conversations import ConversacionStore  # noqa: E402
from intelligence.graph.builder import build_grafo_api, config_job  # noqa: E402
from intelligence.graph.hitl import crear_ejecutor_redis  # noqa: E402
from intelligence.worker import JobStore, Worker  # noqa: E402
from tests.fakes import llamada  # noqa: E402
from tests.test_api import CONSULTA, JobStoreFake, ModeloConUso  # noqa: E402
from tests.test_orquestador import SupervisorGuionado, decision  # noqa: E402

SEGUNDA = "¿Y cuál fue su pedido más grande?"
RESPUESTA_1 = "Distribuidora Andina gastó $22.400."
RESPUESTA_2 = "Su pedido más grande fue el PED-2041, de $12.800."


def guion_dos_turnos() -> tuple[SupervisorGuionado, ModeloConUso]:
    """Turno 1: investigador → analista → FIN. Turno 2: investigador ×2 → analista → FIN.

    En el turno 2 el investigador interviene dos veces: si la memoria de trabajo no se reiniciara, sería
    su tercera intervención en la conversación y el tope (2) forzaría la síntesis.
    """
    supervisor = SupervisorGuionado(respuestas=[AIMessage("")], vistos=[], decisiones=[
        decision("investigador", "Traé los pedidos de Distribuidora Andina."),
        decision("analista", "Sumá los totales."),
        decision("FINISH", completa=True),
        decision("investigador", "Traé los pedidos de Distribuidora Andina (cliente 101)."),
        decision("investigador", "Agregá el detalle del pedido PED-2041."),
        decision("analista", "Calculá el máximo de los totales."),
        decision("FINISH", completa=True),
    ])
    especialistas = ModeloConUso(recibidos=[], respuestas=[
        llamada("buscar_cliente", {"nombre": "Distribuidora Andina"}, "i1"),
        AIMessage('Datos: ```json [{"total": 12800}, {"total": 9600}] ```'),
        AIMessage("Total: $22.400"),
        AIMessage(RESPUESTA_1),
        AIMessage('Datos: ```json [{"pedido_id": "PED-2041", "total": 12800}, {"total": 9600}] ```'),
        AIMessage("Detalle de PED-2041: 4 pallets de $3.200."),
        AIMessage("Máximo: $12.800 (PED-2041)"),
        AIMessage(RESPUESTA_2),
    ])
    return supervisor, especialistas


class Sistema:
    """Grafo + worker + stores sobre un Redis y un checkpointer dados (lo que arma `recursos()`)."""

    def __init__(self, supervisor: Any, modelo: Any, *, redis: Any = None, checkpointer: Any = None,
                 presupuesto: int = 1_000_000) -> None:
        self.redis = redis or fakeredis.FakeAsyncRedis(decode_responses=True)
        self.checkpointer = checkpointer or InMemorySaver()
        self.grafo = build_grafo_api(modelo, modelo_supervisor=supervisor, checkpointer=self.checkpointer,
                                     ejecutor=crear_ejecutor_redis(self.redis), presupuesto_tokens=presupuesto)
        self.jobs = JobStoreFake(self.redis, consumidor="test")
        self.convs = ConversacionStore(self.redis, self.jobs)
        self.worker = Worker(self.jobs, self.grafo, 30)

    async def procesar_siguiente(self) -> dict[str, Any]:
        crudo = await self.jobs.tomar(timeout=1)
        assert crudo is not None, "la cola estaba vacía"
        mensaje = json.loads(crudo)
        await self.worker.procesar(mensaje)
        await self.jobs.confirmar(crudo)
        return await self.jobs.get(mensaje["job_id"])

    async def turno(self, conversation_id: str, mensaje: str) -> dict[str, Any]:
        resultado, job = await self.convs.enviar(conversation_id, mensaje)
        assert resultado == "ok", resultado
        return await self.procesar_siguiente()

    async def estado(self, conversation_id: str) -> dict[str, Any]:
        return (await self.grafo.aget_state(config_job(conversation_id))).values


class TestConversacionMultiturno(unittest.IsolatedAsyncioTestCase):
    async def test_el_segundo_turno_recuerda_el_primero(self) -> None:
        supervisor, especialistas = guion_dos_turnos()
        s = Sistema(supervisor, especialistas, presupuesto=350)
        conv = await s.convs.crear()
        cid = conv["conversation_id"]

        primero = await s.turno(cid, CONSULTA)
        self.assertEqual((primero["status"], primero["result"]["turno"]), ("DONE", 1))
        self.assertEqual(primero["result"]["respuesta"], RESPUESTA_1)
        self.assertNotIn("CONVERSACIÓN PREVIA", supervisor.vistos[0])

        segundo = await s.turno(cid, SEGUNDA)
        self.assertEqual(segundo["status"], "DONE")  # no pidió aprobación de costo: el presupuesto es por turno
        r = segundo["result"]
        self.assertEqual((r["turno"], r["respuesta"]), (2, RESPUESTA_2))
        # El supervisor del turno 2 vio la pregunta y la respuesta del turno 1 para resolver "su".
        primera_decision_t2 = supervisor.vistos[3]
        self.assertIn("CONVERSACIÓN PREVIA", primera_decision_t2)
        self.assertIn(CONSULTA, primera_decision_t2)
        self.assertIn(RESPUESTA_1, primera_decision_t2)
        self.assertIn(SEGUNDA, primera_decision_t2.split("CONSULTA DEL USUARIO:")[1])
        # Memoria de trabajo reiniciada: el investigador intervino 2 veces en el turno 2 sin forzar el cierre.
        self.assertEqual([(a["agente"], a["iteracion"]) for a in r["aportes"]],
                         [("investigador", 1), ("investigador", 2), ("analista", 1)])
        self.assertFalse(any(d["forzada"] for d in r["decisiones"]))
        self.assertEqual(r["advertencias"], [])
        # Tokens: 4 llamadas de 100 por turno; el total de la conversación se acumula.
        self.assertEqual((r["tokens"], r["tokens_conversacion"]), (400, 800))

        estado = await s.estado(cid)
        self.assertEqual([t["consulta"] for t in estado["historial"]], [CONSULTA, SEGUNDA])
        self.assertEqual(sum(isinstance(m, HumanMessage) for m in estado["messages"]), 2)
        self.assertEqual((await s.convs.get(cid))["turnos"], 2)

    async def test_la_conversacion_sobrevive_a_un_reinicio(self) -> None:
        supervisor, especialistas = guion_dos_turnos()
        antes = Sistema(supervisor, especialistas)
        cid = (await antes.convs.crear())["conversation_id"]
        await antes.turno(cid, CONSULTA)

        # "Reinicio": objetos nuevos; solo se conservan Redis y el checkpointer (lo que persiste afuera).
        despues = Sistema(supervisor, especialistas, redis=antes.redis, checkpointer=antes.checkpointer)
        self.assertEqual([t["respuesta"] for t in (await despues.estado(cid))["historial"]], [RESPUESTA_1])
        segundo = await despues.turno(cid, SEGUNDA)
        self.assertEqual((segundo["status"], segundo["result"]["turno"]), ("DONE", 2))
        self.assertIn(RESPUESTA_1, supervisor.vistos[3])

    async def test_un_turno_por_vez(self) -> None:
        s = Sistema(*guion_dos_turnos())
        cid = (await s.convs.crear())["conversation_id"]
        self.assertEqual((await s.convs.enviar(cid, CONSULTA))[0], "ok")
        resultado, activo = await s.convs.enviar(cid, SEGUNDA)
        self.assertEqual((resultado, activo["status"]), ("ocupada", "PENDING"))
        await s.procesar_siguiente()
        self.assertEqual((await s.convs.enviar(cid, SEGUNDA))[0], "ok")  # terminó: ya se puede seguir
        self.assertEqual((await s.convs.enviar("no-existe", "hola"))[0], "no_existe")

    async def test_reintentar_un_job_no_duplica_el_turno(self) -> None:
        s = Sistema(*guion_dos_turnos())
        cid = (await s.convs.crear())["conversation_id"]
        job = await s.turno(cid, CONSULTA)
        # El mensaje vuelve a la cola (p. ej. el worker murió antes de confirmarlo): no se corre de nuevo.
        await s.redis.rpush(JobStore.COLA, json.dumps({"job_id": job["job_id"], "tipo": "start"}))
        otra_vez = await s.procesar_siguiente()
        self.assertEqual(otra_vez["status"], "DONE")
        estado = await s.estado(cid)
        self.assertEqual((len(estado["historial"]), sum(isinstance(m, HumanMessage) for m in estado["messages"])),
                         (1, 1))


class TestEndpointsConversacion(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        from intelligence.api.main import app

        self.s = Sistema(*guion_dos_turnos())
        app.state.jobs, app.state.redis, app.state.workers = self.s.jobs, self.s.redis, 0
        app.state.grafo, app.state.conversaciones = self.s.grafo, self.s.convs
        self.app = app
        self.cliente = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def asyncTearDown(self) -> None:
        await self.cliente.aclose()

    async def test_flujo_completo_por_http(self) -> None:
        r = await self.cliente.post("/conversations", json={"mensaje": CONSULTA})
        self.assertEqual(r.status_code, 201)
        cid, job_id = r.json()["conversacion"]["conversation_id"], r.json()["job"]["job_id"]
        self.assertEqual(r.json()["conversacion"]["titulo"], CONSULTA)

        ocupada = await self.cliente.post(f"/conversations/{cid}/messages", json={"mensaje": SEGUNDA})
        self.assertEqual(ocupada.status_code, 409)
        await self.s.procesar_siguiente()

        r = await self.cliente.post(f"/conversations/{cid}/messages", json={"mensaje": SEGUNDA})
        self.assertEqual((r.status_code, r.json()["conversation_id"]), (202, cid))
        await self.s.procesar_siguiente()

        job = (await self.cliente.get(f"/tasks/{r.json()['job_id']}")).json()
        Job.model_validate(job)  # la respuesta cumple el contrato publicado
        self.assertEqual((job["status"], job["conversation_id"], job["result"]["turno"]), ("DONE", cid, 2))

        detalle = (await self.cliente.get(f"/conversations/{cid}")).json()
        self.assertEqual([t["respuesta"] for t in detalle["historial"]], [RESPUESTA_1, RESPUESTA_2])
        self.assertEqual((detalle["turnos"], detalle["job_activo"]), (2, r.json()["job_id"]))
        self.assertEqual([c["conversation_id"] for c in (await self.cliente.get("/conversations")).json()], [cid])
        self.assertNotEqual(job_id, r.json()["job_id"])

    async def test_validacion_de_entradas(self) -> None:
        cid = (await self.cliente.post("/conversations", json={})).json()["conversacion"]["conversation_id"]
        for cuerpo in ({"mensaje": ""}, {"mensaje": "   "}, {}, {"mensaje": "hola", "extra": 1}, {"mensaje": "x" * 4001}):
            with self.subTest(cuerpo=cuerpo):
                r = await self.cliente.post(f"/conversations/{cid}/messages", json=cuerpo)
                self.assertEqual(r.status_code, 422)
        self.assertEqual((await self.cliente.post("/conversations/no-existe/messages",
                                                  json={"mensaje": "hola"})).status_code, 404)
        self.assertEqual((await self.cliente.get("/conversations/no-existe")).status_code, 404)
        self.assertEqual((await self.cliente.post("/tasks", json={"consulta": "hola", "otro": 1})).status_code, 422)
        self.assertEqual((await self.cliente.post("/tasks/x/approve", json={"aprobado": "quizas"})).status_code, 422)

    async def test_sirve_la_interfaz_web(self) -> None:
        raiz = await self.cliente.get("/")
        self.assertEqual((raiz.status_code, raiz.headers["location"]), (307, "/ui/"))
        pagina = await self.cliente.get("/ui/")
        self.assertEqual(pagina.status_code, 200)
        for recurso in ("app.css", "app.js", "mascota.js"):
            with self.subTest(recurso=recurso):
                self.assertIn(recurso, pagina.text)
                self.assertEqual((await self.cliente.get(f"/ui/{recurso}")).status_code, 200)

    def test_todos_los_endpoints_declaran_su_contrato_de_salida(self) -> None:
        esquema = self.app.openapi()
        for ruta, metodos in esquema["paths"].items():
            for metodo, op in metodos.items():
                exito = next(c for c in op["responses"] if c.startswith("2"))
                with self.subTest(ruta=ruta, metodo=metodo):
                    self.assertIn("schema", op["responses"][exito]["content"]["application/json"])
                    self.assertNotEqual(op["responses"][exito]["content"]["application/json"]["schema"], {})


class TestContratosDeHerramientas(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        h.fallas.desactivar()

    async def test_las_entradas_invalidas_no_llegan_a_la_herramienta(self) -> None:
        for herramienta, args in ((h.buscar_pedidos, {"cliente_id": -1}),
                                  (h.buscar_pedidos, {"cliente_id": 101, "estado": "perdido"}),
                                  (h.buscar_cliente, {"nombre": ""}),
                                  (h.consultar_runbook, {"consulta": "x" * 301}),
                                  (h.detalle_pedido, {"pedido_id": "PED-2041", "extra": True})):
            with self.subTest(herramienta=herramienta.name, args=args), self.assertRaises(ValidationError):
                await herramienta.ainvoke(args)
        with self.assertRaises(ValidationError):
            estadisticas.invoke({"valores": []})

    async def test_el_llm_ve_el_esquema_con_descripciones(self) -> None:
        esquema = h.buscar_pedidos.tool_call_schema.model_json_schema()
        self.assertIn("buscar_cliente", esquema["properties"]["cliente_id"]["description"])
        self.assertEqual(esquema["properties"]["cliente_id"]["minimum"], 1)

    async def test_una_salida_fuera_de_contrato_falla_en_la_herramienta(self) -> None:
        base = h._base()
        rota = {**base, "pedidos": [{**base["pedidos"][0], "estado": "perdido"}]}
        with mock.patch.object(h, "_base", return_value=rota), self.assertRaises(ValidationError):
            await h.detalle_pedido.ainvoke({"pedido_id": base["pedidos"][0]["pedido_id"]})

    async def test_las_salidas_validas_no_cambian(self) -> None:
        r = await h.buscar_pedidos.ainvoke({"cliente_id": 102})
        self.assertEqual((r["pedidos"], r["total"], r["moneda"]), (3, 14500, "ARS"))
        self.assertEqual(await h.buscar_cliente.ainvoke({"nombre": "Distribuidora Andina"}),
                         {"coincidencias": [{"cliente_id": 101, "nombre": "Distribuidora Andina",
                                             "ciudad": "Mendoza", "segmento": "mayorista"}]})


if __name__ == "__main__":
    unittest.main()
