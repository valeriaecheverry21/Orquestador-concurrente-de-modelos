"""Pruebas sin red de las herramientas de datos del investigador (base de pedidos y runbooks)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import intelligence.agents.tools as h  # noqa: E402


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



if __name__ == "__main__":
    unittest.main()
