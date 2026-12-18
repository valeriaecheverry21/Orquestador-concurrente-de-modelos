"""Herramientas del agente (Pre-entrega 5).

Simulan consultas a la base de datos de pedidos de Cordillera Logística (`datos_agente/pedidos_atlas.json`)
y una búsqueda técnica en los runbooks de Atlas (`data/runbooks_atlas.json`).

El LLM elige qué herramienta llamar leyendo SOLO el nombre, el docstring y los tipos de los
argumentos, así que los docstrings dicen cuándo usar cada una, qué devuelve y qué hacer si falla.

Errores: las herramientas lanzan `ValueError` (argumento inválido) o `ConnectionError` (falla
simulada de la base). El `ToolNode` del grafo convierte la excepción en un `ToolMessage` con el
texto del error, así el modelo lo lee y puede reintentar con otros argumentos o pedir aclaraciones.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import os
import unicodedata
from functools import cache
from typing import Any

from langchain_core.tools import BaseTool, tool

from intelligence.agents.contracts import (BuscarClienteInput, BuscarClienteOutput, BuscarPedidosInput,
                                           BuscarPedidosOutput, ConsultarRunbookInput, ConsultarRunbookOutput,
                                           DetallePedidoInput, DetallePedidoOutput, EstadoPedido)

from intelligence.paths import BASE_PEDIDOS, DATA_DIR  # noqa: E402  (data/ = runbooks compartidos con el RAG)
LATENCIA_SIMULADA_S = 0.05  # simula el viaje de ida y vuelta a la base

# --------------------------------------------------------------------------- datos


@cache
def _base() -> dict[str, Any]:
    return json.loads(BASE_PEDIDOS.read_text(encoding="utf-8"))


@cache
def _runbooks() -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / "runbooks_atlas.json").read_text(encoding="utf-8"))["runbooks"]


def _normalizar(texto: str) -> str:
    """Minúsculas y sin tildes, para que 'ferreteria' encuentre 'Ferretería'."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return " ".join(sin_tildes.lower().split())


def _total(pedido: dict[str, Any]) -> int:
    return sum(item["cantidad"] * item["precio_unitario"] for item in pedido["items"])


# --------------------------------------------------------------------------- fallas simuladas


class SimuladorFallas:
    """Inyección de fallas para demostrar el ciclo de reintento.

    Las herramientas listadas fallan con `ConnectionError` la PRIMERA vez que se las llama;
    la segunda llamada funciona. Se activa con la variable de entorno
    `AGENTE_FALLAS_SIMULADAS="detalle_pedido,buscar_pedidos"` o desde código con `activar()`.
    """

    def __init__(self) -> None:
        self._pendientes: set[str] = set()

    def activar(self, *herramientas: str) -> None:
        self._pendientes = set(herramientas)

    def desactivar(self) -> None:
        self._pendientes.clear()

    def desde_entorno(self) -> None:
        valor = os.getenv("AGENTE_FALLAS_SIMULADAS", "")
        self.activar(*(h.strip() for h in valor.split(",") if h.strip()))

    def revisar(self, herramienta: str) -> None:
        if herramienta in self._pendientes:
            self._pendientes.discard(herramienta)
            raise ConnectionError(
                f"Timeout al consultar la base de pedidos desde '{herramienta}' (falla transitoria). "
                "Volvé a intentar la misma llamada."
            )


fallas = SimuladorFallas()
fallas.desde_entorno()


# --------------------------------------------------------------------------- herramientas


@tool(args_schema=BuscarClienteInput)
async def buscar_cliente(nombre: str) -> dict[str, Any]:
    """Busca clientes de Cordillera Logística por nombre (o parte del nombre) y devuelve su cliente_id.

    Usala SIEMPRE que el usuario mencione un cliente por su nombre y no por su número: las demás
    herramientas necesitan el cliente_id numérico. No distingue mayúsculas ni tildes.

    Args:
        nombre: nombre del cliente tal como lo escribió el usuario, p. ej. "Distribuidora Andina".

    Returns:
        {"coincidencias": [{"cliente_id", "nombre", "ciudad", "segmento"}, ...]}.
        - Una sola coincidencia: usá ese cliente_id.
        - Varias coincidencias: el nombre es ambiguo; NO elijas una al azar, preguntale al usuario
          cuál de ellas quiere (mostrale nombre y ciudad).
        - Ninguna coincidencia: viene "error" y "sugerencias" (nombres parecidos, p. ej. por errores
          de tipeo). Si hay una única sugerencia clara reintentá con ella; si hay varias, pedí aclaración.
    """
    await asyncio.sleep(LATENCIA_SIMULADA_S)
    fallas.revisar("buscar_cliente")
    clientes = _base()["clientes"]
    buscado = _normalizar(nombre)
    if not buscado:
        raise ValueError("El nombre está vacío. Pedile al usuario el nombre o el número de cliente.")

    exactos = [c for c in clientes if _normalizar(c["nombre"]) == buscado]
    coincidencias = exactos or [c for c in clientes if buscado in _normalizar(c["nombre"])]
    if coincidencias:
        return BuscarClienteOutput(coincidencias=coincidencias).model_dump(exclude_none=True)

    nombres = {_normalizar(c["nombre"]): c["nombre"] for c in clientes}
    parecidos = difflib.get_close_matches(buscado, list(nombres), n=3, cutoff=0.6)
    return BuscarClienteOutput(
        coincidencias=[],
        error=f"No hay ningún cliente llamado '{nombre}'.",
        sugerencias=[nombres[p] for p in parecidos],
    ).model_dump()


@tool(args_schema=BuscarPedidosInput)
async def buscar_pedidos(cliente_id: int, estado: EstadoPedido | None = None) -> dict[str, Any]:
    """Consulta en la base de datos los pedidos de UN cliente: cantidad, monto total y lista resumida.

    Usala para preguntas como "¿cuántos pedidos tuvo el cliente X?", "¿cuánto nos compró?",
    "¿tiene pedidos demorados?" o "¿cuál fue su último pedido?". Necesita el cliente_id numérico:
    si solo tenés el nombre, llamá antes a `buscar_cliente`.

    Args:
        cliente_id: número de cliente, p. ej. 102.
        estado: opcional, filtra por estado: "preparando", "en_transito", "demorado",
            "entregado" o "cancelado". Omitilo para traer todos.

    Returns:
        {"cliente_id", "cliente", "pedidos": cantidad de pedidos, "total": suma en pesos de los
        pedidos NO cancelados, "cancelados": cantidad de cancelados, "detalle": lista ordenada de más
        viejo a más nuevo con pedido_id, fecha, estado y total}. El último de "detalle" es el más reciente.
        Para ver los productos o el envío de un pedido usá `detalle_pedido`.
        Si el cliente_id no existe se lanza un error: verificá el número con `buscar_cliente`.
    """
    await asyncio.sleep(LATENCIA_SIMULADA_S)
    fallas.revisar("buscar_pedidos")
    cliente = next((c for c in _base()["clientes"] if c["cliente_id"] == cliente_id), None)
    if cliente is None:
        raise ValueError(
            f"No existe el cliente_id {cliente_id}. Usá buscar_cliente para obtener un número válido "
            "o pedile al usuario que lo confirme."
        )
    pedidos = sorted(
        (p for p in _base()["pedidos"] if p["cliente_id"] == cliente_id and (estado is None or p["estado"] == estado)),
        key=lambda p: p["fecha"],
    )
    return BuscarPedidosOutput(
        cliente_id=cliente_id,
        cliente=cliente["nombre"],
        filtro_estado=estado,
        pedidos=len(pedidos),
        total=sum(_total(p) for p in pedidos if p["estado"] != "cancelado"),
        cancelados=sum(p["estado"] == "cancelado" for p in pedidos),
        detalle=[
            {"pedido_id": p["pedido_id"], "fecha": p["fecha"], "estado": p["estado"], "total": _total(p)}
            for p in pedidos
        ],
    ).model_dump()


@tool(args_schema=DetallePedidoInput)
async def detalle_pedido(pedido_id: str) -> dict[str, Any]:
    """Devuelve el detalle completo de UN pedido: productos, cantidades, precios, total, estado y código de envío.

    Usala cuando el usuario pregunta por un pedido concreto ("¿qué tenía el último pedido?",
    "¿dónde está el PED-2098?"). El pedido_id tiene el formato "PED-" seguido de 4 dígitos; si no lo
    conocés, obtenelo antes con `buscar_pedidos`.

    Args:
        pedido_id: identificador del pedido, p. ej. "PED-2098".

    Returns:
        {"pedido_id", "cliente_id", "cliente", "fecha", "estado", "envio", "items": [...], "total"}.
        "envio" es el código de seguimiento de Atlas (null si todavía no se despachó).
        Si la base responde con un timeout, es una falla transitoria: reintentá la misma llamada.
    """
    await asyncio.sleep(LATENCIA_SIMULADA_S)
    fallas.revisar("detalle_pedido")
    buscado = pedido_id.strip().upper()
    if buscado.isdigit():
        buscado = f"PED-{buscado}"
    pedido = next((p for p in _base()["pedidos"] if p["pedido_id"] == buscado), None)
    if pedido is None:
        raise ValueError(
            f"No existe el pedido '{pedido_id}'. El formato es PED-XXXX; consultá buscar_pedidos "
            "para ver los pedidos válidos del cliente."
        )
    cliente = next(c for c in _base()["clientes"] if c["cliente_id"] == pedido["cliente_id"])
    return DetallePedidoOutput(**pedido, cliente=cliente["nombre"], total=_total(pedido)).model_dump()


@tool(args_schema=ConsultarRunbookInput)
async def consultar_runbook(consulta: str) -> dict[str, Any]:
    """Búsqueda técnica en los runbooks operativos de la plataforma Atlas (alertas y procedimientos).

    Usala cuando el usuario pregunta qué hacer ante una alerta (p. ej. "ATL-GW-429", "ATL-KAFKA-LAG"),
    un problema de un servicio de Atlas (atlas-gateway, atlas-tracking...) o un envío demorado.
    NO sirve para datos de clientes o pedidos.

    Args:
        consulta: código de alerta, id de runbook (RB-ATL-1xx) o palabras clave del problema.

    Returns:
        {"resultados": hasta 2 runbooks con id, titulo, codigo_alerta, servicio y contenido}.
        Si "resultados" viene vacío, reformulá la consulta con otras palabras clave o el código exacto.
    """
    await asyncio.sleep(LATENCIA_SIMULADA_S)
    fallas.revisar("consultar_runbook")
    terminos = [t for t in _normalizar(consulta).replace(",", " ").split() if len(t) > 2]
    if not terminos:
        raise ValueError("La consulta está vacía: indicá un código de alerta o palabras clave.")

    def puntaje(rb: dict[str, Any]) -> int:
        codigos = _normalizar(f"{rb['id']} {rb['codigo_alerta']}")
        texto = _normalizar(f"{rb['titulo']} {rb['servicio']} {' '.join(rb['etiquetas'])} {rb['contenido']}")
        return sum(10 * (t in codigos) + texto.count(t) for t in terminos)

    puntuados = sorted(((puntaje(rb), rb) for rb in _runbooks()), key=lambda x: -x[0])
    campos = ("id", "titulo", "codigo_alerta", "servicio", "contenido")
    return ConsultarRunbookOutput(resultados=[{k: rb[k] for k in campos} for p, rb in puntuados[:2] if p > 0]).model_dump()


HERRAMIENTAS: list[BaseTool] = [buscar_cliente, buscar_pedidos, detalle_pedido, consultar_runbook]
