"""Contratos Pydantic de las herramientas de los agentes: entrada (`args_schema`) y salida.

- **Entrada**: cada herramienta declara su `args_schema`. LangChain le muestra al LLM esos campos (con su
  descripción) y valida los argumentos antes de ejecutar: un `cliente_id` negativo o una consulta vacía no
  llegan a la función, el agente recibe el error de validación y puede corregir la llamada.
- **Salida**: cada herramienta construye su modelo de salida y devuelve `model_dump()`. Si la lógica
  devolviera un dato fuera de contrato (un total negativo, un estado inexistente), falla en la herramienta
  y no le llega al LLM como si fuera un dato válido.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EstadoPedido = Literal["preparando", "en_transito", "demorado", "entregado", "cancelado"]


class Entrada(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Salida(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- investigador: base de pedidos


class BuscarClienteInput(Entrada):
    nombre: str = Field(min_length=1, max_length=120,
                        description='Nombre del cliente tal como lo escribió el usuario, p. ej. "Distribuidora Andina".')


class Cliente(Salida):
    cliente_id: int = Field(ge=1)
    nombre: str
    ciudad: str
    segmento: str


class BuscarClienteOutput(Salida):
    coincidencias: list[Cliente]
    error: str | None = None
    sugerencias: list[str] | None = None


class BuscarPedidosInput(Entrada):
    cliente_id: int = Field(ge=1, description="Número de cliente, p. ej. 102. Si solo tenés el nombre, usá buscar_cliente.")
    estado: EstadoPedido | None = Field(None, description="Opcional: filtra por estado. Omitilo para traer todos.")


class PedidoLinea(Salida):
    pedido_id: str = Field(pattern=r"^PED-\d{4}$")
    fecha: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    estado: EstadoPedido
    total: int = Field(ge=0)


class BuscarPedidosOutput(Salida):
    cliente_id: int
    cliente: str
    filtro_estado: EstadoPedido | None
    pedidos: int = Field(ge=0, description="Cantidad de pedidos")
    total: int = Field(ge=0, description="Suma en pesos de los pedidos NO cancelados")
    cancelados: int = Field(ge=0)
    moneda: Literal["ARS"] = "ARS"
    detalle: list[PedidoLinea]


class DetallePedidoInput(Entrada):
    pedido_id: str = Field(min_length=1, max_length=20, description='Identificador del pedido, p. ej. "PED-2098".')


class ItemPedido(Salida):
    producto: str
    cantidad: int = Field(ge=1)
    precio_unitario: int = Field(ge=0)


class DetallePedidoOutput(Salida):
    pedido_id: str = Field(pattern=r"^PED-\d{4}$")
    cliente_id: int
    cliente: str
    fecha: str
    estado: EstadoPedido
    envio: str | None = Field(description="Código de seguimiento de Atlas (None si no se despachó)")
    items: list[ItemPedido]
    total: int = Field(ge=0)
    moneda: Literal["ARS"] = "ARS"


# --------------------------------------------------------------------------- investigador: documentación


class ConsultarRunbookInput(Entrada):
    consulta: str = Field(min_length=1, max_length=300,
                          description="Código de alerta (p. ej. ATL-GW-429), id de runbook (RB-ATL-1xx) o palabras clave.")


class Runbook(Salida):
    id: str
    titulo: str
    codigo_alerta: str
    servicio: str
    contenido: str


class ConsultarRunbookOutput(Salida):
    resultados: list[Runbook] = Field(max_length=2)


class BuscarManualInput(Entrada):
    consulta: str = Field(min_length=1, max_length=500,
                          description='Pregunta o palabras clave; incluí los códigos exactos si los hay (p. ej. "ATL-GW-429").')


class Fragmento(Salida):
    fuente: str | None = Field(description="doc_id del documento o runbook (para citar entre corchetes)")
    seccion: str | None
    contenido: str


class BuscarManualOutput(Salida):
    fragmentos: list[Fragmento]


# --------------------------------------------------------------------------- analista


class CalcularInput(Entrada):
    expresion: str = Field(min_length=1, max_length=300,
                           description='Expresión aritmética, p. ej. "(12800 + 9600) / 2". Números SIN separador de miles.')


class CalcularOutput(Salida):
    expresion: str
    resultado: float


class EstadisticasInput(Entrada):
    valores: list[float] = Field(min_length=1, max_length=1000, description="Lista de números, p. ej. [12800, 9600, 21500].")


class EstadisticasOutput(Salida):
    n: int = Field(ge=1)
    suma: float
    promedio: float
    mediana: float
    minimo: float
    maximo: float
    desvio: float = Field(ge=0, description="Desvío estándar muestral (0 si hay un solo valor)")


class PorcentajeInput(Entrada):
    parte: float = Field(description="El valor a comparar.")
    total: float = Field(description="El valor de referencia (distinto de cero).")


class PorcentajeOutput(Salida):
    parte: float
    total: float
    porcentaje: float


class ValidarPedidosInput(Entrada):
    pedidos_json: str = Field(min_length=1, max_length=50_000, description=(
        'La lista de pedidos en JSON, p. ej. \'[{"pedido_id": "PED-2041", "fecha": "2026-08-14", '
        '"estado": "entregado", "total": 12800}]\'. También acepta la salida completa de buscar_pedidos.'))


class ValidarPedidosOutput(Salida):
    valido: bool
    pedidos: int = Field(ge=0)
    errores: list[str]
    por_estado: dict[str, int]
