"""Contratos de datos del sistema (Pydantic): lo que produce un turno del grafo y lo que ve el revisor.

El worker valida con estos modelos el resultado de cada job antes de guardarlo en Redis, y la API los
reutiliza en sus `response_model`: si el grafo devolviera algo fuera de contrato, falla en el borde en vez
de llegarle al cliente.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["PENDING", "RUNNING", "WAITING_APPROVAL", "DONE", "FAILED"]
Agente = Literal["investigador", "analista"]


class Contrato(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Accion(Contrato):
    """Acción con efectos secundarios detectada en la consulta (ver `graph/hitl.py`)."""

    tipo: Literal["reembolso", "cancelacion"]
    pedido_id: str = Field(pattern=r"^PED-\d{4}$")
    existe: bool
    monto: int | None = Field(None, ge=0, description="Monto del pedido en pesos")
    cliente: str | None = None
    estado_pedido: str | None = None


class ResultadoAccion(Contrato):
    estado: Literal["ejecutada", "ya_ejecutada", "rechazada"]
    accion: Accion
    aprobado_por: str | None = None
    fecha: str | None = None
    registro: str | None = Field(None, description="Clave de Redis donde quedó registrada la acción")
    motivo: str | None = Field(None, description="Comentario del revisor si la rechazó")


class Aprobacion(Contrato):
    turno: int = Field(1, ge=1)
    motivo: Literal["accion", "costo"]
    aprobado: bool
    comentario: str
    revisor: str
    fecha: str


class DecisionResumen(Contrato):
    paso: int = Field(ge=1)
    siguiente: Literal["investigador", "analista", "sintesis"]
    forzada: bool = Field(description="True si el código anuló la elección del LLM por un tope")
    razon: str


class AporteResumen(Contrato):
    agente: Agente
    iteracion: int = Field(ge=1)
    herramientas: list[str]
    ok: bool


class ResultadoTurno(Contrato):
    """Resultado de un job terminado (DONE): un turno de la conversación."""

    turno: int = Field(ge=1, description="Número de turno dentro de la conversación")
    respuesta: str | None
    accion: Accion | None = None
    resultado_accion: ResultadoAccion | None = None
    aprobaciones: list[Aprobacion] = []
    advertencias: list[str] = []
    tokens: int = Field(ge=0, description="Tokens usados en este turno")
    tokens_conversacion: int = Field(ge=0, description="Tokens acumulados en toda la conversación")
    tokens_por_nodo: dict[str, int]
    decisiones: list[DecisionResumen]
    aportes: list[AporteResumen]


class PedidoAprobacion(Contrato):
    """Lo que ve el revisor cuando el grafo se pausa (`interrupt`)."""

    motivo: Literal["accion", "costo"]
    mensaje: str
    # motivo = "accion"
    accion: Accion | None = None
    respuesta_propuesta: str | None = None
    # motivo = "costo"
    tokens: int | None = None
    presupuesto: int | None = None
    siguiente: Literal["investigador", "analista"] | None = None
    instruccion: str | None = None


class ErrorJob(Contrato):
    tipo: str
    mensaje: str


class Decision(Contrato):
    """Lo que manda la persona que revisa. También es el valor con el que se reanuda el `interrupt`."""

    aprobado: bool
    comentario: str = Field(default="", max_length=500)
    revisor: str = Field(default="anonimo", max_length=80)
