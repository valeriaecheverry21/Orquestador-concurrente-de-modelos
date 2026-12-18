"""Pedidos y respuestas de la API (Pydantic). Todos los endpoints los declaran como `response_model`."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from intelligence.schemas import Decision, ErrorJob, PedidoAprobacion, ResultadoTurno, Status

EJEMPLO = "Para Distribuidora Andina: ¿cuánto suman sus pedidos no cancelados y cuál es el promedio?"


class Entrada(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --------------------------------------------------------------------------- pedidos


class TaskRequest(Entrada):
    consulta: str = Field(min_length=3, max_length=4000, examples=[EJEMPLO])
    simular_falla: bool = Field(default=False, description="Hace fallar el grafo para probar el estado FAILED.")


class MensajeRequest(Entrada):
    mensaje: str = Field(min_length=1, max_length=4000, examples=["¿Y cuál fue su pedido más grande?"])
    simular_falla: bool = Field(default=False, description="Hace fallar el grafo para probar el estado FAILED.")


class ConversacionRequest(Entrada):
    mensaje: str | None = Field(default=None, min_length=1, max_length=4000, examples=[EJEMPLO],
                                description="Primer mensaje (opcional): si viene, se encola el primer turno.")


DecisionRequest = Decision


# --------------------------------------------------------------------------- respuestas


class Salida(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobAceptado(Salida):
    job_id: str
    status: Status
    status_url: str
    conversation_id: str | None = None


class JobResumen(Salida):
    job_id: str
    status: Status
    consulta: str
    conversation_id: str | None
    created_at: str
    updated_at: str
    progreso: str


class Job(Salida):
    job_id: str
    status: Status
    consulta: str
    conversation_id: str | None = Field(description="None si se creó con POST /tasks (consulta suelta)")
    simular_falla: bool
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    intentos: int = Field(ge=0)
    progreso: str
    result: ResultadoTurno | None = None
    interrupt: PedidoAprobacion | None = None
    error: ErrorJob | None = None
    decision: Decision | None = None


class AprobacionAceptada(Salida):
    job_id: str
    status: Status
    decision: Decision


class TurnoConversacion(Salida):
    turno: int
    consulta: str
    respuesta: str


class Conversacion(Salida):
    conversation_id: str
    titulo: str | None
    turnos: int = Field(description="Mensajes enviados (incluye el turno en curso, si lo hay)")
    job_activo: str | None = Field(description="Último job de la conversación")
    created_at: str
    updated_at: str


class ConversacionDetalle(Conversacion):
    historial: list[TurnoConversacion] = Field(
        description="Turnos cerrados, leídos del checkpointer de LangGraph en Redis")


class ConversacionCreada(Salida):
    conversacion: Conversacion
    job: JobAceptado | None = None


class Health(Salida):
    redis: str
    workers: int
    observabilidad: bool
    pendientes: int
    phoenix_url: str | None = Field(default=None, description="Dónde ver las trazas (None si están apagadas)")


class ErrorResponse(Salida):
    detail: str
