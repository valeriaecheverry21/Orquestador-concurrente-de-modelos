"""Modelos Pydantic: mensajes de entrada, configuración del modelo y respuestas."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

Provider = Literal["openai", "anthropic", "gemini"]

PROVEEDORES: tuple[str, ...] = get_args(Provider)


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    model_config = ConfigDict(frozen=True)

    role: Role
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _no_vacio(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("el contenido no puede estar vacío")
        return v


class ModelConfig(BaseModel):
    """Parámetros del modelo, validados antes de llamar a la API."""

    model_config = ConfigDict(frozen=True)

    provider: Provider
    # Sin valor por defecto: el modelo sale siempre del entorno (OPENAI_MODEL, ANTHROPIC_MODEL, GEMINI_MODEL).
    model: str = Field(min_length=1, description="Nombre del modelo del proveedor, p. ej. el valor de GEMINI_MODEL")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, gt=0, le=128_000)
    timeout: float = Field(default=60.0, gt=0, description="Segundos por petición")
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_base_delay: float = Field(default=1.0, ge=0, description="Espera base del backoff exponencial")

    @property
    def model_name(self) -> str:
        return self.model


class ErrorType(StrEnum):
    AUTHENTICATION = "authentication"
    PERMISSION = "permission"
    RATE_LIMIT = "rate_limit"
    QUOTA = "quota"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER = "server"
    BAD_REQUEST = "bad_request"
    NOT_FOUND = "not_found"
    CONFIG = "config"
    UNKNOWN = "unknown"


class LLMError(BaseModel):
    """Error controlado: se devuelve en lugar de propagar la excepción."""

    type: ErrorType
    message: str
    retryable: bool = False
    status_code: int | None = None


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ModelResponse(BaseModel):
    """Respuesta unificada, igual para cualquier proveedor."""

    provider: Provider
    model: str
    content: str = ""
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    latency_ms: float = 0.0
    attempts: int = 1
    error: LLMError | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class StreamChunk(BaseModel):
    """Fragmento de texto del streaming. Si `error` no es None, el stream terminó con un error."""

    text: str = ""
    error: LLMError | None = None


# --- Pre-entrega 2: contrato de salida del pipeline de extracción (chain.py) ---


class NivelCriticidad(StrEnum):
    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


class EntidadesTecnicas(BaseModel):
    """Entidades técnicas extraídas de un texto (descripción de arquitectura, log de error, ...)."""

    model_config = ConfigDict(extra="forbid")

    tecnologias: list[str] = Field(
        min_length=1,
        description=(
            "Tecnologías, frameworks, lenguajes, bases de datos o servicios mencionados en el texto, "
            "con su nombre propio (p. ej. 'FastAPI', 'Redis'). Sin duplicados. Nunca vacía."
        ),
    )
    nivel_de_criticidad: NivelCriticidad = Field(
        description=(
            "Impacto del problema o riesgo descrito: 'baja' (informativo o cosmético), "
            "'media' (degradación parcial) o 'alta' (caída, pérdida de datos o fallo de seguridad)."
        ),
    )
    resumen_tecnico: str = Field(
        min_length=10,
        max_length=400,
        description="Resumen técnico en español, de una o dos frases, del sistema y de su problema principal.",
    )

    @field_validator("tecnologias")
    @classmethod
    def _limpiar_tecnologias(cls, v: list[str]) -> list[str]:
        """Quita espacios, vacíos y duplicados (sin distinguir mayúsculas), conservando el orden."""
        vistas: dict[str, str] = {}
        for nombre in v:
            nombre = nombre.strip()
            if nombre:
                vistas.setdefault(nombre.casefold(), nombre)
        if not vistas:
            raise ValueError("debe incluir al menos una tecnología con nombre")
        return list(vistas.values())

    @field_validator("resumen_tecnico")
    @classmethod
    def _resumen_no_vacio(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 10:
            raise ValueError("el resumen técnico es demasiado corto")
        return v


# --- Pre-entrega 3: salida de la cadena RAG (rag_chain.py) ---

NO_LO_SE = "No lo sé"


class RespuestaGenerada(BaseModel):
    """Lo que devuelve el LLM (lo valida el PydanticOutputParser)."""

    respuesta: str = Field(
        min_length=1,
        description=f"Respuesta basada solo en el contexto. Si no está en el contexto, empieza con '{NO_LO_SE}'.",
    )
    encontrada: bool = Field(description="true solo si la respuesta está en el contexto")
    referencias: list[str] = Field(
        default_factory=list,
        description="ids de los fragmentos usados, copiados del atributo id (p. ej. '02_despliegue_y_ci.md#1')",
    )


class Referencia(BaseModel):
    """Fragmento del dataset que respalda la respuesta."""

    id: str
    fuente: str
    similitud: float = Field(description="similitud coseno entre la pregunta y el fragmento (1 = idéntico)")
    extracto: str


class RespuestaRAG(BaseModel):
    """Salida final de get_rag_response(): texto y referencias verificadas."""

    pregunta: str
    respuesta: str
    encontrada: bool
    referencias: list[Referencia] = Field(default_factory=list)
