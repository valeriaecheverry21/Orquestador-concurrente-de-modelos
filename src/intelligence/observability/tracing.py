"""Observabilidad de la API con Arize Phoenix (OpenInference sobre OpenTelemetry).

- `iniciar()` reutiliza `observabilidad.instrumentar()` de la Pre-entrega 5: instrumenta LangChain/LangGraph
  (un span por nodo, agente, herramienta y llamada al LLM, con tokens y modelo), Pinecone y la latencia HTTP.
  Phoenix calcula el costo de cada llamada con esos tokens y su tabla de precios por modelo.
- `traza_job()` abre el span raíz de cada ejecución de un job (`job.start` o `job.resume`) y le pone como
  `session.id` la conversación (o el job_id si es una consulta suelta): en Phoenix, la pestaña *Sessions*
  agrupa todos los turnos de una conversación, y también la ejecución inicial y la reanudación después de
  la aprobación humana.
- `@trazar(...)` es el decorador para funciones propias que no pasan por LangChain.

Las trazas van a un proyecto propio (`PHOENIX_PROYECTO`, por defecto `intelligence-system`), separado de las
corridas de consola de las pre-entregas anteriores, así el dashboard muestra solo el tráfico de la API.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from typing import Any, ParamSpec, TypeVar

os.environ.setdefault("PHOENIX_PROYECTO", "intelligence-system")  # antes de importar observabilidad.py

from openinference.instrumentation import using_metadata, using_session  # noqa: E402
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SpanExporter  # noqa: E402
from opentelemetry.trace import Span, Status, StatusCode  # noqa: E402

import intelligence.observability.instrumentation as observabilidad  # noqa: E402

logger = logging.getLogger("api.observabilidad")
P = ParamSpec("P")
R = TypeVar("R")

_proveedor: TracerProvider | None = None


def iniciar(exportador: SpanExporter | None = None) -> TracerProvider:
    """Conecta el exportador OTLP con Phoenix e instrumenta todo. Es idempotente."""
    global _proveedor
    _proveedor = observabilidad.instrumentar(exportador)
    logger.info("Trazas → %s (proyecto %s)", observabilidad.PHOENIX_URL, observabilidad.PROYECTO)
    return _proveedor


def cerrar() -> None:
    """Envía los spans pendientes antes de apagar el proceso."""
    if _proveedor is not None:
        _proveedor.force_flush(timeout_millis=10_000)


def activo() -> bool:
    return _proveedor is not None


def _span(nombre: str, tipo: OpenInferenceSpanKindValues, atributos: dict[str, Any]) -> Any:
    if _proveedor is None:
        return nullcontext(None)
    tracer = _proveedor.get_tracer("api.orquestador")
    return tracer.start_as_current_span(
        nombre, attributes={SpanAttributes.OPENINFERENCE_SPAN_KIND: tipo.value, **atributos})


def trazar(nombre: str, tipo: OpenInferenceSpanKindValues = OpenInferenceSpanKindValues.CHAIN
           ) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Decorador: un span por llamada a la función asíncrona, con su salida como `output.value`."""

    def decorador(funcion: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(funcion)
        async def envuelta(*args: P.args, **kwargs: P.kwargs) -> R:
            with _span(nombre, tipo, {}) as span:
                resultado = await funcion(*args, **kwargs)
                if span is not None:
                    span.set_attribute(SpanAttributes.OUTPUT_VALUE, _json(resultado))
                return resultado

        return envuelta

    return decorador


def _json(valor: Any) -> str:
    try:
        return json.dumps(valor, ensure_ascii=False, default=str)[:20_000]
    except (TypeError, ValueError):
        return str(valor)[:20_000]


@asynccontextmanager
async def traza_job(job_id: str, tipo: str, entrada: Any, metadatos: dict[str, Any] | None = None, *,
                    sesion: str | None = None) -> AsyncIterator[Span | None]:
    """Span raíz de una ejecución del job. Todo lo que corre adentro (el grafo entero) cuelga de él.

    Si el bloque lanza una excepción, OpenTelemetry la registra en el span y lo marca como ERROR.
    """
    sesion = sesion or job_id
    meta = {"job_id": job_id, "tipo": tipo, **(metadatos or {})}
    with using_session(sesion), using_metadata(meta):
        with _span(f"job.{tipo}", OpenInferenceSpanKindValues.AGENT, {
            SpanAttributes.SESSION_ID: sesion,
            SpanAttributes.INPUT_VALUE: _json(entrada),
            SpanAttributes.METADATA: _json(meta),
        }) as span:
            yield span


def registrar_resultado(span: Span | None, status: str, salida: Any) -> None:
    if span is None:
        return
    span.set_attribute("job.status", status)
    span.set_attribute(SpanAttributes.OUTPUT_VALUE, _json(salida))
    span.set_status(Status(StatusCode.OK))
