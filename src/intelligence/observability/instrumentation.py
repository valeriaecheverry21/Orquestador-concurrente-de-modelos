"""Instrumentación OpenInference -> Arize Phoenix (módulo de observabilidad).

`instrumentar()` deja trazado todo el sistema con una sola llamada:

    agente_supervisor (AGENT)
      └─ agente -> modelo de chat (LLM)  ─> HTTP POST a la API del proveedor
      └─ delegar_documentacion (TOOL)
           └─ agente_documentacion (AGENT)
                └─ buscar_manual (TOOL)
                     └─ EnsembleRetriever ─> BM25Retriever
                                          └> VectorStoreRetriever ─> pinecone.embed ─> HTTP
                                                                  └> pinecone.query ─> HTTP

- LangChain/LangGraph y el LLM: `openinference-instrumentation-langchain`. No se suman los
  instrumentadores de los SDK (`openai`, `anthropic`...): crearían un segundo span LLM por llamada y los tokens
  contarían doble.
- Pinecone: no existe un paquete OpenInference, así que se envuelven `Index.query` e
  `Inference.embed` a mano. Sin esto la recuperación sería una "mancha ciega".
- HTTP: spans propios para separar red de procesamiento (ver `red_ms` y `servidor_ms`).

Atributos de latencia en los spans HTTP:
- `latencia.total_ms`: duración completa de la llamada.
- `latencia.conexion_ms`: TCP + TLS (0 si se reutiliza la conexión).
- `latencia.servidor_ms`: lo que informa el proveedor en sus cabeceras, si lo informa.
- `latencia.red_ms`: total - servidor. Solo existe cuando hay `servidor_ms`: no se estima.
"""

from __future__ import annotations

import functools
import json
import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import Span, Status, StatusCode

PHOENIX_URL = os.getenv("PHOENIX_URL", "http://localhost:6006").rstrip("/")
PROYECTO = os.getenv("PHOENIX_PROYECTO", "orquestador-agentes")

_HOSTS_PINECONE = ("pinecone.io",)
_HOSTS_LLM = ("api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com")
_proveedor: TracerProvider | None = None


def _tracer() -> trace.Tracer:
    return _proveedor.get_tracer("orquestador.observabilidad")


def _ms(segundos: float) -> float:
    return round(segundos * 1000, 1)


@contextmanager
def _span(nombre: str, tipo: OpenInferenceSpanKindValues, atributos: dict[str, Any] | None = None) -> Iterator[Span]:
    base = {SpanAttributes.OPENINFERENCE_SPAN_KIND: tipo.value}
    # start_as_current_span registra la excepción y marca el span como ERROR si algo falla.
    with _tracer().start_as_current_span(nombre, attributes={**base, **(atributos or {})}) as span:
        yield span
        span.set_status(Status(StatusCode.OK))


# ----------------------------------------------------------------------------- latencia HTTP


def servidor_ms(cabeceras: Any) -> float | None:
    """Milisegundos de procesamiento informados por el servidor, o None si no los informa."""
    for nombre in ("openai-processing-ms", "x-envoy-upstream-service-time", "x-pinecone-request-latency-ms"):
        try:
            return float(cabeceras[nombre])
        except (KeyError, TypeError, ValueError):
            continue
    # Anthropic: "x-originResponse;dur=N". Google: "gfet4t7; dur=N".
    m = re.search(r"(?:x-originResponse|gfet4t7);\s*dur=([\d.]+)", cabeceras.get("server-timing") or "")
    return float(m.group(1)) if m else None


def _anotar_latencia(span: Span, total: float, cabeceras: Any, estado: int) -> None:
    span.set_attribute("http.response.status_code", estado)
    span.set_attribute("latencia.total_ms", total)
    if estado >= 400:
        span.set_attribute("http.error", True)
    servidor = servidor_ms(cabeceras)
    if servidor is not None:
        span.set_attribute("latencia.servidor_ms", servidor)
        span.set_attribute("latencia.red_ms", round(max(total - servidor, 0), 1))


def _instrumentar_httpx2() -> None:
    """Span por cada llamada de los SDK de OpenAI, Anthropic y Gemini, con las fases de red de httpcore."""
    import httpx2
    from google.genai._api_client import BaseApiClient

    # El SDK de Gemini usa aiohttp si está instalado (lo trae langchain-community); se fuerza httpx2 para
    # que los tres proveedores pasen por la misma medición.
    BaseApiClient._use_aiohttp = lambda self: False

    original = httpx2.AsyncClient.send

    @functools.wraps(original)
    async def send(self: Any, request: Any, **kwargs: Any) -> Any:
        if request.url.host not in _HOSTS_LLM:
            return await original(self, request, **kwargs)
        marcas: dict[str, float] = {}

        async def fase(evento: str, _info: Any) -> None:
            marcas[evento.split(".", 1)[-1]] = time.perf_counter()

        request.extensions = {**request.extensions, "trace": fase}
        atributos = {"http.request.method": request.method, "server.address": request.url.host,
                     "url.path": request.url.path}
        with _span(f"HTTP {request.method} {request.url.host}{request.url.path}",
                   OpenInferenceSpanKindValues.CHAIN, atributos) as span:
            inicio = time.perf_counter()
            respuesta = await original(self, request, **kwargs)
            total = _ms(time.perf_counter() - inicio)

            def entre(a: str, b: str) -> float | None:
                return _ms(marcas[b] - marcas[a]) if a in marcas and b in marcas else None

            tcp = entre("connect_tcp.started", "connect_tcp.complete")
            tls = entre("start_tls.started", "start_tls.complete")
            span.set_attribute("latencia.conexion_ms", round((tcp or 0) + (tls or 0), 1))
            for clave, valor in {
                "latencia.tcp_ms": tcp,
                "latencia.envio_ms": entre("send_request_headers.started", "send_request_body.complete"),
                "latencia.espera_ms": entre("send_request_body.complete", "receive_response_headers.complete"),
                "latencia.descarga_ms": entre("receive_response_headers.complete", "receive_response_body.complete"),
            }.items():
                if valor is not None:
                    span.set_attribute(clave, valor)
            _anotar_latencia(span, total, respuesta.headers, respuesta.status_code)
            return respuesta

    httpx2.AsyncClient.send = send


def _instrumentar_urllib3() -> None:
    """Span por cada llamada REST del SDK de Pinecone (usa urllib3)."""
    from urllib3.connectionpool import HTTPConnectionPool

    original = HTTPConnectionPool.urlopen

    @functools.wraps(original)
    def urlopen(self: Any, method: str, url: str, *args: Any, **kwargs: Any) -> Any:
        dentro_de_traza = trace.get_current_span().get_span_context().is_valid
        if not dentro_de_traza or not self.host.endswith(_HOSTS_PINECONE + (".invalid",)):
            return original(self, method, url, *args, **kwargs)
        ruta = url.split("?")[0]
        with _span(f"HTTP {method} {ruta}", OpenInferenceSpanKindValues.CHAIN,
                   {"http.request.method": method, "server.address": self.host, "url.path": ruta}) as span:
            inicio = time.perf_counter()
            respuesta = original(self, method, url, *args, **kwargs)
            _anotar_latencia(span, _ms(time.perf_counter() - inicio), respuesta.headers, respuesta.status)
            return respuesta

    HTTPConnectionPool.urlopen = urlopen


# ----------------------------------------------------------------------------- Pinecone


def _instrumentar_pinecone() -> None:
    from langchain_pinecone import PineconeEmbeddings
    from pinecone.db_data import Index

    query = Index.query
    embed = PineconeEmbeddings.embed_query

    @functools.wraps(query)
    def query_trazada(self: Any, *args: Any, **kwargs: Any) -> Any:
        atributos = {"db.system.name": "pinecone", "db.operation.name": "query",
                     "db.namespace": str(kwargs.get("namespace") or ""), "db.query.top_k": int(kwargs.get("top_k") or 0)}
        if kwargs.get("filter"):
            atributos["db.query.filter"] = json.dumps(kwargs["filter"], ensure_ascii=False)
        with _span("pinecone.query", OpenInferenceSpanKindValues.RETRIEVER, atributos) as span:
            resultado = query(self, *args, **kwargs)
            for i, m in enumerate(resultado.matches):
                prefijo = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.{i}.document"
                span.set_attribute(f"{prefijo}.id", m.id)
                span.set_attribute(f"{prefijo}.score", float(m.score))
                span.set_attribute(f"{prefijo}.content", str((m.metadata or {}).get("text", "")))
            return resultado

    @functools.wraps(embed)
    def embed_trazado(self: Any, text: str) -> list[float]:
        with _span("pinecone.embed", OpenInferenceSpanKindValues.EMBEDDING, {
            SpanAttributes.EMBEDDING_MODEL_NAME: self.model,
            SpanAttributes.INPUT_VALUE: text,
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.embedding.text": text,
        }) as span:
            vector = embed(self, text)
            span.set_attribute("embedding.dimension", len(vector))
            return vector

    Index.query = query_trazada
    PineconeEmbeddings.embed_query = embed_trazado


# ----------------------------------------------------------------------------- jerarquía


@contextmanager
def _dentro_del_span_de(run_manager: Any) -> Iterator[None]:
    """Activa el span OpenInference de una ejecución de LangChain.

    LangChain crea sus spans por callbacks y no los deja como contexto activo de OpenTelemetry; sin
    esto, los spans de HTTP y de Pinecone quedarían sueltos en lugar de colgar del LLM o del retriever.
    """
    span = LangChainInstrumentor().get_span(run_manager.run_id) if run_manager else None
    if span is None:
        yield
        return
    with trace.use_span(span, end_on_exit=False, record_exception=False, set_status_on_exception=False):
        yield


def _conectar_contexto() -> None:
    from langchain_anthropic import ChatAnthropic
    from langchain_core.vectorstores.base import VectorStoreRetriever
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_openai.chat_models.base import BaseChatOpenAI

    recuperar = VectorStoreRetriever._get_relevant_documents

    def envolver(agenerate: Any) -> Any:
        @functools.wraps(agenerate)
        async def _agenerate(self: Any, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
            with _dentro_del_span_de(run_manager):
                return await agenerate(self, messages, stop, run_manager, **kwargs)

        return _agenerate

    @functools.wraps(recuperar)
    def _get_relevant_documents(self: Any, query: str, *, run_manager: Any, **kwargs: Any) -> Any:
        with _dentro_del_span_de(run_manager):
            return recuperar(self, query, run_manager=run_manager, **kwargs)

    for clase in (BaseChatOpenAI, ChatAnthropic, ChatGoogleGenerativeAI):
        clase._agenerate = envolver(clase._agenerate)
    VectorStoreRetriever._get_relevant_documents = _get_relevant_documents


# ----------------------------------------------------------------------------- API pública


def instrumentar(exportador: SpanExporter | None = None) -> TracerProvider:
    """Configura el exportador OTLP hacia Phoenix e instrumenta LLM, agentes y Pinecone. Es idempotente."""
    global _proveedor
    if _proveedor is not None:
        return _proveedor
    _proveedor = TracerProvider(resource=Resource({ResourceAttributes.PROJECT_NAME: PROYECTO}))
    exportador = exportador or OTLPSpanExporter(endpoint=f"{PHOENIX_URL}/v1/traces")
    _proveedor.add_span_processor(BatchSpanProcessor(exportador))
    # No se registra como proveedor global a propósito: el SDK de Anthropic lo detectaría y emitiría su
    # propio span LLM por llamada, duplicando los tokens que ya registra LangChain.
    LangChainInstrumentor().instrument(tracer_provider=_proveedor)
    _instrumentar_httpx2()
    _instrumentar_urllib3()
    _instrumentar_pinecone()
    _conectar_contexto()
    return _proveedor


__all__ = ["PHOENIX_URL", "PROYECTO", "instrumentar", "servidor_ms"]
