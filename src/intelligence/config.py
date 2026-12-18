"""Configuración de la API (Pre-entrega 7), leída del `.env` una sola vez."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _bool(nombre: str, defecto: bool) -> bool:
    valor = os.getenv(nombre)
    return defecto if valor is None else valor.strip().lower() in ("1", "true", "si", "sí", "yes")


@dataclass(frozen=True)
class Settings:
    # 127.0.0.1 y no localhost: en Windows, localhost prueba primero IPv6 y suma ~2 s por conexión.
    redis_url: str = os.getenv("REDIS_URL", "redis://127.0.0.1:6379")
    # Proveedor del LLM para la API; si no se indica, el LLM_PROVIDER de las pre-entregas anteriores.
    llm_provider: str | None = os.getenv("APP_LLM_PROVIDER") or os.getenv("LLM_PROVIDER")
    # Tope de llamadas al LLM por minuto, compartido por todos los workers del proceso (0 = sin tope).
    # Sirve para respetar la cuota del proveedor (p. ej. el plan gratis de Gemini: 15 por minuto).
    llm_rpm: float = float(os.getenv("APP_LLM_RPM", "0"))
    # Workers que consumen la cola en paralelo (5 = las 5 peticiones concurrentes de la prueba de carga).
    workers: int = int(os.getenv("APP_WORKERS", "5"))
    # Si es false, la API solo encola: los workers corren aparte con `python -m intelligence.worker`.
    workers_en_api: bool = _bool("APP_WORKERS_EN_API", True)
    # Tiempo máximo de una ejecución del grafo; al vencerse el job pasa a FAILED.
    job_timeout_s: float = float(os.getenv("APP_JOB_TIMEOUT_S", "300"))
    # Presupuesto de tokens por tarea: al superarlo, el grafo se pausa y pide aprobación humana.
    presupuesto_tokens: int = int(os.getenv("APP_PRESUPUESTO_TOKENS", "60000"))
    # Días que se guardan los jobs y los checkpoints en Redis.
    ttl_dias: int = int(os.getenv("APP_TTL_DIAS", "7"))
    # Trazas hacia Arize Phoenix (ver observabilidad.py para PHOENIX_URL y PHOENIX_PROYECTO).
    observabilidad: bool = _bool("APP_OBSERVABILIDAD", True)
    # El investigador usa Pinecone si hay PINECONE_API_KEY y esto es true.
    usar_pinecone: bool = _bool("APP_USAR_PINECONE", True)


settings = Settings()
