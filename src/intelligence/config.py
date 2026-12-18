"""Configuración de la API y los workers, validada con pydantic-settings.

Se lee del entorno y del `.env` una sola vez. Un valor fuera de rango (p. ej. `APP_WORKERS=0`) corta el
arranque con un `ValidationError` que nombra la variable, en vez de fallar más tarde en medio de un job.
Las variables de la aplicación usan el prefijo `APP_`; `REDIS_URL` y `LLM_PROVIDER` conservan su nombre
porque las comparten otros módulos.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Proveedor = Literal["anthropic", "openai", "gemini"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="APP_", extra="ignore", frozen=True)

    # 127.0.0.1 y no localhost: en Windows, localhost prueba primero IPv6 y suma ~2 s por conexión.
    redis_url: str = Field("redis://127.0.0.1:6379", validation_alias=AliasChoices("REDIS_URL", "APP_REDIS_URL"),
                           description="Redis 8+ (módulos JSON y Search para los checkpoints de LangGraph)")
    # Proveedor del LLM. Si no se indica APP_LLM_PROVIDER se usa LLM_PROVIDER.
    llm_provider: Proveedor | None = Field(None, validation_alias=AliasChoices("APP_LLM_PROVIDER", "LLM_PROVIDER"))
    # Tope de llamadas al LLM por minuto, compartido por todos los workers del proceso (0 = sin tope).
    # Sirve para respetar la cuota del proveedor (p. ej. el plan gratis de Gemini: 15 por minuto).
    llm_rpm: float = Field(0, ge=0)
    # Workers que consumen la cola en paralelo.
    workers: int = Field(5, ge=1, le=64)
    # Si es false, la API solo encola: los workers corren aparte con `python -m intelligence.worker`.
    workers_en_api: bool = True
    # Tiempo máximo de una ejecución del grafo; al vencerse el job pasa a FAILED.
    job_timeout_s: float = Field(300, gt=0)
    # Presupuesto de tokens por tarea: al superarlo, el grafo se pausa y pide aprobación humana.
    presupuesto_tokens: int = Field(60_000, gt=0)
    # Días que se guardan los jobs y los checkpoints en Redis.
    ttl_dias: int = Field(7, ge=1)
    # Trazas hacia Arize Phoenix (ver observability/instrumentation.py para PHOENIX_URL y PHOENIX_PROYECTO).
    observabilidad: bool = True
    # El investigador usa Pinecone si hay PINECONE_API_KEY y esto es true.
    usar_pinecone: bool = True
    # URL de Phoenix para abrir desde el navegador. En Docker difiere de PHOENIX_URL (http://phoenix:6006,
    # que solo resuelve dentro de la red de compose).
    phoenix_url_publica: str | None = Field(
        None, validation_alias=AliasChoices("PHOENIX_URL_PUBLICA", "APP_PHOENIX_URL_PUBLICA"))

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _proveedor(cls, valor: object) -> object:
        # LLM_PROVIDER=all (comparar proveedores en el cliente del M1) no elige uno: build_model decide.
        if isinstance(valor, str) and valor.strip().lower() in ("", "all", "auto"):
            return None
        return valor


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
