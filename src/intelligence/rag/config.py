"""Configuración compartida de la pre-entrega 4 (Pinecone): variables de entorno, embeddings y chunking.

Todo lo que tiene que ser IGUAL al indexar y al consultar (modelo de embeddings, dimensión, namespace,
tamaño de chunk) sale de aquí, para que la ingesta, el recuperador y la evaluación no se desalineen.

Proveedores de embeddings (`EMBEDDING_PROVIDER`):

| Proveedor  | Modelo                               | Dimensión | Necesita            |
|------------|--------------------------------------|-----------|---------------------|
| `openai`   | text-embedding-3-small               | 1536      | OPENAI_API_KEY      |
| `pinecone` | multilingual-e5-large (Pinecone Inference) | 1024 | solo PINECONE_API_KEY |
| `local`    | intfloat/multilingual-e5-small (HF)  | 384       | nada (se descarga)  |

Con `auto` (por defecto) se usa `openai` si hay OPENAI_API_KEY y, si no, `pinecone`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings

load_dotenv()


@dataclass(frozen=True)
class PerfilEmbeddings:
    proveedor: str
    modelo: str
    dimension: int
    # Chunking medido en tokens del tokenizador del propio modelo (o uno equivalente).
    chunk_size: int
    chunk_overlap: int
    tokenizador: str  # "tiktoken:<encoding>" o "hf:<modelo>"


PERFILES: dict[str, PerfilEmbeddings] = {
    # 600 tokens: en el rango recomendado (500-800) y muy lejos del límite de 8191 del modelo.
    "openai": PerfilEmbeddings("openai", "text-embedding-3-small", 1536, 600, 80, "tiktoken:cl100k_base"),
    # Los modelos E5 admiten 512 tokens: 480 deja margen para el prefijo "passage: " y nada se trunca.
    # multilingual-e5-large usa el mismo tokenizador (XLM-RoBERTa) que multilingual-e5-small.
    "pinecone": PerfilEmbeddings("pinecone", "multilingual-e5-large", 1024, 480, 60,
                                 "hf:intfloat/multilingual-e5-small"),
    "local": PerfilEmbeddings("local", "intfloat/multilingual-e5-small", 384, 480, 60,
                              "hf:intfloat/multilingual-e5-small"),
}

TOP_K = 5


def _env(nombre: str, defecto: str | None = None) -> str | None:
    valor = os.getenv(nombre, "").strip()
    return valor or defecto


def pinecone_api_key() -> str:
    clave = _env("PINECONE_API_KEY")
    if not clave:
        raise RuntimeError("Falta PINECONE_API_KEY en el .env (https://app.pinecone.io → API Keys)")
    return clave


def _requerida(nombre: str, para_que: str) -> str:
    valor = _env(nombre)
    if not valor:
        raise RuntimeError(f"Falta {nombre} en el .env ({para_que}). Ver .env.example.")
    return valor


# Sin valores por defecto en el código: el índice y el namespace salen siempre del entorno.
def index_name() -> str:
    return _requerida("INDEX_NAME", "nombre del índice de Pinecone")


def namespace() -> str:
    return _requerida("PINECONE_NAMESPACE", "namespace del índice donde están los chunks")


def cloud() -> str:
    return _env("PINECONE_CLOUD", "aws")


def region() -> str:
    return _env("PINECONE_REGION", "us-east-1")


def perfil_embeddings(proveedor: str | None = None) -> PerfilEmbeddings:
    proveedor = (proveedor or _env("EMBEDDING_PROVIDER", "auto")).lower()
    if proveedor == "auto":
        proveedor = "openai" if _env("OPENAI_API_KEY") else "pinecone"
    if proveedor not in PERFILES:
        raise ValueError(f"EMBEDDING_PROVIDER inválido: {proveedor!r}. Usa uno de {sorted(PERFILES)} o 'auto'")
    return PERFILES[proveedor]


@lru_cache(maxsize=None)
def get_embeddings(proveedor: str | None = None) -> Embeddings:
    """Modelo de embeddings único para indexar y para consultar (se crea una sola vez por proveedor)."""
    perfil = perfil_embeddings(proveedor)
    if perfil.proveedor == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=perfil.modelo, dimensions=perfil.dimension)
    if perfil.proveedor == "pinecone":
        from langchain_pinecone import PineconeEmbeddings

        return PineconeEmbeddings(model=perfil.modelo, pinecone_api_key=pinecone_api_key())
    from intelligence.rag.local import get_embeddings as embeddings_locales  # mismo modelo que la pre-entrega 3

    return embeddings_locales()


def contador_tokens(perfil: PerfilEmbeddings) -> Callable[[str], int]:
    """Función que cuenta tokens como lo hace el modelo de embeddings (para dimensionar los chunks)."""
    tipo, nombre = perfil.tokenizador.split(":", 1)
    if tipo == "tiktoken":
        import tiktoken

        encoding = tiktoken.get_encoding(nombre)
        return lambda texto: len(encoding.encode(texto, disallowed_special=()))
    # Tokenizador de Hugging Face con la librería `tokenizers` (el mismo motor que AutoTokenizer, sin
    # instalar transformers): baja solo el tokenizer.json del modelo.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(nombre)
    if tokenizer.truncation is not None:  # el tokenizer.json de e5 trae truncado a 512: acá hay que contar todo
        if hasattr(tokenizer, "no_truncation"):
            tokenizer.no_truncation()
        else:  # tokenizers >= 1.0
            tokenizer.truncation = None
    # strip(): transformers no cuenta el "▁" suelto que deja un salto de línea al final
    return lambda texto: len(tokenizer.encode(texto.strip(), add_special_tokens=False).ids)
