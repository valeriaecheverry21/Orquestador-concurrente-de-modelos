"""Inicializa la infraestructura: comprueba si el índice de Pinecone existe y, si no, lo crea (Serverless).

Uso:
    python -m intelligence.rag.index              # crea el índice si falta y valida dimensión y métrica
    python -m intelligence.rag.index --recreate   # BORRA el índice y lo vuelve a crear (p. ej. tras cambiar de modelo)

La dimensión del índice se toma del modelo de embeddings configurado (1536 para text-embedding-3-small).
Si el índice ya existe con otra dimensión, el script se detiene con un error claro en lugar de dejar que
falle la primera inserción (el típico "mismatch de dimensiones").
"""

from __future__ import annotations

import argparse
import logging
import time

from pinecone import Pinecone, ServerlessSpec

import intelligence.rag.config as cfg

logger = logging.getLogger("setup_pinecone")

METRICA = "cosine"


class DimensionIncorrectaError(RuntimeError):
    pass


def cliente() -> Pinecone:
    return Pinecone(api_key=cfg.pinecone_api_key())


def _esperar_listo(pc: Pinecone, nombre: str, timeout: float = 120) -> None:
    limite = time.monotonic() + timeout
    while not pc.describe_index(nombre).status["ready"]:
        if time.monotonic() > limite:
            raise TimeoutError(f"El índice '{nombre}' no estuvo listo en {timeout:.0f} s")
        time.sleep(2)


def asegurar_indice(pc: Pinecone | None = None, *, recrear: bool = False) -> dict:
    """Garantiza que el índice exista, esté listo y tenga la dimensión del modelo de embeddings."""
    pc = pc or cliente()
    nombre = cfg.index_name()
    perfil = cfg.perfil_embeddings()

    if recrear and pc.has_index(nombre):
        logger.warning("Borrando el índice '%s' (--recreate)", nombre)
        pc.delete_index(nombre)

    if pc.has_index(nombre):
        logger.info("El índice '%s' ya existe", nombre)
        creado = False
    else:
        logger.info("Creando índice serverless '%s' (dim=%d, métrica=%s, %s/%s)",
                    nombre, perfil.dimension, METRICA, cfg.cloud(), cfg.region())
        pc.create_index(
            name=nombre,
            dimension=perfil.dimension,
            metric=METRICA,
            spec=ServerlessSpec(cloud=cfg.cloud(), region=cfg.region()),
            tags={"proyecto": "manual-atlas", "embeddings": perfil.modelo.replace("/", "_")},
        )
        creado = True
    _esperar_listo(pc, nombre)

    descripcion = pc.describe_index(nombre)
    if descripcion.dimension != perfil.dimension:
        raise DimensionIncorrectaError(
            f"El índice '{nombre}' tiene dimensión {descripcion.dimension}, pero el modelo '{perfil.modelo}' "
            f"genera vectores de {perfil.dimension}. Usa otro INDEX_NAME o ejecuta: python -m intelligence.rag.index --recreate"
        )
    if descripcion.metric != METRICA:
        logger.warning("El índice usa la métrica '%s' (se esperaba '%s')", descripcion.metric, METRICA)

    return {"indice": nombre, "creado": creado, "dimension": descripcion.dimension,
            "metrica": descripcion.metric, "host": descripcion.host, "modelo": perfil.modelo}


def main() -> None:
    parser = argparse.ArgumentParser(description="Crea/valida el índice serverless de Pinecone")
    parser.add_argument("--recreate", action="store_true", help="borra y vuelve a crear el índice")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    info = asegurar_indice(recrear=args.recreate)
    estado = "creado" if info["creado"] else "ya existía"
    print(f"Índice '{info['indice']}' {estado}: dim={info['dimension']}, métrica={info['metrica']}, "
          f"modelo de embeddings={info['modelo']}\nhost: {info['host']}")


if __name__ == "__main__":
    main()
