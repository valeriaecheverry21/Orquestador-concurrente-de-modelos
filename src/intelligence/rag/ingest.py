"""Pipeline de ingesta a Pinecone: carga → chunking → embeddings → upsert con metadatos.

Uso:
    python -m intelligence.rag.ingest             # crea el índice si falta y sube/actualiza ./data
    python -m intelligence.rag.ingest --rebuild   # vacía el namespace antes de subir
    python -m intelligence.rag.ingest --dry-run   # solo muestra los chunks y sus metadatos (no llama a ninguna API)
    python -m intelligence.rag.ingest --si-falta  # no hace nada si el namespace ya tiene exactamente esos chunks
                                                  # (lo usan run.sh y docker compose en cada arranque)

Formatos admitidos en ./data:
- `.md`   → un documento por archivo (categoría y etiquetas según CATALOGO_MARKDOWN).
- `.json` → una colección con una lista `runbooks` (o `documentos`): un documento por elemento.
- `.pdf`  → un documento por página (la página queda en los metadatos).

Esquema de cada vector (todo en la metadata, así la búsqueda no necesita otra base de datos):
    id:  "<doc_id>#<n>"                  determinista: reingestar sobrescribe en lugar de duplicar
    text            el texto original del chunk (lo que LangChain devuelve como page_content)
    doc_id          identificador del documento fuente (el que usa el golden set)
    fuente, tipo    archivo de origen y formato (markdown | json | pdf)
    pagina, seccion página (1 en md/json) y título de la sección donde empieza el chunk
    categoria       arquitectura | despliegue | incidentes | seguridad | operaciones
    etiquetas       lista de strings (Pinecone permite filtrar con $in)
    chunk, n_tokens posición del chunk dentro del documento y su tamaño
    embedding_model modelo con el que se generó el vector (se verifica al consultar)
"""

from __future__ import annotations

import argparse
import os
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

import intelligence.rag.config as cfg

logger = logging.getLogger("ingesta_pinecone")

from intelligence.paths import DATA_DIR  # noqa: E402
EXTENSIONES = (".md", ".json", ".pdf")

# Metadatos de los capítulos del manual (los .md no traen front-matter).
CATALOGO_MARKDOWN: dict[str, dict] = {
    "01_arquitectura_atlas.md": {
        "categoria": "arquitectura",
        "etiquetas": ["microservicios", "kafka", "postgresql", "redis", "kubernetes", "slo", "observabilidad"],
    },
    "02_despliegue_y_ci.md": {
        "categoria": "despliegue",
        "etiquetas": ["ci", "github-actions", "canary", "rollback", "hotfix", "pull-request"],
    },
    "03_gestion_de_incidentes.md": {
        "categoria": "incidentes",
        "etiquetas": ["severidad", "on-call", "postmortem", "incident-commander"],
    },
    "04_seguridad_y_credenciales.md": {
        "categoria": "seguridad",
        "etiquetas": ["vault", "secretos", "mfa", "oauth", "mtls", "datos-personales"],
    },
}

_TITULO_MD = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
_ID_INVALIDO = re.compile(r"[^A-Za-z0-9._#-]")


@dataclass(frozen=True)
class ResultadoIngesta:
    documentos: int
    chunks: int
    eliminados: int = 0
    namespace: str = ""


# ----------------------------------------------------------------------------- carga

def _cargar_markdown(ruta: Path) -> list[Document]:
    meta = CATALOGO_MARKDOWN.get(ruta.name, {"categoria": "general", "etiquetas": []})
    return [Document(page_content=ruta.read_text(encoding="utf-8"), metadata={
        "doc_id": ruta.name, "fuente": ruta.name, "tipo": "markdown", "pagina": 1, **meta})]


def _cargar_json(ruta: Path) -> list[Document]:
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    elementos = datos.get("runbooks") or datos.get("documentos") if isinstance(datos, dict) else datos
    if not elementos:
        raise ValueError(f"{ruta.name}: se esperaba una lista 'runbooks' o 'documentos'")
    documentos = []
    for el in elementos:
        cabecera = [el["titulo"]]
        if el.get("codigo_alerta"):
            cabecera.append(f"Código de alerta: {el['codigo_alerta']}")
        if el.get("servicio"):
            cabecera.append(f"Servicio: {el['servicio']}")
        documentos.append(Document(
            page_content="\n".join(cabecera) + "\n\n" + el["contenido"],
            metadata={"doc_id": el["id"], "fuente": ruta.name, "tipo": "json", "pagina": 1,
                      "seccion": el["titulo"], "categoria": el.get("categoria", "general"),
                      "etiquetas": list(el.get("etiquetas", []))},
        ))
    return documentos


def _cargar_pdf(ruta: Path) -> list[Document]:
    from pypdf import PdfReader

    documentos = []
    for n, pagina in enumerate(PdfReader(ruta).pages, start=1):
        texto = (pagina.extract_text() or "").strip()
        if texto:
            documentos.append(Document(page_content=texto, metadata={
                "doc_id": ruta.name, "fuente": ruta.name, "tipo": "pdf", "pagina": n,
                "categoria": "general", "etiquetas": []}))
    return documentos


CARGADORES = {".md": _cargar_markdown, ".json": _cargar_json, ".pdf": _cargar_pdf}


def cargar_documentos(data_dir: Path = DATA_DIR) -> list[Document]:
    archivos = sorted(p for p in data_dir.iterdir() if p.suffix.lower() in EXTENSIONES)
    if not archivos:
        raise FileNotFoundError(f"No hay archivos {EXTENSIONES} en {data_dir}")
    documentos = [doc for p in archivos for doc in CARGADORES[p.suffix.lower()](p)]
    logger.info("%d archivos -> %d documentos", len(archivos), len(documentos))
    return documentos


# ----------------------------------------------------------------------------- chunking

def build_splitter(perfil: cfg.PerfilEmbeddings | None = None) -> RecursiveCharacterTextSplitter:
    """RecursiveCharacterTextSplitter con separadores de Markdown y tamaño medido en tokens del modelo."""
    perfil = perfil or cfg.perfil_embeddings()
    return RecursiveCharacterTextSplitter(
        chunk_size=perfil.chunk_size,
        chunk_overlap=perfil.chunk_overlap,
        length_function=cfg.contador_tokens(perfil),
        separators=RecursiveCharacterTextSplitter.get_separators_for_language(Language.MARKDOWN),
        keep_separator=True,
    )


def _seccion(texto: str, inicio: int) -> str:
    """Título de la sección vigente en la posición `inicio` (el último encabezado anterior)."""
    titulos = [m.group(1) for m in _TITULO_MD.finditer(texto) if m.start() <= inicio]
    return titulos[-1] if titulos else ""


def fragmentar(documentos: list[Document], splitter: RecursiveCharacterTextSplitter,
               modelo: str = "", contar=None) -> list[Document]:
    """Divide cada documento y copia sus metadatos a cada chunk, con un id estable `<doc_id>#<n>`."""
    contar = contar or splitter._length_function
    contadores: dict[str, int] = {}
    chunks: list[Document] = []
    for doc in documentos:
        cursor = 0
        for texto in splitter.split_text(doc.page_content):
            inicio = doc.page_content.find(texto[:80], cursor)
            cursor = inicio if inicio >= 0 else cursor
            doc_id = doc.metadata["doc_id"]
            n = contadores.get(doc_id, 0)
            contadores[doc_id] = n + 1
            metadata = {
                **doc.metadata,
                "seccion": doc.metadata.get("seccion") or _seccion(doc.page_content, cursor),
                "chunk": n,
                "n_tokens": contar(texto),
                "embedding_model": modelo,
            }
            chunks.append(Document(id=_ID_INVALIDO.sub("_", f"{doc_id}#{n}"), page_content=texto, metadata=metadata))
    return chunks


# ----------------------------------------------------------------------------- Pinecone

def _lotes(items: list, n: int):
    it = iter(items)
    while lote := list(islice(it, n)):
        yield lote


def ids_en_namespace(index, ns: str) -> set[str]:
    return {vid for pagina in index.list(namespace=ns) for vid in pagina}


def _esperar_conteo(index, ns: str, esperado: int, timeout: float = 90) -> None:
    """Pinecone serverless es eventualmente consistente: espera a que el namespace refleje la ingesta."""
    limite = time.monotonic() + timeout
    while True:
        stats = index.describe_index_stats()
        actual = stats.namespaces[ns].vector_count if ns in stats.namespaces else 0
        if actual == esperado:
            return
        if time.monotonic() > limite:
            logger.warning("El namespace '%s' muestra %d vectores (se esperaban %d); puede tardar unos segundos más",
                           ns, actual, esperado)
            return
        time.sleep(2)


def ingest(data_dir: Path = DATA_DIR, *, rebuild: bool = False, si_falta: bool = False) -> ResultadoIngesta:
    from langchain_pinecone import PineconeVectorStore

    from intelligence.rag.index import asegurar_indice, cliente

    perfil = cfg.perfil_embeddings()
    ns = cfg.namespace()
    pc = cliente()
    asegurar_indice(pc)  # crea el índice si falta y valida la dimensión ANTES de generar embeddings
    index = pc.Index(cfg.index_name())

    documentos = cargar_documentos(data_dir)
    chunks = fragmentar(documentos, build_splitter(perfil), perfil.modelo)
    logger.info("%d chunks (chunk_size=%d tokens, overlap=%d, modelo=%s) -> namespace '%s'",
                len(chunks), perfil.chunk_size, perfil.chunk_overlap, perfil.modelo, ns)

    existentes = ids_en_namespace(index, ns)
    if si_falta and not rebuild and existentes == {c.id for c in chunks}:
        logger.info("El namespace '%s' ya tiene los %d chunks: no se regeneran embeddings", ns, len(chunks))
        return ResultadoIngesta(len(documentos), 0, 0, ns)
    if rebuild and existentes:
        logger.info("--rebuild: vaciando el namespace '%s' (%d vectores)", ns, len(existentes))
        index.delete(delete_all=True, namespace=ns)
        existentes = set()

    vectorstore = PineconeVectorStore(index=index, embedding=cfg.get_embeddings(), namespace=ns, text_key="text")
    vectorstore.add_documents(chunks, ids=[c.id for c in chunks], namespace=ns, batch_size=64)

    # Chunks que ya no existen (un documento se acortó o se borró): se eliminan para no dejar basura.
    obsoletos = sorted(existentes - {c.id for c in chunks})
    for lote in _lotes(obsoletos, 1000):
        index.delete(ids=lote, namespace=ns)
    if obsoletos:
        logger.info("Eliminados %d chunks obsoletos", len(obsoletos))

    _esperar_conteo(index, ns, len(chunks))
    return ResultadoIngesta(len(documentos), len(chunks), len(obsoletos), ns)


# ----------------------------------------------------------------------------- CLI

def configurar_logs() -> None:
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    for ruidoso in ("httpx", "urllib3", "pinecone", "huggingface_hub", "transformers", "sentence_transformers"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)


def _mostrar_chunks(chunks: list[Document]) -> None:
    print(f"{'id':<34} {'categoria':<13} {'tokens':>6}  seccion")
    for c in chunks:
        m = c.metadata
        print(f"{c.id:<34} {m['categoria']:<13} {m['n_tokens']:>6}  {m['seccion'][:60]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sube ./data a un índice serverless de Pinecone")
    parser.add_argument("--rebuild", action="store_true", help="vacía el namespace antes de subir")
    parser.add_argument("--dry-run", action="store_true", help="solo muestra los chunks, sin llamar a APIs")
    parser.add_argument("--si-falta", action="store_true",
                        help="no hace nada si el índice ya está cargado; sin PINECONE_API_KEY termina sin error")
    args = parser.parse_args()
    configurar_logs()

    if args.si_falta and not os.getenv("PINECONE_API_KEY"):
        print("Sin PINECONE_API_KEY: no se carga la Vector DB (el investigador usa solo los datos locales).")
        return

    if args.dry_run:
        perfil = cfg.perfil_embeddings()
        chunks = fragmentar(cargar_documentos(), build_splitter(perfil), perfil.modelo)
        _mostrar_chunks(chunks)
        print(f"\n{len(chunks)} chunks · modelo {perfil.modelo} (dim {perfil.dimension}) · "
              f"índice '{cfg.index_name()}' · namespace '{cfg.namespace()}'")
        return

    r = ingest(rebuild=args.rebuild, si_falta=args.si_falta)
    print(f"{r.documentos} documentos / {r.chunks} chunks subidos a '{cfg.index_name()}' "
          f"(namespace '{r.namespace}'); {r.eliminados} obsoletos eliminados")


if __name__ == "__main__":
    main()
