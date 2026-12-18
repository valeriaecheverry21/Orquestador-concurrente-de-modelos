"""Recuperador híbrido: BM25 (léxico) + Pinecone (vectorial) combinados con un EnsembleRetriever.

Uso:
    python rag_system.py "¿Qué hago si salta ATL-KAFKA-LAG?"
    python rag_system.py "rotación de contraseñas" --modo vectorial --categoria seguridad
    python rag_system.py "..." --local      # sin Pinecone: vectores en memoria con el modelo local

Por qué híbrido: la búsqueda vectorial entiende paráfrasis ("¿cuánto tarda en vencer un token?"), pero
falla con códigos y nombres propios que el modelo de embeddings no conoce (`ATL-GW-429`, `scans.v2.dlq`,
`atlasctl`). BM25 es justo lo contrario. El EnsembleRetriever fusiona ambas listas con Reciprocal Rank
Fusion (RRF): cada documento suma peso / (60 + posición) por cada lista en la que aparece.

El corpus de BM25 se descarga del propio índice de Pinecone (el texto está en la metadata), así que
Pinecone es la única fuente de verdad y ambos recuperadores ven exactamente los mismos chunks.
"""

from __future__ import annotations

import argparse
import logging
import re
import unicodedata
import warnings
from itertools import islice
from typing import Literal

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore

with warnings.catch_warnings():  # langchain-community avisa que está en mantenimiento; BM25Retriever sigue ahí
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

import intelligence.rag.config as cfg

logger = logging.getLogger("rag_system")

Modo = Literal["hibrido", "vectorial", "lexico"]
MODOS: tuple[Modo, ...] = ("lexico", "vectorial", "hibrido")

# Palabras vacías del español (y algunas del dominio que aparecen en casi todos los chunks).
STOPWORDS = frozenset("""
a al algo algun alguna algunas alguno algunos ante antes aun bajo cada como con contra cual cuales cuando
cuanto cuantos de del desde donde dos e el ella ellas ellos en entre era es esa ese eso esta estan este esto
fue ha hace hacer hay la las le les lo los mas me mientras muy ni no nos o otra otro para pero por porque
puede que se si sin sobre solo son su sus tambien te tiene tienen todo todos tras un una uno unos y ya
debe deben atlas
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")


def tokenizar(texto: str) -> list[str]:
    """Tokenizador para BM25: minúsculas, sin tildes, sin palabras vacías.

    Conserva los identificadores técnicos completos (`atl-gw-429`, `scans.v2`) y además añade sus partes,
    para que "gateway" encuentre `atlas-gateway` y el código exacto puntúe más alto que una parte suelta.
    """
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    tokens: list[str] = []
    for tok in _TOKEN.findall(texto):
        if tok not in STOPWORDS:
            tokens.append(tok)
        partes = re.split(r"[._/-]", tok)
        if len(partes) > 1:
            tokens.extend(p for p in partes if p and p not in STOPWORDS)
    return tokens


# ----------------------------------------------------------------------------- corpus desde Pinecone

def descargar_corpus(index, namespace: str, lote: int = 100) -> list[Document]:
    """Lee todos los chunks del namespace (ids con `list` + metadata con `fetch`)."""
    ids = sorted(vid for pagina in index.list(namespace=namespace) for vid in pagina)
    documentos: list[Document] = []
    it = iter(ids)
    while bloque := list(islice(it, lote)):
        respuesta = index.fetch(ids=bloque, namespace=namespace)
        for vid in bloque:
            vector = respuesta.vectors.get(vid)
            if vector is None:
                continue
            metadata = dict(vector.metadata or {})
            texto = metadata.pop("text", "")
            documentos.append(Document(id=vid, page_content=texto, metadata=metadata))
    return documentos


async def adescargar_corpus(index, namespace: str, lote: int = 100) -> list[Document]:
    """Versión async de `descargar_corpus` con el índice de `PineconeAsyncio` (no bloquea el event loop)."""
    ids = sorted([vid async for pagina in index.list(namespace=namespace) for vid in pagina])
    documentos: list[Document] = []
    it = iter(ids)
    while bloque := list(islice(it, lote)):
        respuesta = await index.fetch(ids=bloque, namespace=namespace)
        for vid in bloque:
            vector = respuesta.vectors.get(vid)
            if vector is None:
                continue
            metadata = dict(vector.metadata or {})
            texto = metadata.pop("text", "")
            documentos.append(Document(id=vid, page_content=texto, metadata=metadata))
    return documentos


def _validar_dimension(nombre: str, dimension: int, perfil: cfg.PerfilEmbeddings) -> None:
    if dimension != perfil.dimension:
        raise RuntimeError(f"El índice '{nombre}' tiene dimensión {dimension} y el modelo '{perfil.modelo}' "
                           f"genera {perfil.dimension}: revisa EMBEDDING_PROVIDER / INDEX_NAME")


def _validar_corpus(corpus: list[Document], nombre: str, ns: str, perfil: cfg.PerfilEmbeddings) -> None:
    modelos = {d.metadata.get("embedding_model") for d in corpus}
    if corpus and modelos != {perfil.modelo}:
        raise RuntimeError(f"El namespace '{ns}' se indexó con {sorted(map(str, modelos))} pero se consulta con "
                           f"'{perfil.modelo}'. Ejecuta: python -m intelligence.rag.ingest --rebuild")
    logger.info("Corpus BM25: %d chunks descargados de '%s' (namespace '%s')", len(corpus), nombre, ns)


# ----------------------------------------------------------------------------- sistema

class RAGSystem:
    """Encapsula un EnsembleRetriever (BM25 + vectorial) y devuelve los top-k chunks de una consulta."""

    def __init__(
        self,
        vectorstore: VectorStore,
        corpus: list[Document],
        *,
        k: int = cfg.TOP_K,
        pesos: tuple[float, float] = (0.5, 0.5),  # (léxico, vectorial)
        candidatos: int = 10,
    ):
        if not corpus:
            raise ValueError("El corpus está vacío: ejecuta primero python -m intelligence.rag.ingest")
        self.vectorstore = vectorstore
        self.corpus = corpus
        self.k = k
        self.pesos = pesos
        # Cada recuperador aporta más candidatos que k: la fusión decide cuáles quedan en el top-k.
        self.candidatos = max(candidatos, k)
        self._retrievers: dict[str | None, dict[str, BaseRetriever]] = {}
        self.ensemble = self._retrievers_para(None)["hibrido"]

    # --- construcción ---------------------------------------------------------------------------------

    @classmethod
    def desde_pinecone(cls, **kwargs) -> "RAGSystem":
        """Conexión síncrona (CLI y evaluación). La API usa `adesde_pinecone`."""
        from langchain_pinecone import PineconeVectorStore
        from intelligence.rag.index import cliente

        perfil = cfg.perfil_embeddings()
        pc = cliente()
        nombre = cfg.index_name()
        if not pc.has_index(nombre):
            raise RuntimeError(f"El índice '{nombre}' no existe. Ejecuta: python -m intelligence.rag.ingest")
        _validar_dimension(nombre, pc.describe_index(nombre).dimension, perfil)

        index = pc.Index(nombre)
        ns = cfg.namespace()
        corpus = descargar_corpus(index, ns)
        _validar_corpus(corpus, nombre, ns, perfil)
        vectorstore = PineconeVectorStore(index=index, embedding=cfg.get_embeddings(), namespace=ns, text_key="text")
        return cls(vectorstore, corpus, **kwargs)

    @classmethod
    async def adesde_pinecone(cls, **kwargs) -> "RAGSystem":
        """Conexión 100 % async con `PineconeAsyncio`: la usan la API y los workers.

        El vectorstore queda con el índice async, así que las consultas van por `abuscar` (embeddings con
        `aembed_query` y búsqueda con `asimilarity_search`). Cerrar con `aclose()` al apagar.
        """
        from langchain_pinecone import PineconeVectorStore
        from pinecone import PineconeAsyncio

        perfil = cfg.perfil_embeddings()
        nombre = cfg.index_name()
        async with PineconeAsyncio(api_key=cfg.pinecone_api_key()) as pc:
            if not await pc.has_index(nombre):
                raise RuntimeError(f"El índice '{nombre}' no existe. Ejecuta: python -m intelligence.rag.ingest")
            descripcion = await pc.describe_index(nombre)
            _validar_dimension(nombre, descripcion.dimension, perfil)
            index = pc.IndexAsyncio(host=descripcion.host)  # sesión propia: sigue abierta al cerrar `pc`

        ns = cfg.namespace()
        try:
            corpus = await adescargar_corpus(index, ns)
            _validar_corpus(corpus, nombre, ns, perfil)
        except BaseException:
            await index.close()
            raise
        vectorstore = PineconeVectorStore(index=index, embedding=cfg.get_embeddings(), namespace=ns, text_key="text")
        # Abrir el contexto UNA vez: si no, PineconeVectorStore cierra la sesión del índice al terminar cada
        # consulta y las búsquedas concurrentes fallan con "Session is closed".
        await vectorstore.__aenter__()
        return cls(vectorstore, corpus, **kwargs)

    async def aclose(self) -> None:
        """Cierra la sesión HTTP del índice async (solo aplica a `adesde_pinecone`)."""
        cerrar = getattr(self.vectorstore, "aclose", None)
        if cerrar is not None and getattr(self.vectorstore, "_async_index_provided", False):
            await cerrar()

    @classmethod
    def desde_local(cls, proveedor: str = "local", **kwargs) -> "RAGSystem":
        """Mismo pipeline de chunking, pero con los vectores en memoria (sirve para probar sin Pinecone)."""
        from intelligence.rag.ingest import build_splitter, cargar_documentos, fragmentar

        perfil = cfg.perfil_embeddings(proveedor)
        corpus = fragmentar(cargar_documentos(), build_splitter(perfil), perfil.modelo)
        vectorstore = InMemoryVectorStore(cfg.get_embeddings(proveedor))
        vectorstore.add_documents(corpus, ids=[d.id for d in corpus])
        return cls(vectorstore, corpus, **kwargs)

    # --- recuperadores ------------------------------------------------------------------------------

    def _filtro_vectorial(self, categoria: str):
        if isinstance(self.vectorstore, InMemoryVectorStore):
            return lambda doc: doc.metadata.get("categoria") == categoria
        return {"categoria": {"$eq": categoria}}  # sintaxis de filtros de metadata de Pinecone

    def _retrievers_para(self, categoria: str | None) -> dict[str, BaseRetriever]:
        if categoria not in self._retrievers:
            corpus = [d for d in self.corpus if categoria is None or d.metadata.get("categoria") == categoria]
            if not corpus:
                raise ValueError(f"No hay chunks con categoria={categoria!r}")
            lexico = BM25Retriever.from_documents(corpus, k=self.candidatos, preprocess_func=tokenizar)
            search_kwargs = {"k": self.candidatos}
            if categoria is not None:
                search_kwargs["filter"] = self._filtro_vectorial(categoria)
            vectorial = self.vectorstore.as_retriever(search_kwargs=search_kwargs)
            hibrido = EnsembleRetriever(retrievers=[lexico, vectorial], weights=list(self.pesos), id_key=None)
            self._retrievers[categoria] = {"lexico": lexico, "vectorial": vectorial, "hibrido": hibrido}
        return self._retrievers[categoria]

    # --- consulta -----------------------------------------------------------------------------------

    def buscar(self, consulta: str, *, k: int | None = None, modo: Modo = "hibrido",
               categoria: str | None = None) -> list[Document]:
        """Devuelve los top-k chunks (5 por defecto). `modo` permite comparar contra cada recuperador solo."""
        if modo not in MODOS:
            raise ValueError(f"modo inválido: {modo!r}")
        documentos = self._retrievers_para(categoria)[modo].invoke(consulta)
        return documentos[: k or self.k]

    async def abuscar(self, consulta: str, *, k: int | None = None, modo: Modo = "hibrido",
                      categoria: str | None = None) -> list[Document]:
        documentos = await self._retrievers_para(categoria)[modo].ainvoke(consulta)
        return documentos[: k or self.k]

    def __call__(self, consulta: str) -> list[Document]:
        return self.buscar(consulta)


def main() -> None:
    from intelligence.rag.ingest import configurar_logs

    parser = argparse.ArgumentParser(description="Consulta el recuperador híbrido")
    parser.add_argument("consulta")
    parser.add_argument("--modo", choices=MODOS, default="hibrido")
    parser.add_argument("--categoria", help="filtra por metadata (arquitectura, seguridad, operaciones...)")
    parser.add_argument("-k", type=int, default=cfg.TOP_K)
    parser.add_argument("--local", action="store_true", help="vectores en memoria, sin Pinecone")
    args = parser.parse_args()
    configurar_logs()

    rag = RAGSystem.desde_local() if args.local else RAGSystem.desde_pinecone()
    for i, doc in enumerate(rag.buscar(args.consulta, k=args.k, modo=args.modo, categoria=args.categoria), 1):
        m = doc.metadata
        extracto = " ".join(doc.page_content.split())[:160]
        print(f"{i}. [{m.get('doc_id')}] {m.get('seccion', '')}  ({m.get('categoria')}, pág. {int(m.get('pagina', 1))})")
        print(f"   {extracto}…")


if __name__ == "__main__":
    main()
