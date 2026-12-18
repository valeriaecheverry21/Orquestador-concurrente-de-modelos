"""Pruebas sin red de la pre-entrega 4: ingesta, recuperador híbrido, evaluación y setup de Pinecone.

Pinecone se sustituye por objetos falsos y los embeddings por DeterministicFakeEmbedding, así que no se
necesita ninguna API key.
"""

from __future__ import annotations

import math
import sys
import zlib
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings  # noqa: E402
from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402

import intelligence.rag.config as cfg  # noqa: E402
import intelligence.rag.index as setup_pinecone  # noqa: E402
from intelligence.rag.evaluate import cargar_golden_set, evaluar, metricas  # noqa: E402
from intelligence.rag.ingest import build_splitter, cargar_documentos, fragmentar  # noqa: E402
from intelligence.rag.retriever import RAGSystem, descargar_corpus, tokenizar  # noqa: E402

PERFIL = cfg.PERFILES["openai"]  # tokenizador tiktoken: no descarga modelos


def _corpus() -> list[Document]:
    return fragmentar(cargar_documentos(), build_splitter(PERFIL), PERFIL.modelo)


class HashEmbedding(Embeddings):
    """Embedding falso pero con sentido: bolsa de palabras con hashing (sin red ni modelos)."""

    def __init__(self, size: int = 256):
        self.size = size

    def _vector(self, texto: str) -> list[float]:
        v = [0.0] * self.size
        for tok in tokenizar(texto):
            v[zlib.crc32(tok.encode()) % self.size] += 1.0
        norma = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norma for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def _rag(corpus: list[Document], **kwargs) -> RAGSystem:
    vs = InMemoryVectorStore(HashEmbedding())
    vs.add_documents(corpus, ids=[d.id for d in corpus])
    return RAGSystem(vs, corpus, **kwargs)


class TestIngesta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = _corpus()

    def test_carga_markdown_y_json(self):
        docs = cargar_documentos()
        tipos = {d.metadata["tipo"] for d in docs}
        self.assertEqual(tipos, {"markdown", "json"})
        self.assertEqual(sum(d.metadata["tipo"] == "json" for d in docs), 6)

    def test_ids_unicos_y_deterministas(self):
        ids = [c.id for c in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, [c.id for c in _corpus()])
        self.assertIn("RB-ATL-102#0", ids)

    def test_metadata_compatible_con_pinecone(self):
        obligatorios = {"doc_id", "fuente", "tipo", "pagina", "seccion", "categoria", "etiquetas", "chunk",
                        "n_tokens", "embedding_model"}
        for c in self.chunks:
            self.assertTrue(obligatorios <= c.metadata.keys(), c.id)
            for clave, valor in c.metadata.items():
                # Pinecone solo admite str, número, bool o lista de str (nunca None).
                ok = isinstance(valor, (str, int, float, bool)) or (
                    isinstance(valor, list) and all(isinstance(v, str) for v in valor))
                self.assertTrue(ok, f"{c.id}: {clave}={valor!r}")

    def test_chunks_respetan_el_tamano(self):
        self.assertTrue(all(c.metadata["n_tokens"] <= PERFIL.chunk_size for c in self.chunks))
        # Los capítulos del manual (~1100-1200 tokens) se dividen; los runbooks caben en un chunk.
        self.assertGreater(sum(c.metadata["doc_id"].endswith(".md") for c in self.chunks), 4)

    def test_seccion_detectada(self):
        chunk = next(c for c in self.chunks if "## 1.3" in c.page_content[:20])
        self.assertEqual(chunk.metadata["seccion"], "1.3 Bus de eventos y almacenamiento")


class TestTokenizador(unittest.TestCase):
    def test_codigos_y_tildes(self):
        tokens = tokenizar("¿Qué hago con ATL-GW-429 en atlas-gateway?")
        self.assertIn("atl-gw-429", tokens)
        self.assertIn("gateway", tokens)
        self.assertIn("hago", tokens)
        self.assertNotIn("que", tokens)
        self.assertIn("scans.v2.dlq", tokenizar("muevo el evento a scans.v2.dlq"))


class TestMetricas(unittest.TestCase):
    def test_precision_y_recall(self):
        m = metricas(["a", "b", "a", "c", "d"], "a", set(), 5)
        self.assertEqual((m["recall"], m["precision"], m["mrr"], m["posicion"]), (1.0, 0.4, 1.0, 1))

    def test_documentos_relevantes_extra(self):
        m = metricas(["b", "a", "c", "x", "y"], "a", {"c"}, 5)
        self.assertEqual((m["recall"], m["precision"], m["mrr"]), (1.0, 0.4, 0.5))

    def test_fallo(self):
        m = metricas(["b", "c"], "a", set(), 5)
        self.assertEqual((m["recall"], m["precision"], m["mrr"], m["posicion"]), (0.0, 0.0, 0.0, None))


class TestRAGSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = _corpus()
        cls.rag = _rag(cls.corpus)

    def test_devuelve_top_5(self):
        for modo in ("lexico", "vectorial", "hibrido"):
            self.assertEqual(len(self.rag.buscar("despliegue canario", modo=modo)), 5)

    def test_codigo_tecnico_en_primer_lugar(self):
        consulta = "¿Qué hago si salta la alerta ATL-GW-429?"
        self.assertEqual(self.rag.buscar(consulta, modo="lexico")[0].metadata["doc_id"], "RB-ATL-102")
        self.assertEqual(self.rag.buscar(consulta)[0].metadata["doc_id"], "RB-ATL-102")

    def test_fusion_rrf_combina_ambas_listas(self):
        consulta = "rotación de certificados TLS internos"
        lexico = {d.id for d in self.rag.buscar(consulta, modo="lexico", k=10)}
        vectorial = {d.id for d in self.rag.buscar(consulta, modo="vectorial", k=10)}
        hibrido = {d.id for d in self.rag.ensemble.invoke(consulta)}
        self.assertEqual(hibrido, lexico | vectorial)

    def test_filtro_por_categoria(self):
        docs = self.rag.buscar("secretos en vault", categoria="seguridad")
        self.assertTrue(docs)
        self.assertTrue(all(d.metadata["categoria"] == "seguridad" for d in docs))

    def test_corpus_vacio(self):
        with self.assertRaises(ValueError):
            RAGSystem(InMemoryVectorStore(DeterministicFakeEmbedding(size=8)), [])

    def test_evaluacion_completa(self):
        r = evaluar(self.rag, cargar_golden_set())
        self.assertEqual(set(r["modos"]), {"lexico", "vectorial", "hibrido"})
        for x in r["modos"].values():
            self.assertTrue(0 <= x["precision"] <= 1 and 0 <= x["recall"] <= 1)
        self.assertGreaterEqual(r["modos"]["lexico"]["recall"], 0.75)


class IndexFalso:
    """Imita los métodos de pinecone.Index que usa descargar_corpus()."""

    def __init__(self, docs: list[Document]):
        self.datos = {d.id: {**d.metadata, "text": d.page_content} for d in docs}

    def list(self, namespace):
        ids = list(self.datos)
        yield ids[:3]
        yield ids[3:]

    def fetch(self, ids, namespace):
        return SimpleNamespace(vectors={i: SimpleNamespace(metadata=self.datos[i]) for i in ids})


class TestPineconeFalso(unittest.TestCase):
    def test_descargar_corpus_reconstruye_el_texto(self):
        corpus = _corpus()
        descargado = descargar_corpus(IndexFalso(corpus), "ns", lote=4)
        self.assertEqual(len(descargado), len(corpus))
        original = {d.id: d.page_content for d in corpus}
        for d in descargado:
            self.assertEqual(d.page_content, original[d.id])
            self.assertNotIn("text", d.metadata)

    def test_setup_detecta_mismatch_de_dimensiones(self):
        pc = SimpleNamespace(
            has_index=lambda n: True,
            describe_index=lambda n: SimpleNamespace(dimension=768, metric="cosine", host="h",
                                                     status={"ready": True}),
        )
        with unittest.mock.patch.object(cfg, "perfil_embeddings", return_value=PERFIL):
            with self.assertRaises(setup_pinecone.DimensionIncorrectaError):
                setup_pinecone.asegurar_indice(pc)

    def test_setup_crea_indice_serverless(self):
        creados = []
        pc = SimpleNamespace(
            has_index=lambda n: bool(creados),
            create_index=lambda **kw: creados.append(kw),
            describe_index=lambda n: SimpleNamespace(dimension=1536, metric="cosine", host="h",
                                                     status={"ready": True}),
        )
        with unittest.mock.patch.object(cfg, "perfil_embeddings", return_value=PERFIL):
            info = setup_pinecone.asegurar_indice(pc)
        self.assertTrue(info["creado"])
        self.assertEqual(creados[0]["dimension"], 1536)
        self.assertEqual(creados[0]["metric"], "cosine")
        self.assertEqual(type(creados[0]["spec"]).__name__, "ServerlessSpec")



if __name__ == "__main__":
    unittest.main()
