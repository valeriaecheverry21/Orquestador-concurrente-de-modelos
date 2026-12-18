"""Guardas de estándares: nada síncrono adentro de `async def` y configuración validada desde el entorno."""

from __future__ import annotations

import ast
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from pydantic import ValidationError  # noqa: E402

from intelligence.config import Settings  # noqa: E402
import intelligence.rag.config as rag_cfg  # noqa: E402

PAQUETE = RAIZ / "src" / "intelligence"

# Llamadas que bloquean el event loop si se hacen dentro de una corrutina.
METODOS_BLOQUEANTES = {"invoke", "batch", "stream", "get_relevant_documents", "similarity_search", "to_thread"}
MODULOS_BLOQUEANTES = {"requests", "urllib"}


def _llamadas_bloqueantes(funcion: ast.AsyncFunctionDef) -> list[str]:
    """Llamadas bloqueantes en el cuerpo de la corrutina (sin entrar en funciones anidadas síncronas)."""
    hallazgos: list[str] = []
    # `async with x.stream(...)`, `async for c in x.stream(...)` y `await x.algo()` ya son asíncronos.
    esperadas = {id(item.context_expr) for n in ast.walk(funcion) if isinstance(n, ast.AsyncWith) for item in n.items}
    esperadas |= {id(n.iter) for n in ast.walk(funcion) if isinstance(n, ast.AsyncFor)}
    esperadas |= {id(n.value) for n in ast.walk(funcion) if isinstance(n, ast.Await)}
    pendientes: list[ast.AST] = list(funcion.body)
    while pendientes:
        nodo = pendientes.pop()
        if isinstance(nodo, (ast.FunctionDef, ast.Lambda)):
            continue  # una función síncrona anidada no corre en la corrutina por definirse ahí
        if (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Attribute)
                and (id(nodo) not in esperadas or nodo.func.attr == "to_thread")):  # to_thread siempre se espera
            base = nodo.func.value
            nombre_base = base.id if isinstance(base, ast.Name) else None
            if nodo.func.attr in METODOS_BLOQUEANTES:
                hallazgos.append(f"{funcion.name}: .{nodo.func.attr}() en la línea {nodo.lineno}")
            elif nombre_base == "time" and nodo.func.attr == "sleep":
                hallazgos.append(f"{funcion.name}: time.sleep() en la línea {nodo.lineno}")
            elif nombre_base in MODULOS_BLOQUEANTES:
                hallazgos.append(f"{funcion.name}: {nombre_base}.{nodo.func.attr}() en la línea {nodo.lineno}")
        pendientes.extend(ast.iter_child_nodes(nodo))
    return hallazgos


class TestTodoAsync(unittest.TestCase):
    def test_sin_requests_en_el_paquete(self) -> None:
        for archivo in PAQUETE.rglob("*.py"):
            arbol = ast.parse(archivo.read_text(encoding="utf-8"))
            for nodo in ast.walk(arbol):
                if isinstance(nodo, ast.Import):
                    modulos = [a.name for a in nodo.names]
                elif isinstance(nodo, ast.ImportFrom):
                    modulos = [nodo.module or ""]
                else:
                    continue
                for modulo in modulos:
                    self.assertNotEqual(modulo.split(".")[0], "requests", f"{archivo.name} importa requests")

    def test_ninguna_corrutina_bloquea_el_event_loop(self) -> None:
        hallazgos = []
        for archivo in PAQUETE.rglob("*.py"):
            arbol = ast.parse(archivo.read_text(encoding="utf-8"))
            for nodo in ast.walk(arbol):
                if isinstance(nodo, ast.AsyncFunctionDef):
                    hallazgos += [f"{archivo.relative_to(PAQUETE)} · {h}" for h in _llamadas_bloqueantes(nodo)]
        self.assertEqual(hallazgos, [], "Llamadas síncronas adentro de async def:\n" + "\n".join(hallazgos))


class TestSettings(unittest.TestCase):
    def _settings(self, **entorno: str) -> Settings:
        with mock.patch.dict(os.environ, entorno, clear=True):
            return Settings(_env_file=None)

    def test_valores_por_defecto(self) -> None:
        s = self._settings()
        self.assertEqual((s.workers, s.ttl_dias, s.llm_provider), (5, 7, None))

    def test_lee_el_entorno_y_convierte_tipos(self) -> None:
        s = self._settings(APP_WORKERS="3", APP_WORKERS_EN_API="false", REDIS_URL="redis://r:6379",
                           APP_LLM_PROVIDER="gemini", APP_LLM_RPM="12")
        self.assertEqual((s.workers, s.workers_en_api, s.redis_url, s.llm_provider, s.llm_rpm),
                         (3, False, "redis://r:6379", "gemini", 12.0))

    def test_llm_provider_all_no_elige_proveedor(self) -> None:
        self.assertIsNone(self._settings(LLM_PROVIDER="all").llm_provider)

    def test_rechaza_valores_invalidos(self) -> None:
        for entorno in ({"APP_WORKERS": "0"}, {"APP_JOB_TIMEOUT_S": "-1"}, {"APP_LLM_PROVIDER": "llama"},
                        {"APP_TTL_DIAS": "cero"}):
            with self.subTest(entorno=entorno), self.assertRaises(ValidationError):
                self._settings(**entorno)


class TestSinHardcoding(unittest.TestCase):
    def test_indice_y_namespace_salen_del_entorno(self) -> None:
        with mock.patch.dict(os.environ, {"INDEX_NAME": "", "PINECONE_NAMESPACE": ""}):
            with self.assertRaisesRegex(RuntimeError, "INDEX_NAME"):
                rag_cfg.index_name()
            with self.assertRaisesRegex(RuntimeError, "PINECONE_NAMESPACE"):
                rag_cfg.namespace()
        with mock.patch.dict(os.environ, {"INDEX_NAME": "otro-indice", "PINECONE_NAMESPACE": "v2"}):
            self.assertEqual((rag_cfg.index_name(), rag_cfg.namespace()), ("otro-indice", "v2"))

    def test_el_modelo_sale_del_entorno(self) -> None:
        from intelligence.llm.chains import build_model

        with mock.patch.dict(os.environ, {"GEMINI_MODEL": ""}):
            with self.assertRaisesRegex(RuntimeError, "GEMINI_MODEL"):
                build_model("gemini")


if __name__ == "__main__":
    unittest.main()
