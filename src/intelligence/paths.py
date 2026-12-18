"""Rutas del proyecto. La raíz se puede fijar con INTELLIGENCE_ROOT (p. ej. en Docker)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("INTELLIGENCE_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"  # documentos que se indexan en el RAG (manual y runbooks de Atlas)
BASE_PEDIDOS = ROOT / "datos_agente" / "pedidos_atlas.json"  # base de pedidos simulada (no se indexa)
GOLDEN_SET = ROOT / "datos_agente" / "golden_set.json"  # preguntas de evaluación del RAG (no se indexa)
DOCS_DIR = ROOT / "docs"
