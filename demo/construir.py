"""Arma la demo pública (sitio estático) de Atlas Intelligence en demo/atlas-intelligence/.

Copia la interfaz real (src/intelligence/api/static/) y le agrega demo.js, que responde a las llamadas a la API
con turnos reales grabados (datos.json) en lugar de un backend. No toca la app.

    python demo/construir.py
    vercel deploy demo/atlas-intelligence --prod
"""

from __future__ import annotations

import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ESTATICOS = RAIZ / "src" / "intelligence" / "api" / "static"
DEMO = RAIZ / "demo"
SALIDA = DEMO / "atlas-intelligence"

REPO = "https://github.com/valeriaecheverry21/Orquestador-concurrente-de-modelos"
IMAGEN = f"https://raw.githubusercontent.com/valeriaecheverry21/Orquestador-concurrente-de-modelos/entrega-final/docs/interfaz_inicio.png"
DESCRIPCION = ("Plataforma de orquestación multiagente con aprobación humana: LangGraph, RAG híbrido, "
               "memoria persistente en Redis y observabilidad con Phoenix.")

META = f"""  <meta name="description" content="{DESCRIPCION}">
  <meta property="og:type" content="website">
  <meta property="og:title" content="Atlas Intelligence · orquestación multiagente">
  <meta property="og:description" content="{DESCRIPCION}">
  <meta property="og:image" content="{IMAGEN}">
  <meta name="twitter:card" content="summary_large_image">
"""


def construir() -> Path:
    if SALIDA.exists():
        shutil.rmtree(SALIDA)
    shutil.copytree(ESTATICOS, SALIDA)
    shutil.copy2(DEMO / "demo.js", SALIDA / "demo.js")
    shutil.copy2(DEMO / "datos.json", SALIDA / "datos.json")

    indice = SALIDA / "index.html"
    html = indice.read_text(encoding="utf-8")
    viewport = '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
    primer_script = '  <script src="mascota.js'
    assert viewport in html and html.count(primer_script) == 1, "cambió index.html: revisar construir.py"
    html = html.replace(viewport, viewport + META, 1)
    # demo.js va primero: reemplaza fetch antes de que app.js haga la primera llamada.
    html = html.replace(primer_script, '  <script src="demo.js?v=1"></script>\n' + primer_script, 1)
    indice.write_text(html, encoding="utf-8")
    return SALIDA


if __name__ == "__main__":
    print(f"Demo lista en {construir().relative_to(RAIZ)}")
