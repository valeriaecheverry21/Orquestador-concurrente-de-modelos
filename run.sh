#!/usr/bin/env bash
# Levanta el Sistema Intelligence con un solo comando.
#
#   ./run.sh            Docker si está instalado (Redis 8 + Phoenix + carga del índice + API + worker);
#                       si no, modo local.
#   ./run.sh --docker   fuerza Docker Compose
#   ./run.sh --local    fuerza el modo local: entorno virtual con Python 3.12+, carga del índice y API con
#                       los workers adentro. Necesita un Redis 8 accesible en REDIS_URL (local o Redis Cloud).
#
# Interfaz: http://localhost:8000/ui/ · Docs de la API: http://localhost:8000/docs · Phoenix: http://localhost:6006
set -euo pipefail
cd "$(dirname "$0")"

modo="${1:-auto}"
PUERTO="${PUERTO:-8000}"

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Creé .env a partir de .env.example."
  echo "Completá la clave del LLM elegido (LLM_PROVIDER) y PINECONE_API_KEY, y volvé a correr ./run.sh"
  exit 1
fi

if [[ "$modo" == "auto" ]]; then
  if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then modo="--docker"; else modo="--local"; fi
fi

case "$modo" in
  --docker)
    echo "Docker Compose: Redis 8, Phoenix, carga del índice, API y worker."
    echo "Cuando esté listo: interfaz http://localhost:8000/ui/ · trazas http://localhost:6006"
    exec docker compose up --build
    ;;
  --local) ;;
  *) echo "Uso: ./run.sh [--docker | --local]"; exit 2 ;;
esac

# ----------------------------------------------------------------------------- modo local

python_312() {
  for candidato in python3.13 python3.12 python3 python py; do
    if command -v "$candidato" >/dev/null 2>&1 &&
       "$candidato" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
      echo "$candidato"; return 0
    fi
  done
  return 1
}

if [[ ! -d .venv ]]; then
  PY="$(python_312)" || { echo "Hace falta Python 3.12 o superior (o Docker)."; exit 1; }
  echo "Creando el entorno virtual con $("$PY" --version)…"
  "$PY" -m venv .venv
fi
if [[ -x .venv/bin/python ]]; then VPY=.venv/bin/python; else VPY=.venv/Scripts/python; fi
"$VPY" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo ".venv no es Python 3.12+: borralo y volvé a correr."; exit 1; }

echo "Instalando dependencias…"
"$VPY" -m pip install --quiet --upgrade pip
"$VPY" -m pip install --quiet -e .

echo "Verificando la configuración…"
"$VPY" - <<'PY'
import asyncio, sys
from redis import asyncio as aioredis
from intelligence.config import settings

async def revisar() -> None:
    cliente = aioredis.from_url(settings.redis_url)
    try:
        await cliente.ping()
        modulos = {m[b"name"].decode() if isinstance(m, dict) else m[1].decode() for m in await cliente.module_list()}
    finally:
        await cliente.aclose()
    if not {"ReJSON", "search"} <= modulos:
        sys.exit("Redis responde pero le faltan los módulos JSON/Search: usá Redis 8 o Redis Stack.")

try:
    asyncio.run(revisar())
except SystemExit:
    raise
except Exception as e:
    sys.exit(f"No pude conectarme a Redis en REDIS_URL ({e}). Levantá Redis 8 o usá ./run.sh --docker.")
print("Redis ok")
PY

echo "Cargando el manual en Pinecone (solo si falta)…"
"$VPY" -m intelligence.rag.ingest --si-falta

PHOENIX="$(grep -E '^PHOENIX_URL=' .env | cut -d= -f2- || true)"
PHOENIX="${PHOENIX:-http://localhost:6006}"
if ! "$VPY" -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=3)" "$PHOENIX" 2>/dev/null; then
  echo "Aviso: Phoenix no responde en $PHOENIX, las trazas no se van a ver."
  echo "       Levantalo aparte con: pip install arize-phoenix && python -m phoenix.server.main serve"
fi

echo
echo "Interfaz: http://localhost:$PUERTO/ui/ · API: http://localhost:$PUERTO/docs · trazas: $PHOENIX"
exec "$VPY" -m uvicorn intelligence.api.main:app --host 127.0.0.1 --port "$PUERTO"
