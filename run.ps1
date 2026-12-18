# Levanta el Sistema Intelligence con un solo comando (Windows / PowerShell). Igual que run.sh:
#
#   .\run.ps1            Docker si está instalado; si no, modo local
#   .\run.ps1 -Docker    fuerza Docker Compose
#   .\run.ps1 -Local     fuerza el modo local (Python 3.12+ y un Redis 8 accesible en REDIS_URL)
#
# Interfaz: http://localhost:8000/ui/ · Docs de la API: http://localhost:8000/docs · Phoenix: http://localhost:6006
param([switch]$Docker, [switch]$Local, [int]$Puerto = 8000)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "Creé .env a partir de .env.example."
    Write-Host "Completá la clave del LLM elegido (LLM_PROVIDER) y PINECONE_API_KEY, y volvé a correr .\run.ps1"
    exit 1
}

if (-not $Docker -and -not $Local) {
    $hayDocker = $null -ne (Get-Command docker -ErrorAction SilentlyContinue)
    if ($hayDocker) { docker compose version *> $null; $hayDocker = ($LASTEXITCODE -eq 0) }
    if ($hayDocker) { $Docker = $true } else { $Local = $true }
}

if ($Docker) {
    Write-Host "Docker Compose: Redis 8, Phoenix, carga del índice, API y worker."
    Write-Host "Cuando esté listo: interfaz http://localhost:8000/ui/ · trazas http://localhost:6006"
    docker compose up --build
    exit $LASTEXITCODE
}

# ----------------------------------------------------------------------------- modo local

function Test-Python312([string]$exe, [string[]]$extra = @()) {
    try { & $exe @extra -c "import sys; sys.exit(sys.version_info < (3, 12))" 2>$null; return $LASTEXITCODE -eq 0 }
    catch { return $false }
}

if (-not (Test-Path .venv)) {
    $candidatos = @(@{exe = "py"; extra = @("-3.12")}, @{exe = "python"; extra = @()}, @{exe = "python3"; extra = @()})
    $elegido = $candidatos | Where-Object { Test-Python312 $_.exe $_.extra } | Select-Object -First 1
    if (-not $elegido) { Write-Host "Hace falta Python 3.12 o superior (o Docker Desktop)."; exit 1 }
    Write-Host "Creando el entorno virtual…"
    & $elegido.exe @($elegido.extra) -m venv .venv
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Python312 $py)) { Write-Host ".venv no es Python 3.12+: borralo y volvé a correr."; exit 1 }

Write-Host "Instalando dependencias…"
& $py -m pip install --quiet --upgrade pip
& $py -m pip install --quiet -e .
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "Verificando Redis…"
& $py -c @"
import asyncio, sys
from redis import asyncio as aioredis
from intelligence.config import settings

async def revisar():
    cliente = aioredis.from_url(settings.redis_url)
    try:
        await cliente.ping()
        modulos = {m[b'name'].decode() if isinstance(m, dict) else m[1].decode() for m in await cliente.module_list()}
    finally:
        await cliente.aclose()
    if not {'ReJSON', 'search'} <= modulos:
        sys.exit('Redis responde pero le faltan los módulos JSON/Search: usá Redis 8 o Redis Stack.')

try:
    asyncio.run(revisar())
except SystemExit:
    raise
except Exception as e:
    sys.exit(f'No pude conectarme a Redis en REDIS_URL ({e}). Levantá Redis 8 o usá .\\run.ps1 -Docker.')
print('Redis ok')
"@
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "Cargando el manual en Pinecone (solo si falta)…"
& $py -m intelligence.rag.ingest --si-falta
if ($LASTEXITCODE -ne 0) { exit 1 }

$phoenix = (Select-String -Path .env -Pattern '^PHOENIX_URL=(.+)$' | Select-Object -First 1).Matches.Groups[1].Value
if (-not $phoenix) { $phoenix = "http://localhost:6006" }
try { Invoke-WebRequest $phoenix -UseBasicParsing -TimeoutSec 3 | Out-Null }
catch {
    Write-Host "Aviso: Phoenix no responde en $phoenix, las trazas no se van a ver."
    Write-Host "       Levantalo aparte con: pip install arize-phoenix; python -m phoenix.server.main serve"
}

Write-Host ""
Write-Host "Interfaz: http://localhost:$Puerto/ui/ · API: http://localhost:$Puerto/docs · trazas: $phoenix"
& $py -m uvicorn intelligence.api.main:app --host 127.0.0.1 --port $Puerto
