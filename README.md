> **Pre-entrega 7 (API de producción y monitoreo activo)**: ver la [sección al final](#pre-entrega-7-api-de-producción-y-monitoreo-activo) y la carpeta `app/`. El repositorio acumula las pre-entregas 1 a 7, cada una en su sección.

# Unified Async LLM Client

Cliente asíncrono en Python 3.12 que ofrece **una única interfaz** para OpenAI y Anthropic (Claude), con streaming, validación con Pydantic, reintentos y manejo controlado de errores.

## Estructura

| Archivo | Contenido |
|---|---|
| `schemas.py` | Modelos Pydantic: `ChatMessage`, `ModelConfig` (temperatura 0–2, `max_tokens`, timeout, reintentos), `ModelResponse`, `StreamChunk`, `LLMError` |
| `llm_clients.py` | `BaseLLMClient` (clase abstracta), `OpenAIClient`, `AnthropicClient` y `AsyncLLMManager` |
| `main.py` | Script de validación: pregunta "¿Qué es la entropía?" en modo normal y en streaming |
| `server.py` + `static/index.html` | Servidor web local (FastAPI) con una página para probar el cliente |
| `tests/test_clients.py` | Pruebas sin red (API simulada): respuestas, streaming, rate limit, API key inválida, errores de red |
| `.env.example` | Plantilla de variables de entorno |
| `orquestador.py` | Ejercicio anterior (simulación de llamadas concurrentes con `asyncio`) |

## Instalación

Requiere Python 3.12.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Variables de entorno

Copia la plantilla y completa tus claves:

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

| Variable | Obligatoria | Descripción |
|---|---|---|
| `OPENAI_API_KEY` | Para usar OpenAI | Clave de https://platform.openai.com/api-keys |
| `ANTHROPIC_API_KEY` | Para usar Anthropic | Clave de https://console.anthropic.com/ |
| `LLM_PROVIDER` | No (por defecto `all` en `main.py`) | `openai`, `anthropic` o `all` |
| `OPENAI_MODEL` | No (por defecto `gpt-4o-mini`) | Modelo de OpenAI |
| `ANTHROPIC_MODEL` | No (por defecto `claude-opus-5-5`) | Modelo de Claude |
| `LLM_TEMPERATURE` | No (por defecto `0.7`) | Entre 0 y 2. Solo se envía a OpenAI (ver notas) |
| `LLM_MAX_TOKENS` | No (por defecto `4096`) | Máximo de tokens de salida |
| `LLM_TIMEOUT` | No (por defecto `60`) | Segundos por petición |
| `LLM_MAX_RETRIES` | No (por defecto `3`) | Reintentos ante errores transitorios |

El archivo `.env` está en `.gitignore`: nunca se sube al repositorio.

## Ejecutar el script de prueba

```bash
python main.py                       # ambos proveedores
python main.py --provider openai
python main.py --provider anthropic
```

Para cada proveedor se hace la misma pregunta dos veces: primero en modo normal (respuesta completa, latencia y tokens) y después en streaming (el texto aparece a medida que llega). Si falta una clave o es inválida, se muestra un error controlado y el script sigue con el siguiente proveedor.

## Interfaz web en localhost (opcional)

```bash
uvicorn server:app
```

Abre http://localhost:8000, elige el proveedor, escribe la pregunta y pulsa **Enviar (streaming)** o **Enviar (normal)**. Para detener el servidor, pulsa `Ctrl+C` en la terminal.

Endpoints que expone `server.py` (documentación interactiva en http://localhost:8000/docs):

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/providers` | Proveedores disponibles y si tienen API key |
| `POST` | `/api/chat` | Respuesta completa (`ModelResponse`) |
| `POST` | `/api/chat/stream` | Streaming: una línea JSON (`StreamChunk`) por fragmento |

Cuerpo de las peticiones POST: `{"provider": "openai" | "anthropic", "message": "..."}`.

## Pruebas sin API key

```bash
python -m unittest discover -s tests -v
```

Simulan las respuestas HTTP de ambas APIs, así que no hacen llamadas reales ni gastan saldo.

## Uso desde código

```python
import asyncio
from dotenv import load_dotenv
from llm_clients import AsyncLLMManager
from schemas import ChatMessage, ModelConfig, Role

async def demo():
    load_dotenv()
    config = ModelConfig(provider="anthropic", max_tokens=1024)   # o provider="openai"
    async with AsyncLLMManager(config) as llm:
        # Modo normal
        resp = await llm.generate("¿Qué es la entropía?")
        print(resp.content if resp.ok else resp.error)

        # Streaming
        async for chunk in llm.stream([ChatMessage(role=Role.USER, content="Explícalo en una frase")]):
            print(chunk.error or chunk.text, end="", flush=True)

asyncio.run(demo())
```

`AsyncLLMManager.from_env()` arma la configuración a partir de las variables de entorno. Para cambiar de proveedor solo hay que cambiar `provider`; el resto del código no cambia.

## Decisiones de diseño

- **Sin bloquear el event loop**: se usan `AsyncOpenAI` y `AsyncAnthropic`, y todas las llamadas usan `await`.
- **Streaming**: `stream()` es un generador asíncrono (`async for` + `yield`) que emite `StreamChunk` con cada fragmento de texto.
- **Errores controlados**: `generate()` y `stream()` no lanzan excepciones de la API. Las convierten en un `LLMError` con tipo (`authentication`, `rate_limit`, `quota`, `timeout`, `connection`, `server`, ...) y un mensaje.
- **Reintentos con backoff exponencial**: solo para errores transitorios (rate limit 429, timeouts, errores de red, 5xx). Una API key inválida o la cuota agotada no se reintentan, porque fallarían igual. En streaming solo se reintenta si todavía no llegó ningún fragmento, para no duplicar texto.
- **Validación**: Pydantic rechaza configuraciones inválidas (`temperature=3`, `max_tokens=0`, proveedor desconocido, mensajes vacíos) antes de llamar a la API.

## Notas sobre Anthropic

- Los modelos actuales de Claude **no aceptan `temperature`** (la API responde 400). El parámetro se valida igual en `ModelConfig` para mantener la interfaz común, pero solo se envía a OpenAI.
- Los mensajes con rol `system` se envían en el parámetro `system`, que es como lo espera la API de Anthropic.
- Está activado el *fallback* del servidor (`fallbacks="default"`): si el modelo rechaza una petición por sus filtros de seguridad, la API la reintenta automáticamente con otro modelo dentro de la misma llamada.

---

# Pre-entrega 2: Pipeline de extracción de entidades técnicas

Recibe un párrafo de texto sin procesar (una descripción de arquitectura, un log de error...) y devuelve un objeto validado con Pydantic, usando LangChain (LCEL).

| Archivo | Contenido |
|---|---|
| `schemas.py` | `EntidadesTecnicas` (contrato de salida) y el enum `NivelCriticidad` (`baja`, `media`, `alta`) |
| `chain.py` | `ChatPromptTemplate`, cadena LCEL con `.with_structured_output()` y `.with_retry()`, y la función `process_text()` |
| `test_pipeline.py` | Mini-script asíncrono de prueba (usa la API real) |
| `tests/test_chain.py` | Pruebas sin red: esquema, recuperación tras un JSON mal formado y respuesta cortada |

## La cadena

```python
chain = PROMPT | model.with_structured_output(EntidadesTecnicas, include_raw=True) | RunnableLambda(_validar)
chain = chain.with_retry(retry_if_exception_type=ERRORES_REINTENTABLES, stop_after_attempt=3, wait_exponential_jitter=True)
```

- **Contrato (`EntidadesTecnicas`)**: `tecnologias` no puede estar vacía (se quitan duplicados y nombres en blanco), `nivel_de_criticidad` solo admite los tres valores del enum y `resumen_tecnico` tiene entre 10 y 400 caracteres. No se aceptan campos extra.
- **Prompt modular**: `ChatPromptTemplate` con las variables `{texto}` y `{instrucciones_formato}`; no hay f-strings.
- **`finish_reason`**: con `include_raw=True` la cadena recibe también el mensaje crudo del modelo. Si el `finish_reason` / `stop_reason` indica que la respuesta se cortó (`length`, `max_tokens`), el objeto se descarta aunque se haya podido parsear y se lanza `RespuestaIncompletaError`.
- **Reintentos**: un JSON mal formado, una salida que no cumple el esquema o una respuesta cortada lanzan `SalidaInvalidaError`, y `.with_retry()` repite la llamada (3 intentos en total, con backoff exponencial). Los errores de red y de rate limit los reintenta el SDK (`LLM_MAX_RETRIES`).
- **Modelo**: `build_model()` reutiliza `ModelConfig` y las variables de entorno del Módulo 1 (`LLM_PROVIDER`, `OPENAI_MODEL`, `ANTHROPIC_MODEL`, `LLM_MAX_TOKENS`...) para crear un `ChatOpenAI` o un `ChatAnthropic`.
- **Logs**: el logger `pipeline` registra cada respuesta recibida, su `finish_reason`, el resultado de la validación y cada intento fallido.

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
python test_pipeline.py                              # usa el proveedor de LLM_PROVIDER
python -m unittest tests.test_chain -v               # pruebas sin red, no gastan saldo
```

`test_pipeline.py` ejecuta tres casos: un texto claro, un texto ambiguo (prueba de estrés) y una llamada con `max_tokens=15` para forzar una respuesta cortada y ver los reintentos en los logs.

Uso desde código:

```python
import asyncio
from chain import process_text

resultado = asyncio.run(process_text("La API en FastAPI agota el pool de conexiones de PostgreSQL..."))
print(resultado.model_dump_json(indent=2))
```

## Ejemplo de salida

Formato del objeto que devuelve `process_text()` (ejemplo ilustrativo):

```json
{
  "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "API con caché en Redis y persistencia en PostgreSQL; cuello de botella en conexiones concurrentes."
}
```

---

# Pre-entrega 3: Sistema de recuperación semántica local (RAG)

Responde preguntas sobre un manual técnico usando **solo** la información de los documentos indexados. Si la respuesta no está en ellos, dice **"No lo sé"** en lugar de inventarla.

| Archivo | Contenido |
|---|---|
| `data/` | Dataset de ejemplo: 4 capítulos (`.md`) del manual de **Atlas**, una plataforma ficticia de seguimiento de envíos (arquitectura, despliegue, incidentes, seguridad) |
| `ingesta.py` | Módulo de ingesta: carga, chunking, embeddings y persistencia en ChromaDB (`./vectorstore`) |
| `rag_chain.py` | Retriever, prompt de "filtro de veracidad", cadena LCEL y `get_rag_response()` asíncrona |
| `schemas.py` | `RespuestaGenerada` (lo que parsea el `PydanticOutputParser`) y `RespuestaRAG` / `Referencia` (salida final) |
| `test_rag.py` | Las dos pruebas end-to-end con la API real: pregunta con respuesta y pregunta trampa |
| `tests/test_rag_chain.py` | Pruebas sin red: ingesta, persistencia, chunking, referencias, "No lo sé" y reintentos |

El dataset es ficticio a propósito: como el modelo no puede conocer Atlas de antemano, cualquier dato correcto en la respuesta tiene que venir del contexto recuperado.

## Cómo ejecutarlo

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # Linux / macOS: cp .env.example .env  → completar ANTHROPIC_API_KEY (u OPENAI_API_KEY)

python ingesta.py                 # 1) indexa ./data en ./vectorstore (la 1.ª vez descarga el modelo de embeddings, ~470 MB)
python test_rag.py                # 2) pregunta con respuesta + pregunta trampa, con verificaciones automáticas
python rag_chain.py "¿Cuándo se puede desplegar a producción?"   # pregunta libre

python -m unittest tests.test_rag_chain -v                     # pruebas sin red: no gastan saldo
```

`python ingesta.py` se puede ejecutar todas las veces que se quiera: si los documentos no cambiaron, no reindexa nada. `python ingesta.py --rebuild` fuerza la reindexación. `get_rag_response()` también llama a la ingesta, así que el paso 1 es opcional.

## Flujo

```
pregunta ─► RecuperadorSemantico: embedding de la pregunta ─► top-4 en ChromaDB (similitud coseno)
         ─► fragmentos en <fragmento id="..."> ─► PROMPT ─► LLM (async) ─► PydanticOutputParser
         ─► validación de referencias ─► RespuestaRAG {respuesta, encontrada, referencias[]}
```

```python
import asyncio
from rag_chain import get_rag_response

r = asyncio.run(get_rag_response("¿En cuánto tiempo hay que reconocer una alerta SEV1?"))
print(r.respuesta, [ref.id for ref in r.referencias])
```

## Decisiones de diseño

- **Embeddings locales e iguales en ambos lados**: `intfloat/multilingual-e5-small` (HuggingFace, multilingüe, sin API key). `get_embeddings()` es la única fuente del modelo, tanto para indexar como para consultar. Además, el nombre del modelo se guarda en los metadatos de la colección y `abrir_vectorstore()` se niega a consultar si no coincide (evita el error de los embeddings no coincidentes). Los prefijos `passage:` / `query:` que pide E5 se aplican automáticamente.
- **Chunking**: `RecursiveCharacterTextSplitter` con separadores de Markdown (corta primero por títulos, luego por párrafos), **500 tokens y 50 de overlap**. Los tokens se cuentan con el tokenizador del propio modelo de embeddings, cuyo límite es de 512 tokens: así ningún fragmento se trunca al vectorizarlo. El dataset produce 11 fragmentos.
- **Persistencia**: `chromadb.PersistentClient` en `./vectorstore` (ignorada por git). La colección guarda una huella SHA-256 de los documentos y de la configuración (modelo, chunk size, overlap). Si la huella coincide, la ingesta no hace nada; si cambia un documento, se reconstruye. La huella se escribe al final, así que una indexación interrumpida se rehace en la siguiente ejecución.
- **Retriever**: `RecuperadorSemantico` (un `BaseRetriever` de LangChain) calcula el embedding de la pregunta y busca por vector. Devuelve **top_k = 4** fragmentos con su `id` (`archivo#n`) y su similitud. La búsqueda de Chroma es síncrona y se ejecuta en un hilo (`asyncio.to_thread`) para no bloquear el event loop.
- **Generación grounded**: el prompt de sistema actúa como filtro de veracidad: solo puede usar el CONTEXTO y, si la respuesta no está, debe empezar con "No lo sé", con `encontrada=false` y sin referencias. La salida pasa por un `PydanticOutputParser` cuyas instrucciones de formato van en el prompt.
- **Referencias verificadas**: las referencias que da el modelo se cruzan con los fragmentos realmente recuperados. Las inventadas se descartan y se completan las válidas con fuente, similitud y extracto. Si el modelo dice que encontró la respuesta pero no cita ningún fragmento real, la salida se considera inválida.
- **Reintentos**: un JSON mal formado o referencias inválidas reintentan **solo la generación** (3 intentos con backoff); la búsqueda no se repite.
- **LLM**: se reutiliza `build_model()` de la pre-entrega 2 (`LLM_PROVIDER`, `ANTHROPIC_MODEL`, `OPENAI_MODEL`... del `.env`).
- **Concurrencia**: `test_rag.py` lanza las dos preguntas a la vez con `asyncio.gather`. El modelo de embeddings, el cliente de Chroma y la cadena se cargan una sola vez, protegidos con un lock.

## Las dos pruebas (`test_rag.py`)

| Prueba | Pregunta | Resultado esperado |
|---|---|---|
| Respuesta en los documentos | ¿En cuánto tiempo hay que reconocer una alerta SEV1 y en qué plazo debe publicarse el postmortem? | "5 minutos" y "5 días hábiles", citando `03_gestion_de_incidentes.md` |
| Pregunta trampa | ¿Qué proveedor de SMS usa atlas-notify para enviar los mensajes a los clientes? | "No lo sé…", `encontrada=false`, sin referencias. El manual dice que atlas-notify envía SMS, pero nunca nombra al proveedor, así que una respuesta concreta sería una alucinación |

El script imprime ambas respuestas en JSON y una lista de verificaciones `[OK]` / `[FALLO]`.

---

# Pre-entrega 4: Sistema RAG escalable en la nube con Pinecone

Módulo de recuperación que lleva el RAG de la pre-entrega 3 a un índice **Pinecone Serverless** y lo combina con búsqueda léxica **BM25** en un recuperador híbrido. Incluye la evaluación con un golden set (Precision@5 y Recall@5).

| Archivo | Contenido |
|---|---|
| `pinecone_config.py` | Variables de entorno, perfil de embeddings (modelo, dimensión, tamaño de chunk) y `get_embeddings()` compartido entre ingesta y consulta |
| `setup_pinecone.py` | Verifica si el índice existe y, si no, lo crea en modo Serverless; valida dimensión y métrica |
| `ingesta_pinecone.py` | Carga (`.md`, `.json`, `.pdf`), chunking con `RecursiveCharacterTextSplitter`, embeddings y upsert con metadatos |
| `rag_system.py` | Clase `RAGSystem`: `EnsembleRetriever` = `BM25Retriever` + `PineconeVectorStore`, top-5 |
| `evaluate.py` | Precision@k, Recall@k y MRR sobre `golden_set.json`, comparando léxico / vectorial / híbrido |
| `golden_set.json` | 8 preguntas con su `documento_id_esperado` |
| `data/runbooks_atlas.json` | 6 runbooks operativos (códigos de alerta, comandos): el caso donde BM25 aporta |
| `tests/test_rag_system.py` | Pruebas sin red (Pinecone y embeddings simulados) |

## Replicar el índice paso a paso

1. **Cuenta y clave**: crea una cuenta gratuita en https://app.pinecone.io y copia una API key (el plan *Starter* alcanza: el índice ocupa 16–17 vectores).
2. **Variables de entorno** en `.env` (plantilla en `.env.example`):

   | Variable | Obligatoria | Descripción |
   |---|---|---|
   | `PINECONE_API_KEY` | Sí | Clave de Pinecone |
   | `INDEX_NAME` | No (`manual-atlas`) | Nombre del índice |
   | `OPENAI_API_KEY` | Para usar `text-embedding-3-small` | Si falta, se usan los embeddings hospedados de Pinecone |
   | `EMBEDDING_PROVIDER` | No (`auto`) | `openai`, `pinecone`, `local` o `auto` |
   | `PINECONE_NAMESPACE` | No (`manual-atlas-v1`) | Namespace donde se guardan los chunks |
   | `PINECONE_CLOUD` / `PINECONE_REGION` | No (`aws` / `us-east-1`) | Ubicación del índice serverless |

3. **Instalar y ejecutar**:

   ```bash
   pip install -r requirements.txt
   python setup_pinecone.py            # crea el índice serverless si no existe (idempotente)
   python ingesta_pinecone.py          # chunking + embeddings + upsert (también verifica/crea el índice)
   python rag_system.py "¿Qué hago si salta la alerta ATL-GW-429?"
   python evaluate.py                  # reporte de métricas en consola
   ```

   Otras opciones: `python ingesta_pinecone.py --dry-run` muestra los chunks y sus metadatos sin llamar a ninguna API; `--rebuild` vacía el namespace antes de subir; `python setup_pinecone.py --recreate` borra y recrea el índice (necesario si se cambia a un modelo de otra dimensión); `python evaluate.py --local` evalúa sin Pinecone (vectores en memoria con el modelo local de la pre-entrega 3).

4. **Pruebas sin red**: `python -m unittest tests.test_rag_system -v`.

## Embeddings y dimensión del índice

| `EMBEDDING_PROVIDER` | Modelo | Dimensión | Chunk / overlap |
|---|---|---|---|
| `openai` (por defecto si hay `OPENAI_API_KEY`) | `text-embedding-3-small` | **1536** | 600 / 80 tokens (tiktoken `cl100k_base`) |
| `pinecone` (por defecto si no la hay) | `multilingual-e5-large` vía Pinecone Inference | 1024 | 480 / 60 tokens (tokenizador XLM-R) |
| `local` | `intfloat/multilingual-e5-small` | 384 | 480 / 60 tokens |

La dimensión del índice **sale del perfil del modelo**, nunca se escribe a mano. Para evitar el *mismatch de dimensiones*: `setup_pinecone.py` compara la dimensión del índice con la del modelo **antes** de generar embeddings y se detiene con un mensaje claro; además cada vector guarda `embedding_model` en su metadata y `RAGSystem` se niega a consultar un namespace indexado con otro modelo. Los modelos E5 admiten 512 tokens, por eso su chunk es de 480 (así no se trunca nada al vectorizar).

## Ingesta: esquema de metadatos

El texto original del chunk se guarda **dentro de la metadata** (`text`), así una búsqueda devuelve el contenido sin consultar otra base de datos. Cada vector:

```json
{
  "id": "RB-ATL-102#0",
  "values": [0.012, -0.034, "..."],
  "metadata": {
    "text": "Errores 429 en atlas-gateway\nCódigo de alerta: ATL-GW-429\n...",
    "doc_id": "RB-ATL-102", "fuente": "runbooks_atlas.json", "tipo": "json",
    "pagina": 1, "seccion": "Errores 429 en atlas-gateway",
    "categoria": "operaciones", "etiquetas": ["atlas-gateway", "rate-limit", "http-429", "api-publica"],
    "chunk": 0, "n_tokens": 202, "embedding_model": "text-embedding-3-small"
  }
}
```

- **Ids deterministas** (`<doc_id>#<n>`): reingestar sobrescribe en lugar de duplicar, y los chunks que ya no existen (documento acortado o borrado) se eliminan.
- **Namespace** (`manual-atlas-v1`): aísla este dataset de cualquier otro en el mismo índice (otra versión del manual, otro cliente...). Todas las operaciones (upsert, query, list, fetch, delete) van al namespace.
- **Chunking**: `RecursiveCharacterTextSplitter` con separadores de Markdown (corta primero por títulos y luego por párrafos), con el tamaño medido en tokens del modelo. Con OpenAI, los capítulos del manual (~1.100–1.200 tokens) quedan en 2–3 chunks de ~550 tokens; los runbooks (~200–280 tokens) en uno.
- **Metadatos avanzados**: `pagina` (en PDFs es la página real), `seccion` (el título vigente donde empieza el chunk), `categoria` y `etiquetas` permiten filtrar: `rag.buscar("...", categoria="seguridad")` aplica `{"categoria": {"$eq": "seguridad"}}` en Pinecone y el mismo filtro en BM25.
- La ingesta espera a que `describe_index_stats` refleje todos los vectores (Pinecone serverless es eventualmente consistente), así `evaluate.py` puede correr justo después.

## Recuperador híbrido (`RAGSystem`)

```python
from rag_system import RAGSystem

rag = RAGSystem.desde_pinecone()                  # k=5, pesos (0.5 léxico, 0.5 vectorial)
docs = rag.buscar("¿Qué hago si salta la alerta ATL-GW-429?")
docs = await rag.abuscar("...")                   # versión asíncrona
docs = rag.buscar("...", modo="vectorial")        # "lexico" | "vectorial" | "hibrido"
```

- `EnsembleRetriever([BM25Retriever, PineconeVectorStore.as_retriever()], weights=[0.5, 0.5])`. Cada uno aporta 10 candidatos y la fusión **Reciprocal Rank Fusion** (`peso / (60 + posición)`) decide el top-5.
- **El corpus de BM25 se descarga de Pinecone** (`index.list` + `index.fetch`, el texto viene en la metadata): Pinecone es la única fuente de verdad y los dos recuperadores ven exactamente los mismos chunks.
- **Tokenizador de BM25** propio: minúsculas, sin tildes, sin palabras vacías, y conserva los identificadores técnicos completos (`atl-gw-429`, `scans.v2.dlq`) además de sus partes, para que "gateway" encuentre `atlas-gateway`. Con el `split()` por defecto, "ATL-GW-429?" no coincidiría con "ATL-GW-429".

## Evaluación (`evaluate.py`)

`golden_set.json` tiene 8 preguntas con formato `{"pregunta": "...", "documento_id_esperado": "..."}` (opcionalmente `documentos_relevantes` y `tipo`): 3 directas, 2 paráfrasis (sin las palabras del documento: "recorridos" en vez de "rutas", "código al celular" en vez de "SMS") y 3 con códigos o comandos (`ATL-GW-429`, `vault-agent-init`, `scans.v2.dlq`).

- **Recall@5**: 1 si el documento esperado está entre los 5 chunks recuperados.
- **Precision@5**: fracción de los 5 chunks que pertenecen al documento esperado (o a uno de `documentos_relevantes`).
- **MRR**: 1 / posición del primer chunk correcto.

Precision@5 tiene un techo con este corpus: un runbook es un único chunk, así que si es lo único útil, la precisión máxima es 1/5 = 0,20. El reporte muestra ese techo para interpretar el número.

### Resultados

Ejecución real con `python evaluate.py` contra el índice serverless `manual-atlas` (namespace `manual-atlas-v1`, 17 chunks, embeddings `multilingual-e5-large` de Pinecone, dimensión 1024):

```
 #  tipo       esperado                        P@k máx           lexico        vectorial          hibrido
                                                          R@k  P@k  pos    R@k  P@k  pos    R@k  P@k  pos
 1  directa    03_gestion_de_incidentes.md        0.60     ✓  0.60    1     ✓  0.60    1     ✓  0.60    1
 2  directa    02_despliegue_y_ci.md              0.60     ✓  0.40    1     ✓  0.40    1     ✓  0.60    1
 3  parafrasis 04_seguridad_y_credenciales.md     0.40     ✓  0.40    1     ✓  0.20    1     ✓  0.40    1
 4  directa    01_arquitectura_atlas.md           0.60     ✓  0.20    1     ✓  0.40    1     ✓  0.20    1
 5  codigo     RB-ATL-102                         0.60     ✓  0.20    1     ✓  0.20    1     ✓  0.20    1
 6  codigo     RB-ATL-104                         0.60     ✓  0.40    1     ✓  0.60    1     ✓  0.60    1
 7  parafrasis RB-ATL-103                         0.20     ✓  0.20    1     ✓  0.20    1     ✓  0.20    1
 8  codigo     RB-ATL-101                         0.20     ✓  0.20    1     ✗  0.00    -     ✓  0.20    2

  modo        Recall@5  Precision@5    MRR
  lexico          1.00         0.33   1.00
  vectorial       0.88         0.33   0.88
  hibrido         1.00         0.38   0.94

  Precision@5 máxima alcanzable con este corpus: 0.47
  Híbrido: el documento correcto aparece en el top-5 en 8/8 preguntas.
```

Lectura:

- **Recall@5**: el híbrido encuentra el documento correcto en las 8 preguntas. La búsqueda vectorial sola falla la pregunta 8 (un código de alerta, `RB-ATL-101`): los embeddings no distinguen bien identificadores técnicos casi iguales entre runbooks. BM25 lo encuentra por coincidencia exacta y la fusión lo rescata (posición 2). Ese es justo el caso para el que se agrega la búsqueda léxica.
- **Precision@5**: el híbrido obtiene 0,38 sobre un máximo posible de 0,47, por encima de cada recuperador por separado (0,33). Gana en las preguntas 2 y 6, donde combina los chunks buenos de ambos.
- **MRR**: el híbrido queda en 0,94 porque en la pregunta 8 el documento correcto aparece segundo y no primero.

Con `python evaluate.py --local` (vectores en memoria con `multilingual-e5-small`, sin Pinecone) los tres modos logran Recall@5 = 1 y el híbrido queda en Precision@5 = 0,35. Los números cambian algo según el modelo de embeddings.

---

# Pre-entrega 5: Agente de razonamiento cíclico con memoria persistente

Agente ReAct hecho con **LangGraph**. Consulta una base de pedidos simulada de Cordillera Logística y los runbooks de Atlas. El propio LLM decide qué herramienta llamar, encadena varias llamadas cuando las necesita, reintenta ante errores, pide aclaraciones si algo es ambiguo y recuerda la conversación por `thread_id` gracias a un checkpointer **SQLite**.

| Archivo | Contenido |
|---|---|
| `herramientas.py` | 4 herramientas `@tool` asíncronas con docstrings detallados + simulador de fallas |
| `agente.py` | `AgentState(MessagesState)`, `StateGraph`, `ToolNode`, `tools_condition`, `AsyncSqliteSaver`, `recursion_limit` |
| `run_agent.py` | `demo` (escenario que genera la traza) y `chat` (conversación interactiva por `thread_id`) |
| `datos_agente/pedidos_atlas.json` | Base de datos simulada: 6 clientes y 12 pedidos |
| `trazas/traza_react.json` / `.log` | Traza ReAct de una ejecución real |
| `tests/test_agente.py` | 12 pruebas sin red (LLM guionado, herramientas y checkpointer reales) |

## Levantar el entorno

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # Linux / macOS: cp .env.example .env  → completar OPENAI_API_KEY o ANTHROPIC_API_KEY
```

```bash
python run_agent.py demo                         # escenario completo → trazas/traza_react.{json,log}
python run_agent.py --provider openai demo       # forzar proveedor (por defecto LLM_PROVIDER de .env)
python run_agent.py chat --thread mi-sesion      # chat; cerrá y volvé a abrir con el mismo --thread: recuerda todo
python -m unittest tests.test_agente -v          # pruebas sin API key
```

Variables opcionales: `AGENTE_DB` (ruta del archivo SQLite, por defecto `checkpoints.sqlite`, ignorado por git) y `AGENTE_FALLAS_SIMULADAS` (p. ej. `detalle_pedido`: esa herramienta falla una vez con timeout, para ver el reintento).

## El grafo

```
START ──> agente ──tools_condition──> herramientas
            ^  └──────(sin tool_calls)──> END     │
            └─────────────────────────────────────┘
```

- **Estado**: `AgentState` hereda de `MessagesState`. Su campo `messages` usa el reducer `add_messages`, así que cada nodo devuelve solo los mensajes nuevos y LangGraph los agrega al historial. Además, `pasos_modelo` cuenta las llamadas al LLM.
- **Nodo `agente`**: `model.bind_tools(HERRAMIENTAS)`. El LLM decide entre llamar a una herramienta y responder, sin ningún `if/else` de ruteo escrito a mano.
- **Nodo `herramientas`**: `ToolNode(..., handle_tool_errors=True)`. Si una herramienta lanza una excepción, el error vuelve al modelo como `ToolMessage(status="error")` y el ciclo sigue.
- **Arista condicional**: `tools_condition` va a `herramientas` si el último `AIMessage` tiene `tool_calls`, y a `END` si no.
- **Persistencia**: `AsyncSqliteSaver` (la versión asíncrona de `SqliteSaver`, del paquete `langgraph-checkpoint-sqlite`) guarda un checkpoint después de cada paso, indexado por `thread_id`. Como vive en un archivo, la memoria sobrevive al reinicio del proceso.

## Herramientas (`@tool`)

| Herramienta | Simula | Cuándo la elige el modelo (según el docstring) |
|---|---|---|
| `buscar_cliente(nombre)` | `SELECT` por nombre, sin distinguir mayúsculas ni tildes | El usuario nombra un cliente; devuelve coincidencias o, si no hay, `sugerencias` por similitud (errores de tipeo) |
| `buscar_pedidos(cliente_id, estado?)` | Agregación de pedidos de un cliente | Cantidad, total (sin cancelados), lista ordenada; el último es el más reciente |
| `detalle_pedido(pedido_id)` | Lectura de un pedido | Productos, envío, estado de un pedido puntual |
| `consultar_runbook(consulta)` | Búsqueda técnica en `data/runbooks_atlas.json` | Alertas y problemas de Atlas, no datos de clientes |

Cada docstring explica cuándo usar la herramienta, el formato de los argumentos, qué devuelve y **qué hacer ante cada tipo de resultado** (ambiguo → preguntar; sugerencia única → reintentar; timeout → reintentar; id inexistente → verificar con otra herramienta).

## Cómo se cumplen los criterios

| Criterio | Implementación |
|---|---|
| Autonomía | `bind_tools` + `tools_condition`: el LLM elige herramienta y argumentos. En el turno 1 de la traza encadena `buscar_cliente` → `buscar_pedidos` por su cuenta. |
| Ciclo de retorno | Los errores vuelven como `ToolMessage` de error (`handle_tool_errors=True`) y la arista `herramientas → agente` cierra el ciclo. En la traza, `detalle_pedido` falla con un timeout simulado y el agente reintenta. Un nombre con error de tipeo y dos candidatos lo lleva a pedir aclaración. |
| Resiliencia de estado | `AsyncSqliteSaver` + `thread_id`. El turno 5 se ejecuta con una conexión SQLite **nueva** y el agente recuerda los turnos anteriores. Un `thread_id` distinto no ve esa conversación. |
| Código limpio | Python 3.12, type hints, todo asíncrono (`ainvoke`/`astream`, herramientas `async def`, checkpointer `aiosqlite`). |
| Bucles infinitos | `recursion_limit=10` en cada invocación (`config_hilo`). Si se alcanza, `cerrar_turno_cortado` responde los `tool_calls` pendientes con un `ToolMessage` de cancelación, para que el hilo siga siendo válido en el turno siguiente. |
| Estado sucio | El estado guardado conserva todo, pero el nodo `agente` le envía al LLM solo los últimos ~6.000 tokens (`trim_messages`, `start_on="human"`, sin separar un `tool_call` de su resultado). |

## Pruebas (`tests/test_agente.py`)

Sin red y sin API key: el LLM es un `BaseChatModel` guionado, y las herramientas, el grafo y el checkpointer son los reales.

- Multi-paso: el modelo llama a `buscar_cliente` y `buscar_pedidos`, y el `ToolNode` ejecuta las dos.
- Reintento: la primera llamada falla, el modelo ve el `ToolMessage` de error y reintenta con éxito.
- Persistencia: se cierra la conexión, se abre otra sobre el mismo archivo y el hilo `hilo-a` conserva sus 6 mensajes; `hilo-b` empieza vacío.
- `recursion_limit`: un modelo que pide herramientas sin parar se corta, y el hilo queda sin `tool_calls` huérfanos.
- Recorte de contexto y datos de las herramientas (el cliente 102 tiene 3 pedidos por $14.500, como en la consigna).

## Observabilidad con Arize Phoenix

Sistema multi-agente (supervisor + especialistas de operaciones y documentación) con trazas en Phoenix.

| Archivo | Contenido |
|---|---|
| `equipo.py` | Supervisor y dos especialistas; reutiliza `agente.py`, `herramientas.py` y `rag_system.py` |
| `observabilidad.py` | Instrumentación OpenInference: agentes, LLM, Pinecone y latencia de red por llamada HTTP |
| `generar_trazas.py` | Limpia el proyecto en Phoenix y ejecuta 7 consultas, con fallos intencionales |
| `analizar_trazas.py` | Calcula latencia, tokens y costo a partir de las trazas |

El servidor va en un entorno aparte, porque sus dependencias son distintas de las del proyecto:

```powershell
python -m venv .venv-phoenix
.venv-phoenix\Scripts\python -m pip install arize-phoenix
.venv-phoenix\Scripts\python -m phoenix.server.main serve   # http://localhost:6006
```

Con `GEMINI_API_KEY` y `PINECONE_API_KEY` en el `.env`, en otra terminal:

```powershell
.venv\Scripts\python generar_trazas.py --pausa 15
.venv\Scripts\python analizar_trazas.py
```

El índice de Pinecone usa `multilingual-e5-large`. Si el `.env` tiene `OPENAI_API_KEY`, agregar
`EMBEDDING_PROVIDER=pinecone` para que `rag_system.py` y `evaluate.py` no usen los embeddings de OpenAI.

## APIs con Redis: cola de tareas y aprobación humana

Las dos leen `REDIS_URL` del `.env` (por defecto, `redis://127.0.0.1:6379`). `RedisSaver` necesita
Redis 8 o superior, porque usa los módulos JSON y Search: `docker run -d -p 6379:6379 redis:8`.

**`api_cola.py`** (puerto 8000): la API encola y un worker procesa.

```powershell
.venv\Scripts\python api_cola.py
Invoke-RestMethod -Method Post http://127.0.0.1:8000/process -ContentType application/json -Body '{"query": "hola"}'
Invoke-RestMethod http://127.0.0.1:8000/status/<job_id>
```

**`api_aprobacion.py`** (puerto 8001): los reembolsos de más de 1000 esperan la decisión de una persona.

```powershell
$env:CHECKPOINTER = "redis"   # sin esta línea usa MemorySaver y pierde el estado al reiniciar
.venv\Scripts\python api_aprobacion.py
Invoke-RestMethod -Method Post "http://127.0.0.1:8001/tasks/B2/start?monto=2500"
# reiniciar la API y aprobar o rechazar
Invoke-RestMethod -Method Post http://127.0.0.1:8001/tasks/B2/approve -ContentType application/json -Body '{"aprobado": false}'
```

---

# Pre-entrega 6: Orquestador multi-agente especializado

Un **Supervisor** recibe una consulta que necesita dos dominios (conseguir datos y procesarlos), delega en
dos especialistas, valida sus aportes con una rúbrica y, cuando la tarea está completa, pasa a una fase
de **síntesis** que redacta la respuesta final.

| Archivo | Contenido |
|---|---|
| `state.py` | `OrquestadorState(MessagesState)`: estado compartido con `contribuciones`, `decisiones`, `next_agent`, `pasos`, `task_completed` |
| `agents/research_agent.py` | **Investigador**: agente ReAct (`create_react_agent`) con herramientas de consulta: base de pedidos, runbooks y Pinecone |
| `agents/analyst_agent.py` | **Analista**: agente ReAct con herramientas de cómputo: `calcular` (AST seguro), `estadisticas`, `porcentaje`, `validar_pedidos` (esquema Pydantic) |
| `agents/supervisor.py` | **Supervisor**: prompt con rúbrica, salida estructurada (`DecisionLLM`) y topes de parada en código |
| `graph.py` | `StateGraph` principal, nodo de síntesis, arista condicional `enrutar` y CLI |
| `demo_orquestador.ipynb` | Notebook ejecutado que muestra el flujo de delegación paso a paso (con sus salidas) |
| `docs/` | Diagrama (`grafo.png`, `grafo.mmd`) y la salida de una corrida por consola (`corrida_demo.txt`, `corrida_demo.json`) |
| `tests/test_orquestador.py` | Pruebas sin red: flujo completo, contexto acotado, refinamiento, topes y herramientas del analista |

## El grafo

![Grafo del orquestador](docs/grafo.png)

```mermaid
graph TD;
	__start__([__start__]):::first
	supervisor(supervisor)
	investigador(investigador)
	analista(analista)
	sintesis(sintesis)
	__end__([__end__]):::last
	__start__ --> supervisor;
	analista --> supervisor;
	investigador --> supervisor;
	supervisor -.-> analista;
	supervisor -.-> investigador;
	supervisor -.-> sintesis;
	sintesis --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Generado con `graph.get_graph().draw_mermaid()` / `draw_mermaid_png()` (`python graph.py --diagrama`).
Las flechas punteadas son la arista condicional del supervisor: `enrutar(state) -> Literal["investigador",
"analista", "sintesis"]`. LangGraph toma los destinos posibles de ese `Literal`. Los especialistas siempre
vuelven al supervisor y la síntesis va a `END`.

## Cómo ejecutarlo

```powershell
.venv\Scripts\pip install -r requirements.txt
$env:EMBEDDING_PROVIDER = "pinecone"     # el índice manual-atlas tiene embeddings de Pinecone (1024)
.venv\Scripts\python graph.py --provider gemini                        # consulta de demo
.venv\Scripts\python graph.py --provider gemini "¿Qué pedidos demorados hay y qué dice el runbook?"
.venv\Scripts\python graph.py --diagrama                               # regenera docs/grafo.*
.venv\Scripts\python -m pytest tests/test_orquestador.py               # pruebas sin red
```

Sin `PINECONE_API_KEY`, el investigador trabaja igual con las fuentes locales (base de pedidos y runbooks).
La consola muestra cada paso a medida que termina: la decisión del supervisor (destino, rúbrica, razón e
instrucción), el aporte de cada especialista con las herramientas que usó y la respuesta final.

## Por qué una topología jerárquica (supervisor + especialistas)

- **El problema tiene fases con dependencia**: primero hay que conseguir los datos, después calcular y al
  final redactar. Un supervisor central que vuelve a evaluar después de cada aporte permite ese orden y
  también volver atrás (pedir un refinamiento) cuando un aporte no alcanza. En una red de agentes que se
  derivan entre sí (topología *network*), esa decisión quedaría repartida y sería más difícil de cortar.
- **Herramientas acotadas por rol**: el investigador solo lee fuentes y no calcula. El analista solo
  calcula y valida, y no ve las fuentes. Así cada prompt es corto y cada agente elige entre pocas
  herramientas. Además, el analista nunca inventa un dato que el investigador no trajo.
- **Un único punto de control**: la condición de parada, la rúbrica y los topes viven en un solo nodo.
  Así es fácil auditarlos y probarlos. A diferencia de `equipo.py` (Pre-entrega 5, especialistas como
  herramientas del supervisor), acá el ruteo es un `StateGraph` explícito con aristas condicionales, así
  que cada paso queda registrado en el estado.

## Estado compartido (`state.py`)

| Campo | Reducer | Para qué |
|---|---|---|
| `messages` | `add_messages` (heredado) | Consulta del usuario, aporte de cada especialista (`AIMessage` con `name=agente`) y respuesta final (`name="sintesis"`) |
| `contribuciones` | `operator.add` | `{agente, iteracion, instruccion, resultado, herramientas, ok}`: quién aportó qué, en qué vuelta y con qué herramientas |
| `decisiones` | `operator.add` | Bitácora del supervisor: destino, instrucción, razón, rúbrica y si la decisión fue forzada por un tope |
| `advertencias` | `operator.add` | Problemas que la síntesis tiene que informar (rúbrica incompleta, tope alcanzado, LLM caído) |
| `next_agent`, `instruccion_actual` | reemplazo | Última decisión del supervisor: la lee la arista condicional y el especialista |
| `pasos`, `task_completed` | reemplazo | Contador para la condición de parada y bandera de fin |

Como `contribuciones` usa un reducer de suma, un refinamiento **no pisa** el aporte anterior: los dos
quedan registrados (`investigador #1`, `investigador #2`) y `ultimo_aporte()` elige el más reciente.

## Contexto acotado (evitar la contaminación de contexto)

Ningún agente recibe el historial completo:

- **Investigador**: solo la instrucción del supervisor. Si es un refinamiento, también su propio aporte anterior.
- **Analista**: la instrucción y el **último** aporte del investigador (texto final, sin los ToolMessages).
  Si es un refinamiento, también su aporte anterior.
- **Supervisor**: la consulta, un resumen de los aportes (instrucción, herramientas y resultado) y el
  presupuesto restante. No ve las llamadas a herramientas.
- **Síntesis**: la consulta, el último aporte de cada especialista y las advertencias.

Por eso las instrucciones del supervisor tienen que ser autocontenidas, y el prompt se lo exige. El test
`test_contexto_acotado_de_los_especialistas` verifica que la consulta original no llega a los especialistas.

## Validación y condición de parada (sin "supervisor infinito")

1. **Rúbrica en el prompt del supervisor**: antes de cada decisión completa `datos_completos`,
   `calculos_verificados` y `sin_contradicciones`. Solo puede elegir `FINISH` si las tres son verdaderas, y
   el prompt prohíbe pedir refinamientos "por las dudas".
2. **Salida estructurada**: `DecisionLLM.siguiente` es un `Literal["investigador", "analista", "FINISH"]`.
   El LLM no puede devolver un nodo que no existe. `FINISH` se mapea a `sintesis`.
3. **Topes en código**, que no dependen del LLM:
   - `MAX_ITERACIONES = 2` por especialista (un aporte y un refinamiento). Si el supervisor pide una
     tercera intervención, se fuerza la síntesis y la tarea pendiente queda como advertencia.
   - `MAX_PASOS = 6` decisiones del supervisor y `recursion_limit` en el grafo y en cada agente ReAct.
4. **Fallas**: si el supervisor no puede decidir (p. ej. 503 del proveedor, después de 3 intentos), si un
   especialista no termina o si la síntesis falla, el flujo no se cae. Cierra con lo disponible y lo informa.

## Conflictos entre agentes

- **Roles sin solapamiento**: solo el investigador produce datos y solo el analista produce números
  derivados. No puede haber dos versiones del mismo dato generadas por agentes distintos.
- **El analista valida antes de calcular** (`validar_pedidos`). Si los datos faltan o no cumplen el
  esquema, responde `FALTAN DATOS:` o `CONFLICTO:` en vez de completar. La rúbrica del supervisor marca
  `sin_contradicciones = false` y deriva al investigador con el problema concreto.
- **Gana la versión más reciente**: un refinamiento reemplaza al aporte anterior del mismo agente
  (`ultimo_aporte`), pero los dos quedan en `contribuciones` para auditar.
- **La síntesis no arbitra**: usa los números del analista y los datos del investigador tal cual. Si
  quedó algo sin resolver, lo informa en vez de elegir una versión.

## Demo del flujo de delegación

`demo_orquestador.ipynb` (ya ejecutado, con salidas) corre la consulta de demo con Gemini y Pinecone:

> Para el cliente Distribuidora Andina: ¿cuánto suman sus pedidos no cancelados, cuál es el monto
> promedio por pedido y qué porcentaje del total representa su pedido más grande? Si tiene pedidos
> demorados, ¿qué indica el runbook de Atlas para un envío demorado?

| Paso | Supervisor → | Rúbrica (datos / cálculos / sin contradicciones) | Especialista y herramientas |
|---|---|---|---|
| 1 | investigador | ✘ / ✘ / ✔ | `buscar_cliente`, `buscar_manual`, `buscar_pedidos` |
| 2 | analista | ✔ / ✘ / ✔ | `validar_pedidos`, `estadisticas`, `porcentaje` |
| 3 | investigador (refinamiento: buscar mejor el runbook) | ✔ / ✔ / ✔ | `buscar_manual` |
| 4 | sintesis → END | ✔ / ✔ / ✔ | — |

Resultado: $45.400 en pedidos no cancelados, un promedio de $15.133,33 y el pedido más grande (PED-2119,
$20.100) es el 44,27 % del total. Coincide con la base: PED-2102 ($5.760) está cancelado y no se cuenta.
No hay un runbook específico de "envío demorado", así que el investigador lo dice y trae el más cercano
(RB-ATL-101, `ATL-KAFKA-LAG`). La síntesis aclara que no hay datos para saber si el pedido en tránsito
está demorado.

En el paso 3 el LLM marcó las tres condiciones de la rúbrica como verdaderas y aun así pidió un
refinamiento. Esa decisión no es coherente con la regla "las tres en ✔ → FINISH", y el tope de 2
intervenciones por especialista es lo que acota ese tipo de desvío.

Para volver a ejecutar el notebook: abrilo en VS Code o Jupyter con el kernel de `.venv`, o corré
`jupyter nbconvert --execute` si lo tenés instalado.

---

# Pre-entrega 7: API de producción y monitoreo activo

API REST (FastAPI) que expone el orquestador multi-agente de la Pre-entrega 6. Recibe la consulta, la
encola en Redis y devuelve un `job_id` al instante; un pool de workers ejecuta el grafo en segundo plano.
El estado de los jobs y los checkpoints de LangGraph viven en Redis, cada ejecución se traza en Arize
Phoenix y las tareas críticas se pausan hasta que una persona las aprueba.

| Archivo | Contenido |
|---|---|
| `app/main.py` | FastAPI: `POST /tasks`, `GET /tasks/{id}`, `GET /tasks`, `GET /health` |
| `app/graph.py` | El orquestador del M6 + `AsyncRedisSaver`, nodo `clasificar`, conteo de tokens por nodo y aristas al HITL |
| `app/worker.py` | `JobStore` (estado y cola en Redis) y `Worker` (PENDING → RUNNING → WAITING_APPROVAL / DONE / FAILED) |
| `app/hitl.py` | Detección de tareas críticas, nodo `aprobacion_humana` (`interrupt`), nodo `ejecutar_accion` y `POST /tasks/{id}/approve` |
| `app/observability.py` | Init de Phoenix (OpenInference), span raíz por job con `session.id`, decorador `@trazar` |
| `app/config.py` | Variables `APP_*` del `.env` |
| `scripts/prueba_carga.py` | Las 5 peticiones concurrentes, con polling y aprobación de la tarea crítica |
| `scripts/metricas_phoenix.py` | Lee de Phoenix las trazas de la corrida: p95, costo por ejecución y tokens por nodo |
| `tests/test_api.py` | 14 pruebas sin red (fakeredis + LLM guionado) |
| `docker-compose.yml`, `Dockerfile`, `requirements-api.txt` | Redis 8 + Phoenix + API + worker |
| `screenshots/` | Capturas del dashboard de Phoenix |

## Arquitectura

```
cliente ── POST /tasks ──> FastAPI ──(MULTI: HSET job + RPUSH)──> Redis  jobs:queue
   │                         │                                        │ BLMOVE (cola confiable)
   │◄── 202 {job_id} ────────┘                                        ▼
   │                                                    worker 1..5 ── grafo.astream(thread_id=job_id)
   │── GET /tasks/{id} (polling) ──> HGETALL job:{id}        │   checkpoints → Redis (AsyncRedisSaver)
   │                                                         │   spans      → Phoenix (OTLP)
   │── POST /tasks/{id}/approve ──> WATCH/MULTI: WAITING_APPROVAL → PENDING + mensaje "resume"
```

- **Endpoints que no bloquean**: solo hablan con Redis mediante `redis.asyncio`; ninguno ejecuta el grafo.
  `POST /tasks` responde en milisegundos aunque haya 5 grafos corriendo. Lo único síncrono al arrancar
  (conectar Pinecone) va en `asyncio.to_thread`.
- **Workers**: N tareas de asyncio (`APP_WORKERS=5`) en el mismo proceso de la API o, con
  `APP_WORKERS_EN_API=false`, en un proceso aparte (`python -m app.worker`, servicio `worker` del compose,
  escalable con `--scale worker=3`).
- **Cola confiable**: `BLMOVE jobs:queue → jobs:processing:{worker}` en una sola operación. El mensaje se
  borra recién al terminar; si el proceso se cae, al reiniciar devuelve sus mensajes a la cola y el grafo
  **retoma desde el último checkpoint de Redis** (`astream(None, thread_id)`), sin repetir lo ya hecho.
- **Tope de llamadas al LLM** (`APP_LLM_RPM`): un único `InMemoryRateLimiter` (token bucket de LangChain,
  asíncrono) compartido por todos los workers. Con el plan gratis de Gemini (15 llamadas por minuto por
  modelo), la primera prueba de carga sin tope recibió 429 `RESOURCE_EXHAUSTED` en 3 de los 5 jobs (quedaron
  en FAILED con el error, ver `trazas/carga_api_sin_tope_429.json`). Con `APP_LLM_RPM=12` los jobs esperan
  su turno en lugar de fallar.
- **Errores**: cualquier excepción en segundo plano, o superar `APP_JOB_TIMEOUT_S`, deja el job en
  `FAILED` con `{"error": {"tipo", "mensaje"}}`. El cliente que hace polling siempre llega a un estado final.
  Se puede probar con `{"consulta": "...", "simular_falla": true}`.

### Estado en Redis

| Clave | Tipo | Contenido |
|---|---|---|
| `job:{id}` | hash | `status`, `consulta`, `progreso` (último nodo terminado), `intentos`, fechas, `result` / `interrupt` / `error` |
| `jobs:queue` / `jobs:processing:{worker}` | list | mensajes `start` y `resume` |
| `jobs:index` | zset | ids por fecha (para `GET /tasks`) |
| `checkpoint:*`, `checkpoint_write:*` | JSON | checkpoints de LangGraph, uno por paso, indexados por `thread_id` = `job_id` |
| `acciones:{job_id}`, `acciones:log` | string / list | acciones ejecutadas tras la aprobación (simulan el sistema de pagos) |

Jobs y checkpoints expiran a los `APP_TTL_DIAS` (7 por defecto).

## Human-in-the-loop

```
START → clasificar → supervisor ─┬─> investigador / analista ─> (vuelven al supervisor)
                                 ├─> aprobacion_humana ── motivo "costo"  ─┬─ aprobado → sigue
                                 │                                         └─ rechazado → sintesis
                                 └─> sintesis ─┬─> END
                                               └─> aprobacion_humana ── motivo "accion" ─┬─ aprobado → ejecutar_accion → END
                                                                                         └─ rechazado → END
```

El sistema marca una tarea como **crítica** en dos casos:

1. **Herramienta con efectos secundarios**: `clasificar` detecta que la consulta pide reembolsar o cancelar
   un pedido (`PED-XXXX`). El equipo investiga y redacta la respuesta, pero `ejecutar_accion` está
   detrás de `aprobacion_humana`: no hay camino en el grafo que la ejecute sin aprobación.
   "¿Cuánto suman los pedidos no cancelados?" no es crítica: hace falta un verbo de acción y un id de pedido.
2. **Costo alto**: si la tarea ya gastó más de `APP_PRESUPUESTO_TOKENS` tokens y el supervisor quiere
   delegar otra vez, se pide permiso antes de seguir gastando.

`interrupt()` guarda el estado en Redis y corta la ejecución; el job queda en `WAITING_APPROVAL` con el
pedido de aprobación en `interrupt` (motivo, mensaje, monto, respuesta propuesta) y **el worker queda
libre**. `POST /tasks/{id}/approve` encola la reanudación (`Command(resume=decision)`) y responde 202. La
reanudación puede ocurrir horas después o en otro proceso, porque el estado está en Redis. La aprobación
es atómica (WATCH/MULTI): un doble clic no reanuda dos veces, y `ejecutar_accion` es idempotente por job.

## Cómo levantarlo

### 1. Redis 8

`AsyncRedisSaver` usa los módulos JSON y Search, que vienen en Redis 8 (no sirven Redis 7 ni Memurai).
Cualquiera de estas opciones:

```powershell
docker run -d --name redis -p 6379:6379 redis:8                   # con Docker
docker compose up -d redis                                         # o con el compose del repo
```

Sin Docker: crear una base gratuita en [Redis Cloud](https://redis.io/try-free/) (trae JSON y Search) y
copiar su URL en el `.env`: `REDIS_URL=redis://default:<password>@<host>:<puerto>`.

### 2. Phoenix

```powershell
python -m venv .venv-phoenix
.venv-phoenix\Scripts\python -m pip install arize-phoenix
.venv-phoenix\Scripts\python -m phoenix.server.main serve          # http://localhost:6006
```

### 3. La API

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # completar REDIS_URL, GEMINI_API_KEY (o la clave del proveedor elegido)
$env:APP_LLM_PROVIDER = "gemini"; $env:EMBEDDING_PROVIDER = "pinecone"
$env:APP_LLM_RPM = "12"; $env:APP_JOB_TIMEOUT_S = "900"   # plan gratis de Gemini: 15 llamadas/min (ver abajo)
.venv\Scripts\uvicorn app.main:app --port 8000                     # docs en http://localhost:8000/docs
```

Todo junto con Docker: `docker compose up --build` (API en :8000, Phoenix en :6006, worker aparte).

### 4. Probarla a mano

```powershell
$job = Invoke-RestMethod -Method Post http://127.0.0.1:8000/tasks -ContentType application/json `
  -Body '{"consulta": "Reembolsá el pedido PED-2041 de Distribuidora Andina"}'
Invoke-RestMethod http://127.0.0.1:8000/tasks/$($job.job_id)       # PENDING → RUNNING → WAITING_APPROVAL
Invoke-RestMethod -Method Post http://127.0.0.1:8000/tasks/$($job.job_id)/approve -ContentType application/json `
  -Body '{"aprobado": true, "revisor": "valeria"}'
Invoke-RestMethod http://127.0.0.1:8000/tasks/$($job.job_id)       # DONE, result.resultado_accion.estado = "ejecutada"
```

### 5. Las 5 peticiones concurrentes

```powershell
.venv\Scripts\python scripts\prueba_carga.py          # 5 POST a la vez, polling, aprueba la tarea crítica
.venv\Scripts\python scripts\metricas_phoenix.py      # p95, costo por ejecución y tokens por nodo según Phoenix
```

En Phoenix (proyecto `api-orquestador`): la vista de trazas muestra el costo de cada ejecución (Phoenix lo
calcula con los tokens de entrada y salida y su tabla de precios por modelo) y la latencia P50/P95/P99;
la pestaña *Sessions* agrupa por `job_id` la ejecución inicial y la reanudación tras la aprobación.

### Pruebas sin red

```powershell
.venv\Scripts\python -m pytest tests/test_api.py
```

Redis se reemplaza por `fakeredis` y el LLM por modelos guionados; el grafo, los agentes, el worker, el
`JobStore` y el HITL son los reales. Cubren: el ciclo PENDING → RUNNING → DONE, el paso a FAILED por
excepción y por timeout, la recuperación de mensajes de un worker caído, 5 jobs concurrentes sin mezclar
sus conteos de tokens, la aprobación y el rechazo de una acción, el presupuesto de tokens (aprobado y
rechazado), el doble clic en aprobar y los endpoints por HTTP. El checkpointer de las pruebas es
`InMemorySaver` porque fakeredis no implementa los módulos de Redis 8.

## Resultados: 5 peticiones concurrentes (17/12/2026, Gemini `gemini-3.5-flash-lite`, Redis Cloud 8.8)

`scripts/prueba_carga.py` envió las 5 consultas a la vez. Las 5 terminaron en `DONE`; la del reembolso pasó por
`WAITING_APPROVAL`, el script la aprobó por HTTP y el grafo siguió desde el checkpoint de Redis hasta
`ejecutar_accion`. Datos crudos: `trazas/carga_api.json` (cliente) y `trazas/carga_phoenix.json` (Phoenix).

| # | Consulta | Tokens | Costo (USD) | Latencia del grafo |
|---|---|---|---|---|
| 1 | Distribuidora Andina: total y promedio | 13.164 | 0,00636 | 232,0 s |
| 2 | Ferretería Los Andes: demorados + runbook | 24.213 | 0,01044 | 238,1 s |
| 3 | Cliente 103: pedidos por estado y % | 11.256 | 0,00585 | 165,2 s |
| 4 | Alerta ATL-GW-429 | 6.157 | 0,00368 | 93,2 s |
| 5 | Reembolso PED-2041 (HITL: 2 trazas) | 15.077 | 0,00761 | 111,0 s (107 s + 4 s tras aprobar) |

**Métricas del dashboard de Phoenix** (proyecto `api-orquestador`):

- **Costo por ejecución**: Phoenix lo calcula con los tokens de entrada y salida de cada span LLM y su tabla
  de precios (`gemini-3.5-flash-lite`: USD 0,30 / 2,50 por millón). Total de la corrida **USD 0,0339**
  (63.972 tokens de entrada, 5.895 de salida), en promedio **USD 0,0068 por ejecución**. Columna *total
  cost* en `screenshots/01_…png` y gráfico *Cost* en `screenshots/02_…png`.
- **Latencia p95**: **236,89 s** (p50 165,18 s, máx. 238,10 s), en el gráfico *Trace latency* de
  `screenshots/02_…png`. `metricas_phoenix.py` da 238,1 s porque usa el rango más cercano sin interpolar.

**Lectura de las trazas:**

- **El investigador es el nodo más caro**: 38.887 de los 69.867 tokens (56 %) y 415 s de los ~815 s de nodo
  sumados. Es un agente ReAct: cada herramienta (`buscar_cliente`, `buscar_pedidos`, `buscar_manual` con
  Pinecone) es otra vuelta al LLM con todo el historial del agente. En la consulta 2 consumió 20.404 tokens
  él solo: el supervisor le pidió un refinamiento porque no había traído el runbook, y entre las dos
  intervenciones llamó 3 veces a `buscar_manual` buscando un runbook de "envío demorado" que no existe
  (`screenshots/03_…png`). Le siguen el analista (13.628) y el supervisor (13.529 en 14 decisiones).
- **La latencia está en la espera de cuota, no en el cómputo**: una consulta parecida a la 1, ejecutada sola, tardó 24 s. En la
  carga, las 46 llamadas al LLM pasan por el tope de 12 por minuto (`APP_LLM_RPM`, por la cuota gratuita de
  Gemini), y eso son ~4 minutos para la última. Los spans `ChatGoogleGenerativeAI` duran 25–80 s mientras
  que su HTTP hijo dura menos de 1 s: el resto es la espera del rate limiter. Con un plan pago (sin tope),
  la latencia volvería a ser la de un job solo.
- **Encolar no se ve afectado**: `POST /tasks` respondió en menos de 1 s en las 5 peticiones (Redis Cloud
  está en otra región), con los 5 grafos corriendo.
- **HITL**: la sesión del job 5 (`screenshots/04_…png`) tiene dos trazas: `job.start` termina con el pedido
  de aprobación (reembolso de $12.800) y `job.resume`, dos minutos después, ejecuta la acción en 4 s sin
  llamar al LLM.
- **FAILED**: `screenshots/05_…png` muestra un job con `simular_falla=true`: el span queda en error con la
  excepción y el job en `FAILED` en Redis. En la primera corrida sin tope de llamadas, 3 jobs recibieron 429 de
  Gemini y también terminaron en `FAILED` con el error (`trazas/carga_api_sin_tope_429.json`).

| Captura | Qué muestra |
|---|---|
| `screenshots/01_trazas_costo_y_latencia_por_ejecucion.png` | Las 6 trazas de la corrida con latencia, tokens y costo por ejecución |
| `screenshots/02_metricas_latencia_p95_y_costo.png` | Pestaña Metrics: percentiles de latencia (p95) y costo estimado en USD |
| `screenshots/03_traza_detalle_nodos_del_grafo.png` | Una traza abierta: job → orquestador → supervisor / investigador → LLM → HTTP |
| `screenshots/04_sesion_hitl_pausa_y_reanudacion.png` | La sesión del reembolso: pausa por aprobación y reanudación |
| `screenshots/05_traza_job_failed.png` | Un job que falla: span en error y excepción registrada |
