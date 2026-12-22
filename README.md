# Atlas Intelligence

**Plataforma de orquestación multiagente con aprobación humana.** Un equipo de agentes de IA que
investiga, calcula y responde sobre los datos de la empresa, y pide permiso antes de actuar.

> Sistema de orquestación multiagente asíncrono, con RAG híbrido (BM25 + vectorial), memoria
> conversacional persistente, control humano en el circuito (*human-in-the-loop*) y observabilidad de
> punta a punta con OpenTelemetry. Proyecto final "Sistema Intelligence de grado de producción" del
> curso AI Engineering de Coderhouse.

**Demo en vivo:** https://atlas-intelligence-omega.vercel.app: la interfaz real servida como sitio estático.
No tiene modelo conectado: reproduce, con los mismos estados que un job de verdad, turnos reales que el sistema
resolvió (búsqueda en el manual, delegación entre agentes, memoria de 3 turnos y reembolso con aprobación
humana). Se arma con `python demo/construir.py` (ver [`demo/`](demo/)).

**Arquitectura en un párrafo.** Una API **FastAPI** totalmente asíncrona recibe mensajes de una
conversación y los encola en **Redis**. Cada mensaje es un *turno*: un worker lo ejecuta sobre un
**grafo de LangGraph**. En ese grafo, un **Supervisor** (LLM con salida estructurada) delega en dos
especialistas ReAct: el **Investigador**, que hace RAG híbrido (BM25 + **Pinecone**) sobre el manual
técnico y consulta la base de pedidos, y el **Analista**, que calcula con herramientas deterministas.
Una **Síntesis** redacta la respuesta citando fuentes. El estado del grafo se guarda en cada paso con
`AsyncRedisSaver`, así que una conversación sigue donde estaba aunque se reinicie el servidor (`thread_id` =
conversación). Las acciones con efectos secundarios (reembolsos, cancelaciones) y los turnos que superan
el presupuesto de tokens pausan el grafo con `interrupt()` hasta que una persona aprueba por HTTP. Todas
las entradas y salidas, de la API y de cada herramienta de los agentes, son modelos **Pydantic**. Cada
turno queda trazado en **Arize Phoenix**: un span por nodo, agente, herramienta y llamada al LLM, con
tokens y costo.

```bash
cp .env.example .env     # completar la clave del LLM y PINECONE_API_KEY
./run.sh                 # Windows: .\run.ps1
```

**Interfaz** http://localhost:8000/ui/ · **API** http://localhost:8000/docs · **Trazas** http://localhost:6006

![Interfaz: inicio](docs/interfaz_inicio.png)

---

## Contenido

1. [Grafo de agentes](#1-grafo-de-agentes)
2. [Arquitectura de servicios](#2-arquitectura-de-servicios)
3. [Despliegue local en un comando](#3-despliegue-local-en-un-comando)
4. [Uso: interfaz y API](#4-uso-interfaz-y-api)
5. [Persistencia y conversaciones](#5-persistencia-y-conversaciones)
6. [Validación con Pydantic y todo async](#6-validación-con-pydantic-y-todo-async)
7. [Observabilidad: las 6 pruebas en Phoenix](#7-observabilidad-las-6-pruebas-en-phoenix)
8. [Pruebas](#8-pruebas)
9. [Variables de entorno](#9-variables-de-entorno)
10. [Estructura del repositorio](#10-estructura-del-repositorio)
11. [Decisiones técnicas y límites](#11-decisiones-técnicas-y-límites)
12. [Cumplimiento de la consigna](#12-cumplimiento-de-la-consigna)

---

## 1. Grafo de agentes

Un turno de la conversación recorre este grafo (`src/intelligence/graph/builder.py`). GitHub dibuja el
diagrama; la misma figura está en [`docs/grafo.png`](docs/grafo.png) y su fuente en [`docs/grafo.mmd`](docs/grafo.mmd).

```mermaid
flowchart TD
    inicio(["Mensaje del usuario<br/>(un turno de la conversación)"]) --> clasificar
    clasificar["<b>clasificar</b><br/>abre el turno y detecta<br/>reembolsos / cancelaciones"] --> supervisor
    supervisor{{"<b>Supervisor</b> · LLM con salida estructurada<br/>elige el siguiente paso<br/>topes: 6 decisiones · 2 intervenciones por agente"}}

    supervisor -- "faltan datos" --> investigador
    supervisor -- "faltan cálculos" --> analista
    supervisor -- "FINISH" --> sintesis
    supervisor -- "el turno supera el<br/>presupuesto de tokens" --> aprobacion

    investigador["<b>Investigador</b> · agente ReAct<br/>buscar_manual (BM25 + Pinecone)<br/>consultar_runbook · buscar_cliente<br/>buscar_pedidos · detalle_pedido"] -- "aporte" --> supervisor
    analista["<b>Analista</b> · agente ReAct<br/>calcular · estadisticas<br/>porcentaje · validar_pedidos"] -- "aporte" --> supervisor

    sintesis["<b>Síntesis</b><br/>respuesta final con fuentes<br/>+ historial de la conversación"]
    sintesis -- "sin acción sensible" --> fin
    sintesis -- "reembolso / cancelación<br/>de un pedido existente" --> aprobacion

    aprobacion[/"<b>aprobacion_humana</b><br/>interrupt() · el job queda en WAITING_APPROVAL<br/>hasta POST /tasks/{id}/approve"/]
    aprobacion -- "aprueba la acción" --> ejecutar
    aprobacion -- "rechaza la acción" --> fin
    aprobacion -- "aprueba más tokens:<br/>sigue el agente elegido" --> investigador
    aprobacion -. "aprueba más tokens" .-> analista
    aprobacion -- "rechaza más tokens" --> sintesis

    ejecutar["<b>ejecutar_accion</b><br/>idempotente por job_id"] --> fin
    fin(["Fin del turno<br/>estado guardado en Redis (AsyncRedisSaver)"])

    classDef llm fill:#EEE8FC,stroke:#9C88E4,color:#2E2752
    classDef agente fill:#E3EDFB,stroke:#7FA6E0,color:#2E2752
    classDef calculo fill:#E4F4EC,stroke:#6DBB98,color:#2E2752
    classDef humano fill:#FCEEF2,stroke:#E3A9B8,color:#2E2752
    classDef borde fill:#FBF8F4,stroke:#B9B3CC,color:#2E2752
    class supervisor,sintesis llm
    class investigador agente
    class analista calculo
    class aprobacion,ejecutar humano
    class inicio,fin,clasificar borde
```

| Nodo | Qué hace | Código |
|---|---|---|
| `clasificar` | Abre el turno: reinicia la memoria de trabajo del turno (aportes, decisiones, tokens) sin tocar el historial, y detecta con reglas si la consulta pide un reembolso o una cancelación | `graph/builder.py`, `graph/hitl.py` |
| `supervisor` | LLM con salida estructurada (`siguiente`, `razon`, `instruccion`). Ve los últimos 3 turnos de la conversación. El código hace cumplir los topes aunque el LLM elija otra cosa (`forzada=True`) | `agents/supervisor.py` |
| `investigador` | Agente ReAct (`create_agent`). `buscar_manual` hace búsqueda híbrida BM25 + Pinecone (`EnsembleRetriever`, async); las demás herramientas leen la base de pedidos y los runbooks | `agents/researcher.py`, `agents/tools.py`, `rag/retriever.py` |
| `analista` | Agente ReAct con herramientas deterministas: el LLM no hace cuentas | `agents/analyst.py` |
| `sintesis` | Redacta la respuesta solo con los aportes, cita las fuentes entre corchetes y agrega el turno al historial | `graph/orchestrator.py` |
| `aprobacion_humana` | `interrupt()` con un `PedidoAprobacion`. Se reanuda con `Command(resume=Decision)` | `graph/hitl.py` |
| `ejecutar_accion` | Ejecuta la acción aprobada una sola vez (clave de idempotencia por `job_id` en Redis) | `graph/hitl.py` |

## 2. Arquitectura de servicios

```mermaid
flowchart LR
    ui["Interfaz web<br/>/ui (HTML + JS)"] -->|HTTP| api
    cli["curl / scripts"] -->|HTTP| api
    api["<b>FastAPI</b><br/>valida con Pydantic<br/>solo encola y lee"] -->|"RPUSH jobs:queue<br/>hashes job:* y conv:*"| redis[("<b>Redis 8</b><br/>cola de jobs · conversaciones<br/>checkpoints de LangGraph")]
    worker["<b>Workers</b> (asyncio)<br/>BLMOVE: cola confiable<br/>ejecutan el grafo"] -->|"AsyncRedisSaver"| redis
    redis --> worker
    worker -->|"ainvoke / astream"| llm["LLM<br/>Gemini · Claude · OpenAI"]
    worker -->|"IndexAsyncio"| pinecone[("Pinecone<br/>manual-atlas")]
    api -. OTLP .-> phoenix["<b>Arize Phoenix</b><br/>trazas, tokens y costo"]
    worker -. OTLP .-> phoenix
```

- La API nunca ejecuta el grafo: encola y responde `202`, así el event loop queda libre. Los workers corren
  como tareas de asyncio dentro de la API (modo local) o en un proceso aparte (`python -m intelligence.worker`,
  así es en Docker y se puede escalar con `--scale worker=3`).
- La cola es confiable: `BLMOVE` pasa el job a una lista de "en proceso". Si un worker muere a mitad de un turno,
  el job se recupera al reiniciar y LangGraph sigue desde el último checkpoint en vez de repetir lo hecho.

## 3. Despliegue local en un comando

Requisitos: **Docker** (recomendado) o **Python 3.12+** con un **Redis 8** accesible (local o Redis Cloud;
hacen falta los módulos JSON y Search que trae Redis 8). Claves: la del LLM elegido y la de Pinecone.

```bash
git clone https://github.com/valeriaecheverry21/Orquestador-concurrente-de-modelos.git
cd Orquestador-concurrente-de-modelos
git checkout entrega-final
cp .env.example .env      # completar GEMINI_API_KEY (u otra) y PINECONE_API_KEY
./run.sh                  # Windows (PowerShell): .\run.ps1
```

`run.sh` / `run.ps1` eligen solos:

| Modo | Qué levanta |
|---|---|
| **Docker** (`./run.sh --docker`, o `docker compose up --build`) | `redis:8` con volumen y AOF · `phoenix` · `ingesta` (tarea de una sola vez) · `api` con healthcheck · `worker`. La API y el worker arrancan cuando la ingesta termina bien |
| **Local** (`./run.sh --local`) | Crea `.venv` con Python 3.12+, instala el paquete, verifica Redis y sus módulos, carga el índice si falta y levanta la API con 5 workers adentro. Avisa si Phoenix no responde |

La carga del índice (`python -m intelligence.rag.ingest --si-falta`) es idempotente: si el namespace ya tiene
exactamente esos chunks no regenera embeddings, y sin `PINECONE_API_KEY` termina sin error.

## 4. Uso: interfaz y API

### Interfaz web (`/ui`)

La API sirve una interfaz propia, sin dependencias ni build. Muestra la lista de conversaciones (sale de Redis),
el progreso del turno en vivo, la ruta de agentes que eligió el supervisor, las fuentes citadas, las
herramientas, los tokens por agente y una tarjeta para aprobar o rechazar las acciones sensibles. Mora, la osita polar
que hace de mascota, cambia de cara según el estado del turno: curiosa (en cola o esperando aprobación), concentrada
(trabajando), contenta (listo) o sobrecargada (falló).

![Interfaz: conversación](docs/interfaz_conversacion.png)

### Endpoints

Documentación interactiva (OpenAPI) en `/docs`. Todos declaran `response_model`.

| Método y ruta | Respuesta | Qué hace |
|---|---|---|
| `POST /conversations` | `201 ConversacionCreada` | Crea una conversación; si trae `mensaje`, encola el primer turno |
| `POST /conversations/{id}/messages` | `202 JobAceptado` · `404` · `409` | Encola un turno. `409` si la conversación tiene un turno en curso |
| `GET /conversations/{id}` | `ConversacionDetalle` | Datos e historial, leído del checkpointer |
| `GET /conversations` | `list[Conversacion]` | Últimas conversaciones |
| `POST /tasks` | `202 JobAceptado` | Consulta suelta de un turno |
| `GET /tasks/{id}` | `Job` | `PENDING` · `RUNNING` · `WAITING_APPROVAL` · `DONE` · `FAILED`, con el resultado validado |
| `GET /tasks` | `list[JobResumen]` | Últimos jobs |
| `POST /tasks/{id}/approve` | `202 AprobacionAceptada` · `404` · `409` | Decisión humana (`aprobado`, `revisor`, `comentario`) |
| `GET /health` | `Health` | Redis, workers, cola y URL de Phoenix |

```bash
# 1) primer turno
curl -s -X POST localhost:8000/conversations -H 'Content-Type: application/json' \
     -d '{"mensaje": "¿Cuántos pedidos tiene Ferretería Los Andes y cuánto suman los no cancelados?"}'
# → {"conversacion": {"conversation_id": "c0e4…", …}, "job": {"job_id": "…", "status": "PENDING", …}}

# 2) consultar hasta DONE
curl -s localhost:8000/tasks/<job_id>

# 3) seguir la conversación: "esos pedidos" se resuelve con el turno anterior
curl -s -X POST localhost:8000/conversations/<conversation_id>/messages -H 'Content-Type: application/json' \
     -d '{"mensaje": "¿Y cuál de esos pedidos es el más caro?"}'

# 4) una acción sensible queda en WAITING_APPROVAL hasta que alguien decide
curl -s -X POST localhost:8000/tasks/<job_id>/approve -H 'Content-Type: application/json' \
     -d '{"aprobado": true, "revisor": "ana", "comentario": "verificado"}'
```

## 5. Persistencia y conversaciones

- **Checkpointer:** `AsyncRedisSaver` (`langgraph-checkpoint-redis`). El `thread_id` es el `conversation_id`;
  cada mensaje es un job con su propio `job_id`. Probado con un reinicio real del proceso (prueba 4): el
  historial sale de Redis y el turno 3 recuerda el cliente y el total del turno 1.
- **Memoria de conversación vs. memoria del turno:** `historial` se acumula entre turnos. En cambio, los aportes,
  las decisiones, las advertencias y los tokens usan un reducer (`por_turno`) que `clasificar` reinicia al
  abrir cada turno. Así el presupuesto de tokens y los topes del supervisor son por turno, y el supervisor ve
  solo los últimos 3 turnos resumidos.
- **Un turno a la vez:** `POST /conversations/{id}/messages` responde `409` si el último turno sigue abierto
  (`WATCH`/`MULTI` en Redis, sin carreras).
- **Reintentos sin duplicar:** el `job_id` y el id del `HumanMessage` quedan en el estado. Si un worker retoma
  un job ya empezado, reanuda desde el checkpoint en lugar de agregar el mensaje otra vez.
- Jobs, conversaciones y checkpoints vencen a los `APP_TTL_DIAS` (7 por defecto).

## 6. Validación con Pydantic y todo async

- **API:** pedidos con `extra="forbid"` y límites de largo (`api/schemas.py`); toda respuesta con
  `response_model`. Un pedido inválido recibe `422`.
- **Agentes:** cada herramienta declara `args_schema` (entrada) y devuelve un modelo de salida
  (`agents/contracts.py`). El supervisor responde con salida estructurada.
- **Dominio:** el worker valida el resultado de cada turno (`ResultadoTurno`) y cada pedido de aprobación
  (`PedidoAprobacion`) antes de guardarlos (`schemas.py`). Si el grafo produce algo fuera de contrato, el
  error se ve en el borde y no le llega al cliente.
- **Configuración:** `pydantic-settings` con tipos y rangos (`config.py`). Los modelos y el índice de Pinecone
  no tienen valor por defecto en el código: si falta la variable, se avisa cuál.
- **Async de punta a punta:** LLM con `ainvoke`/`astream`, Pinecone con `PineconeAsyncio`/`IndexAsyncio`,
  Redis con `redis.asyncio` y checkpointer async. Un test recorre el AST de todo `src/` y falla si una función
  `async def` hace una llamada bloqueante (`invoke`, `time.sleep`, `requests`, `to_thread`, …).

## 7. Observabilidad: las 6 pruebas en Phoenix

OpenInference instrumenta LangChain/LangGraph y exporta por OTLP a Phoenix. Cada ejecución de un job abre un
span raíz (`job.start` o `job.resume`) cuyo `session.id` es la conversación. Así, la pestaña *Sessions* de
Phoenix muestra todos los turnos juntos y también la pausa y la reanudación de una aprobación.

Seis pruebas de punta a punta contra servicios reales (Redis 8.8, Pinecone, Gemini y Phoenix), con el script
[`scripts/pruebas_e2e.py`](scripts/pruebas_e2e.py). Resultado: **6/6 OK, 26/26 comprobaciones**.
Detalle y todas las capturas en [`docs/trazas/`](docs/trazas/README.md).

| # | Prueba | Evidencia |
|---|---|---|
| 1 | RAG: `buscar_manual` encuentra el runbook y la respuesta lo cita | [traza](docs/trazas/02_p1_rag_traza_buscar_manual.png) |
| 2 | Delegación: supervisor → investigador → analista → síntesis, total correcto | [traza](docs/trazas/03_p2_delegacion_supervisor_investigador_analista.png) |
| 3 | Conversación multi-turno: resuelve "esos pedidos" y devuelve `409` si hay un turno en curso | [sesión](docs/trazas/04_p3_p4_conversacion_3_turnos_sesion.png) |
| 4 | Persistencia: reinicio real del proceso y el turno 3 recuerda el turno 1 | [sesión](docs/trazas/04_p3_p4_conversacion_3_turnos_sesion.png) |
| 5 | Human-in-the-loop: pausa, doble aprobación simultánea (`202` + `409`) y ejecución única | [sesión](docs/trazas/05_p5_hitl_pausa_y_reanudacion_sesion.png) |
| 6 | Errores: `422`, `404` y una falla en el grafo que deja el job en `FAILED` | [traza](docs/trazas/06_p6_job_failed_traza_error.png) |

![Traza de la prueba 2 en Phoenix](docs/trazas/03_p2_delegacion_supervisor_investigador_analista.png)

![Sesión de la conversación de 3 turnos](docs/trazas/04_p3_p4_conversacion_3_turnos_sesion.png)

## 8. Pruebas

```bash
pip install -e ".[dev]"
pytest                                   # 90 tests sin red: fakeredis, InMemorySaver y modelos guionados
python scripts/pruebas_e2e.py fase1      # pruebas de punta a punta (necesita la API corriendo)
# reiniciar la API y después:
python scripts/pruebas_e2e.py fase2
```

| Archivo | Cubre |
|---|---|
| `test_conversaciones.py` | Multi-turno, reinicio simulado, `409`, reintentos idempotentes, flujo HTTP, `422`/`404`, contratos de salida en OpenAPI, interfaz servida |
| `test_api.py` | Cola confiable, workers, timeout, recuperación de jobs, aprobación humana |
| `test_async_y_config.py` | Auditoría AST de llamadas bloqueantes, `Settings`, variables obligatorias |
| `test_orquestador.py` | Supervisor, topes, refinamientos y síntesis |
| `test_tools.py` | Herramientas de los agentes y sus contratos |
| `test_rag_system.py`, `test_chain.py`, `test_clients.py` | RAG híbrido, cadena RAG y cliente LLM asíncrono |

## 9. Variables de entorno

Plantilla completa en [`.env.example`](.env.example). `.env` está en `.gitignore`.

| Variable | Obligatoria | Uso |
|---|---|---|
| `LLM_PROVIDER` | sí | `gemini` · `anthropic` · `openai` |
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | la del proveedor | Clave del LLM |
| `GEMINI_MODEL` / `ANTHROPIC_MODEL` / `OPENAI_MODEL` | la del proveedor | Modelo (sin valor por defecto en el código) |
| `PINECONE_API_KEY` | para RAG | Vector DB |
| `INDEX_NAME`, `PINECONE_NAMESPACE` | sí | Índice y namespace del manual |
| `EMBEDDING_PROVIDER` | no | `pinecone` (multilingual-e5-large, 1024 dim) · `openai` · `local` |
| `REDIS_URL` | no | Redis 8 (por defecto `redis://127.0.0.1:6379`; Docker lo fija solo) |
| `PHOENIX_URL`, `PHOENIX_PROYECTO` | no | Destino de las trazas y nombre del proyecto |
| `APP_LLM_RPM` | no | Tope de llamadas por minuto al LLM (Gemini gratis: 12) |
| `APP_WORKERS`, `APP_WORKERS_EN_API` | no | Workers concurrentes y si corren dentro de la API |
| `APP_JOB_TIMEOUT_S`, `APP_PRESUPUESTO_TOKENS`, `APP_TTL_DIAS` | no | Timeout por job, presupuesto de tokens por turno, vida de los datos |

## 10. Estructura del repositorio

```
src/intelligence/
  api/            main.py (FastAPI), schemas.py (contratos HTTP), static/ (interfaz web)
  graph/          builder.py (grafo de la API), orchestrator.py (síntesis y grafo base), hitl.py, state.py
  agents/         supervisor.py, researcher.py, analyst.py, tools.py, contracts.py (Pydantic de herramientas)
  rag/            retriever.py (BM25 + Pinecone async), ingest.py, index.py, config.py, evaluate.py
  llm/            client.py (cliente LLM async unificado), chains.py, schemas.py
  observability/  instrumentation.py (OpenInference → Phoenix), tracing.py (spans por job), analysis.py
  worker.py       cola confiable en Redis y ejecución del grafo
  conversations.py, schemas.py, config.py, paths.py
data/             manual técnico de Atlas (4 .md + runbooks.json), lo que se indexa en Pinecone
datos_agente/     base de pedidos y golden set de evaluación del RAG
docs/             grafo.mmd/png, capturas de la interfaz y trazas/ (evidencia de las 6 pruebas)
scripts/          pruebas_e2e.py, prueba_carga.py, metricas_phoenix.py
tests/            90 tests sin red
run.sh, run.ps1, docker-compose.yml, Dockerfile, pyproject.toml (Python ≥ 3.12), .python-version
```

## 11. Decisiones técnicas y límites

- **Supervisor con topes en código.** El LLM decide, pero el código impone 6 decisiones por turno y 2
  intervenciones por especialista. Si los ignora, la decisión queda marcada `forzada` y se ve en la traza.
- **Cálculos fuera del LLM.** El analista solo combina herramientas deterministas, y la síntesis tiene
  prohibido recalcular.
- **Aprobación humana para lo irreversible.** La detección de acciones es por reglas (no por LLM), así que
  una acción nunca se ejecuta por una alucinación. La ejecución es idempotente aunque el job se reintente.
- **API y ejecución separadas por una cola.** Turnos largos (minutos con un LLM limitado por cuota) no
  bloquean la API, sobreviven a reinicios y escalan agregando workers.
- **RAG híbrido.** BM25 encuentra códigos exactos (`ATL-GW-429`) y Pinecone la semántica. El corpus de BM25 se
  descarga de Pinecone al arrancar, así hay una sola fuente de verdad.
- **Límites conocidos.** Con el plan gratis de Gemini (15 llamadas/min) un turno con los dos especialistas
  tarda entre 1 y 4 minutos; `APP_LLM_RPM` evita los errores 429. La base de pedidos es un JSON de demo y
  la "ejecución" de un reembolso registra la acción en Redis, no mueve dinero.

## 12. Cumplimiento de la consigna

| Requisito | Dónde |
|---|---|
| Integración de las pre-entregas en una estructura unificada | Paquete `src/intelligence/` por capas (cliente LLM, RAG, agentes, grafo, API, observabilidad) |
| Comunicación async con LLM y bases de datos | §6; auditoría AST en `tests/test_async_y_config.py` |
| Checkpointer de LangGraph: la conversación sobrevive a reinicios | §5; prueba 4 con reinicio real |
| Pydantic en API y herramientas de agentes | §6; `api/schemas.py`, `agents/contracts.py`, `schemas.py` |
| ≥ 5 pruebas con trazas visibles en Phoenix y capturas en el repo | §7; 6 pruebas, capturas en `docs/trazas/` |
| README con diagrama del grafo | §1 (Mermaid y `docs/grafo.png`) |
| Despliegue local con un solo comando | §3; `./run.sh`, `.\run.ps1` o `docker compose up --build` |
| Python 3.12, dependencias declaradas, sin secretos en el código | `pyproject.toml` (`requires-python >= 3.12`), `.python-version`, `.env.example`; `.env` nunca se subió |

El repositorio se construyó por pre-entregas: la rama `main` conserva la pre-entrega 7 y el historial de git
las anteriores. Esta rama (`entrega-final`) es el ensamblado y refactor final.
