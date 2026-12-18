# Pruebas de punta a punta y trazas en Phoenix

Seis pruebas corridas el 18/12/2026 contra servicios reales: la API (`uvicorn`, 5 workers), Redis 8.8
(cola de jobs + checkpointer `AsyncRedisSaver`), Pinecone (`manual-atlas`, namespace `manual-atlas-v1`),
Gemini (`gemini-3.5-flash-lite`, tope de 12 llamadas por minuto) y Arize Phoenix (proyecto `intelligence-system`).

```bash
python scripts/pruebas_e2e.py fase1     # pruebas 1, 2, 3, 5 y 6, en paralelo
# reiniciar la API (se cortó el proceso de uvicorn y se levantó uno nuevo)
python scripts/pruebas_e2e.py fase2     # prueba 4
```

Resultado: **6/6 OK, 26/26 checks**. El detalle de cada job (respuesta, tokens, herramientas, agentes,
duración) está en [`pruebas_e2e.json`](pruebas_e2e.json).

| # | Prueba | Qué se verificó | Duración | Tokens | Captura |
|---|---|---|---|---|---|
| 1 | RAG | `buscar_manual` (BM25 + Pinecone) encuentra el runbook RB-ATL-102 y la respuesta lo cita | 76 s | 7.436 | [02](02_p1_rag_traza_buscar_manual.png) |
| 2 | Delegación multi-agente | Supervisor → investigador → analista → síntesis, cierre sin topes forzados, total correcto ($45.400) | 220 s | 17.806 | [03](03_p2_delegacion_supervisor_investigador_analista.png) |
| 3 | Conversación multi-turno | 409 si llega un mensaje con el turno en curso; el turno 2 resuelve "esos pedidos" (PED-2033, 41,38 %) | 242 s | 32.045 | [04](04_p3_p4_conversacion_3_turnos_sesion.png) |
| 4 | Persistencia tras reinicio | Con un proceso nuevo, `GET /conversations/{id}` devuelve los 2 turnos desde Redis y el turno 3 recuerda el cliente y el total | 18 s | 1.632 | [04](04_p3_p4_conversacion_3_turnos_sesion.png) |
| 5 | Human-in-the-loop | El reembolso de PED-2041 pausa en `WAITING_APPROVAL`; doble aprobación simultánea → 202 + 409; se ejecuta una sola vez | 191 s | 12.821 | [05](05_p5_hitl_pausa_y_reanudacion_sesion.png) |
| 6 | Errores controlados | 422 con consulta vacía o campos extra, 404 con job inexistente, falla en el grafo → `FAILED` con el error | 4 s | — | [06](06_p6_job_failed_traza_error.png) |

Las pruebas de la fase 1 corrieron en paralelo y compartieron el tope de 12 llamadas por minuto de Gemini,
por eso las duraciones incluyen espera de cupo.

## Capturas

**01 · Todas las trazas del proyecto** (8 jobs: 7 OK y la falla simulada en rojo, con latencia por percentil)

![Trazas del proyecto](01_proyecto_trazas_latencia_y_costo.png)

**02 · Prueba 1, RAG:** árbol de spans `job.start → orquestador_api → clasificar → supervisor → investigador →
agente_investigador → tools → buscar_manual → EnsembleRetriever`, con tokens y costo por llamada al LLM

![Traza RAG](02_p1_rag_traza_buscar_manual.png)

**03 · Prueba 2, delegación:** el supervisor decide investigador y después analista; a la derecha, las
decisiones y los tokens por nodo

![Traza de delegación](03_p2_delegacion_supervisor_investigador_analista.png)

**04 · Pruebas 3 y 4, conversación:** la sesión de Phoenix agrupa los 3 turnos de la misma conversación; el
turno 3 corrió en el proceso nuevo, después del reinicio

![Sesión de la conversación](04_p3_p4_conversacion_3_turnos_sesion.png)

**05 · Prueba 5, human-in-the-loop:** la misma sesión tiene la ejecución que se pausa (`job.start`, con el
pedido de aprobación) y la reanudación (`job.resume`, con la decisión del revisor)

![Sesión HITL](05_p5_hitl_pausa_y_reanudacion_sesion.png)

**06 · Prueba 6, falla:** el span raíz queda en `Error` con la excepción registrada

![Traza con error](06_p6_job_failed_traza_error.png)
