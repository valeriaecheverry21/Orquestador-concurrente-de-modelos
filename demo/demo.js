/* Atlas Intelligence · modo demo.
 *
 * La demo pública no tiene backend: este script se carga antes que app.js y reemplaza `fetch` para las rutas
 * de la API. Responde con conversaciones y turnos REALES que el sistema generó (exportados de Redis a
 * datos.json) y, cuando alguien hace una pregunta nueva, reproduce el turno grabado más parecido con los
 * mismos estados que pasa un job de verdad: en cola → agentes trabajando → (aprobación humana) → terminado.
 * Lo que se crea en la demo queda en el localStorage del navegador.
 */
(function () {
  "use strict";

  const REPO = "https://github.com/valeriaecheverry21/Orquestador-concurrente-de-modelos/tree/entrega-final";
  const CLAVE = "atlas.demo.v1";
  const PASO_MS = 1800;            // duración simulada de cada nodo del grafo
  const fetchReal = window.fetch.bind(window);
  const datosListos = fetchReal("datos.json").then((r) => r.json());

  // ------------------------------------------------------------------ estado (grabado + lo creado acá)

  let mem = null;
  async function estado() {
    if (mem) return mem;
    const datos = await datosListos;
    const guardado = JSON.parse(localStorage.getItem(CLAVE) || "null");
    mem = guardado || { conversaciones: [], jobs: {} };
    mem.datos = datos;
    const propias = new Set(mem.conversaciones.map((c) => c.conversation_id));
    datos.conversaciones = datos.conversaciones.filter((c) => !propias.has(c.conversation_id));
    // app.js busca en localStorage los job_id de cada conversación para mostrar el detalle de sus turnos.
    const jobsUI = JSON.parse(localStorage.getItem("intelligence.jobs") || "{}");
    Object.entries(datos.jobs_por_conversacion).forEach(([c, ids]) => { jobsUI[c] = ids; });
    localStorage.setItem("intelligence.jobs", JSON.stringify(jobsUI));
    return mem;
  }
  const guardar = () => localStorage.setItem(CLAVE, JSON.stringify({ conversaciones: mem.conversaciones, jobs: mem.jobs }));
  const ahora = () => new Date().toISOString();
  const nuevoId = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2));
  const copia = (x) => JSON.parse(JSON.stringify(x));

  function todasLasConversaciones() {
    return [...mem.conversaciones, ...mem.datos.conversaciones];
  }
  const buscarConv = (id) => todasLasConversaciones().find((c) => c.conversation_id === id);

  // ------------------------------------------------------------------ elegir el turno grabado

  const normal = (s) => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");

  function plantillaPara(texto) {
    const t = normal(texto);
    const P = mem.datos.plantillas;
    if (t.includes("reembols") || t.includes("devolv")) return (t.includes("represent") || t.includes("gasto")) ? P.fb532b3a : P.d6b0d86d;
    if (t.includes("atl-gw") || t.includes("alerta") || t.includes("manual") || t.includes("429")) return P.a9319436;
    if (t.includes("recorda") || t.includes("que cliente") || t.includes("de quien")) return P["4971e039"];
    if (t.includes("demorad") || t.includes("atrasad")) return P["91d5370d"];
    if (t.includes("mas caro") || t.includes("mayor monto")) return t.includes("porcentaje") ? P["94cf8422"] : P.dc2456ea;
    if (t.includes("andina")) return P["4a951f74"];
    if (t.includes("ferreteria") || t.includes("los andes")) return P["8e30acdc"];
    return null;
  }

  function respuestaSinGrabar(consulta) {
    return {
      job_id: "", status: "DONE", consulta, conversation_id: "", progreso: "terminado", interrupt: null, error: null, decision: null,
      result: {
        turno: 1, accion: null, resultado_accion: null, aprobaciones: [], advertencias: ["modo demo"],
        tokens: 0, tokens_conversacion: 0, tokens_por_nodo: {}, aportes: [],
        decisiones: [{ paso: 1, siguiente: "sintesis", forzada: false, razon: "En la demo pública no hay un modelo conectado; solo se reproducen turnos reales grabados." }],
        respuesta:
          "Esta es la **demo pública** de Atlas Intelligence: no tiene un modelo conectado, así que solo puede " +
          "reproducir turnos reales que el sistema ya resolvió.\n\n" +
          "Probá con alguna de las preguntas sugeridas, por ejemplo:\n" +
          "- ¿Qué hay que hacer ante la alerta ATL-GW-429?\n" +
          "- ¿Cuánto suman los pedidos no cancelados de Distribuidora Andina?\n" +
          "- ¿Qué pedidos de Ferretería Los Andes están demorados? (y después: *¿Y cuál de esos es el más caro?*)\n" +
          "- Reembolsá el pedido PED-2041 de Distribuidora Andina (pide tu aprobación)\n\n" +
          "Para preguntarle cualquier cosa, cloná el repositorio y corré `./run.sh`.",
      },
    };
  }

  // Secuencia de nodos que recorre el grafo para un turno grabado (lo que el worker escribe en `progreso`).
  function nodosDe(plantilla) {
    const nodos = ["clasificar", "supervisor"];
    (plantilla.result?.decisiones || []).forEach((d) => {
      nodos.push(d.siguiente);
      if (d.siguiente !== "sintesis") nodos.push("supervisor");
    });
    return nodos;
  }

  function crearJob(conv, texto) {
    const plantilla = plantillaPara(texto) || respuestaSinGrabar(texto);
    const job = {
      job_id: nuevoId(), status: "PENDING", consulta: texto, conversation_id: conv.conversation_id,
      created_at: ahora(), updated_at: ahora(), started_at: null, finished_at: null, progreso: "en cola",
      result: null, interrupt: null, error: null, decision: null,
      _plantilla: copia(plantilla), _nodos: nodosDe(plantilla), _inicio: Date.now(), _turno: conv.turnos + 1,
    };
    mem.jobs[job.job_id] = job;
    conv.job_activo = job.job_id;
    conv.updated_at = ahora();
    guardar();
    return job;
  }

  // Avanza el job según el tiempo transcurrido, como lo haría un worker.
  function avanzar(job) {
    if (["DONE", "FAILED"].includes(job.status)) return job;
    const conv = buscarConv(job.conversation_id);
    const p = job._plantilla;

    if (job.decision) {                                  // reanudación tras la aprobación humana
      const t = Date.now() - job._reanudado;
      if (t < 1200) { job.status = "PENDING"; job.progreso = "reanudación en cola"; }
      else if (t < 1200 + PASO_MS) { job.status = "RUNNING"; job.progreso = "terminó " + [...job._nodos, "aprobacion_humana"].join(", "); }
      else terminar(job, conv);
      return job;
    }
    if (job.status === "WAITING_APPROVAL") return job;

    const t = Date.now() - job._inicio;
    if (t < 1300) { job.status = "PENDING"; job.progreso = "en cola"; return job; }
    job.started_at = job.started_at || ahora();
    const hechos = Math.floor((t - 1300) / PASO_MS);
    if (hechos < job._nodos.length) {
      job.status = "RUNNING";
      job.progreso = hechos === 0 ? "trabajando" : "terminó " + job._nodos.slice(0, hechos).join(", ");
      job.updated_at = ahora();
      return job;
    }
    // La síntesis ya escribió el turno en el historial (igual que el grafo real antes del interrupt).
    if (!conv.historial.some((h) => h.turno === job._turno)) {
      conv.historial.push({ turno: job._turno, consulta: job.consulta, respuesta: p.interrupt?.respuesta_propuesta || p.result.respuesta });
      conv.turnos = job._turno;
    }
    if (p.interrupt && !job.decision) {
      job.status = "WAITING_APPROVAL";
      job.progreso = "esperando aprobación";
      job.interrupt = p.interrupt;
      guardar();
      return job;
    }
    terminar(job, conv);
    return job;
  }

  function terminar(job, conv) {
    const r = copia(job._plantilla.result);
    r.turno = job._turno;
    if (job.decision) {
      r.resultado_accion = job.decision.aprobado
        ? { ...(r.resultado_accion || {}), estado: "ejecutada", aprobado_por: job.decision.revisor, fecha: ahora(), motivo: null }
        : { ...(r.resultado_accion || {}), estado: "rechazada", aprobado_por: job.decision.revisor, fecha: ahora(), motivo: job.decision.comentario || null };
    }
    Object.assign(job, { status: "DONE", progreso: "terminado", result: r, finished_at: ahora(), updated_at: ahora() });
    conv.job_activo = null;
    conv.updated_at = ahora();
    guardar();
  }

  const publico = (job) => Object.fromEntries(Object.entries(job).filter(([k]) => !k.startsWith("_")));
  const resumen = (c) => ({ conversation_id: c.conversation_id, titulo: c.titulo, turnos: c.turnos, created_at: c.created_at, updated_at: c.updated_at });

  // ------------------------------------------------------------------ rutas de la API

  async function responder(metodo, ruta, cuerpo) {
    await estado();
    const url = new URL(ruta, location.href);
    const partes = url.pathname.replace(/^.*?\/(health|conversations|tasks)/, "$1").split("/").filter(Boolean);

    if (partes[0] === "health")
      return [200, { redis: "demo", workers: 5, observabilidad: true, pendientes: 0, phoenix_url: null }];

    if (partes[0] === "conversations" && partes.length === 1 && metodo === "GET")
      return [200, todasLasConversaciones().map(resumen).sort((a, b) => b.updated_at.localeCompare(a.updated_at))];

    if (partes[0] === "conversations" && partes.length === 1 && metodo === "POST") {
      const texto = String(cuerpo?.mensaje || "").trim();
      if (!texto) return [422, { detail: "El mensaje no puede estar vacío." }];
      const conv = { conversation_id: nuevoId(), titulo: texto.slice(0, 80), turnos: 0, job_activo: null, created_at: ahora(), updated_at: ahora(), historial: [] };
      mem.conversaciones.unshift(conv);
      const job = crearJob(conv, texto);
      return [202, { conversacion: resumen(conv), job: publico(job) }];
    }

    if (partes[0] === "conversations" && partes.length >= 2) {
      const conv = buscarConv(partes[1]);
      if (!conv) return [404, { detail: "Conversación inexistente." }];
      if (partes[2] === "messages" && metodo === "POST") {
        if (!mem.conversaciones.includes(conv)) {         // las grabadas se copian para poder seguirlas
          const propia = copia(conv);
          mem.conversaciones.unshift(propia);
          mem.datos.conversaciones = mem.datos.conversaciones.filter((c) => c !== conv);
          return responder(metodo, ruta, cuerpo);
        }
        const activo = conv.job_activo && mem.jobs[conv.job_activo];
        if (activo && !["DONE", "FAILED"].includes(avanzar(activo).status))
          return [409, { detail: "Hay un turno en curso." }];
        return [202, publico(crearJob(conv, String(cuerpo?.mensaje || "").trim()))];
      }
      if (conv.job_activo && mem.jobs[conv.job_activo]) avanzar(mem.jobs[conv.job_activo]);
      return [200, copia(conv)];
    }

    if (partes[0] === "tasks" && partes[1]) {
      const propio = mem.jobs[partes[1]];
      const grabado = mem.datos.jobs[partes[1]];
      if (!propio && !grabado) return [404, { detail: "Job inexistente." }];
      if (partes[2] === "approve" && metodo === "POST") {
        if (!propio || propio.status !== "WAITING_APPROVAL") return [409, { detail: "Ese job no espera aprobación." }];
        propio.decision = { aprobado: !!cuerpo?.aprobado, revisor: cuerpo?.revisor || "revisor", comentario: cuerpo?.comentario || "" };
        propio._reanudado = Date.now();
        propio.status = "PENDING";
        guardar();
        return [202, publico(propio)];
      }
      return [200, propio ? publico(avanzar(propio)) : grabado];
    }

    return [404, { detail: "Ruta no disponible en la demo." }];
  }

  window.fetch = async function (recurso, opciones = {}) {
    const ruta = typeof recurso === "string" ? recurso : recurso.url;
    if (!/^\/?(health|conversations|tasks)\b/.test(ruta.replace(location.origin, "").replace(/^\//, "")))
      return fetchReal(recurso, opciones);
    const cuerpo = opciones.body ? JSON.parse(opciones.body) : null;
    const [codigo, datos] = await responder((opciones.method || "GET").toUpperCase(), ruta, cuerpo);
    await new Promise((r) => setTimeout(r, 120));
    return new Response(JSON.stringify(datos), { status: codigo, headers: { "Content-Type": "application/json" } });
  };

  // ------------------------------------------------------------------ ajustes de la portada para la demo

  document.addEventListener("DOMContentLoaded", () => {
    const salud = document.getElementById("salud");
    if (salud) {
      salud.title = "Demo pública: reproduce turnos reales grabados del sistema";
      const TEXTO = "Demo · turnos reales grabados";
      const s = salud.querySelector("span");
      // app.js escribe "N workers · M en cola" cada 15 s; en la demo se muestra el aviso en su lugar.
      new MutationObserver(() => { if (s.textContent !== TEXTO) s.textContent = TEXTO; })
        .observe(s, { childList: true, characterData: true, subtree: true });
      s.textContent = TEXTO;
    }
    const trazas = document.getElementById("link-phoenix");
    if (trazas) trazas.href = REPO.replace("/tree/entrega-final", "/tree/entrega-final/docs/trazas");
    document.querySelectorAll('a[href="/docs"]').forEach((a) => { a.href = REPO + "#4-uso-interfaz-y-api"; });
    const nav = document.querySelector(".nav__links");
    if (nav) nav.insertAdjacentHTML("beforeend", `<a href="${REPO}" target="_blank" rel="noopener">GitHub</a>`);
  });
})();
