/* Sistema Intelligence: lógica de la interfaz. Habla solo con la API REST del mismo origen.
 *
 *   POST /conversations · POST /conversations/{id}/messages · GET /conversations[/{id}]
 *   GET /tasks/{id} (sondeo hasta DONE / FAILED / WAITING_APPROVAL) · POST /tasks/{id}/approve · GET /health
 *
 * El historial de una conversación sale del checkpointer (GET /conversations/{id}). El detalle de cada turno
 * (agentes, herramientas, decisiones, tokens) sale de su job; los job_id de las conversaciones abiertas en este
 * navegador se recuerdan en localStorage para poder mostrarlo al volver.
 */
(function () {
  "use strict";

  const AGENTES = {
    supervisor:   { nombre: "Supervisor",   rol: "Coordina", color: "var(--c-supervisor)" },
    investigador: { nombre: "Investigador", rol: "Busca",    color: "var(--c-investigador)" },
    analista:     { nombre: "Analista",     rol: "Calcula",  color: "var(--c-analista)" },
    sintesis:     { nombre: "Síntesis",     rol: "Redacta",  color: "var(--c-sintesis)" },
  };
  const SUGERENCIAS = [
    "¿Qué hay que hacer ante la alerta ATL-GW-429?",
    "¿Cuánto suman los pedidos no cancelados de Distribuidora Andina?",
    "¿Qué pedidos de Ferretería Los Andes están demorados?",
    "Reembolsá el pedido PED-2041 de Distribuidora Andina",
  ];
  const FINALES = new Set(["DONE", "FAILED", "WAITING_APPROVAL"]);
  const CLAVE_JOBS = "intelligence.jobs";
  const CLAVE_REVISOR = "intelligence.revisor";

  const $ = (sel) => document.querySelector(sel);
  const estado = { conversaciones: [], actual: null, turnos: [], sondeos: new Map() };

  // ------------------------------------------------------------------ utilidades

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pesos = (n) => (n == null ? "—" : "$" + Number(n).toLocaleString("es-AR"));
  const miles = (n) => Number(n || 0).toLocaleString("es-AR");

  function haceCuanto(iso) {
    const s = (Date.now() - new Date(iso).getTime()) / 1000;
    if (s < 60) return "recién";
    if (s < 3600) return `hace ${Math.floor(s / 60)} min`;
    if (s < 86400) return `hace ${Math.floor(s / 3600)} h`;
    return new Date(iso).toLocaleDateString("es-AR", { day: "numeric", month: "short" });
  }

  function segundos(job) {
    const fin = job.finished_at ? new Date(job.finished_at) : new Date();
    return Math.max(0, Math.round((fin - new Date(job.created_at)) / 1000));
  }

  // Markdown mínimo y seguro: escapa todo y después aplica negrita, código, listas y citas [FUENTE].
  function markdown(texto) {
    const enLinea = (s) => esc(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*\w])\*([^*\n]+?)\*(?![*\w])/g, "$1<em>$2</em>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[([^\]\n]{2,60})\]/g, '<span class="cita">$1</span>');
    const html = [];
    let lista = null;
    const cerrar = () => { if (lista) { html.push(`</${lista}>`); lista = null; } };
    for (const linea of String(texto || "").split("\n")) {
      const vineta = linea.match(/^\s*[*-]\s+(.*)$/);
      const numero = linea.match(/^\s*\d+[.)]\s+(.*)$/);
      if (vineta || numero) {
        const tipo = vineta ? "ul" : "ol";
        if (lista !== tipo) { cerrar(); html.push(`<${tipo}>`); lista = tipo; }
        html.push(`<li>${enLinea((vineta || numero)[1])}</li>`);
      } else if (linea.trim()) {
        cerrar(); html.push(`<p>${enLinea(linea)}</p>`);
      } else {
        cerrar();
      }
    }
    cerrar();
    return html.join("");
  }

  function aviso(texto) {
    const el = $("#aviso");
    el.textContent = texto;
    el.hidden = false;
    clearTimeout(aviso.t);
    aviso.t = setTimeout(() => { el.hidden = true; }, 3800);
  }

  async function api(metodo, ruta, cuerpo) {
    const r = await fetch(ruta, {
      method: metodo,
      headers: cuerpo ? { "Content-Type": "application/json" } : {},
      body: cuerpo ? JSON.stringify(cuerpo) : undefined,
    });
    const datos = await r.json().catch(() => ({}));
    if (!r.ok) {
      const detalle = Array.isArray(datos.detail) ? datos.detail.map((d) => d.msg).join("; ") : datos.detail;
      const error = new Error(detalle || `Error ${r.status}`);
      error.status = r.status;
      throw error;
    }
    return datos;
  }

  const jobsGuardados = () => JSON.parse(localStorage.getItem(CLAVE_JOBS) || "{}");
  function recordarJob(convId, jobId) {
    const todos = jobsGuardados();
    todos[convId] = [...new Set([...(todos[convId] || []), jobId])].slice(-50);
    localStorage.setItem(CLAVE_JOBS, JSON.stringify(todos));
  }

  const etiquetaAgente = (clave, extra = "") =>
    `<span class="ruta__paso ${extra}" style="--c:${AGENTES[clave].color}"><i class="punto"></i>${AGENTES[clave].nombre}</span>`;

  // ------------------------------------------------------------------ vistas

  function mostrarInicio() {
    estado.actual = null;
    estado.turnos = [];
    history.replaceState(null, "", location.pathname);
    $("#vista-conversacion").hidden = true;
    $("#vista-inicio").hidden = false;
    pintarLista();
    $("#texto-inicio").focus();
  }

  async function abrirConversacion(id) {
    estado.actual = id;
    history.replaceState(null, "", `#c/${id}`);
    $("#vista-inicio").hidden = true;
    $("#vista-conversacion").hidden = false;
    pintarLista();
    $("#hilo").innerHTML = "";
    try {
      const conv = await api("GET", `/conversations/${id}`);
      const ids = new Set(jobsGuardados()[id] || []);
      if (conv.job_activo) ids.add(conv.job_activo);
      const jobs = (await Promise.all([...ids].map((j) => api("GET", `/tasks/${j}`).catch(() => null)))).filter(Boolean);

      const porTurno = new Map(jobs.filter((j) => j.status === "DONE" && j.result).map((j) => [j.result.turno, j]));
      estado.turnos = conv.historial.map((t) => ({ consulta: t.consulta, respuesta: t.respuesta, job: porTurno.get(t.turno) || null }));
      // Turnos todavía abiertos o que fallaron. Uno que espera aprobación ya pasó por la síntesis, así que
      // figura en el historial: se le asocia su job. Los demás (en cola, trabajando, fallidos) van al final.
      jobs.filter((j) => j.status !== "DONE").sort((a, b) => a.created_at.localeCompare(b.created_at))
        .forEach((j) => {
          const enHistorial = estado.turnos.findLast((t) => !t.job && t.consulta === j.consulta);
          if (enHistorial) enHistorial.job = j;
          else estado.turnos.push({ consulta: j.consulta, respuesta: null, job: j });
        });

      pintarCabecera(conv);
      pintarHilo();
      estado.turnos.filter((t) => t.job && !FINALES.has(t.job.status)).forEach((t) => sondear(t.job.job_id));
    } catch (e) {
      if (e.status === 404) { aviso("Esa conversación ya no existe (o expiró)."); mostrarInicio(); return; }
      aviso(e.message);
    }
    $("#texto-conv").focus();
  }

  function pintarCabecera(conv) {
    const primera = estado.turnos[0]?.consulta || "";
    const recortado = conv.titulo && primera.length > conv.titulo.length;
    $("#conv-titulo").textContent = conv.titulo ? conv.titulo.trimEnd() + (recortado ? "…" : "") : "Conversación nueva";
    const tokens = estado.turnos.reduce((max, t) => Math.max(max, t.job?.result?.tokens_conversacion || 0), 0);
    $("#conv-meta").innerHTML = `${conv.turnos} ${conv.turnos === 1 ? "turno" : "turnos"}` +
      (tokens ? ` · ${miles(tokens)} tokens` : "") + ` · <code>${esc(conv.conversation_id.slice(0, 8))}</code>`;
    const ultimo = estado.turnos.at(-1)?.job?.status || "INICIO";
    $("#mascota-conv").innerHTML = Mascota.svg(Mascota.ESTADO[ultimo], 74);
  }

  function pintarLista() {
    const ul = $("#lista");
    if (!estado.conversaciones.length) {
      ul.innerHTML = `<li class="lista__vacia">Todavía no hay conversaciones. Hacé tu primera pregunta.</li>`;
      return;
    }
    ul.innerHTML = estado.conversaciones.map((c) => `
      <li><button data-conv="${esc(c.conversation_id)}" aria-current="${c.conversation_id === estado.actual}">
        <span class="lista__titulo">${esc(c.titulo || "Conversación nueva")}</span>
        <span class="lista__meta">${c.turnos} ${c.turnos === 1 ? "turno" : "turnos"} · ${haceCuanto(c.updated_at)}</span>
      </button></li>`).join("");
  }

  async function cargarConversaciones() {
    try {
      estado.conversaciones = await api("GET", "/conversations?limite=40");
    } catch { estado.conversaciones = []; }
    pintarLista();
  }

  // ------------------------------------------------------------------ hilo

  function pintarHilo() {
    $("#hilo").innerHTML = estado.turnos.map((t, i) => `
      <div class="burbuja">${esc(t.consulta)}</div>
      ${tarjetaTurno(t, i)}`).join("");
  }

  function tarjetaTurno(t, i) {
    const job = t.job;
    if (!job) return tarjetaRespuesta(t.respuesta, null);
    switch (job.status) {
      case "PENDING":
      case "RUNNING": return tarjetaTrabajando(job);
      case "WAITING_APPROVAL": return tarjetaAprobacion(job, i);
      case "FAILED": return tarjetaError(job);
      default: return tarjetaRespuesta(job.result?.respuesta ?? t.respuesta, job);
    }
  }

  function rutaDelTurno(r) {
    const pasos = ["supervisor", ...r.decisiones.map((d) => d.siguiente)];
    return pasos.map((p, i) => etiquetaAgente(p, r.decisiones[i - 1]?.forzada ? "forzada" : ""))
      .join('<span class="ruta__flecha">→</span>');
  }

  function tarjetaRespuesta(texto, job) {
    const r = job?.result;
    const cabeza = r ? `
      <div class="tarjeta__cabeza">
        <div class="ruta">${rutaDelTurno(r)}</div>
        <span class="tarjeta__sub empuje">${miles(r.tokens)} tokens${job ? ` · ${segundos(job)} s` : ""}</span>
      </div>` : `
      <div class="tarjeta__cabeza"><span class="tarjeta__sub">Turno anterior (recuperado de Redis)</span></div>`;

    let chips = "";
    if (r) {
      const herramientas = [...new Set(r.aportes.flatMap((a) => a.herramientas))];
      chips = herramientas.map((h) => `<span class="chip chip--herramienta">${esc(h)}</span>`).join("");
      r.advertencias.forEach((a) => { chips += `<span class="chip chip--alerta">${esc(a)}</span>`; });
      chips = chips ? `<div class="chips">${chips}</div>` : "";
    }

    let detalle = "";
    if (r && r.decisiones.length) {
      const total = Object.values(r.tokens_por_nodo).reduce((a, b) => a + b, 0) || 1;
      const filas = Object.entries(r.tokens_por_nodo).filter(([n]) => AGENTES[n]).map(([n, v]) => `
        <div class="tokens__fila" style="--c:${AGENTES[n].color}">
          <span>${AGENTES[n].nombre}</span><span class="tokens__barra"><i style="width:${(v / total) * 100}%"></i></span><span>${miles(v)}</span>
        </div>`).join("");
      detalle = `
        <details class="detalle">
          <summary>Cómo lo resolvió el equipo</summary>
          <ol class="decisiones">${r.decisiones.map((d) => `
            <li><span class="num">${d.paso}</span><span>El supervisor eligió <strong>${AGENTES[d.siguiente].nombre}</strong>${d.forzada ? " (forzado por un tope)" : ""}: ${esc(d.razon)}</span></li>`).join("")}
          </ol>
          <div class="tokens">${filas}</div>
        </details>`;
    }
    let resultado = "";
    if (r?.resultado_accion) {
      const ra = r.resultado_accion;
      const que = `${ra.accion.tipo === "reembolso" ? "Reembolso" : "Cancelación"} de ${ra.accion.pedido_id}${ra.accion.monto != null ? ` por ${pesos(ra.accion.monto)}` : ""}`;
      resultado = ra.estado === "rechazada"
        ? `<div class="resultado resultado--no">✕ ${esc(que)}: rechazado${ra.motivo ? ` (${esc(ra.motivo)})` : ""}. No se ejecutó.</div>`
        : `<div class="resultado">✓ ${esc(que)}: aprobado por ${esc(ra.aprobado_por || "revisor")} y ${ra.estado === "ya_ejecutada" ? "ya estaba ejecutado" : "ejecutado"}.</div>`;
    }
    return `<article class="tarjeta">${cabeza}<div class="respuesta">${markdown(texto)}</div>${resultado}${chips}${detalle}</article>`;
  }

  // Qué está pasando según el último nodo que terminó (el worker guarda "terminó <nodo>" en `progreso`).
  const DESPUES_DE = {
    clasificar: "El supervisor está leyendo tu pregunta",
    supervisor: "El supervisor está repartiendo el trabajo",
    investigador: "El investigador terminó de buscar; el supervisor revisa",
    analista: "El analista terminó los cálculos; el supervisor revisa",
    sintesis: "Redactando la respuesta final",
    aprobacion_humana: "Ejecutando lo que aprobaste",
    ejecutar_accion: "Acción registrada; cerrando el turno",
  };

  function tarjetaTrabajando(job) {
    const progreso = job.progreso || "";
    estado.vistos = estado.vistos || new Map();
    const vistos = estado.vistos.get(job.job_id) || new Set();
    Object.keys(AGENTES).forEach((a) => { if (progreso.includes(a)) vistos.add(a); });
    estado.vistos.set(job.job_id, vistos);
    const pasos = Object.keys(AGENTES).map((p) => etiquetaAgente(p, vistos.has(p) ? "hecho" : "")).join("");
    const ultimo = progreso.startsWith("terminó ") ? progreso.slice(8).split(", ").at(-1) : null;
    const texto = job.status === "PENDING"
      ? (progreso.includes("reanudación") ? "Retomando con tu decisión" : "En cola, esperando un worker libre")
      : DESPUES_DE[ultimo] || "El supervisor está leyendo tu pregunta";
    return `
      <article class="tarjeta tarjeta--trabajando" data-job="${esc(job.job_id)}">
        <div class="tarjeta__mascota">${Mascota.svg(Mascota.ESTADO[job.status], 92)}</div>
        <div>
          <div class="tarjeta__titulo">${esc(texto)}<span class="puntos-cargando"><i></i><i></i><i></i></span></div>
          <div class="tarjeta__sub">${segundos(job)} s · el turno sigue aunque cierres la página</div>
          <div class="progreso">${pasos}</div>
        </div>
      </article>`;
  }

  function tarjetaAprobacion(job, i) {
    const p = job.interrupt;
    const revisor = localStorage.getItem(CLAVE_REVISOR) || "";
    const datos = p.motivo === "accion" && p.accion ? [
      ["Acción", p.accion.tipo], ["Pedido", p.accion.pedido_id], ["Monto", pesos(p.accion.monto)],
      ["Cliente", p.accion.cliente || "—"], ["Estado del pedido", p.accion.estado_pedido || "—"],
    ] : [
      ["Tokens del turno", miles(p.tokens)], ["Presupuesto", miles(p.presupuesto)],
      ["Siguiente agente", p.siguiente ? AGENTES[p.siguiente].nombre : "—"],
    ];
    return `
      <article class="tarjeta tarjeta--aprobacion" data-job="${esc(job.job_id)}">
        <div class="tarjeta__cabeza">
          <div class="tarjeta__mascota">${Mascota.svg("curioso", 64)}</div>
          <div><div class="tarjeta__titulo">Necesito tu aprobación</div>
          <div class="tarjeta__sub">${p.motivo === "accion" ? "Es una acción con efectos secundarios" : "El turno supera el presupuesto de tokens"}</div></div>
        </div>
        <div class="respuesta"><p>${esc(p.mensaje)}</p></div>
        <div class="datos">${datos.map(([k, v]) => `<div class="dato"><small>${k}</small><strong>${esc(v)}</strong></div>`).join("")}</div>
        ${p.respuesta_propuesta ? `<details class="detalle"><summary>Respuesta que se enviaría</summary><div class="respuesta" style="margin-top:10px">${markdown(p.respuesta_propuesta)}</div></details>` : ""}
        <form class="decision" data-job="${esc(job.job_id)}" data-turno="${i}">
          <div class="campos">
            <input class="campo" name="revisor" placeholder="Tu nombre" maxlength="80" value="${esc(revisor)}" required>
            <input class="campo" name="comentario" placeholder="Comentario (opcional)" maxlength="500">
          </div>
          <div class="acciones">
            <button class="boton boton--claro" type="submit" value="rechazar">Rechazar</button>
            <button class="boton boton--oscuro" type="submit" value="aprobar">Aprobar</button>
          </div>
        </form>
      </article>`;
  }

  function tarjetaError(job) {
    return `
      <article class="tarjeta tarjeta--error">
        <div class="tarjeta__cabeza">
          <div class="tarjeta__mascota">${Mascota.svg("sobrecargado", 64)}</div>
          <div><div class="tarjeta__titulo">El turno falló</div>
          <div class="tarjeta__sub">${esc(job.error?.tipo || "Error")}: ${esc(job.error?.mensaje || "sin detalle")}</div></div>
        </div>
        <div class="tarjeta__sub">Podés volver a enviar el mensaje. La traza completa está en Phoenix.</div>
      </article>`;
  }

  // ------------------------------------------------------------------ sondeo de jobs

  function sondear(jobId) {
    if (estado.sondeos.has(jobId)) return;
    const convAlEmpezar = estado.actual;
    const paso = async () => {
      if (estado.actual !== convAlEmpezar) { estado.sondeos.delete(jobId); return; }
      try {
        const job = await api("GET", `/tasks/${jobId}`);
        const turno = estado.turnos.find((t) => t.job?.job_id === jobId);
        const cambio = !turno || turno.job.status !== job.status || turno.job.progreso !== job.progreso;
        if (turno) turno.job = job;
        if (cambio) {
          pintarHilo();
          $("#hilo").lastElementChild?.scrollIntoView({ behavior: "smooth", block: "end" });
        }
        else document.querySelectorAll(`[data-job="${jobId}"] .tarjeta__sub`).forEach((el) => {
          el.textContent = `${segundos(job)} s · el turno sigue aunque cierres la página`;
        });
        if (FINALES.has(job.status)) {
          estado.sondeos.delete(jobId);
          pintarCabecera(await api("GET", `/conversations/${convAlEmpezar}`));
          cargarConversaciones();
          return;
        }
      } catch (e) { aviso(e.message); }
      estado.sondeos.set(jobId, setTimeout(paso, 1500));
    };
    estado.sondeos.set(jobId, setTimeout(paso, 600));
  }

  // ------------------------------------------------------------------ acciones

  async function enviar(texto) {
    try {
      if (!estado.actual) {
        const creada = await api("POST", "/conversations", { mensaje: texto });
        const id = creada.conversacion.conversation_id;
        recordarJob(id, creada.job.job_id);
        await cargarConversaciones();
        await abrirConversacion(id);
        return true;
      }
      const job = await api("POST", `/conversations/${estado.actual}/messages`, { mensaje: texto });
      recordarJob(estado.actual, job.job_id);
      estado.turnos.push({ consulta: texto, respuesta: null, job: { ...job, consulta: texto, created_at: new Date().toISOString(), progreso: "en cola" } });
      pintarHilo();
      $("#hilo").lastElementChild?.scrollIntoView({ behavior: "smooth", block: "end" });
      sondear(job.job_id);
      cargarConversaciones();
      return true;
    } catch (e) {
      aviso(e.status === 409 ? "El equipo todavía está trabajando en el turno anterior." : e.message);
      return false;
    }
  }

  async function decidir(form, aprobado) {
    const datos = new FormData(form);
    const revisor = String(datos.get("revisor") || "").trim();
    if (!revisor) { form.revisor.focus(); return; }
    localStorage.setItem(CLAVE_REVISOR, revisor);
    form.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    const jobId = form.dataset.job;
    try {
      await api("POST", `/tasks/${jobId}/approve`, { aprobado, revisor, comentario: String(datos.get("comentario") || "") });
      const turno = estado.turnos[Number(form.dataset.turno)];
      turno.job = { ...turno.job, status: "PENDING", progreso: "reanudación en cola" };
      pintarHilo();
      sondear(jobId);
    } catch (e) {
      aviso(e.status === 409 ? "Esa aprobación ya se había registrado." : e.message);
      form.querySelectorAll("button").forEach((b) => { b.disabled = false; });
    }
  }

  async function salud() {
    const el = $("#salud");
    try {
      const h = await api("GET", "/health");
      el.className = "salud ok";
      el.querySelector("span").textContent = `${h.workers} workers · ${h.pendientes} en cola`;
      if (h.phoenix_url) $("#link-phoenix").href = h.phoenix_url;
      el.title = `Redis ${h.redis} · trazas ${h.observabilidad ? "activas" : "apagadas"}`;
    } catch {
      el.className = "salud mal";
      el.querySelector("span").textContent = "sin conexión";
    }
  }

  // ------------------------------------------------------------------ eventos

  function autoAltura(ta) { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight, 200) + "px"; }

  function conectarCompositor(form, ta) {
    ta.addEventListener("input", () => autoAltura(ta));
    ta.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); }
    });
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const texto = ta.value.trim();
      if (!texto) return;
      const boton = form.querySelector("button");
      boton.disabled = true;
      if (await enviar(texto)) { ta.value = ""; autoAltura(ta); }
      boton.disabled = false;
    });
  }

  function iniciar() {
    $("#mascota-inicio").innerHTML = Mascota.svg("tranquilo", 230);
    $("#agentes-inicio").innerHTML = Object.values(AGENTES).map((a) => `
      <li class="agente" style="--c:${a.color}"><i class="punto"></i><span><strong>${a.nombre}</strong><small>${a.rol}</small></span></li>`).join("");
    $("#sugerencias").innerHTML = SUGERENCIAS.map((s) => `<button class="sugerencia" type="button">${esc(s)}</button>`).join("");

    conectarCompositor($("#form-inicio"), $("#texto-inicio"));
    conectarCompositor($("#form-conv"), $("#texto-conv"));

    $("#sugerencias").addEventListener("click", (e) => {
      const b = e.target.closest(".sugerencia");
      if (!b) return;
      $("#texto-inicio").value = b.textContent;
      autoAltura($("#texto-inicio"));
      $("#texto-inicio").focus();
    });
    $("#lista").addEventListener("click", (e) => {
      const b = e.target.closest("[data-conv]");
      if (b) abrirConversacion(b.dataset.conv);
    });
    $("#nueva").addEventListener("click", mostrarInicio);
    document.querySelectorAll("[data-ir=inicio]").forEach((a) => a.addEventListener("click", (e) => {
      if (estado.actual) { e.preventDefault(); mostrarInicio(); }
    }));
    $("#hilo").addEventListener("submit", (e) => {
      if (!e.target.matches(".decision")) return;
      e.preventDefault();
      decidir(e.target, e.submitter?.value === "aprobar");
    });

    salud();
    setInterval(salud, 15000);
    cargarConversaciones().then(() => {
      const m = location.hash.match(/^#c\/([\w-]+)$/);
      if (m) abrirConversacion(m[1]);
    });
  }

  iniciar();
})();
