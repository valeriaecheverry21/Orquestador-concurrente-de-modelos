/* Mora: la mascota del Sistema Intelligence. Una osita polar, blanca y peludita que cambia de cara según el
 * estado del turno.
 *
 *   Mascota.svg(estado, tamaño)  →  string con el <svg>
 *   Mascota.ESTADO[status]       →  estado de ánimo para un status de job de la API
 *
 * Estados: tranquilo | curioso | concentrado | sobrecargado | recuperado
 * Los degradados y filtros (peludo, brillo, difuso) se definen una sola vez en index.html (<svg id="defs">).
 */
(function () {
  "use strict";

  const TINTA = "#2E2752";

  const ESTADO = {
    INICIO: "tranquilo",
    PENDING: "curioso",
    RUNNING: "concentrado",
    WAITING_APPROVAL: "curioso",
    DONE: "recuperado",
    FAILED: "sobrecargado",
  };

  // Coordenadas relativas al centro de la cara (80, 72).
  function ojos(estado) {
    const brillo = (x) => `<ellipse cx="${x + 2}" cy="-3.2" rx="2.4" ry="2" fill="#fff"/><circle cx="${x - 1.8}" cy="3.2" r="1" fill="#fff" opacity=".8"/>`;
    switch (estado) {
      case "curioso":
        return `<g class="ojos"><ellipse cx="-20" cy="0" rx="6" ry="7.4" fill="${TINTA}"/><ellipse cx="20" cy="0" rx="6" ry="7.4" fill="${TINTA}"/>${brillo(-20)}${brillo(20)}</g>`;
      case "concentrado":
        return `<g class="ojos"><ellipse cx="-20" cy="1.5" rx="5.2" ry="3.8" fill="${TINTA}"/><ellipse cx="20" cy="1.5" rx="5.2" ry="3.8" fill="${TINTA}"/>
          <circle cx="-18.4" cy="0.2" r="1.2" fill="#fff"/><circle cx="21.6" cy="0.2" r="1.2" fill="#fff"/>
          <path d="M-26 -3 Q-20 -4.6 -14 -3 M14 -3 Q20 -4.6 26 -3" fill="none" stroke="${TINTA}" stroke-width="2" stroke-linecap="round"/></g>`;
      case "sobrecargado":
        return `<g fill="none" stroke="${TINTA}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M-25 -5 L-16 0 L-25 5"/><path d="M25 -5 L16 0 L25 5"/></g>`;
      case "recuperado":
        return `<g fill="none" stroke="${TINTA}" stroke-width="2.8" stroke-linecap="round"><path d="M-26 2 Q-20 -6 -14 2"/><path d="M14 2 Q20 -6 26 2"/></g>`;
      default: // tranquilo
        return `<g class="ojos"><ellipse cx="-20" cy="0" rx="5.4" ry="6.6" fill="${TINTA}"/><ellipse cx="20" cy="0" rx="5.4" ry="6.6" fill="${TINTA}"/>${brillo(-20)}${brillo(20)}</g>`;
    }
  }

  // Boca debajo de la nariz (la nariz está en y = 14).
  function boca(estado) {
    const s = `fill="none" stroke="${TINTA}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"`;
    switch (estado) {
      case "curioso":      return `<path d="M0 17 L0 19.5" ${s}/><ellipse cx="0" cy="25" rx="2.8" ry="3.2" fill="${TINTA}"/>`;
      case "concentrado":  return `<path d="M0 17 L0 19.5 M-4.5 23 L4.5 23" ${s}/>`;
      case "sobrecargado": return `<path d="M0 17 L0 19.5 M-7 25 Q-3.5 22 0 25 Q3.5 28 7 25" ${s}/>`;
      case "recuperado":   return `<path d="M0 17 L0 19.5 M-8 21 Q-4 28 0 21 Q4 28 8 21" ${s}/>`;
      default:             return `<path d="M0 17 L0 19.5 M-6 21 Q-3 25 0 21 Q3 25 6 21" ${s}/>`;
    }
  }

  function extras(estado) {
    switch (estado) {
      case "sobrecargado":
        return `<path class="gota" d="M126 26 q5 8 0 12 q-5 -4 0 -12z" fill="#CFE0F6" stroke="#8FB1E6" stroke-width="1.2"/>
                <path class="gota" d="M34 30 q4 7 0 10 q-4 -3 0 -10z" fill="#CFE0F6" stroke="#8FB1E6" stroke-width="1.2"/>`;
      case "recuperado":
        return `<g class="destellos" fill="#B7A4EC">
          <path d="M14 66 l2.4 6 6 2.4 -6 2.4 -2.4 6 -2.4 -6 -6 -2.4 6 -2.4z"/>
          <path d="M146 28 l1.8 4.4 4.4 1.8 -4.4 1.8 -1.8 4.4 -1.8 -4.4 -4.4 -1.8 4.4 -1.8z"/>
          <path d="M146 102 l1.4 3.4 3.4 1.4 -3.4 1.4 -1.4 3.4 -1.4 -3.4 -3.4 -1.4 3.4 -1.4z" fill="#BEE5D3"/></g>`;
      case "curioso":
        return `<text class="pregunta" x="122" y="30" font-size="22" font-weight="800" fill="#9C88E4">?</text>`;
      case "concentrado":
        return `<g class="ideas" fill="#B7A4EC"><circle cx="66" cy="6" r="2.2"/><circle cx="80" cy="3" r="1.7"/><circle cx="94" cy="6" r="2"/></g>`;
      default:
        return "";
    }
  }

  function svg(estado = "tranquilo", tam = 160) {
    return `
<svg class="mascota animo--${estado}" viewBox="0 0 160 160" width="${tam}" height="${tam}" role="img"
     aria-label="Mora, la osita polar (${estado})">
  <ellipse class="sombra" cx="80" cy="155" rx="48" ry="5" fill="#3E3570" opacity=".14" filter="url(#difuso)"/>
  <g class="cuerpo-entero">
    <!-- patitas -->
    <g filter="url(#contorno)">
      <ellipse cx="61" cy="146" rx="16" ry="10" fill="url(#g-polar-sombra)" filter="url(#peludo)"/>
      <ellipse cx="99" cy="146" rx="16" ry="10" fill="url(#g-polar-sombra)" filter="url(#peludo)"/>
    </g>
    <!-- orejitas -->
    <g class="cabeza" filter="url(#contorno)">
      <circle cx="52" cy="21" r="11" fill="url(#g-polar-sombra)" filter="url(#peludo)"/>
      <circle cx="108" cy="21" r="11" fill="url(#g-polar-sombra)" filter="url(#peludo)"/>
      <circle cx="52" cy="22" r="5.5" fill="#F4C9D6"/>
      <circle cx="108" cy="22" r="5.5" fill="#F4C9D6"/>
    </g>
    <!-- cuerpo alto y redondo, cabeza y cuerpo de una sola pieza -->
    <g filter="url(#contorno)">
      <path d="M80 16 C105 16 117 32 119 54 C121 72 131 90 133 112 C135 134 117 142 80 142 C43 142 25 134 27 112 C29 90 39 72 41 54 C43 32 55 16 80 16 Z"
            fill="url(#g-polar)" filter="url(#peludo)"/>
    </g>
    <ellipse cx="80" cy="112" rx="30" ry="26" fill="#fff" opacity=".55" filter="url(#difuso)"/>
    <ellipse cx="64" cy="34" rx="12" ry="7" fill="#fff" opacity=".8" filter="url(#difuso)"/>
    <!-- bracitos caídos a los costados -->
    <g filter="url(#contorno)">
      <ellipse cx="37" cy="104" rx="10" ry="24" transform="rotate(10 37 104)" fill="url(#g-polar-sombra)" filter="url(#peludo)"/>
      <ellipse cx="123" cy="104" rx="10" ry="24" transform="rotate(-10 123 104)" fill="url(#g-polar-sombra)" filter="url(#peludo)"/>
    </g>
    <!-- cara (las coordenadas de ojos y boca están pensadas a escala 1; acá van al 70 %) -->
    <g class="cabeza">
      <g class="cara" transform="translate(80 50) scale(.7)">
        <ellipse cx="-31" cy="16" rx="9" ry="5.4" fill="#F2A7BD" opacity=".75" filter="url(#difuso)"/>
        <ellipse cx="31" cy="16" rx="9" ry="5.4" fill="#F2A7BD" opacity=".75" filter="url(#difuso)"/>
        <ellipse cx="0" cy="18" rx="17" ry="13" fill="url(#g-crema)" filter="url(#peludo)"/>
        ${ojos(estado)}
        <path d="M-5 11.5 Q0 9.5 5 11.5 Q4 17 0 17.5 Q-4 17 -5 11.5 Z" fill="${TINTA}"/>
        <ellipse cx="-1.6" cy="12" rx="1.6" ry="1" fill="#fff" opacity=".7"/>
        ${boca(estado)}
      </g>
    </g>
    ${extras(estado)}
  </g>
</svg>`;
  }

  window.Mascota = { ESTADO, svg };
})();
