/* Mora: la mascota del Sistema Intelligence. Un hongo lavanda, translúcido y peludito, que cambia de cara
 * según el estado del turno.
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

  function ojos(estado) {
    const brillo = (x) => `<circle cx="${x + 2}" cy="-2.8" r="2" fill="#fff"/><circle cx="${x - 1.8}" cy="2.6" r=".9" fill="#fff" opacity=".8"/>`;
    switch (estado) {
      case "curioso":
        return `<g class="ojos"><ellipse cx="-15" cy="0" rx="6.4" ry="8" fill="${TINTA}"/><ellipse cx="15" cy="0" rx="6.4" ry="8" fill="${TINTA}"/>${brillo(-15)}${brillo(15)}</g>`;
      case "concentrado":
        return `<g class="ojos"><ellipse cx="-15" cy="1.5" rx="6" ry="4.2" fill="${TINTA}"/><ellipse cx="15" cy="1.5" rx="6" ry="4.2" fill="${TINTA}"/>
          <circle cx="-13" cy="0" r="1.3" fill="#fff"/><circle cx="17" cy="0" r="1.3" fill="#fff"/>
          <path d="M-21 -2.6 Q-15 -4.2 -9 -2.6 M9 -2.6 Q15 -4.2 21 -2.6" stroke="${TINTA}" stroke-width="2.2" stroke-linecap="round"/></g>`;
      case "sobrecargado":
        return `<g fill="none" stroke="${TINTA}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M-20 -5 L-11 0 L-20 5"/><path d="M20 -5 L11 0 L20 5"/></g>`;
      case "recuperado":
        return `<g fill="none" stroke="${TINTA}" stroke-width="2.8" stroke-linecap="round"><path d="M-21 2 Q-15 -6 -9 2"/><path d="M9 2 Q15 -6 21 2"/></g>`;
      default: // tranquilo
        return `<g class="ojos"><ellipse cx="-15" cy="0" rx="5.6" ry="7" fill="${TINTA}"/><ellipse cx="15" cy="0" rx="5.6" ry="7" fill="${TINTA}"/>${brillo(-15)}${brillo(15)}</g>`;
    }
  }

  function boca(estado) {
    const s = `fill="none" stroke="${TINTA}" stroke-width="2.3" stroke-linecap="round"`;
    switch (estado) {
      case "curioso":      return `<ellipse cx="0" cy="13" rx="3" ry="3.6" fill="${TINTA}"/>`;
      case "concentrado":  return `<path d="M-4 13 L4 13" ${s}/>`;
      case "sobrecargado": return `<path d="M-8 14 Q-4 10.5 0 14 Q4 17.5 8 14" ${s}/>`;
      case "recuperado":   return `<path d="M-7 10 Q0 18 7 10" ${s}/>`;
      default:             return `<path d="M-4.5 11 Q0 15 4.5 11" ${s}/>`;
    }
  }

  function extras(estado) {
    switch (estado) {
      case "sobrecargado":
        return `<path class="gota" d="M136 82 q6 9 0 14 q-6 -5 0 -14z" fill="#CFE0F6" stroke="#8FB1E6" stroke-width="1.2"/>
                <g stroke="#9C88E4" stroke-width="2" stroke-linecap="round" opacity=".8"><path d="M22 34 l-7 -6"/><path d="M30 24 l-3 -9"/></g>`;
      case "recuperado":
        return `<g class="destellos" fill="#B7A4EC">
          <path d="M18 52 l2.4 6 6 2.4 -6 2.4 -2.4 6 -2.4 -6 -6 -2.4 6 -2.4z"/>
          <path d="M140 40 l1.8 4.4 4.4 1.8 -4.4 1.8 -1.8 4.4 -1.8 -4.4 -4.4 -1.8 4.4 -1.8z"/>
          <path d="M144 104 l1.4 3.4 3.4 1.4 -3.4 1.4 -1.4 3.4 -1.4 -3.4 -3.4 -1.4 3.4 -1.4z" fill="#BEE5D3"/></g>`;
      case "curioso":
        return `<text class="pregunta" x="136" y="70" font-size="24" font-weight="800" fill="#9C88E4">?</text>`;
      case "concentrado":
        return `<g class="ideas" fill="#fff"><circle cx="60" cy="38" r="2.4"/><circle cx="98" cy="30" r="1.8"/><circle cx="116" cy="54" r="2.2"/></g>`;
      default:
        return "";
    }
  }

  function svg(estado = "tranquilo", tam = 160) {
    return `
<svg class="mascota animo--${estado}" viewBox="0 0 160 160" width="${tam}" height="${tam}" role="img"
     aria-label="Mora, la mascota (${estado})">
  <ellipse class="sombra" cx="80" cy="154" rx="44" ry="5" fill="#3E3570" opacity=".14" filter="url(#difuso)"/>
  <g class="cuerpo-entero">
    <!-- cuerpo -->
    <path d="M80 74 C113 74 128 99 126 123 C124 145 107 153 80 153 C53 153 36 145 34 123 C32 99 47 74 80 74 Z"
          fill="url(#g-cuerpo)" filter="url(#peludo)"/>
    <ellipse cx="40" cy="130" rx="8.5" ry="11" transform="rotate(-22 40 130)" fill="url(#g-cuerpo)" filter="url(#peludo)"/>
    <ellipse cx="120" cy="130" rx="8.5" ry="11" transform="rotate(22 120 130)" fill="url(#g-cuerpo)" filter="url(#peludo)"/>
    <!-- sombrero -->
    <g class="sombrero">
      <path d="M10 76 C10 34 46 12 80 12 C114 12 150 34 150 76 C150 89 133 93 80 93 C27 93 10 89 10 76 Z"
            fill="url(#g-sombrero)" filter="url(#brillo)"/>
      <path d="M22 80 C40 88 120 88 138 80" fill="none" stroke="#fff" stroke-opacity=".55" stroke-width="2.5" stroke-linecap="round"/>
      <ellipse cx="52" cy="38" rx="13" ry="8" fill="#fff" opacity=".5" filter="url(#difuso)"/>
      <circle cx="96" cy="30" r="5" fill="#fff" opacity=".45"/>
      <circle cx="122" cy="56" r="4" fill="#fff" opacity=".4"/>
      <circle cx="36" cy="64" r="3" fill="#fff" opacity=".35"/>
    </g>
    <!-- cara -->
    <g class="cara" transform="translate(80 114)">
      <ellipse cx="-27" cy="10" rx="7.5" ry="4.4" fill="#F2A7BD" opacity=".7" filter="url(#difuso)"/>
      <ellipse cx="27" cy="10" rx="7.5" ry="4.4" fill="#F2A7BD" opacity=".7" filter="url(#difuso)"/>
      ${ojos(estado)}
      ${boca(estado)}
    </g>
    ${extras(estado)}
  </g>
</svg>`;
  }

  window.Mascota = { ESTADO, svg };
})();
