/* Mora: la mascota del Sistema Intelligence. Un osito lavanda y peludito que cambia de cara según el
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
    const brillo = (x) => `<circle cx="${x + 1.8}" cy="-2.4" r="1.8" fill="#fff"/><circle cx="${x - 1.5}" cy="2.4" r=".8" fill="#fff" opacity=".8"/>`;
    switch (estado) {
      case "curioso":
        return `<g class="ojos"><ellipse cx="-20" cy="0" rx="5.6" ry="7" fill="${TINTA}"/><ellipse cx="20" cy="0" rx="5.6" ry="7" fill="${TINTA}"/>${brillo(-20)}${brillo(20)}</g>`;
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
        return `<g class="ojos"><ellipse cx="-20" cy="0" rx="5" ry="6.2" fill="${TINTA}"/><ellipse cx="20" cy="0" rx="5" ry="6.2" fill="${TINTA}"/>${brillo(-20)}${brillo(20)}</g>`;
    }
  }

  // Boca debajo de la nariz (la nariz está en y = 14).
  function boca(estado) {
    const s = `fill="none" stroke="${TINTA}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"`;
    switch (estado) {
      case "curioso":      return `<path d="M0 18 L0 21" ${s}/><ellipse cx="0" cy="25" rx="2.8" ry="3.2" fill="${TINTA}"/>`;
      case "concentrado":  return `<path d="M0 18 L0 21 M-4.5 23 L4.5 23" ${s}/>`;
      case "sobrecargado": return `<path d="M0 18 L0 21 M-7 25 Q-3.5 22 0 25 Q3.5 28 7 25" ${s}/>`;
      case "recuperado":   return `<path d="M0 18 L0 21 M-8 21 Q-4 28 0 21 Q4 28 8 21" ${s}/>`;
      default:             return `<path d="M0 18 L0 21 M-6 21 Q-3 25 0 21 Q3 25 6 21" ${s}/>`;
    }
  }

  function extras(estado) {
    switch (estado) {
      case "sobrecargado":
        return `<path class="gota" d="M138 40 q6 9 0 14 q-6 -5 0 -14z" fill="#CFE0F6" stroke="#8FB1E6" stroke-width="1.2"/>
                <g stroke="#9C88E4" stroke-width="2" stroke-linecap="round" opacity=".8"><path d="M20 30 l-7 -6"/><path d="M30 20 l-3 -9"/></g>`;
      case "recuperado":
        return `<g class="destellos" fill="#B7A4EC">
          <path d="M14 66 l2.4 6 6 2.4 -6 2.4 -2.4 6 -2.4 -6 -6 -2.4 6 -2.4z"/>
          <path d="M146 28 l1.8 4.4 4.4 1.8 -4.4 1.8 -1.8 4.4 -1.8 -4.4 -4.4 -1.8 4.4 -1.8z"/>
          <path d="M146 102 l1.4 3.4 3.4 1.4 -3.4 1.4 -1.4 3.4 -1.4 -3.4 -3.4 -1.4 3.4 -1.4z" fill="#BEE5D3"/></g>`;
      case "curioso":
        return `<text class="pregunta" x="138" y="40" font-size="24" font-weight="800" fill="#9C88E4">?</text>`;
      case "concentrado":
        return `<g class="ideas" fill="#B7A4EC"><circle cx="58" cy="10" r="2.4"/><circle cx="80" cy="5" r="1.8"/><circle cx="102" cy="10" r="2.2"/></g>`;
      default:
        return "";
    }
  }

  function svg(estado = "tranquilo", tam = 160) {
    return `
<svg class="mascota animo--${estado}" viewBox="0 0 160 160" width="${tam}" height="${tam}" role="img"
     aria-label="Mora, la osita (${estado})">
  <ellipse class="sombra" cx="80" cy="155" rx="44" ry="5" fill="#3E3570" opacity=".14" filter="url(#difuso)"/>
  <g class="cuerpo-entero">
    <!-- cuerpo, patitas y pancita -->
    <ellipse cx="80" cy="126" rx="40" ry="28" fill="url(#g-pelaje)" filter="url(#peludo)"/>
    <ellipse cx="80" cy="130" rx="24" ry="18" fill="url(#g-crema)" opacity=".9" filter="url(#peludo)"/>
    <ellipse cx="60" cy="150" rx="13" ry="8" fill="url(#g-pelaje)" filter="url(#peludo)"/>
    <ellipse cx="100" cy="150" rx="13" ry="8" fill="url(#g-pelaje)" filter="url(#peludo)"/>
    <ellipse cx="60" cy="151" rx="6" ry="3.6" fill="#F2C3D2" opacity=".85"/>
    <ellipse cx="100" cy="151" rx="6" ry="3.6" fill="#F2C3D2" opacity=".85"/>
    <ellipse cx="44" cy="124" rx="11" ry="15" transform="rotate(20 44 124)" fill="url(#g-pelaje)" filter="url(#peludo)"/>
    <ellipse cx="116" cy="124" rx="11" ry="15" transform="rotate(-20 116 124)" fill="url(#g-pelaje)" filter="url(#peludo)"/>
    <!-- cabeza -->
    <g class="cabeza">
      <circle cx="40" cy="34" r="17" fill="url(#g-pelaje)" filter="url(#peludo)"/>
      <circle cx="120" cy="34" r="17" fill="url(#g-pelaje)" filter="url(#peludo)"/>
      <circle cx="40" cy="35" r="8.5" fill="#F2C3D2" opacity=".9"/>
      <circle cx="120" cy="35" r="8.5" fill="#F2C3D2" opacity=".9"/>
      <ellipse cx="80" cy="70" rx="52" ry="45" fill="url(#g-pelaje)" filter="url(#peludo)"/>
      <ellipse cx="58" cy="44" rx="15" ry="9" fill="#fff" opacity=".35" filter="url(#difuso)"/>
      <!-- cara -->
      <g class="cara" transform="translate(80 72)">
        <ellipse cx="-32" cy="12" rx="8" ry="4.6" fill="#F2A7BD" opacity=".75" filter="url(#difuso)"/>
        <ellipse cx="32" cy="12" rx="8" ry="4.6" fill="#F2A7BD" opacity=".75" filter="url(#difuso)"/>
        <ellipse cx="0" cy="18" rx="17" ry="12.5" fill="url(#g-crema)"/>
        ${ojos(estado)}
        <path d="M-5 12.5 Q0 10.5 5 12.5 Q4 18 0 18.5 Q-4 18 -5 12.5 Z" fill="${TINTA}"/>
        <ellipse cx="-1.5" cy="13" rx="1.6" ry="1" fill="#fff" opacity=".7"/>
        ${boca(estado)}
      </g>
    </g>
    ${extras(estado)}
  </g>
</svg>`;
  }

  window.Mascota = { ESTADO, svg };
})();
