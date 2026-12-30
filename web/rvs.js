(() => {
  'use strict';
  const TURN = 2 * Math.PI;
  const SECONDS = 9; // time for one orbit on screen
  const LIMIT = 80; // km/s
  const NOTES = {
    S725: 'Gaia rates the companion as almost certainly dark. The spectra show two stars.',
    S489: 'The lines split and merge twice in each 90-day orbit.',
    S229: 'The orbit is eccentric, so the lines are apart for only part of it.',
    S1012:
      'Gaia already doubted this one. It is the clearest case and was checked against spectra from 2004 and 2013.',
  };

  const wrap = (x) => x - Math.floor(x);
  const title = (star) => star.name || 'NLTT 45832';

  /** Position angle and distance of the relative orbit at a phase from 0 to 1. */
  function place(star, phase) {
    const e = star.eccentricity;
    const mean = star.start + TURN * phase;
    let anomaly = mean;
    for (let i = 0; i < 30; i++) {
      anomaly -= (anomaly - e * Math.sin(anomaly) - mean) / (1 - e * Math.cos(anomaly));
    }
    const nu =
      2 *
      Math.atan2(
        Math.sqrt(1 + e) * Math.sin(anomaly / 2),
        Math.sqrt(1 - e) * Math.cos(anomaly / 2),
      );
    return {
      angle: star.argument + nu,
      distance: (1 - e * e) / (1 + e * Math.cos(nu)) / (1 + e),
      speed: star.amplitude * (Math.cos(star.argument + nu) + e * Math.cos(star.argument)),
    };
  }

  /** Measured line profile between the two nearest phase steps. */
  function profile(star, phase) {
    const n = star.profiles.length;
    const x = wrap(phase) * n;
    const i = Math.floor(x) % n;
    const f = x - Math.floor(x);
    const next = star.profiles[(i + 1) % n];
    return star.profiles[i].map((y, k) => y * (1 - f) + next[k] * f);
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { place, profile };
    return;
  }

  const root = document.getElementById('starsMount');
  if (!root || typeof rvsReport === 'undefined') return;

  const { velocity, stars } = rvsReport;

  root.innerHTML = `
    <div class="star-picker" role="group" aria-label="Star">${stars
      .map((s, i) => `<button type="button" data-star="${i}">${title(s)}</button>`)
      .join('')}</div>
    <p id="starNote" class="star-note" aria-live="polite"></p>
    <div class="star-transport">
      <button type="button" id="starPlay"></button>
      <input type="range" id="starPhase" min="0" max="1" step="0.005" value="0"
        aria-label="Orbital phase" />
      <output id="starRead"></output>
    </div>
    <div class="star-panels">
      <figure>
        <figcaption>Orbit from above</figcaption>
        <svg id="starOrbit" viewBox="0 0 300 300" role="img"
          aria-label="Two stars moving around their common centre"></svg>
      </figure>
      <figure>
        <figcaption>Measured spectral line</figcaption>
        <svg id="starLine" viewBox="0 0 300 300" role="img"
          aria-label="Line strength against velocity at the selected phase"></svg>
      </figure>
      <figure>
        <figcaption>All phases of the orbit</figcaption>
        <svg id="starTrail" viewBox="0 0 300 300" role="img"
          aria-label="Line strength against velocity for one full orbit"></svg>
      </figure>
    </div>
    <dl id="starFacts" class="star-facts"></dl>`;

  const $ = (id) => root.querySelector('#' + id);
  const x = (v) => 20 + ((v + LIMIT) / (2 * LIMIT)) * 260;
  const height = (y) => 232 - Math.max(-0.14, y) * 190;
  const down = (phase) => 20 + phase * 235;
  const axis = `<g class="star-axis"><path d="M20 262H280"/>${[-50, 0, 50]
    .map((v) => `<path d="M${x(v)} 262v5"/><text x="${x(v)}" y="281">${v}</text>`)
    .join('')}<text x="150" y="297">Velocity (km/s)</text></g>`;

  let star = stars[0];
  let phase = 0.06;
  let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  let last = 0;

  function choose(index) {
    star = stars[index];
    for (const b of root.querySelectorAll('[data-star]')) {
      b.setAttribute('aria-pressed', String(Number(b.dataset.star) === index));
    }
    $('starNote').textContent = NOTES[star.label];
    const ring = (sign) =>
      Array.from({ length: 121 }, (_, i) => {
        const p = place(star, i / 120);
        return [
          150 + sign * p.distance * 100 * Math.cos(p.angle),
          135 - sign * p.distance * 100 * Math.sin(p.angle),
        ]
          .map((v) => v.toFixed(1))
          .join(' ');
      }).join('L');
    $('starOrbit').innerHTML = `
      <path class="ring-a" d="M${ring(1)}"/><path class="ring-b" d="M${ring(-1)}"/>
      <path class="cross" d="M146 135h8M150 131v8"/>
      <circle class="star-a" r="10"/><circle class="star-b" r="10"/>
      <g class="star-axis"><path d="M150 254v20m-4-5 4 5 4-5"/><text x="150" y="292">To Gaia</text></g>`;
    $('starLine').innerHTML = `${axis}
      <path class="zero" d="M20 ${height(0)}H280"/>
      <path class="mark-a" d=""/><path class="mark-b" d=""/>
      <path class="measured" d=""/>`;
    const n = star.profiles.length;
    const cells = star.profiles
      .map((row, j) =>
        row
          .map((y, k) => {
            const shade = Math.min(1, Math.max(0, y));
            if (shade < 0.04) return '';
            const width = 260 / (velocity.length - 1);
            const top = down(Math.max(0, (j - 0.5) / n));
            const tall = (235 / n) * (j ? 1 : 0.5);
            const cell = (yy, hh) =>
              `<rect x="${(x(velocity[k]) - width / 2).toFixed(2)}" y="${yy.toFixed(2)}" width="${width.toFixed(2)}" height="${hh.toFixed(2)}" opacity="${shade.toFixed(2)}"/>`;
            return cell(top, tall) + (j ? '' : cell(down(1 - 0.5 / n), 235 / n / 2));
          })
          .join(''),
      )
      .join('');
    const track = (sign) =>
      [...star.separation, star.separation[0]]
        .map(
          (v, i) =>
            `${x((sign * v) / 2).toFixed(1)} ${down(i / star.separation.length).toFixed(1)}`,
        )
        .join('L');
    $('starTrail').innerHTML = `${axis}<g class="cells">${cells}</g>
      <path class="ring-a" d="M${track(1)}"/><path class="ring-b" d="M${track(-1)}"/>
      <path class="now" d=""/>`;
    const facts = [
      ['If the companion were dark', `${star.mass} Jupiter masses`],
      ['Gaia probability that it is dark', `${(100 * star.dark).toFixed(0)}%`],
      ['Period from Gaia positions', `${star.gaia_period} days`],
      ['Period from the spectra', `${star.period} days`],
      ['Gaia visits used', star.visits],
    ];
    $('starFacts').innerHTML = facts
      .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`)
      .join('');
    draw();
  }

  function draw() {
    const p = place(star, phase);
    const dx = p.distance * 100 * Math.cos(p.angle);
    const dy = p.distance * 100 * Math.sin(p.angle);
    const set = (id, name, values) => {
      const node = $(id).querySelector(name);
      for (const [k, v] of Object.entries(values)) node.setAttribute(k, v);
    };
    set('starOrbit', '.star-a', { cx: 150 + dx, cy: 135 - dy });
    set('starOrbit', '.star-b', { cx: 150 - dx, cy: 135 + dy });
    const line = profile(star, phase)
      .map((y, k) => `${x(velocity[k]).toFixed(1)} ${height(y).toFixed(1)}`)
      .join('L');
    set('starLine', '.measured', { d: 'M' + line });
    set('starLine', '.mark-a', { d: `M${x(p.speed / 2)} 30V262` });
    set('starLine', '.mark-b', { d: `M${x(-p.speed / 2)} 30V262` });
    set('starTrail', '.now', { d: `M20 ${down(phase)}H280` });
    $('starPhase').value = phase;
    $('starRead').textContent =
      `Day ${Math.round(phase * star.period)} of ${Math.round(star.period)}, ` +
      `${Math.abs(p.speed).toFixed(0)} km/s apart`;
  }

  function label() {
    $('starPlay').textContent = playing ? 'Pause' : 'Play';
  }

  function step(now) {
    if (!playing) return;
    if (last) {
      phase = wrap(phase + Math.min(now - last, 100) / 1000 / SECONDS);
      draw();
    }
    last = now;
    requestAnimationFrame(step);
  }

  function play(on) {
    playing = on;
    last = 0;
    label();
    if (on) requestAnimationFrame(step);
  }

  root.addEventListener('click', (event) => {
    const button = event.target.closest('[data-star]');
    if (button) choose(Number(button.dataset.star));
  });
  $('starPlay').onclick = () => play(!playing);
  $('starPhase').oninput = (event) => {
    play(false);
    phase = Math.min(Number(event.target.value), 0.999);
    draw();
  };
  choose(0);
  play(playing);
})();
