const $ = (id) => document.getElementById(id);
const tau = 2 * Math.PI,
  blue = '#1f5f99',
  orange = '#b5480f',
  skyLine = '#8fbbe0';
let useEllipse = false,
  system,
  revealed = false,
  running = true,
  speed = 1,
  day = 823;
let blind = false,
  lab = false,
  selected = null,
  showCloud = true,
  cloud,
  drag;
const params = { mass: 9, period: 720, ecc: 0.22, tilt: 58, noise: 0.12, seed: 73 };
function canvas(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight,
    d = Math.min(2, devicePixelRatio);
  if (el.width !== Math.round(w * d) || el.height !== Math.round(h * d)) {
    el.width = Math.round(w * d);
    el.height = Math.round(h * d);
  }
  const c = el.getContext('2d');
  c.setTransform(d, 0, 0, d, 0, 0);
  c.clearRect(0, 0, w, h);
  return [c, w, h];
}
function dot(c, x, y, r, color) {
  c.beginPath();
  c.arc(x, y, r, 0, tau);
  c.fillStyle = color;
  c.fill();
}
function line(c, x, y, u, v, color) {
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(u, v);
  c.strokeStyle = color;
  c.stroke();
}
function draw() {
  const [c, w, h] = canvas('sky'),
    ox = w / 2,
    oy = h / 2 + 12;
  const [a, b, f, g] = system.coeff;
  const xy = (t) => {
    const [X, Y] = system.ecc ? keplerXY(t, system.ecc) : [Math.cos(t), Math.sin(t)];
    return [a * X + f * Y, b * X + g * Y];
  };
  const scale = Math.min(
    (w * 0.38) / (Math.hypot(a, f) + Math.abs(a) * (system.ecc || 0)),
    (h / 2 - 110) / (Math.hypot(b, g) + Math.abs(b) * (system.ecc || 0)),
  );
  const pos = (t) => {
    let [x, y] = xy(t);
    return [ox + x * scale, oy - y * scale];
  };
  c.fillStyle = '#15171a';
  c.fillRect(0, 0, w, h);
  c.lineWidth = 1;
  if (lab && !blind) drawLab(c, w, h, params, day);
  else {
    if (showCloud && cloud) {
      for (const [period, a, b, f, g] of cloud.samples) {
        c.beginPath();
        for (let j = 0; j <= 72; j++) {
          const t = (j * tau) / 72;
          c.lineTo(
            ox + scale * (a * Math.cos(t) + f * Math.sin(t)),
            oy - scale * (b * Math.cos(t) + g * Math.sin(t)),
          );
        }
        c.strokeStyle = '#ffffff1c';
        c.stroke();
        const t = (day * tau) / period;
        dot(
          c,
          ox + scale * (a * Math.cos(t) + f * Math.sin(t)),
          oy - scale * (b * Math.cos(t) + g * Math.sin(t)),
          1.65,
          '#ffffff66',
        );
      }
    }
    line(c, ox - 6, oy, ox + 6, oy, skyLine);
    line(c, ox, oy - 6, ox, oy + 6, skyLine);
    const phase = (day * tau) / system.period + (lab ? 0 : (system.phase ?? 0));
    const [x, y] = pos(phase);
    c.setLineDash([3, 6]);
    line(c, ox, oy, x, y, '#ffffff77');
    c.setLineDash([]);
    let point = pos(phase);
    for (let i = 1; i <= 240; i++) {
      const next = pos(phase + (i * tau) / 240);
      c.lineWidth = 1.5;
      line(c, ...point, ...next, 'rgba(143,187,224,' + (0.26 + 0.74 * (i / 240) ** 4) + ')');
      point = next;
    }
    for (let i = 0; i < 24; i++) dot(c, ...pos((i * tau) / 24), 1.6, skyLine);
    dot(c, x, y, 8, '#f2c14e');
    c.fillStyle = '#d0d0cc';
    c.font = '12px system-ui, sans-serif';
    line(c, 24, h - 83, 84, h - 83, '#d0d0cc');
    c.fillText((60 / scale).toFixed(2) + ' mas', 24, h - 91);
  }
  $('time').value = day;
  $('day').value = 'Day ' + Math.floor(day);
  const [ctx, W, H] = canvas('chart');
  if (system.summary) {
    const R = Math.max(Math.hypot(a, f), Math.hypot(b, g)) * (1 + system.ecc);
    for (const k of [0, 1]) {
      ctx.beginPath();
      for (let j = 0; j <= W; j++) {
        const v = xy((((tau * j) / W) * 2009) / system.period)[k];
        ctx.lineTo(j, H / 2 - (v * H * 0.43) / R);
      }
      ctx.strokeStyle = k ? blue : orange;
      ctx.stroke();
    }
    line(ctx, (day * W) / 2009, 0, (day * W) / 2009, H, '#1c1c1c99');
    return;
  }
  const limit =
    Math.max(
      0.1,
      ...system.scans.map((r, i) =>
        Math.max(Math.abs(r[3]), revealed || i >= (system.held ?? 12) ? Math.abs(r[2]) : 0),
      ),
    ) * 1.1;
  const X = (t) => 44 + (t / 2009) * (W - 56),
    Y = (v) => H / 2 - 8 - (v * (H - 38)) / (2 * limit);
  ctx.font = '12px system-ui, sans-serif';
  ctx.fillStyle = '#5c5c58';
  for (let i = -2; i <= 2; i++) {
    line(ctx, 40, Y((i * limit) / 2), W, Y((i * limit) / 2), '#d9d9d4');
    ctx.fillText(((i * limit) / 2).toFixed(limit < 1 ? 2 : 1), 3, Y((i * limit) / 2) + 4);
  }
  for (let i = 0; i <= 2000; i += W < 600 ? 1000 : 500)
    ctx.fillText(i + 'd', Math.min(X(i) - 16, W - 36), H - 2);
  const end = system.held === 0 ? 44 : X(system.scans[system.held ?? 12][0]);
  ctx.fillStyle = '#b5480f12';
  ctx.fillRect(44, 4, end - 44, H - 24);
  line(ctx, X(day), 5, X(day), H - 19, '#1c1c1c99');
  system.scans.forEach(([t, theta, m, p], i) => {
    const u = X(t);
    if (i >= (system.held ?? 12) || revealed) dot(ctx, u, Y(m), 2.6, orange);
    ctx.beginPath();
    ctx.arc(u, Y(p), 3, 0, tau);
    ctx.strokeStyle = blue;
    ctx.stroke();
  });
  $('time').value = day;
  $('day').value = 'Day ' + Math.floor(day);
}
function calibrated(raw) {
  const p = Math.max(1e-6, Math.min(1 - 1e-6, raw));
  return 1 / (1 + Math.exp(-calibration.slope * Math.log(p / (1 - p)) - calibration.intercept));
}
function update() {
  $('inspect').textContent = 'Select a point on the chart to move through time.';
  const idx = $('target').selectedIndex;
  const base = lab ? system : selected || [real, ...demo.cases, fits.stress][idx];
  const alternative = lab ? null : fits[selected?.id ?? idx];
  const elliptical = !!alternative && useEllipse;
  system = elliptical ? { ...base, ...alternative, truth: base.truth, score: base.score } : base;
  $('modelSwitch').hidden = !alternative;
  $('elliptical').setAttribute('aria-pressed', elliptical);
  $('circular').setAttribute('aria-pressed', !elliptical);
  const s = system,
    n = s.held ?? 12,
    actual = !lab && (selected || idx === 0);
  cloud = lab || selected || elliptical ? null : clouds[idx];
  $('preset').hidden = lab;
  $('lab').hidden = !lab;
  $('cloud').hidden = !cloud;
  $('reset').hidden = !lab || blind;
  $('sliders').hidden = $('noiseSeed').hidden = blind;
  $('mystery').hidden = !blind;
  $('challenge').textContent = blind ? 'Skip case' : 'Blind test';
  $('cloud').setAttribute('aria-pressed', showCloud);
  $('create').setAttribute('aria-pressed', lab);
  $('observe').setAttribute('aria-pressed', !lab);
  $('sky').style.cursor = lab ? 'grab' : 'default';
  document.querySelector('.badge').textContent = blind
    ? 'Simulated, sky plane'
    : lab
      ? 'Simulated, 3D view'
      : actual
        ? 'Gaia DR4, sky plane'
        : 'Simulated, sky plane';
  document.querySelector('.canvas-title').textContent = blind
    ? 'Unknown system'
    : lab
      ? 'Planet builder'
      : selected
        ? selected.name || 'Gaia ' + selected.id
        : idx === 0
          ? 'HD 81040'
          : 'Stellar reflex orbit';
  $('verdict').textContent = lab
    ? 'Live circular fit'
    : actual
      ? 'Simplified fit. See Earlier experiments for the stricter reduction.'
      : 'Simulated measurements';
  $('scoreLabel').textContent = s.summary
    ? 'Published period'
    : elliptical
      ? 'Eccentric period'
      : 'Best circular period';
  document.querySelector('.plot small').textContent = s.summary
    ? 'Projected motion from periastron'
    : 'Along-scan motion (mas)';
  document.querySelector('.plot span').innerHTML = s.summary
    ? '<i class="swatch swatch--binary" aria-hidden="true"></i>East <i class="swatch swatch--planet" aria-hidden="true"></i>North'
    : '<i class="swatch swatch--binary" aria-hidden="true"></i>Measured <i class="swatch swatch--ring-planet" aria-hidden="true"></i>Model';
  $('score').textContent = s.period.toFixed(1) + ' d';
  const stats = [['Scans fitted', s.scans.length - n + ' / ' + s.scans.length]];
  if (alternative)
    stats.push(['BIC preference', alternative.deltaBic > 0 ? 'Eccentric' : 'Circular']);
  if (elliptical) stats.push(['Eccentricity', s.ecc.toFixed(3)], ['ΔBIC', s.deltaBic.toFixed(1)]);
  if (cloud) stats.push(['90% interval', Math.round(cloud.lo) + '–' + Math.round(cloud.hi) + ' d']);
  if (actual) {
    if (s.published) stats.push(['Published period', s.published.toFixed(1) + ' d']);
    stats.push(['Early visits', n]);
  } else if (lab) {
    stats.push(
      ['Stellar orbit', s.amplitude.toFixed(3) + ' mas'],
      ['Adjusted score', calibrated(s.score).toFixed(3)],
    );
  } else if (idx === 5) {
    stats.push(
      ['Injected period', revealed ? '571 d' : 'Hidden'],
      ['Injected shape', revealed ? 'e = 0.65' : 'Hidden'],
    );
  } else {
    stats.push(
      ['Adjusted score', calibrated(transformer.scores[idx - 1]).toFixed(3)],
      ['MLP score', s.score.toFixed(3)],
      ['Injected period', revealed ? (s.truth ? s.truth + ' d' : 'None') : 'Hidden'],
    );
  }
  if (!blind && !actual && (lab || idx < 5)) {
    const value = calibrated(lab ? s.score : transformer.scores[idx - 1]);
    stats.push(['Detector', value >= calibration.threshold ? 'Signal' : 'Below threshold']);
  }
  if (blind) stats.splice(1);
  if (s.summary)
    stats.splice(
      0,
      stats.length,
      ['Eccentricity', s.ecc.toFixed(3)],
      ['Start', 'Periastron'],
      ['Simulated recovery', s.hits + ' / 10'],
    );
  $('stats').innerHTML = stats
    .map(([k, v]) => '<div><dt>' + k + '</dt><dd>' + v + '</dd></div>')
    .join('');
  $('reveal').hidden = !n;
  $('reveal').textContent = revealed
    ? 'Hide early scans'
    : 'Reveal ' + n + ' hidden ' + (n === 1 ? 'scan' : 'scans');
  $('assessment').textContent = !n
    ? 'No early visits available for testing.'
    : revealed
      ? 'Early error in mas: orbit ' +
        s.rms.toFixed(3) +
        ', single star ' +
        s.nullRms.toFixed(3) +
        '. ' +
        (s.rms < s.nullRms ? 'Orbit' : 'Single star') +
        ' predicts better.'
      : 'Early observations are excluded from both fits.';
  if (alternative && revealed && n)
    $('assessment').textContent =
      'Early RMSE in mas: circular ' +
      base.rms.toFixed(3) +
      ', eccentric ' +
      alternative.rms.toFixed(3) +
      ', single star ' +
      base.nullRms.toFixed(3) +
      '. Lower is better.';
  if (s.summary)
    $('assessment').textContent =
      'Projected from published Gaia orbital coefficients. Recovery counts how often 10 simulated scan sets recovered the period to within 5%.';
  if (elliptical && s.ecc > 0.8499)
    $('assessment').textContent += ' Fit reached the e = 0.85 limit. Shape uncertain.';
  if (actual && n)
    $('assessment').textContent +=
      base === real ? ' Two visits only 1.8 h apart.' : ' This comparison cannot confirm a planet.';
  draw();
}
function choose(row = null) {
  useEllipse = false;
  blind = false;
  selected = row;
  lab = false;
  revealed = false;
  if ($('target').options.length > 6) {
    const old = $('target').selectedIndex;
    $('target').remove(6);
    $('target').selectedIndex = old === 6 ? 0 : old;
  }
  if (row) {
    $('target').add(new Option(row.name || row.id));
    $('target').selectedIndex = 6;
  }
  update();
}
$('elliptical').onclick = () => {
  useEllipse = true;
  update();
};
$('circular').onclick = () => {
  useEllipse = false;
  update();
};
$('observe').onclick = () => choose();
$('target').onchange = () => choose();
$('cloud').onclick = () => {
  showCloud = !showCloud;
  update();
};
$('reveal').onclick = () => {
  revealed = !revealed;
  update();
};
$('bench').textContent =
  'On the 600 development simulations, the first transformer scored ' +
  (100 * transformer.accuracy).toFixed(1) +
  '% accuracy, the summary-feature MLP scored ' +
  (100 * demo.metrics.accuracy).toFixed(1) +
  '%, and the peak threshold scored ' +
  (100 * demo.metrics.peakBaseline).toFixed(1) +
  '%. On 1,000 fresh examples, the transformer scored 89.9% against 91.5% for the threshold.';
function activateTab(tabId) {
  const btn = $(tabId);
  if (!btn) return;
  const bar = btn.closest('[data-tab-group]');
  if (!bar) return;
  bar.querySelectorAll('[role="tab"]').forEach((tab) => {
    const on = tab === btn;
    tab.setAttribute('aria-selected', on ? 'true' : 'false');
    tab.setAttribute('tabindex', on ? '0' : '-1');
    const panel = $(tab.getAttribute('aria-controls'));
    if (panel) panel.hidden = !on;
  });
  if (tabId === 'tab-tool-viewer') {
    draw();
  } else if (tabId === 'tab-tool-planner') {
    if (typeof window.showPlan === 'function') window.showPlan();
  } else if (tabId === 'tab-tool-catalogue') {
    populate();
  }
}
document.querySelectorAll('[data-tab-group]').forEach((bar) => {
  bar.addEventListener('click', (event) => {
    const tab = event.target.closest && event.target.closest('[role="tab"]');
    if (!tab || !bar.contains(tab)) return;
    activateTab(tab.id);
  });
  bar.addEventListener('keydown', (event) => {
    const tabs = Array.from(bar.querySelectorAll('[role="tab"]'));
    const cur = tabs.indexOf(document.activeElement);
    if (cur < 0) return;
    let next = cur;
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (cur + 1) % tabs.length;
    else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp')
      next = (cur - 1 + tabs.length) % tabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = tabs.length - 1;
    else return;
    event.preventDefault();
    activateTab(tabs[next].id);
    tabs[next].focus();
  });
});
function populate() {
  const query = $('query').value.toLowerCase().trim();
  const rows = catalogue.filter(
    (r) =>
      [true, r.held > 0, r.held >= 5, !r.summary, r.summary][$('filter').selectedIndex] &&
      (r.id + ' ' + r.name).toLowerCase().includes(query),
  );
  $('summary').textContent =
    rows.length +
    ' of ' +
    catalogue.length +
    ' sources, ' +
    catalogue.filter((r) => !r.summary).length +
    ' with local fits. Other paths use published coefficients.';
  $('catalogueRows').replaceChildren();
  for (const r of rows) {
    const tr = $('catalogueRows').insertRow(),
      btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = r.name || r.id;
    btn.onclick = () => {
      activateTab('tab-tool-viewer');
      choose(r);
    };
    const nameCell = document.createElement('th');
    nameCell.scope = 'row';
    nameCell.append(btn);
    tr.append(nameCell);
    for (const value of [
      r.summary ? '\u2013' : r.period.toFixed(1),
      r.published?.toFixed(1) ?? '\u2013',
      r.summary ? '\u2013' : r.held,
    ]) {
      const td = tr.insertCell();
      td.className = 'num';
      td.textContent = value;
    }
  }
}
$('query').oninput = $('filter').onchange = populate;
populate();
function resimulate(hidden = false) {
  blind = hidden === true;
  $('outcome').textContent = '';
  lab = true;
  selected = null;
  revealed = false;
  system = simulateSandbox(params);
  system.score = classifySequence(system.tokens);
  update();
}
$('create').onclick = resimulate;
$('noiseSeed').onclick = () => {
  params.seed++;
  resimulate();
};
for (const [key, label, min, max, step, unit] of [
  ['mass', 'Mass', 0, 15, 0.5, ' Mⱼ'],
  ['period', 'Period', 120, 1500, 10, ' d'],
  ['ecc', 'Eccentricity', 0, 0.75, 0.01, ''],
  ['tilt', 'Inclination', 0, 180, 1, '°'],
  ['noise', 'Noise', 0.03, 0.6, 0.01, ' mas'],
]) {
  const tag = document.createElement('label');
  tag.innerHTML =
    label +
    '<output>' +
    params[key] +
    unit +
    '</output><input type="range" id="' +
    key +
    '" min="' +
    min +
    '" max="' +
    max +
    '" step="' +
    step +
    '" value="' +
    params[key] +
    '">';
  $('sliders').append(tag);
  $(key).oninput = (e) => {
    params[key] = Number(e.target.value);
    tag.querySelector('output').value = params[key] + unit;
    resimulate();
  };
}
$('reset').onclick = () => {
  Object.assign(camera, { yaw: -0.48, pitch: 0.18, zoom: 1 });
  draw();
};
$('sky').onpointerdown = (e) => {
  if (lab && !blind) {
    drag = e;
    $('sky').setPointerCapture(e.pointerId);
  }
};
$('sky').onpointermove = (e) => {
  if (!drag || !lab || blind) return;
  camera.yaw += (e.clientX - drag.clientX) * 0.01;
  camera.pitch += (e.clientY - drag.clientY) * 0.01;
  drag = e;
  draw();
};
$('sky').onlostpointercapture = () => (drag = null);
$('sky').onwheel = (e) => {
  if (!lab || blind) return;
  e.preventDefault();
  camera.zoom = Math.min(2.2, Math.max(0.4, camera.zoom * Math.exp(-e.deltaY * 0.001)));
  draw();
};
function play(value) {
  running = value;
  $('play').textContent = value ? 'Ⅱ' : '▶';
  $('play').ariaLabel = value ? 'Pause orbit' : 'Play orbit';
}
$('play').onclick = () => play(!running);
$('time').oninput = (e) => {
  play(false);
  day = Number(e.target.value);
  draw();
};
$('speed').onclick = () => {
  speed = speed === 4 ? 1 : speed * 2;
  $('speed').textContent = speed + '×';
};
window.onresize = draw;
update();
play(!matchMedia('(prefers-reduced-motion: reduce)').matches);
let last = performance.now();
function animate(now) {
  if (running && now - last >= 32) {
    day = (day + Math.min(now - last, 100) * speed * 0.055) % 2009;
    draw();
  }
  if (now - last >= 32) last = now;
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
function inspect(event) {
  const rect = $('chart').getBoundingClientRect();
  const fraction =
    (event.clientX - rect.left - (system.summary ? 0 : 44)) /
    (rect.width - (system.summary ? 0 : 56));
  const t = Math.max(0, Math.min(2009, 2009 * fraction));
  if (system.summary) {
    $('inspect').textContent = 'Day ' + Math.round(t) + ' from periastron. Click to seek.';
    return t;
  }
  const nearest = system.scans.reduce(
    (best, row, i) => (Math.abs(row[0] - t) < Math.abs(system.scans[best][0] - t) ? i : best),
    0,
  );
  const [time, angle, m, p, error] = system.scans[nearest];
  const hidden = nearest < (system.held ?? 12) && !revealed;
  $('inspect').textContent =
    'Day ' +
    time.toFixed(1) +
    ': ' +
    (hidden ? 'Measurement hidden' : m.toFixed(3) + ' ± ' + error.toFixed(3) + ' mas') +
    ', fit ' +
    p.toFixed(3) +
    ' mas';
  return time;
}
$('chart').onpointermove = inspect;
$('chart').onclick = (e) => {
  play(false);
  day = inspect(e);
  draw();
};
$('chart').onpointerleave = () => ($('inspect').textContent = '');

$('challenge').onclick = () => {
  const pick = (n) => Math.floor(Math.random() * n);
  Object.assign(params, {
    mass: pick(2) ? 2 + pick(25) / 2 : 0,
    period: 180 + 10 * pick(131),
    ecc: pick(36) / 100,
    tilt: pick(181),
    noise: 0.1 + pick(31) / 100,
    seed: pick(1000000),
  });
  for (const key of ['mass', 'period', 'ecc', 'tilt', 'noise']) {
    const input = $(key);
    input.value = params[key];
    const unit = { mass: ' Mⱼ', period: ' d', ecc: '', tilt: '°', noise: ' mas' }[key];
    input.parentElement.querySelector('output').value = input.value + unit;
    params[key] = Number(input.value);
  }
  resimulate(true);
};
function answer(guess) {
  const actual = params.mass > 0;
  blind = false;
  revealed = true;
  $('outcome').textContent =
    (guess === actual ? 'Correct. ' : 'Missed. ') +
    (actual ? 'Companion present. ' : 'Single star. ') +
    'Transformer ' +
    (calibrated(system.score) >= calibration.threshold === actual ? 'correct.' : 'missed.');
  update();
}
$('yes').onclick = () => answer(true);
$('no').onclick = () => answer(false);
