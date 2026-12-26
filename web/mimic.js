(() => {
  'use strict';
  const root = document.getElementById('mimicView');
  if (!root) return;

  const MODELS = [
    {
      key: 'newnet',
      name: 'Transformer trained on these backgrounds',
      desc: 'Trained on all four backgrounds',
      primary: true,
    },
    {
      key: 'oldnet',
      name: 'Transformer trained on noise only',
      desc: 'Earlier weights, recalibrated threshold',
      primary: false,
    },
    {
      key: 'adjusted',
      name: 'Periodogram peak, extra terms removed',
      desc: 'Acceleration and angle terms removed',
      primary: false,
    },
    {
      key: 'peak',
      name: 'Periodogram peak',
      desc: 'Classical periodogram baseline',
      primary: false,
    },
  ];

  const BACKGROUNDS = {
    all: {
      label: 'All',
      desc: 'All four backgrounds pooled. Each trial appears with and without an added 120 to 1,500 day orbit.',
    },
    quiet: {
      label: 'Quiet',
      desc: 'Mixed measurement noise only, with and without an added 120 to 1,500 day orbit.',
    },
    activity: {
      label: 'Activity',
      desc: 'Starspots shift the centre of light, with and without an added 120 to 1,500 day orbit.',
    },
    instrument: {
      label: 'Instrument',
      desc: 'Scan-angle bias and calibration jumps, with and without an added 120 to 1,500 day orbit.',
    },
    binary: {
      label: 'Wide binary',
      desc: 'Long-period orbital motion, with and without an added 120 to 1,500 day orbit.',
    },
  };

  const ORDER = ['all', 'quiet', 'activity', 'instrument', 'binary'];
  const TARGET_FPR = 0.02;
  const DASH = '\u2013';

  const esc = (value) =>
    String(value).replace(
      /[&<>"']/g,
      (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch],
    );
  const finite = (value) => {
    const n =
      typeof value === 'number'
        ? value
        : typeof value === 'string' && value.trim() !== ''
          ? Number(value)
          : NaN;
    return Number.isFinite(n) ? n : null;
  };
  const clamp01 = (value) => Math.max(0, Math.min(1, value));
  const count = (value) => {
    const n = finite(value);
    return n == null ? null : Math.max(0, Math.round(n));
  };
  const countText = (n) => (n == null ? DASH : Math.round(n).toLocaleString('en-US'));
  const pct = (value) => (value == null ? DASH : (value * 100).toFixed(1) + '%');
  const coord = (value) => (clamp01(value) * 100).toFixed(1) + '%';

  const state = { results: null, keys: [], selected: null };
  const get = (id) => root.querySelector('#' + id);

  function readReport() {
    try {
      if (typeof mimicReport !== 'undefined') return mimicReport;
    } catch (err) {
      /* fall through */
    }
    return globalThis.mimicReport || null;
  }

  function keysFrom(results) {
    if (!results || typeof results !== 'object') return [];
    const keys = ORDER.filter((k) => results[k] && typeof results[k] === 'object');
    for (const k of Object.keys(results)) {
      if (!keys.includes(k) && results[k] && typeof results[k] === 'object') keys.push(k);
    }
    return keys;
  }

  function metaFor(key) {
    if (BACKGROUNDS[key]) return BACKGROUNDS[key];
    const label = key.replace(/[_-]+/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase());
    return { label, desc: 'Held-out simulated trials under the same fixed thresholds.' };
  }

  function normCI(raw) {
    if (!Array.isArray(raw) || raw.length < 2) return null;
    const a = finite(raw[0]);
    const b = finite(raw[1]);
    return a == null || b == null ? null : [clamp01(Math.min(a, b)), clamp01(Math.max(a, b))];
  }

  function buildRows(key) {
    const block =
      state.results[key] && typeof state.results[key] === 'object' ? state.results[key] : {};
    return MODELS.map((model) => {
      const src = block[model.key] && typeof block[model.key] === 'object' ? block[model.key] : {};
      const pos = count(src.pos);
      const neg = count(src.neg);
      let tpr = finite(src.tpr);
      let fpr = finite(src.fpr);
      const tp = count(src.tp);
      const fp = count(src.fp);
      if (tpr == null && tp != null && pos) tpr = clamp01(tp / pos);
      else if (tpr != null) tpr = clamp01(tpr);
      if (fpr == null && fp != null && neg) fpr = clamp01(fp / neg);
      else if (fpr != null) fpr = clamp01(fpr);
      return {
        ...model,
        auc: finite(src.auc),
        tpr,
        fpr,
        tp,
        fp,
        pos,
        neg,
        tprCi: normCI(src.tpr_ci),
        fprCi: normCI(src.fpr_ci),
      };
    });
  }

  function barCell(value, scale, primary, marker) {
    if (value == null) return '<span class="exp-val">' + DASH + '</span>';
    return (
      '<div class="exp-bar-wrap">' +
      '<span class="exp-track" aria-hidden="true">' +
      '<span class="exp-fill' +
      (primary ? ' exp-fill--primary' : '') +
      '" style="width:' +
      coord(value / scale) +
      '"></span>' +
      (marker || '') +
      '</span>' +
      '<span class="exp-val">' +
      pct(value) +
      '</span>' +
      '</div>'
    );
  }

  function renderSelected() {
    const key = state.selected;
    if (!key) return;
    const meta = metaFor(key);
    const rows = buildRows(key);
    const maxFpr = Math.max(0.08, ...rows.map((r) => (r.fpr != null ? r.fpr * 1.15 : 0)));
    const fprScale = Math.min(1, maxFpr);
    const targetLeft = coord(TARGET_FPR / fprScale);

    get('mimicDesc').textContent = meta.desc;
    get('mimicRows').innerHTML = rows
      .map((row) => {
        const foundSub =
          row.tp != null && row.pos != null ? countText(row.tp) + ' / ' + countText(row.pos) : DASH;
        const fpSub =
          row.fp != null && row.neg != null ? countText(row.fp) + ' / ' + countText(row.neg) : DASH;
        return (
          '<tr>' +
          '<th scope="row"><span class="exp-model-name">' +
          esc(row.name) +
          '</span><span class="exp-model-desc">' +
          esc(row.desc) +
          '</span></th>' +
          '<td class="num">' +
          barCell(row.tpr, 1, row.primary) +
          '<span class="exp-ci">' +
          esc(foundSub) +
          '</span></td>' +
          '<td class="num">' +
          barCell(
            row.fpr,
            fprScale,
            false,
            '<span class="exp-target" style="left:' + targetLeft + '"></span>',
          ) +
          '<span class="exp-ci">' +
          esc(fpSub) +
          '</span></td>' +
          '<td class="num">' +
          (row.auc != null ? row.auc.toFixed(3) : DASH) +
          '</td>' +
          '</tr>'
        );
      })
      .join('');
    get('mimicScale').textContent =
      'False-alarm bars use a 0 to ' +
      (fprScale * 100).toFixed(0) +
      '% scale. Vertical mark shows the 2% pooled calibration target.';

    get('mimicTabs')
      .querySelectorAll('[data-mimic-tab]')
      .forEach((btn) => {
        const on = btn.dataset.mimicTab === key;
        btn.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
  }

  function build() {
    const report = readReport();
    state.results =
      report && typeof report === 'object' && report.results && typeof report.results === 'object'
        ? report.results
        : null;
    state.keys = keysFrom(state.results);
    if (!state.keys.length) {
      root.innerHTML =
        '<div class="empty-state"><strong>False-alarm results are not available.</strong> Add <code>mimicReport</code> before <code>mimic.js</code>.</div>';
      return;
    }
    state.selected = state.keys.includes('all') ? 'all' : state.keys[0];
    root.innerHTML =
      '<p class="sub-lead">Tests whether starspots, instrument errors and wide binaries are mistaken for a 120 to 1,500 day orbit on real Gaia DR4 schedules. All signals are simulated.</p>' +
      '<div class="controls-row">' +
      '<div class="control-group">' +
      '<span class="control-label" id="mimicBgLabel">Background</span>' +
      '<div class="seg-inline" role="group" aria-labelledby="mimicBgLabel" id="mimicTabs">' +
      state.keys
        .map(
          (k) =>
            '<button type="button" data-mimic-tab="' +
            esc(k) +
            '" aria-pressed="false">' +
            esc(metaFor(k).label) +
            '</button>',
        )
        .join('') +
      '</div></div></div>' +
      '<p class="muted-note" id="mimicDesc"></p>' +
      '<div class="table-scroll">' +
      '<table class="data-table exp-table">' +
      '<caption class="sr-only">False-alarm test results</caption>' +
      '<thead><tr>' +
      '<th scope="col">Detector</th>' +
      '<th scope="col" class="num">Orbits found</th>' +
      '<th scope="col" class="num">False alarms</th>' +
      '<th scope="col" class="num">AUC</th>' +
      '</tr></thead>' +
      '<tbody id="mimicRows"></tbody>' +
      '</table></div>' +
      '<p class="caption" id="mimicScale"></p>' +
      '<p class="caption">Simulation only. Starspots caused 31 of the 39 false alarms for the background-trained transformer. With its original threshold, the noise-only transformer flagged 412 of 2,048 trials without an orbit.</p>' +
      '<details class="disclosure"><summary>Method and limits</summary><div class="disclosure-body">' +
      '<p>Each detector has one threshold set for 2% pooled false alarms on calibration data. That threshold stays fixed across individual backgrounds, so one background can exceed 2%.</p>' +
      '<p>The first transformer has both new training data and new input features, so the cause of the improvement is not isolated. Test schedules are the same eight Gaia schedules used in the sensor comparison.</p>' +
      '</div></details>';

    const tabs = get('mimicTabs');
    tabs.addEventListener('click', (event) => {
      const btn = event.target.closest && event.target.closest('[data-mimic-tab]');
      if (!btn || !tabs.contains(btn)) return;
      state.selected = btn.dataset.mimicTab;
      renderSelected();
    });
    tabs.addEventListener('keydown', (event) => {
      const btns = Array.from(tabs.querySelectorAll('[data-mimic-tab]'));
      const cur = btns.indexOf(document.activeElement);
      if (cur < 0) return;
      let next = cur;
      if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (cur + 1) % btns.length;
      else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp')
        next = (cur - 1 + btns.length) % btns.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = btns.length - 1;
      else return;
      event.preventDefault();
      state.selected = btns[next].dataset.mimicTab;
      renderSelected();
      btns[next].focus();
    });

    renderSelected();
  }

  build();
})();
