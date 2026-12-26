(() => {
  'use strict';
  const root = document.getElementById('transferView');
  if (!root) return;

  const MODELS = [
    {
      key: 'transformer',
      name: 'Transformer',
      desc: 'Physics features and scan transformer',
      primary: true,
    },
    {
      key: 'plain',
      name: 'Transformer, no reconstruction loss',
      desc: 'Same model trained for classification only',
      primary: false,
    },
    {
      key: 'peak',
      name: 'Periodogram peak',
      desc: 'Classical periodogram baseline',
      primary: false,
    },
    {
      key: 'legacy',
      name: 'First transformer',
      desc: 'Earlier model trained on random schedules',
      primary: false,
    },
  ];

  const SCENARIOS = {
    mixed: {
      label: 'Mixed',
      desc: 'Quoted scan errors plus 0.02 to 0.25 mas jitter, correlated noise and 2% outliers.',
    },
    clean: {
      label: 'Clean',
      desc: 'Quoted measurement errors only, with no added noise.',
    },
    stress: {
      label: 'High noise',
      desc: 'Extra 0.35 mas jitter, correlated noise and 4% outliers.',
    },
  };

  const ORDER = ['mixed', 'clean', 'stress'];
  const TARGET_FPR = 0.02;
  const DASH = '\u2013';

  const esc = (value) =>
    String(value).replace(
      /[&<>"']/g,
      (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch],
    );
  const finite = (value) => {
    if (typeof value === 'number') return Number.isFinite(value) ? value : null;
    if (typeof value === 'string' && value.trim() !== '') {
      const n = Number(value);
      return Number.isFinite(n) ? n : null;
    }
    return null;
  };
  const clamp01 = (value) => Math.max(0, Math.min(1, value));
  const count = (value) => {
    const n = finite(value);
    return n == null ? null : Math.max(0, Math.round(n));
  };
  const countText = (n) => (n == null ? DASH : Math.round(n).toLocaleString('en-US'));
  const pct = (value) => (value == null ? DASH : (value * 100).toFixed(1) + '%');
  const coord = (value) => (clamp01(value) * 100).toFixed(1) + '%';

  const state = { results: null, keys: [], selected: null, divisor: 1 };
  const get = (id) => root.querySelector('#' + id);

  function readReport() {
    try {
      if (typeof transferReport !== 'undefined') return transferReport;
    } catch (err) {
      /* fall through */
    }
    return globalThis.transferReport || null;
  }

  function keysFrom(results) {
    if (!results || typeof results !== 'object') return [];
    const keys = ORDER.filter((k) => results[k] && typeof results[k] === 'object');
    for (const k of Object.keys(results)) {
      if (!keys.includes(k) && results[k] && typeof results[k] === 'object') keys.push(k);
    }
    return keys;
  }

  function detectDivisor(results) {
    let max = 0;
    for (const k of Object.keys(results || {})) {
      const block = results[k];
      if (!block || typeof block !== 'object') continue;
      for (const m of MODELS) {
        const raw = block[m.key];
        if (!raw || typeof raw !== 'object') continue;
        for (const v of [raw.tpr, raw.fpr]) {
          const n = finite(v);
          if (n != null) max = Math.max(max, Math.abs(n));
        }
      }
    }
    return max > 1.0000001 ? 100 : 1;
  }

  function metaFor(key) {
    if (SCENARIOS[key]) return SCENARIOS[key];
    const label = key.replace(/[_-]+/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase());
    return { label, desc: 'Held-out simulated trials under the same fixed thresholds.' };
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
      if (tpr != null) tpr = clamp01(tpr / state.divisor);
      if (fpr != null) fpr = clamp01(fpr / state.divisor);
      if (tpr == null && tp != null && pos) tpr = clamp01(tp / pos);
      if (fpr == null && fp != null && neg) fpr = clamp01(fp / neg);
      return { ...model, auc: finite(src.auc), tpr, fpr, tp, fp, pos, neg };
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
    const fprScale = Math.min(1, Math.max(0.05, ...rows.map((r) => (r.fpr || 0) * 1.15)));
    const targetLeft = coord(TARGET_FPR / fprScale);

    get('transferDesc').textContent = meta.desc;
    get('transferRows').innerHTML = rows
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
    get('transferScale').textContent =
      'False-alarm bars use a 0 to ' +
      (fprScale * 100).toFixed(0) +
      '% scale. Vertical mark shows the 2% calibration target.';

    get('transferTabs')
      .querySelectorAll('[data-transfer-tab]')
      .forEach((btn) => {
        btn.setAttribute('aria-pressed', btn.dataset.transferTab === key ? 'true' : 'false');
      });
  }

  function build() {
    const report = readReport();
    state.results =
      report && typeof report === 'object' && report.results && typeof report.results === 'object'
        ? report.results
        : null;
    state.keys = keysFrom(state.results);
    state.divisor = detectDivisor(state.results);
    if (!state.keys.length) {
      root.innerHTML =
        '<div class="empty-state"><strong>Noise test results are not available.</strong> Add <code>transferReport</code> before <code>transfer.js</code>.</div>';
      return;
    }
    state.selected = state.keys.includes('mixed') ? 'mixed' : state.keys[0];
    root.innerHTML =
      '<p class="sub-lead">Simulated orbits and single stars on eight Gaia DR4 schedules under three noise conditions. Thresholds are set once on mixed-noise calibration data.</p>' +
      '<div class="controls-row">' +
      '<div class="control-group">' +
      '<span class="control-label" id="transferScenarioLabel">Noise condition</span>' +
      '<div class="seg-inline" role="group" aria-labelledby="transferScenarioLabel" id="transferTabs">' +
      state.keys
        .map(
          (k) =>
            '<button type="button" data-transfer-tab="' +
            esc(k) +
            '" aria-pressed="false">' +
            esc(metaFor(k).label) +
            '</button>',
        )
        .join('') +
      '</div></div></div>' +
      '<p class="muted-note" id="transferDesc"></p>' +
      '<div class="table-scroll">' +
      '<table class="data-table exp-table">' +
      '<caption class="sr-only">Noise test results</caption>' +
      '<thead><tr>' +
      '<th scope="col">Detector</th>' +
      '<th scope="col" class="num">Orbits found</th>' +
      '<th scope="col" class="num">False alarms</th>' +
      '<th scope="col" class="num">AUC</th>' +
      '</tr></thead>' +
      '<tbody id="transferRows"></tbody>' +
      '</table></div>' +
      '<p class="caption" id="transferScale"></p>' +
      '<p class="caption">Simulation only. Under mixed noise, the periodogram peak finds slightly more orbits than the transformer at this threshold. The orbit reconstruction loss shows no clear benefit.</p>' +
      '<details class="disclosure"><summary>Splits and limits</summary><div class="disclosure-body">' +
      '<p>The 43 Gaia schedules are split into 27 for training, 8 for calibration and 8 for testing. Results come from one split and one training seed.</p>' +
      '</div></details>';

    const tabs = get('transferTabs');
    tabs.addEventListener('click', (event) => {
      const btn = event.target.closest && event.target.closest('[data-transfer-tab]');
      if (!btn || !tabs.contains(btn)) return;
      state.selected = btn.dataset.transferTab;
      renderSelected();
    });
    tabs.addEventListener('keydown', (event) => {
      const btns = Array.from(tabs.querySelectorAll('[data-transfer-tab]'));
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
      state.selected = btns[next].dataset.transferTab;
      renderSelected();
      btns[next].focus();
    });

    renderSelected();
  }

  build();
})();
