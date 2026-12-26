(() => {
  'use strict';
  const button = document.getElementById('mimicButton'),
    dialog = document.getElementById('mimicView');
  if (!button || !dialog) return;
  const MODELS = [
    {
      key: 'newnet',
      name: 'Network trained on mimics',
      short: 'Mimic-trained',
      desc: 'Trained on all four backgrounds',
      color: '#1f5f99',
    },
    {
      key: 'oldnet',
      name: 'Network trained on noise',
      short: 'Noise-trained',
      desc: 'Earlier weights, new threshold',
      color: '#6a4c93',
    },
    {
      key: 'adjusted',
      name: 'Adjusted peak',
      short: 'Adjusted peak',
      desc: 'Acceleration and angle terms removed',
      color: '#2f7d6b',
    },
    {
      key: 'peak',
      name: 'Normalized periodogram peak',
      short: 'Peak',
      desc: 'Classical periodogram baseline',
      color: '#b5480f',
    },
  ];
  const BACKGROUNDS = {
    all: {
      label: 'All backgrounds',
      title: 'All backgrounds, pooled',
      desc: 'Pooled across all four backgrounds. Each appears with and without an added 120–1500 d orbit.',
    },
    quiet: {
      label: 'Quiet',
      title: 'Quiet background',
      desc: 'Mixed noise is still present. Trials appear with and without an added 120–1500 d orbit.',
    },
    activity: {
      label: 'Activity',
      title: 'Activity background',
      desc: 'Activity means an evolving photocentre. Trials appear with and without an added 120–1500 d orbit.',
    },
    instrument: {
      label: 'Instrument',
      title: 'Instrument background',
      desc: 'Scan-angle bias and jumps are present. Trials appear with and without an added 120–1500 d orbit.',
    },
    binary: {
      label: 'Binary',
      title: 'Binary background',
      desc: 'Long-period orbital motion is present. Trials appear with and without an added 120–1500 d orbit.',
    },
  };
  const ORDER = ['all', 'quiet', 'activity', 'instrument', 'binary'],
    TARGET_FPR = 0.02,
    FPR_STEPS = [0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1];
  const DETAILS =
    '<p><b>Held-out design.</b> Measurements are simulated on real held-out Gaia schedules. Each background appears with and without an added 120–1500 d orbit. Positive trials include that orbit, and negative trials use the same background without it. Held-out schedules are not used to fit detectors or set thresholds.</p>' +
    '<p><b>Backgrounds.</b> Quiet still contains mixed noise. Activity means an evolving photocentre. Instrument systematics add scan-angle bias and jumps. Binary adds long-period orbital motion.</p>' +
    '<p><b>Thresholds and scoring.</b> Each detector has a separate threshold, set once for 2% pooled false alarms on balanced calibration backgrounds, then kept fixed for every background. A single background’s false-alarm rate can therefore differ from 2%. The target applies to pooled false alarms. Recall is TP / positive trials. False-alarm rate is FP / negative trials. The noise-trained network’s original threshold flagged 412 of 2,048 controls here. Recalibration reduced this to 36. Bands show the confidence intervals. FPR bars share a zoomed scale within each background and mark the 2% target. AUC ranks with-orbit trials above without-orbit trials. A score of 0.5 is chance and 1 is perfect.</p>' +
    '<p><b>Limits.</b> The 95% Wilson intervals cover simulated trials on eight fixed test schedules. It covers these injected orbits and mimic backgrounds only. Identical photocentre paths cannot distinguish a star from a planet.</p>';
  const state = { results: null, keys: [], selected: null };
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
  const countText = (n) => (n == null ? '—' : Math.round(n).toLocaleString('en-US')),
    pct = (value) => (value * 100).toFixed(1) + '%';
  const ciText = (ci) => (ci ? 'CI ' + pct(ci[0]) + '–' + pct(ci[1]) : 'CI —');
  const coord = (value) => (clamp01(value) * 100).toFixed(2).replace(/\.?0+$/, '') + '%',
    scaleText = (value) => (value * 100).toFixed(1).replace(/\.0$/, '') + '%';
  const get = (id) => dialog.querySelector('#' + id);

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
    const keys = ORDER.filter((key) => results[key] && typeof results[key] === 'object');
    for (const key of Object.keys(results))
      if (!keys.includes(key) && results[key] && typeof results[key] === 'object') keys.push(key);
    return keys;
  }
  function metaFor(key, index) {
    const num = String(index + 1).padStart(2, '0'),
      known = BACKGROUNDS[key],
      label = key.replace(/[_-]+/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase());
    return known
      ? { ...known, num }
      : {
          label,
          title: label + ' background',
          desc: 'Held-out trials under the same fixed thresholds.',
          num,
        };
  }
  function normCI(raw) {
    if (!Array.isArray(raw) || raw.length < 2) return null;
    const a = finite(raw[0]),
      b = finite(raw[1]);
    return a == null || b == null ? null : [clamp01(Math.min(a, b)), clamp01(Math.max(a, b))];
  }
  function buildRows(key) {
    const block =
      state.results[key] && typeof state.results[key] === 'object' ? state.results[key] : {};
    return MODELS.map((model) => {
      const src = block[model.key] && typeof block[model.key] === 'object' ? block[model.key] : {},
        pos = count(src.pos),
        neg = count(src.neg);
      let tpr = finite(src.tpr),
        fpr = finite(src.fpr),
        tp = count(src.tp),
        fp = count(src.fp);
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
  function fprScale(rows) {
    let max = TARGET_FPR;
    for (const row of rows) {
      if (row.fpr != null) max = Math.max(max, row.fpr * 1.08);
      if (row.fprCi) max = Math.max(max, row.fprCi[1] * 1.08);
    }
    return FPR_STEPS.find((step) => step >= max) || 1;
  }
  function track(kind, value, ci, scale = 1) {
    let inner =
      value == null ? '' : `<span class="mimic-fill" style="width:${coord(value / scale)}"></span>`;
    if (value != null && ci) {
      const left = coord(ci[0] / scale),
        width = coord(Math.max(0, ci[1] - ci[0]) / scale);
      inner += `<span class="mimic-ci-band" style="left:${left};width:${width}"></span><span class="mimic-ci-whisker" style="left:${left};width:${width}"></span>`;
    }
    if (value != null && kind === 'fpr')
      inner += `<span class="mimic-target" style="left:${coord(TARGET_FPR / scale)}"></span>`;
    if (value != null && kind === 'auc') inner += '<span class="mimic-chance"></span>';
    return `<div class="mimic-track mimic-track--${kind}${value == null ? ' is-empty' : ''}" aria-hidden="true">${inner}</div>`;
  }
  function rowHTML(row, isBest, fprMax) {
    const nameId = `mimicModel-${row.key}`,
      found =
        row.tp != null || row.pos != null
          ? `<b>${countText(row.tp)}</b> / ${countText(row.pos)} found`
          : 'counts —';
    const falsePos =
        row.fp != null || row.neg != null
          ? `<b>${countText(row.fp)}</b> / ${countText(row.neg)} nulls`
          : 'counts —',
      ciTitle = (ci, what) =>
        ci
          ? `Reported confidence interval ${ciText(ci)}`
          : `${what} confidence interval not reported`;
    return `<article class="mimic-row mimic-row--${row.key}${isBest ? ' is-best' : ''}" aria-labelledby="${nameId}"><div class="mimic-id"><span class="mimic-swatch" aria-hidden="true"></span><div class="mimic-id-text"><h4 id="${nameId}">${esc(row.name)}</h4><p>${esc(row.desc)}</p>${isBest ? '<span class="mimic-best">Top recall</span>' : ''}</div></div>
      <div class="mimic-cell mimic-cell--recall"><div class="mimic-cell-head"><span class="mimic-cell-label">Recall <small><abbr title="True positive rate">TPR</abbr></small></span><span class="mimic-cell-value">${row.tpr != null ? pct(row.tpr) : '—'}</span></div>${track('recall', row.tpr, row.tprCi)}<div class="mimic-cell-foot"><span title="${esc(ciTitle(row.tprCi, 'Recall'))}">${ciText(row.tprCi)}</span><span title="True positives / trials with an added 120–1500 d orbit">${found}</span></div></div>
      <div class="mimic-cell mimic-cell--fpr"><div class="mimic-cell-head"><span class="mimic-cell-label">False alarms <small><abbr title="False positive rate">FPR</abbr></small></span><span class="mimic-cell-value">${row.fpr != null ? pct(row.fpr) : '—'}</span></div>${track('fpr', row.fpr, row.fprCi, fprMax)}<div class="mimic-cell-foot"><span title="${esc(ciTitle(row.fprCi, 'False-alarm'))}">${ciText(row.fprCi)}</span><span title="False positives / trials without the added orbit">${falsePos}</span></div></div>
      <div class="mimic-cell mimic-cell--auc"><div class="mimic-cell-head"><span class="mimic-cell-label"><abbr title="Area under the receiver operating characteristic curve">AUC</abbr></span><span class="mimic-cell-value">${row.auc != null ? row.auc.toFixed(3) : '—'}</span></div>${track('auc', row.auc, null)}<div class="mimic-cell-foot"><span>0.5 = chance</span><span>0–1</span></div></div></article>`;
  }
  function summaryHTML(rows) {
    const tested = rows.filter((row) => row.tpr != null),
      best = tested.length ? Math.max(...tested.map((row) => row.tpr)) : null;
    const bestText = best != null ? pct(best) : null,
      leaders = bestText ? tested.filter((row) => pct(row.tpr) === bestText) : [];
    let topSub = 'recall not reported',
      topTitle = 'Best recall among the four detectors',
      topStyle = '';
    if (leaders.length === 1) {
      topSub = leaders[0].short;
      topTitle = `${leaders[0].name}: recall ${bestText}`;
      topStyle = ` style="color:${leaders[0].color}"`;
    } else if (leaders.length > 1) {
      topSub =
        (leaders.length === rows.length
          ? 'All four detectors'
          : leaders.map((row) => row.short).join(' + ')) + ' tied';
      topTitle = `Tied at ${bestText}: ${leaders.map((row) => row.name).join(', ')}`;
    }
    const newer = rows.find((row) => row.key === 'newnet'),
      older = rows.find((row) => row.key === 'oldnet');
    let gain = '—',
      gainSub = 'recall not reported',
      gainClass = '',
      gainTitle = 'Mimic-trained recall minus noise-trained recall';
    if (newer && older && newer.tpr != null && older.tpr != null) {
      const pts = Math.round((newer.tpr - older.tpr) * 1000) / 10;
      gain = (pts > 0 ? '+' : pts < 0 ? '−' : '') + Math.abs(pts).toFixed(1) + ' pts';
      gainSub = 'difference in recall';
      gainTitle = `Mimic-trained minus noise-trained: ${gain} recall (${pct(newer.tpr)} vs ${pct(older.tpr)})`;
      gainClass = pts > 0 ? ' is-positive' : pts < 0 ? ' is-negative' : '';
    }
    const countRow = rows.find((row) => row.pos != null || row.neg != null),
      pos = countRow ? countRow.pos : null,
      neg = countRow ? countRow.neg : null;
    let trials = '—',
      trialsSub = 'trial counts not reported',
      trialsTitle = 'Held-out trials: counts not reported';
    const parts = [];
    if (pos != null) parts.push(countText(pos) + ' with orbit');
    if (neg != null) parts.push(countText(neg) + ' without');
    if (parts.length) {
      trials = countText((pos || 0) + (neg || 0));
      trialsSub = parts.join(', ');
      trialsTitle = 'Held-out trials: ' + trialsSub;
    }
    return `<div class="mimic-stat"><span class="mimic-stat-label">Top recall</span><strong class="mimic-stat-value"${topStyle} title="${esc(topTitle)}">${bestText || '—'}</strong><span class="mimic-stat-sub" title="${esc(topTitle)}">${esc(topSub)}</span></div><div class="mimic-stat"><span class="mimic-stat-label">Mimic- vs noise-trained</span><strong class="mimic-stat-value${gainClass}" title="${esc(gainTitle)}">${gain}</strong><span class="mimic-stat-sub" title="${esc(gainTitle)}">${esc(gainSub)}</span></div><div class="mimic-stat"><span class="mimic-stat-label">False-alarm target</span><strong class="mimic-stat-value">2%</strong><span class="mimic-stat-sub">pooled over backgrounds</span></div><div class="mimic-stat"><span class="mimic-stat-label">Held-out trials</span><strong class="mimic-stat-value">${trials}</strong><span class="mimic-stat-sub" title="${esc(trialsTitle)}">${esc(trialsSub)}</span></div>`;
  }
  function syncTabs() {
    get('mimicTabs')
      .querySelectorAll('[data-mimic-tab]')
      .forEach((tab) => {
        const on = tab.dataset.mimicTab === state.selected;
        tab.setAttribute('aria-selected', on ? 'true' : 'false');
        tab.setAttribute('tabindex', on ? '0' : '-1');
      });
  }
  function renderTabs() {
    const tabsEl = get('mimicTabs');
    tabsEl.hidden = false;
    tabsEl.innerHTML = state.keys
      .map((key, index) => {
        const meta = metaFor(key, index);
        return `<button type="button" class="mimic-tab" role="tab" id="mimicTab-${index}" aria-controls="mimicPanel" aria-selected="false" tabindex="-1" data-mimic-tab="${esc(key)}">${esc(meta.label)}</button>`;
      })
      .join('');
    syncTabs();
  }
  function renderSelected() {
    const key = state.selected;
    if (!key) return;
    const index = Math.max(0, state.keys.indexOf(key)),
      meta = metaFor(key, index),
      rows = buildRows(key),
      fprMax = fprScale(rows),
      tested = rows.filter((row) => row.tpr != null);
    const bestText = tested.length ? pct(Math.max(...tested.map((row) => row.tpr))) : null,
      leaders = bestText ? tested.filter((row) => pct(row.tpr) === bestText) : [],
      summaryEl = get('mimicSummary'),
      panelEl = get('mimicPanel');
    summaryEl.hidden = false;
    summaryEl.innerHTML = summaryHTML(rows);
    panelEl.setAttribute('role', 'tabpanel');
    panelEl.setAttribute('aria-labelledby', `mimicTab-${index}`);
    panelEl.setAttribute('tabindex', '0');
    panelEl.innerHTML = `<div class="mimic-panel-head"><div><h3>${esc(meta.title)}</h3><p>${esc(meta.desc)}</p></div><div class="mimic-legend"><span><i class="mimic-legend-ci" aria-hidden="true"></i>CI band + whisker</span><span><i class="mimic-legend-target" aria-hidden="true"></i>2% target</span><span class="mimic-legend-scale">FPR bars 0–${scaleText(fprMax)}</span></div></div><div class="mimic-rows">${rows.map((row) => rowHTML(row, leaders.includes(row), fprMax)).join('')}</div>`;
    const facts = rows
      .filter((row) => row.tpr != null || row.fpr != null)
      .map((row) => {
        const bits = [];
        if (row.tpr != null)
          bits.push(
            pct(row.tpr) +
              ' recall' +
              (row.tp != null && row.pos != null
                ? ' (' + countText(row.tp) + ' of ' + countText(row.pos) + ')'
                : ''),
          );
        if (row.fpr != null)
          bits.push(
            pct(row.fpr) +
              ' false alarms' +
              (row.fp != null && row.neg != null
                ? ' (' + countText(row.fp) + ' of ' + countText(row.neg) + ')'
                : ''),
          );
        return row.short + ': ' + bits.join(', ');
      });
    get('mimicAnnounce').textContent =
      `${meta.title}. ${facts.length ? facts.join('; ') : 'No metrics reported'}. False-alarm target: 2% pooled on balanced calibration backgrounds. FPR bars use a 0–${scaleText(fprMax)} scale.`;
    syncTabs();
  }
  function renderEmpty() {
    const tabsEl = get('mimicTabs'),
      summaryEl = get('mimicSummary'),
      panelEl = get('mimicPanel'),
      details = dialog.querySelector('.mimic-details');
    tabsEl.hidden = true;
    tabsEl.innerHTML = '';
    summaryEl.hidden = true;
    summaryEl.innerHTML = '';
    if (details) details.hidden = true;
    panelEl.setAttribute('role', 'region');
    panelEl.setAttribute('aria-labelledby', 'mimicTitle');
    panelEl.removeAttribute('tabindex');
    panelEl.innerHTML =
      '<div class="mimic-empty"><strong>Mimic benchmark results are not available.</strong><p>Add the generated <code>mimicReport</code> before <code>mimic.js</code> to review the held-out backgrounds.</p></div>';
    get('mimicAnnounce').textContent = 'Mimic benchmark results are not available.';
  }
  function refresh() {
    const report = readReport();
    state.results =
      report && typeof report === 'object' && report.results && typeof report.results === 'object'
        ? report.results
        : null;
    state.keys = keysFrom(state.results);
    if (!state.keys.length) {
      state.selected = null;
      renderEmpty();
      return;
    }
    if (!state.selected || !state.keys.includes(state.selected))
      state.selected = state.keys.includes('all') ? 'all' : state.keys[0];
    const details = dialog.querySelector('.mimic-details');
    if (details) details.hidden = false;
    renderTabs();
    renderSelected();
    get('mimicDetails').innerHTML = DETAILS;
  }
  function selectKey(key) {
    if (!state.keys.includes(key) || key === state.selected) return;
    state.selected = key;
    renderSelected();
  }
  function setPressed(on) {
    button.setAttribute('aria-pressed', on ? 'true' : 'false');
    button.setAttribute('aria-expanded', on ? 'true' : 'false');
  }
  function showDialog() {
    if (typeof dialog.showModal === 'function') {
      if (!dialog.open) dialog.showModal();
    } else {
      dialog.setAttribute('open', '');
      dialog.setAttribute('aria-modal', 'true');
    }
    setPressed(true);
  }
  function closeDialog() {
    if (typeof dialog.close === 'function') {
      if (dialog.open) dialog.close();
    } else {
      dialog.removeAttribute('open');
      dialog.removeAttribute('aria-modal');
    }
    setPressed(false);
    button.focus();
  }
  function buildSkeleton() {
    dialog.setAttribute('aria-labelledby', 'mimicTitle');
    dialog.setAttribute('aria-describedby', 'mimicLead');
    dialog.innerHTML = `<div class="mimic-shell"><div class="mimic-bar"><button type="button" class="mimic-close" data-mimic-close aria-label="Close mimic benchmark">Close ×</button></div><div class="mimic-scroll"><div class="mimic-intro"><h2 id="mimicTitle">False alarms from other signals</h2><p id="mimicLead">We add a 120–1500 d orbit to simulated data on real held-out Gaia schedules. Each background appears with and without that added orbit. Compare both networks and two period searches at recalibrated thresholds.</p></div><div class="mimic-tabs" id="mimicTabs" role="tablist" aria-label="Test background"></div><section class="mimic-summary" id="mimicSummary" aria-label="Key results for the selected background"></section><section class="mimic-panel" id="mimicPanel" role="region" tabindex="0"></section><p class="mimic-caveat"><b>Simulation only.</b> Stellar activity caused 31 of the mimic-trained network’s 39 false alarms. Open Method to explore how a star and a planet can produce the same wobble.</p><details class="mimic-details"><summary>Method, calibration and limits</summary><div class="mimic-details-body" id="mimicDetails"></div></details><p class="mimic-sr" id="mimicAnnounce" aria-live="polite"></p></div></div>`;
  }

  button.setAttribute('aria-haspopup', 'dialog');
  button.setAttribute('aria-controls', 'mimicView');
  setPressed(false);
  button.addEventListener('click', () => {
    refresh();
    showDialog();
  });
  dialog.addEventListener('close', () => setPressed(false));
  dialog.addEventListener('cancel', (event) => {
    event.preventDefault();
    closeDialog();
  });
  dialog.addEventListener('click', (event) => {
    const closer = event.target.closest && event.target.closest('[data-mimic-close]');
    if (event.target === dialog || (closer && dialog.contains(closer))) closeDialog();
  });
  dialog.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && typeof dialog.showModal !== 'function') {
      event.preventDefault();
      closeDialog();
    }
  });
  buildSkeleton();
  refresh();
  const tabsEl = get('mimicTabs'),
    MOVE = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
  tabsEl.addEventListener('click', (event) => {
    const tab = event.target.closest && event.target.closest('[data-mimic-tab]');
    if (tab && tabsEl.contains(tab)) selectKey(tab.dataset.mimicTab);
  });
  tabsEl.addEventListener('keydown', (event) => {
    const tabs = Array.from(tabsEl.querySelectorAll('[data-mimic-tab]')),
      current = tabs.indexOf(document.activeElement);
    if (!tabs.length) return;
    let next =
      current < 0
        ? Math.max(
            0,
            tabs.findIndex((tab) => tab.dataset.mimicTab === state.selected),
          )
        : current;
    if (MOVE[event.key]) next = (next + MOVE[event.key] + tabs.length) % tabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = tabs.length - 1;
    else return;
    event.preventDefault();
    selectKey(tabs[next].dataset.mimicTab);
    tabs[next].focus();
  });
})();
