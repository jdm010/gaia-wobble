(() => {
  'use strict';

  const button = document.getElementById('transferButton');
  const dialog = document.getElementById('transferView');
  if (!button || !dialog) return;

  const MODELS = [
    {
      key: 'transformer',
      cls: 'transformer',
      name: 'Physics-informed transformer',
      short: 'New transformer',
      desc: 'Physics features + scan transformer',
      color: '#1f5f99',
    },
    {
      key: 'plain',
      cls: 'plain',
      name: 'Classification only',
      short: 'Classification only',
      desc: 'Same model, no orbit loss',
      color: '#2f7d6b',
    },
    {
      key: 'peak',
      cls: 'peak',
      name: 'Normalized periodogram peak',
      short: 'Periodogram peak',
      desc: 'Classical periodogram baseline',
      color: '#b5480f',
    },
    {
      key: 'legacy',
      cls: 'legacy',
      name: 'Legacy transformer',
      short: 'Legacy transformer',
      desc: 'Previous scan transformer',
      color: '#6a4c93',
    },
  ];

  const SCENARIOS = {
    mixed: {
      label: 'Mixed',
      title: 'Mixed held-out test',
      desc: 'Quoted scan errors plus 0.02–0.25 mas jitter, correlated noise and 2% outliers.',
    },
    clean: {
      label: 'Clean',
      title: 'Clean held-out test',
      desc: 'Only the quoted measurement errors, with no additional noise.',
    },
    stress: {
      label: 'Stress',
      title: 'High-noise test',
      desc: 'Extra jitter of 0.35 mas, correlated noise and 4% outliers.',
    },
  };
  const SCENARIO_ORDER = ['mixed', 'clean', 'stress'];
  const TARGET_FPR = 0.02;

  const state = { report: null, results: null, keys: [], selected: null, rateDivisor: 1 };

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
  const countText = (n) => (n == null ? '—' : Math.max(0, Math.round(n)).toLocaleString('en-US'));
  const pctNum = (value) => (value * 100).toFixed(1);
  const pctText = (value) => pctNum(value) + '%';
  const ciRange = (ci) => (ci ? pctNum(ci[0]) + '–' + pctNum(ci[1]) + '%' : '—');
  const coord = (value) => (clamp01(value) * 100).toFixed(2).replace(/\.?0+$/, '') + '%';

  function readReport() {
    try {
      if (typeof transferReport !== 'undefined') return transferReport;
    } catch (err) {
      /* fall through to globalThis */
    }
    return globalThis.transferReport || null;
  }

  function scenarioMeta(key, index) {
    if (SCENARIOS[key]) return { key, ...SCENARIOS[key], num: String(index + 1).padStart(2, '0') };
    const label = key.replace(/[_-]+/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase());
    return {
      key,
      label,
      title: label + ' held-out test',
      num: String(index + 1).padStart(2, '0'),
      desc: 'Held-out evaluation under the same fixed thresholds. No recalibration for this scenario.',
    };
  }

  function keysFrom(results) {
    if (!results || typeof results !== 'object') return [];
    const keys = SCENARIO_ORDER.filter((key) => results[key] && typeof results[key] === 'object');
    for (const key of Object.keys(results)) {
      if (!keys.includes(key) && results[key] && typeof results[key] === 'object') keys.push(key);
    }
    return keys;
  }

  function detectRateDivisor(results) {
    let max = 0;
    const inspect = (value) => {
      const n = finite(value);
      if (n != null) max = Math.max(max, Math.abs(n));
    };
    for (const key of Object.keys(results || {})) {
      const block = results[key];
      if (!block || typeof block !== 'object') continue;
      for (const model of MODELS) {
        const raw = block[model.key];
        if (!raw || typeof raw !== 'object') continue;
        inspect(raw.fpr);
        inspect(raw.tpr);
        for (const ciKey of ['fpr_ci', 'tpr_ci']) {
          if (Array.isArray(raw[ciKey])) {
            inspect(raw[ciKey][0]);
            inspect(raw[ciKey][1]);
          }
        }
      }
    }
    return max > 1.0000001 ? 100 : 1;
  }

  function normalizeCI(raw, divisor) {
    if (!Array.isArray(raw) || raw.length < 2) return null;
    const a = finite(raw[0]);
    const b = finite(raw[1]);
    if (a == null || b == null) return null;
    return [clamp01(Math.min(a, b) / divisor), clamp01(Math.max(a, b) / divisor)];
  }

  function buildRow(model, raw, divisor) {
    const src = raw && typeof raw === 'object' ? raw : {};
    const pos = count(src.pos);
    const neg = count(src.neg);
    const auc = finite(src.auc);
    let tpr = finite(src.tpr);
    let fpr = finite(src.fpr);
    let tp = count(src.tp);
    let fp = count(src.fp);
    if (tpr != null) tpr = clamp01(tpr / divisor);
    if (fpr != null) fpr = clamp01(fpr / divisor);
    if (tpr == null && tp != null && pos) tpr = clamp01(tp / pos);
    if (fpr == null && fp != null && neg) fpr = clamp01(fp / neg);
    if (tp == null && tpr != null && pos != null) tp = Math.round(tpr * pos);
    if (fp == null && fpr != null && neg != null) fp = Math.round(fpr * neg);
    return {
      key: model.key,
      cls: model.cls,
      name: model.name,
      short: model.short,
      desc: model.desc,
      color: model.color,
      auc,
      tpr,
      fpr,
      tp,
      fp,
      pos,
      neg,
      tprCi: normalizeCI(src.tpr_ci, divisor),
      fprCi: normalizeCI(src.fpr_ci, divisor),
    };
  }

  function buildRows(scenarioKey) {
    const block =
      state.results && state.results[scenarioKey] && typeof state.results[scenarioKey] === 'object'
        ? state.results[scenarioKey]
        : {};
    return MODELS.map((model) => buildRow(model, block[model.key], state.rateDivisor));
  }

  function trackHTML(kind, value, ci) {
    const has = value != null;
    let inner = '';
    if (has) {
      inner += `<span class="transfer-fill" style="width:${coord(value)}"></span>`;
      if (ci) {
        const width = coord(Math.max(0, ci[1] - ci[0]));
        inner += `<span class="transfer-ci-band" style="left:${coord(ci[0])};width:${width}"></span>`;
        inner += `<span class="transfer-ci-whisker" style="left:${coord(ci[0])};width:${width}"></span>`;
      }
      if (kind === 'auc') inner += '<span class="transfer-chance"></span>';
      if (kind === 'fpr') inner += '<span class="transfer-target"></span>';
    }
    return `<div class="transfer-track transfer-track--${kind}${has ? '' : ' transfer-track--empty'}" aria-hidden="true">${inner}</div>`;
  }

  function rowHTML(row, isBest) {
    const nameId = `transferModel-${row.key}`;
    const recallLeft = row.tprCi ? `CI ${ciRange(row.tprCi)}` : 'CI —';
    const recallRight =
      row.tp != null || row.pos != null
        ? `<b>${countText(row.tp)}</b>/${countText(row.pos)} found`
        : 'counts —';
    const fprLeft = row.fprCi ? `CI ${ciRange(row.fprCi)}` : 'CI —';
    const fprRight =
      row.fp != null || row.neg != null
        ? `<b>${countText(row.fp)}</b>/${countText(row.neg)} nulls`
        : 'counts —';
    const recallCiTitle = row.tprCi
      ? `Confidence interval ${ciRange(row.tprCi)}`
      : 'Confidence interval not reported';
    const fprCiTitle = row.fprCi
      ? `Confidence interval ${ciRange(row.fprCi)}`
      : 'Confidence interval not reported';
    return `<article class="transfer-row transfer-row--${row.cls}${isBest ? ' is-best' : ''}" aria-labelledby="${nameId}">
      <div class="transfer-id">
        <span class="transfer-swatch" aria-hidden="true"></span>
        <div class="transfer-id-text">
          <h4 id="${nameId}">${esc(row.name)}</h4>
          <p>${esc(row.desc)}</p>
          ${isBest ? '<span class="transfer-best">Top recall</span>' : ''}
        </div>
      </div>
      <div class="transfer-cell transfer-cell--recall">
        <div class="transfer-cell-head">
          <span class="transfer-cell-label">Recall <small><abbr title="True positive rate">TPR</abbr></small></span>
          <span class="transfer-cell-value">${row.tpr != null ? pctText(row.tpr) : '—'}</span>
        </div>
        ${trackHTML('recall', row.tpr, row.tprCi)}
        <div class="transfer-cell-foot">
          <span title="${esc(recallCiTitle)}">${esc(recallLeft)}</span>
          <span title="True positives / injected signals">${recallRight}</span>
        </div>
      </div>
      <div class="transfer-cell transfer-cell--fpr">
        <div class="transfer-cell-head">
          <span class="transfer-cell-label">False alarms <small><abbr title="False positive rate">FPR</abbr></small></span>
          <span class="transfer-cell-value">${row.fpr != null ? pctText(row.fpr) : '—'}</span>
        </div>
        ${trackHTML('fpr', row.fpr, row.fprCi)}
        <div class="transfer-cell-foot">
          <span title="${esc(fprCiTitle)}">${esc(fprLeft)}</span>
          <span title="False positives / null trials">${fprRight}</span>
        </div>
      </div>
      <div class="transfer-cell transfer-cell--auc">
        <div class="transfer-cell-head">
          <span class="transfer-cell-label"><abbr title="Area under the receiver operating characteristic curve">AUC</abbr></span>
          <span class="transfer-cell-value">${row.auc != null ? row.auc.toFixed(3) : '—'}</span>
        </div>
        ${trackHTML('auc', row.auc, null)}
        <div class="transfer-cell-foot">
          <span>0.5 = chance</span>
          <span>0–1</span>
        </div>
      </div>
    </article>`;
  }

  function getById(id) {
    return dialog.querySelector('#' + id);
  }

  function syncTabs() {
    const tabsEl = getById('transferTabs');
    if (!tabsEl) return;
    tabsEl.querySelectorAll('[data-transfer-tab]').forEach((tab) => {
      const selected = tab.dataset.transferTab === state.selected;
      tab.setAttribute('aria-selected', selected ? 'true' : 'false');
      tab.setAttribute('tabindex', selected ? '0' : '-1');
    });
  }

  function renderTabs() {
    const tabsEl = getById('transferTabs');
    tabsEl.hidden = false;
    tabsEl.innerHTML = state.keys
      .map((key, index) => {
        const meta = scenarioMeta(key, index);
        return `<button type="button" class="transfer-tab" role="tab" id="transferTab-${esc(key)}" aria-selected="false" aria-controls="transferPanel" tabindex="-1" data-transfer-tab="${esc(key)}">${esc(meta.label)}</button>`;
      })
      .join('');
    syncTabs();
  }

  function summaryHTML(rows) {
    const tested = rows.filter((row) => row.tpr != null);
    const best = tested.length ? Math.max(...tested.map((row) => row.tpr)) : null;
    const bestText = best != null ? pctText(best) : null;
    const leaders = bestText ? tested.filter((row) => pctText(row.tpr) === bestText) : [];
    const topValue = bestText || '—';
    let topSub = 'recall not reported';
    let topTitle = 'Best recall among the four detectors';
    let topStyle = '';
    if (leaders.length === 1) {
      topSub = `${leaders[0].short}`;
      topTitle = `${leaders[0].name}: recall ${topValue}`;
      topStyle = ` style="color:${leaders[0].color}"`;
    } else if (leaders.length > 1) {
      topSub =
        (leaders.length === rows.length
          ? 'All four detectors'
          : leaders.map((row) => row.short).join(' + ')) + ' tied';
      topTitle = `Tied at ${topValue}: ${leaders.map((row) => row.name).join(', ')}`;
    }

    const newRow = rows.find((row) => row.key === 'transformer');
    const peakRow = rows.find((row) => row.key === 'peak');
    let gainValue = '—';
    let gainSub = 'recall not reported';
    let gainClass = '';
    let gainTitle = 'New transformer recall minus normalized periodogram peak recall';
    if (newRow && peakRow && newRow.tpr != null && peakRow.tpr != null) {
      const pts = Math.round((newRow.tpr - peakRow.tpr) * 1000) / 10;
      gainValue = (pts > 0 ? '+' : pts < 0 ? '−' : '') + Math.abs(pts).toFixed(1) + ' pts';
      gainSub = 'recall at fixed thresholds';
      gainTitle = `New transformer minus periodogram peak: ${gainValue} recall (${pctText(newRow.tpr)} vs ${pctText(peakRow.tpr)})`;
      if (pts > 0) gainClass = ' is-positive';
      else if (pts < 0) gainClass = ' is-negative';
    }

    const countRow = rows.find((row) => row.pos != null || row.neg != null);
    let trialsValue = '—';
    let trialsSub = 'trial counts not reported';
    if (countRow) {
      const pos = countRow.pos;
      const neg = countRow.neg;
      const parts = [];
      if (pos != null) parts.push(countText(pos) + ' signals');
      if (neg != null) parts.push(countText(neg) + ' nulls');
      trialsValue = countText((pos || 0) + (neg || 0));
      trialsSub = parts.join(', ');
    }

    return `
      <div class="transfer-stat">
        <span class="transfer-stat-label">Top recall</span>
        <strong class="transfer-stat-value"${topStyle} title="${esc(topTitle)}">${topValue}</strong>
        <span class="transfer-stat-sub" title="${esc(topTitle)}">${esc(topSub)}</span>
      </div>
      <div class="transfer-stat">
        <span class="transfer-stat-label">New vs peak</span>
        <strong class="transfer-stat-value${gainClass}" title="${esc(gainTitle)}">${gainValue}</strong>
        <span class="transfer-stat-sub" title="${esc(gainTitle)}">${esc(gainSub)}</span>
      </div>
      <div class="transfer-stat">
        <span class="transfer-stat-label">False-alarm target</span>
        <strong class="transfer-stat-value">${Math.round(TARGET_FPR * 100)}%</strong>
        <span class="transfer-stat-sub">set on mixed calibration nulls</span>
      </div>
      <div class="transfer-stat">
        <span class="transfer-stat-label">Held-out trials</span>
        <strong class="transfer-stat-value">${trialsValue}</strong>
        <span class="transfer-stat-sub" title="${esc(trialsSub)}">${esc(trialsSub)}</span>
      </div>`;
  }

  function renderSelected() {
    const key = state.selected;
    if (!key) return;
    const index = state.keys.indexOf(key);
    const meta = scenarioMeta(key, index < 0 ? 0 : index);
    const rows = buildRows(key);
    const tested = rows.filter((row) => row.tpr != null);
    const bestText = tested.length ? pctText(Math.max(...tested.map((row) => row.tpr))) : null;
    const leaders = bestText ? tested.filter((row) => pctText(row.tpr) === bestText) : [];
    const summaryEl = getById('transferSummary');
    const panelEl = getById('transferPanel');
    const tabsEl = getById('transferTabs');

    summaryEl.hidden = false;
    summaryEl.innerHTML = summaryHTML(rows);

    const anyCI = rows.some((row) => row.tprCi || row.fprCi);
    const legend = `<div class="transfer-legend">${anyCI ? '<span><i class="transfer-legend-ci" aria-hidden="true"></i>CI band + whisker</span>' : ''}<span><i class="transfer-legend-target" aria-hidden="true"></i>2% target</span></div>`;
    panelEl.setAttribute('role', 'tabpanel');
    panelEl.setAttribute('aria-labelledby', `transferTab-${key}`);
    panelEl.innerHTML = `
      <div class="transfer-panel-head">
        <div>
          <h3>${esc(meta.title)}</h3>
          <p>${esc(meta.desc)}</p>
        </div>
        ${legend}
      </div>
      <div class="transfer-rows">
        ${rows.map((row) => rowHTML(row, leaders.includes(row))).join('')}
      </div>`;

    const facts = rows
      .filter((row) => row.tpr != null || row.fpr != null)
      .map((row) => {
        const values = [];
        if (row.tpr != null) values.push(pctText(row.tpr) + ' recall');
        if (row.fpr != null) values.push(pctText(row.fpr) + ' false alarms');
        return `${row.short}: ${values.join(', ')}`;
      });
    getById('transferAnnounce').textContent = facts.length
      ? `${meta.title}. ${facts.join('; ')}. False-alarm target 2% on mixed calibration nulls.`
      : `${meta.title}. No metrics reported.`;
    syncTabs();
    if (tabsEl) tabsEl.setAttribute('aria-label', 'Test scenario');
  }

  function detailsHTML(report) {
    const parts = [
      '<p><b>Scoring.</b> Recall (TPR) is TP / positive signals. The false-alarm rate (FPR) is FP / negative null trials. Each detector has one threshold fixed at a 2% FPR target on the mixed calibration nulls, then reused unchanged in every scenario. “New vs peak” is the new transformer’s recall minus the periodogram peak’s, in percentage points.</p>',
      '<p><b>Bars and uncertainty.</b> The filled bar is the rate. The shaded band and capped whisker show the reported confidence interval (CI). The dashed mark on false-alarm bars is the 2% target. AUC ranks detections across thresholds. A score of 0.5 is chance and 1 is perfect.</p>',
    ];
    const splits = report && typeof report === 'object' ? report.splits : null;
    if (splits && typeof splits === 'object') {
      const bits = [];
      for (const [key, label] of [
        ['train', 'Training'],
        ['cal', 'Calibration'],
        ['test', 'Held-out test'],
      ]) {
        if (Array.isArray(splits[key])) bits.push(`${label}: ${countText(splits[key].length)} IDs`);
      }
      if (bits.length) {
        parts.push(
          `<p><b>Splits.</b> ${esc(bits.join(', '))}. Test scores use only held-out schedules. No test case was used to fit a detector or set a threshold.</p>`,
        );
      }
    }
    parts.push(
      '<p><b>Scope.</b> The 95% Wilson intervals describe repeated simulations on these schedules. They exclude uncertainty from choosing different stars. Both new networks use physics features. Only the first also learns to reconstruct the injected orbit. The extra task showed no clear benefit on this split.</p>',
    );
    return parts.join('');
  }

  function renderEmpty() {
    const tabsEl = getById('transferTabs');
    const summaryEl = getById('transferSummary');
    const panelEl = getById('transferPanel');
    const details = dialog.querySelector('.transfer-details');
    tabsEl.hidden = true;
    tabsEl.innerHTML = '';
    summaryEl.hidden = true;
    summaryEl.innerHTML = '';
    if (details) details.hidden = true;
    panelEl.setAttribute('role', 'region');
    panelEl.setAttribute('aria-labelledby', 'transferTitle');
    panelEl.innerHTML =
      '<div class="transfer-empty"><strong>Benchmark results are not available.</strong><p>Add the generated <code>transferReport</code> before <code>transfer.js</code> to load the held-out comparison.</p></div>';
    getById('transferAnnounce').textContent = 'Benchmark results are not available.';
  }

  function refresh(preferredKey) {
    const report = readReport();
    const results =
      report && typeof report === 'object' && report.results && typeof report.results === 'object'
        ? report.results
        : null;
    state.report = report;
    state.results = results;
    state.rateDivisor = detectRateDivisor(results);
    state.keys = keysFrom(results);
    if (!state.keys.length) {
      state.selected = null;
      renderEmpty();
      return;
    }
    if (preferredKey && state.keys.includes(preferredKey)) state.selected = preferredKey;
    else if (!state.selected || !state.keys.includes(state.selected))
      state.selected = state.keys.includes('mixed') ? 'mixed' : state.keys[0];
    if (dialog.querySelector('.transfer-details'))
      dialog.querySelector('.transfer-details').hidden = false;
    renderTabs();
    renderSelected();
    const detailsBody = getById('transferDetails');
    if (detailsBody) detailsBody.innerHTML = detailsHTML(report);
  }

  function buildSkeleton() {
    dialog.setAttribute('aria-labelledby', 'transferTitle');
    dialog.setAttribute('aria-describedby', 'transferLead');
    dialog.innerHTML = `<div class="transfer-shell">
      <div class="transfer-bar">
        <button type="button" class="transfer-close" data-transfer-close>Close ×</button>
      </div>
      <div class="transfer-scroll">
        <div class="transfer-intro">
          <h2 id="transferTitle">Detection under different noise</h2>
          <p id="transferLead">We simulated companions and single stars on eight unseen Gaia schedules. Each detector used a threshold calibrated for 2% false alarms on eight separate schedules.</p>
        </div>
        <div class="transfer-tabs" id="transferTabs" role="tablist" aria-label="Test scenario"></div>
        <section class="transfer-summary" id="transferSummary" aria-label="Key results for the selected scenario"></section>
        <section class="transfer-panel" id="transferPanel" role="tabpanel" tabindex="0"></section>
        <p class="transfer-caveat"><b>Simulation only.</b> Every signal is synthetic, injected onto a real held-out observing schedule. These results do not detect or confirm real companions.</p>
        <details class="transfer-details">
          <summary>Scoring, uncertainty and splits</summary>
          <div class="transfer-details-body" id="transferDetails"></div>
        </details>
        <p class="transfer-sr" id="transferAnnounce" aria-live="polite"></p>
      </div>
    </div>`;
  }

  function selectKey(key) {
    if (!state.keys.includes(key) || key === state.selected) return;
    state.selected = key;
    renderSelected();
  }

  function showDialog() {
    if (typeof dialog.showModal === 'function') {
      if (!dialog.open) dialog.showModal();
    } else {
      dialog.setAttribute('open', '');
      dialog.setAttribute('aria-modal', 'true');
    }
    button.setAttribute('aria-pressed', 'true');
  }

  function closeDialog() {
    if (typeof dialog.close === 'function') {
      if (dialog.open) dialog.close();
    } else {
      dialog.removeAttribute('open');
      dialog.removeAttribute('aria-modal');
    }
    button.setAttribute('aria-pressed', 'false');
  }

  button.setAttribute('aria-haspopup', 'dialog');
  button.setAttribute('aria-controls', 'transferView');
  button.setAttribute('aria-pressed', 'false');
  button.addEventListener('click', () => {
    refresh();
    showDialog();
  });

  dialog.addEventListener('close', () => button.setAttribute('aria-pressed', 'false'));
  dialog.addEventListener('cancel', () => button.setAttribute('aria-pressed', 'false'));
  dialog.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && typeof dialog.showModal !== 'function') {
      event.preventDefault();
      closeDialog();
    }
  });
  dialog.addEventListener('click', (event) => {
    const closer = event.target.closest && event.target.closest('[data-transfer-close]');
    if (closer && dialog.contains(closer)) {
      closeDialog();
      return;
    }
    if (event.target === dialog) closeDialog();
  });

  buildSkeleton();
  refresh();

  const tabsEl = getById('transferTabs');
  tabsEl.addEventListener('click', (event) => {
    const tab = event.target.closest && event.target.closest('[data-transfer-tab]');
    if (!tab || !tabsEl.contains(tab)) return;
    selectKey(tab.dataset.transferTab);
  });
  tabsEl.addEventListener('keydown', (event) => {
    const tabs = Array.from(tabsEl.querySelectorAll('[data-transfer-tab]'));
    if (!tabs.length) return;
    const current = tabs.indexOf(document.activeElement);
    let next =
      current < 0
        ? Math.max(
            0,
            tabs.findIndex((tab) => tab.dataset.transferTab === state.selected),
          )
        : current;
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (next + 1) % tabs.length;
    else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp')
      next = (next - 1 + tabs.length) % tabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = tabs.length - 1;
    else return;
    event.preventDefault();
    selectKey(tabs[next].dataset.transferTab);
    tabs[next].focus();
  });
})();
