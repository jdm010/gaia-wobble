(function (root, factory) {
  'use strict';
  var api = factory(root);
  if (typeof module === 'object' && module && module.exports) module.exports = api;
  if (root) root.WobbleFusion = api;
  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading' && typeof document.addEventListener === 'function') {
      document.addEventListener(
        'DOMContentLoaded',
        function () {
          api.boot();
        },
        { once: true },
      );
    } else {
      api.boot();
    }
  }
})(
  typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this,
  function (root) {
    'use strict';

    /* ------------------------------------------------------------------ *
     * Constants and pure helpers
     * ------------------------------------------------------------------ */

    const SUBSETS = ['A', 'AP', 'AV', 'APV', 'AVW', 'APVW'];
    const SUBSET_LABELS = {
      A: 'Position',
      AP: 'Position, brightness',
      AV: 'Position, velocity',
      APV: 'Position, brightness, velocity',
      AVW: 'Position, velocity, line width',
      APVW: 'All four',
    };
    const SENSORS = [
      { key: 'A', name: 'Position', status: 'always on', always: true },
      { key: 'P', name: 'Brightness', status: 'photometry' },
      { key: 'V', name: 'Velocity', status: 'radial velocity' },
      { key: 'W', name: 'Line width', status: 'needs velocity' },
    ];
    const BACKGROUNDS = [
      {
        key: 'all',
        label: 'All',
        phrase: 'all backgrounds',
        note: 'All three backgrounds pooled on the same simulated stars.',
      },
      {
        key: 'quiet',
        label: 'Quiet',
        phrase: 'quiet backgrounds',
        note: 'Measurement noise only. Starspots and instrument errors are switched off.',
      },
      {
        key: 'activity',
        label: 'Activity',
        phrase: 'activity backgrounds',
        note: 'Starspots rotate across the disc and shift the centre of light.',
      },
      {
        key: 'instrument',
        label: 'Instrument',
        phrase: 'instrument backgrounds',
        note: 'Scan-angle bias and sudden calibration jumps affect the measured position.',
      },
    ];
    const METHODS = [
      { key: 'network', label: 'Transformer', phrase: 'the transformer' },
      {
        key: 'classical',
        label: 'Logistic regression',
        phrase: 'logistic regression',
      },
    ];
    const PANELS = [
      { key: 'residual', sensor: 'A', title: 'Along-scan residual', unit: 'mas' },
      { key: 'brightness', sensor: 'P', title: 'Brightness', unit: 'mmag' },
      { key: 'velocity', sensor: 'V', title: 'Velocity', unit: 'm/s' },
      { key: 'width', sensor: 'W', title: 'Line width', unit: 'km/s' },
    ];
    const FPR_STEPS = [
      0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1,
    ];
    const INST_COLORS = ['#3a3a36', '#5a5068', '#2a6a5e', '#6e6a4a', '#4c5b6e', '#6d4b57'];
    const DASH = '\u2013';
    const TARGET_ALARM = 0.02;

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
    const round2 = (value) => Math.round(value * 100) / 100;

    function metaFor(list, key, fallback) {
      const hit = list.find((item) => item.key === key);
      if (hit) return hit;
      return fallback || list[0];
    }
    function fmtCount(value) {
      const n = finite(value);
      if (n == null) return DASH;
      const r = Math.round(n);
      return (r < 0 ? '-' : '') + String(Math.abs(r)).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
    }
    function fmtDecimal(value, digits) {
      const n = finite(value);
      if (n == null) return DASH;
      const d = digits == null ? 2 : digits;
      let s = n.toFixed(d);
      if (s.indexOf('.') >= 0) s = s.replace(/\.?0+$/, '');
      if (s === '-0' || s === '') s = '0';
      return s;
    }
    function fmtGrouped(value, digits) {
      const n = finite(value);
      if (n == null) return DASH;
      const d = digits == null ? 2 : digits;
      const fixed = Math.abs(n).toFixed(d);
      const parts = fixed.split('.');
      const whole = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',');
      const frac = parts[1] ? parts[1].replace(/0+$/, '') : '';
      const neg = n < 0 && Number(fixed) !== 0 ? '-' : '';
      return neg + whole + (frac ? '.' + frac : '');
    }
    function fmtPct(rate) {
      const n = finite(rate);
      return n == null ? DASH : (n * 100).toFixed(1) + '%';
    }
    function fmtPctCompact(rate) {
      const n = finite(rate);
      if (n == null) return DASH;
      const p = n * 100;
      if (p > 0 && p < 10) return fmtDecimal(p, 1) + '%';
      return Math.round(p) + '%';
    }
    function fmtAuc(value) {
      const n = finite(value);
      return n == null ? DASH : n.toFixed(3);
    }
    function fmtCi(ci) {
      if (!Array.isArray(ci) || ci.length < 2) return DASH;
      const a = finite(ci[0]),
        b = finite(ci[1]);
      if (a == null || b == null) return DASH;
      return (Math.min(a, b) * 100).toFixed(1) + '\u2013' + (Math.max(a, b) * 100).toFixed(1) + '%';
    }
    function fmtScale(scale) {
      const n = finite(scale);
      return n == null ? DASH : fmtDecimal(n * 100, 2) + '%';
    }
    function fmtMass(mass, lo, hi) {
      const m = finite(mass),
        a = finite(lo),
        b = finite(hi);
      if (m != null) {
        const base = fmtDecimal(m, 1) + ' Jupiter masses';
        if (a != null && b != null)
          return (
            base +
            ' (' +
            fmtDecimal(Math.min(a, b), 1) +
            '\u2013' +
            fmtDecimal(Math.max(a, b), 1) +
            ')'
          );
        return base;
      }
      if (a != null && b != null)
        return (
          fmtDecimal(Math.min(a, b), 1) +
          '\u2013' +
          fmtDecimal(Math.max(a, b), 1) +
          ' Jupiter masses'
        );
      return DASH;
    }
    function coord(value, scale) {
      const s = finite(scale);
      const sc = s != null && s > 0 ? s : 1;
      const v = finite(value);
      if (v == null) return '0%';
      const frac = Math.max(0, Math.min(1, v / sc));
      return String(Math.round(frac * 10000) / 100) + '%';
    }
    function joinWords(list) {
      if (!list.length) return '';
      if (list.length === 1) return list[0];
      return list.slice(0, -1).join(', ') + ' and ' + list[list.length - 1];
    }
    function safeUrl(url) {
      if (typeof url !== 'string') return null;
      const trimmed = url.trim();
      if (!/^https?:\/\/[^\s]+$/i.test(trimmed)) return null;
      return trimmed;
    }

    /* ---------------------------- subsets ----------------------------- */

    function togglesFromSubset(subset) {
      const s = String(subset == null ? '' : subset)
        .toUpperCase()
        .replace(/[^APVW]/g, '');
      const W = s.indexOf('W') >= 0;
      const V = s.indexOf('V') >= 0 || W;
      return { A: true, P: s.indexOf('P') >= 0, V: V, W: W };
    }
    function subsetFromToggles(toggles) {
      const t = toggles && typeof toggles === 'object' ? toggles : {};
      const V = !!t.V;
      return 'A' + (t.P ? 'P' : '') + (V ? 'V' : '') + (V && t.W ? 'W' : '');
    }
    function validSubset(subset) {
      return SUBSETS.indexOf(subset) >= 0 ? subset : subsetFromToggles(togglesFromSubset(subset));
    }
    function toggleSensor(toggles, key) {
      const next = togglesFromSubset(subsetFromToggles(toggles));
      const k = String(key == null ? '' : key).toUpperCase();
      if (k === 'A') return next;
      if (k === 'P') next.P = !next.P;
      else if (k === 'V') {
        next.V = !next.V;
        if (!next.V) next.W = false;
      } else if (k === 'W') {
        next.W = !next.W;
        if (next.W) next.V = true;
      }
      return next;
    }
    function subsetPhrase(subset) {
      const t = togglesFromSubset(subset);
      const words = ['position'];
      if (t.P) words.push('brightness');
      if (t.V) words.push('velocity');
      if (t.W) words.push('line width');
      if (words.length === 1) return 'position alone';
      return joinWords(words);
    }

    /* ---------------------------- readings ---------------------------- */

    function rawCell(results, method, subset, background) {
      const m = results && typeof results === 'object' ? results[method] : null;
      const s = m && typeof m === 'object' ? m[subset] : null;
      const b = s && typeof s === 'object' ? s[background] : null;
      return b && typeof b === 'object' ? b : null;
    }
    function normCI(raw, divisor) {
      if (!Array.isArray(raw) || raw.length < 2) return null;
      const a = finite(raw[0]),
        b = finite(raw[1]);
      if (a == null || b == null) return null;
      const d = divisor > 0 ? divisor : 1;
      return [clamp01(Math.min(a, b) / d), clamp01(Math.max(a, b) / d)];
    }
    function rateDivisor(results) {
      let max = 0;
      const see = (value) => {
        const n = finite(value);
        if (n != null) max = Math.max(max, Math.abs(n));
      };
      if (!results || typeof results !== 'object') return 1;
      for (const method of Object.keys(results)) {
        const block = results[method];
        if (!block || typeof block !== 'object') continue;
        for (const subset of Object.keys(block)) {
          const byBg = block[subset];
          if (!byBg || typeof byBg !== 'object') continue;
          for (const bg of Object.keys(byBg)) {
            const raw = byBg[bg];
            if (!raw || typeof raw !== 'object') continue;
            const det = raw.detect && typeof raw.detect === 'object' ? raw.detect : {};
            see(det.tpr);
            see(det.fpr);
            if (Array.isArray(det.tpr_ci)) {
              see(det.tpr_ci[0]);
              see(det.tpr_ci[1]);
            }
            if (Array.isArray(det.fpr_ci)) {
              see(det.fpr_ci[0]);
              see(det.fpr_ci[1]);
            }
            for (const key of ['planet_called', 'twin_called', 'none_called']) {
              const c = raw[key] && typeof raw[key] === 'object' ? raw[key] : null;
              if (!c) continue;
              see(c.rate);
              if (Array.isArray(c.ci)) {
                see(c.ci[0]);
                see(c.ci[1]);
              }
            }
          }
        }
      }
      return max > 1.0000001 ? 100 : 1;
    }
    function normalizeSubDetect(sub, divisor) {
      const s = sub && typeof sub === 'object' ? sub : {};
      const pos = count(s.pos);
      let tp = count(s.tp);
      let tpr = finite(s.tpr);
      if (tpr != null) tpr = clamp01(tpr / divisor);
      if (tpr == null && tp != null && pos) tpr = clamp01(tp / pos);
      if (tp == null && tpr != null && pos != null) tp = Math.round(tpr * pos);
      return { tp: tp, pos: pos, rate: tpr, ci: normCI(s.tpr_ci, divisor) };
    }
    function normalizeRawCell(raw, divisor) {
      const d = divisor > 0 ? divisor : 1;
      const src = raw && typeof raw === 'object' ? raw : {};
      const det = src.detect && typeof src.detect === 'object' ? src.detect : {};
      const call = (key) => {
        const c = src[key] && typeof src[key] === 'object' ? src[key] : {};
        const total = count(c.total);
        let n = count(c.count);
        let rate = finite(c.rate);
        if (rate != null) rate = clamp01(rate / d);
        if (rate == null && n != null && total) rate = clamp01(n / total);
        if (n == null && rate != null && total != null) n = Math.round(rate * total);
        return { count: n, total: total, rate: rate, ci: normCI(c.ci, d) };
      };
      const pos = count(det.pos),
        neg = count(det.neg);
      let tp = count(det.tp),
        fp = count(det.fp);
      let tpr = finite(det.tpr),
        fpr = finite(det.fpr);
      if (tpr != null) tpr = clamp01(tpr / d);
      if (fpr != null) fpr = clamp01(fpr / d);
      if (tpr == null && tp != null && pos) tpr = clamp01(tp / pos);
      if (fpr == null && fp != null && neg) fpr = clamp01(fp / neg);
      if (tp == null && tpr != null && pos != null) tp = Math.round(tpr * pos);
      if (fp == null && fpr != null && neg != null) fp = Math.round(fpr * neg);
      const auc = finite(det.auc),
        typing = finite(src.typing_auc);
      return {
        present: !!(raw && typeof raw === 'object'),
        found: { tp: tp, pos: pos, rate: tpr, ci: normCI(det.tpr_ci, d) },
        foundPlanet: normalizeSubDetect(det.planet, d),
        foundTwin: normalizeSubDetect(det.twin, d),
        alarm: { fp: fp, neg: neg, rate: fpr, ci: normCI(det.fpr_ci, d) },
        planet: call('planet_called'),
        twin: call('twin_called'),
        none: call('none_called'),
        typingAuc: typing == null ? null : clamp01(typing),
        detectAuc: auc == null ? null : clamp01(auc),
      };
    }
    function normalizeCell(results, method, subset, background, divisor) {
      const raw = rawCell(results, method, subset, background);
      const d = divisor != null ? divisor : rateDivisor(results);
      return normalizeRawCell(raw, d);
    }
    function fprScaleFor(results) {
      const divisor = rateDivisor(results);
      let need = 0;
      if (results && typeof results === 'object') {
        for (const method of Object.keys(results)) {
          const block = results[method];
          if (!block || typeof block !== 'object') continue;
          for (const subset of Object.keys(block)) {
            const byBg = block[subset];
            if (!byBg || typeof byBg !== 'object') continue;
            for (const bg of Object.keys(byBg)) {
              const cell = normalizeRawCell(byBg[bg], divisor);
              if (cell.alarm.rate != null) need = Math.max(need, cell.alarm.rate);
              if (cell.alarm.ci) need = Math.max(need, cell.alarm.ci[1]);
            }
          }
        }
      }
      const wanted = Math.min(1, Math.max(0.02, need * 1.05));
      let step = FPR_STEPS[FPR_STEPS.length - 1];
      for (const candidate of FPR_STEPS) {
        if (candidate >= wanted - 1e-12) {
          step = candidate;
          break;
        }
      }
      return { max: step, label: fmtScale(step) };
    }
    function sentence(state, cell) {
      const s = state && typeof state === 'object' ? state : {};
      const subset = validSubset(s.subset);
      const bg = metaFor(BACKGROUNDS, s.background, {
        phrase: String(s.background || 'unknown') + ' backgrounds',
      });
      const method = metaFor(METHODS, s.method, { phrase: 'the ' + String(s.method || 'model') });
      const r = cell && cell.found && cell.alarm && cell.twin ? cell : normalizeRawCell(cell, 1);
      const head =
        'Simulated test, ' +
        method.phrase +
        ' with ' +
        subsetPhrase(subset) +
        ' on ' +
        bg.phrase +
        ':';
      const parts = [];
      if (r.found.rate != null) parts.push('finds ' + fmtPct(r.found.rate) + ' of companions');
      if (r.alarm.rate != null) parts.push('flags ' + fmtPct(r.alarm.rate) + ' of single stars');
      if (r.typingAuc != null) parts.push('planet vs binary AUC ' + fmtAuc(r.typingAuc));
      if (!parts.length) return head + ' no result for this mix.';
      return head + ' ' + joinWords(parts) + '.';
    }

    /* ---------------------------- examples ---------------------------- */

    function pairs(xs, ys) {
      const out = [];
      if (!Array.isArray(xs) || !Array.isArray(ys)) return out;
      const n = Math.min(xs.length, ys.length);
      for (let i = 0; i < n; i++) {
        const x = finite(xs[i]),
          y = finite(ys[i]);
        if (x != null && y != null) out.push([x, y]);
      }
      return out;
    }
    function splitSeries(value) {
      if (!Array.isArray(value)) return { planet: [], twin: [] };
      const hasNested = value.some((item) => Array.isArray(item));
      if (hasNested) {
        if (value.length >= 3)
          return {
            planet: Array.isArray(value[1]) ? value[1] : [],
            twin: Array.isArray(value[2]) ? value[2] : [],
          };
        if (value.length === 2)
          return {
            planet: Array.isArray(value[0]) ? value[0] : [],
            twin: Array.isArray(value[1]) ? value[1] : [],
          };
        return { planet: [], twin: [] };
      }
      return { planet: [], twin: value };
    }
    function exampleSeries(example, key) {
      const ex = example && typeof example === 'object' ? example : {};
      const days = Array.isArray(ex.days) ? ex.days : [];
      const rvDays = Array.isArray(ex.rv_days) && ex.rv_days.length ? ex.rv_days : days;
      const panel = PANELS.find((p) => p.key === key) || PANELS[0];
      let xs = days,
        raw;
      if (panel.key === 'residual') raw = ex.y;
      else if (panel.key === 'brightness') raw = ex.mag;
      else if (panel.key === 'velocity') {
        raw = ex.rv;
        xs = rvDays;
      } else {
        raw = ex.width;
        xs = rvDays;
      }
      const pair = splitSeries(raw);
      const align = (series) => {
        if (!Array.isArray(series) || !series.length) return [];
        if (Array.isArray(xs) && xs.length === series.length) return pairs(xs, series);
        if (Array.isArray(days) && days.length === series.length) return pairs(days, series);
        return pairs(xs, series);
      };
      return {
        key: panel.key,
        title: panel.title,
        unit: panel.unit,
        sensor: panel.sensor,
        planet: align(pair.planet),
        twin: align(pair.twin),
      };
    }
    function exampleMeta(example) {
      const ex = example && typeof example === 'object' ? example : {};
      const meta = ex.meta && typeof ex.meta === 'object' ? ex.meta : {};
      const light = finite(meta.light_fraction);
      return {
        name:
          ex.name != null && String(ex.name).trim() !== ''
            ? String(ex.name).trim()
            : 'Simulated example',
        background:
          ex.background != null && String(ex.background).trim() !== ''
            ? String(ex.background).trim()
            : null,
        period: finite(meta.period) != null ? fmtGrouped(meta.period, 2) + ' d' : DASH,
        mass:
          finite(meta.planet_mass_mjup) != null
            ? fmtDecimal(meta.planet_mass_mjup, 2) + ' Jupiter masses'
            : DASH,
        distance: finite(meta.distance_pc) != null ? fmtDecimal(meta.distance_pc, 2) + ' pc' : DASH,
        light: light == null ? DASH : fmtDecimal(light <= 1.0000001 ? light * 100 : light, 2) + '%',
      };
    }

    /* ---------------------------- scales ------------------------------ */

    function extent(values) {
      let lo = Infinity,
        hi = -Infinity;
      for (const value of values || []) {
        const n = finite(value);
        if (n == null) continue;
        if (n < lo) lo = n;
        if (n > hi) hi = n;
      }
      return lo === Infinity ? [null, null] : [lo, hi];
    }
    function padRange(min, max, fraction, minSpan) {
      const lo = finite(min),
        hi = finite(max);
      if (lo == null || hi == null) return [0, 1];
      const span = hi - lo;
      if (span <= 0) {
        const pad = Math.abs(lo) > 0 ? Math.abs(lo) * 0.5 : minSpan || 1;
        return [lo - pad, hi + pad];
      }
      const pad = span * (fraction == null ? 0.08 : fraction);
      return [lo - pad, hi + pad];
    }
    function niceTicks(min, max, target) {
      const lo = finite(min),
        hi = finite(max);
      if (lo == null || hi == null) return [];
      if (hi < lo) return [];
      if (hi === lo) return [{ value: lo, text: fmtDecimal(lo, 2) }];
      const countTicks = Math.max(2, Math.round(finite(target) || 4));
      const rawStep = (hi - lo) / countTicks;
      const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
      const norm = rawStep / mag;
      const step =
        (norm >= 7.5 - 1e-9 ? 10 : norm >= 3.5 - 1e-9 ? 5 : norm >= 1.5 - 1e-9 ? 2 : 1) * mag;
      const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
      const first = Math.ceil(lo / step - 1e-9),
        last = Math.floor(hi / step + 1e-9);
      const ticks = [];
      for (let i = first; i <= last; i++) {
        const value = Number((i * step).toFixed(decimals));
        ticks.push({ value: value, text: fmtTickText(value, decimals) });
      }
      return ticks;
    }
    function fmtTickText(value, decimals) {
      const fixed = Math.abs(value).toFixed(decimals);
      if (Number(fixed) === 0) return '0';
      const parts = fixed.split('.');
      const whole = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',');
      const neg = value < 0 ? '-' : '';
      return neg + whole + (parts[1] ? '.' + parts[1] : '');
    }

    /* ------------------------- joint report --------------------------- */

    function normalizeCurve(list) {
      if (!Array.isArray(list)) return [];
      const out = [];
      for (const item of list) {
        const x = Array.isArray(item) ? finite(item[0]) : finite(item && item.t);
        const y = Array.isArray(item) ? finite(item[1]) : finite(item && item.v);
        if (x != null && y != null) out.push([x, y]);
      }
      return out.sort((a, b) => a[0] - b[0]);
    }
    function jointSummary(joint) {
      const j = joint && typeof joint === 'object' ? joint : {};
      const rows = Array.isArray(j.rv) ? j.rv : [];
      const points = [],
        names = [];
      for (const row of rows) {
        if (!row || typeof row !== 'object') continue;
        const t = finite(row.t),
          v = finite(row.v),
          e = finite(row.e);
        if (t == null || v == null) continue;
        const inst =
          row.inst != null && String(row.inst).trim() !== ''
            ? String(row.inst).trim()
            : 'Instrument';
        if (names.indexOf(inst) < 0) names.push(inst);
        points.push({ t: t, v: v, e: e == null ? null : Math.abs(e), inst: inst });
      }
      const instruments = names.map((name, i) => ({
        name: name,
        color: INST_COLORS[i % INST_COLORS.length],
        shape: i % 4,
      }));
      return {
        points: points,
        instruments: instruments,
        jointCurve: normalizeCurve(j.curve_joint),
        astroCurve: normalizeCurve(j.curve_astrometry),
      };
    }
    function jointRows(joint) {
      const j = joint && typeof joint === 'object' ? joint : {};
      const fit = j.joint && typeof j.joint === 'object' ? j.joint : {};
      return [
        {
          label: 'Period',
          value: finite(fit.period) != null ? fmtGrouped(fit.period, 0) + ' d' : DASH,
        },
        { label: 'Eccentricity', value: finite(fit.ecc) != null ? fmtDecimal(fit.ecc, 3) : DASH },
        {
          label: 'Velocity amplitude',
          value: finite(fit.K) != null ? fmtDecimal(fit.K, 0) + ' m/s' : DASH,
        },
        {
          label: 'Inclination',
          value: finite(fit.inclination) != null ? fmtDecimal(fit.inclination, 0) + '\u00b0' : DASH,
        },
        { label: 'Companion mass', value: fmtMass(fit.mass_mjup, fit.mass_lo, fit.mass_hi) },
      ];
    }
    function jointComparisonRows(joint) {
      const j = joint && typeof joint === 'object' ? joint : {};
      const ast = j.astrometry && typeof j.astrometry === 'object' ? j.astrometry : {};
      const rv = j.rv_fit && typeof j.rv_fit === 'object' ? j.rv_fit : {};
      const fit = j.joint && typeof j.joint === 'object' ? j.joint : {};
      return [
        {
          label: 'Period (d)',
          astro: finite(ast.period) != null ? fmtGrouped(ast.period, 0) : DASH,
          rv: finite(rv.period) != null ? fmtGrouped(rv.period, 0) : DASH,
          joint: finite(fit.period) != null ? fmtGrouped(fit.period, 0) : DASH,
        },
        {
          label: 'Eccentricity',
          astro: finite(ast.ecc) != null ? fmtDecimal(ast.ecc, 2) : DASH,
          rv: finite(rv.ecc) != null ? fmtDecimal(rv.ecc, 2) : DASH,
          joint: finite(fit.ecc) != null ? fmtDecimal(fit.ecc, 2) : DASH,
        },
        {
          label: 'Velocity amplitude (m/s)',
          astro: finite(ast.K_pred_ms) != null ? fmtDecimal(ast.K_pred_ms, 0) : DASH,
          rv: finite(rv.K_ms) != null ? fmtDecimal(rv.K_ms, 0) : DASH,
          joint: finite(fit.K) != null ? fmtDecimal(fit.K, 0) : DASH,
        },
        {
          label: 'Inclination',
          astro:
            finite(ast.inclination_deg) != null
              ? fmtDecimal(ast.inclination_deg, 0) + '\u00b0'
              : DASH,
          rv: DASH,
          joint: finite(fit.inclination) != null ? fmtDecimal(fit.inclination, 0) + '\u00b0' : DASH,
        },
        {
          label: 'Companion mass',
          astro: DASH,
          rv: DASH,
          joint: fmtMass(fit.mass_mjup, fit.mass_lo, fit.mass_hi),
        },
      ];
    }
    function noteText(note) {
      if (typeof note === 'string') return note.trim();
      if (note && typeof note === 'object') {
        const text = note.text != null ? note.text : note.note;
        return text != null ? String(text).trim() : '';
      }
      return '';
    }
    function sourceItem(source) {
      if (typeof source === 'string') {
        const text = source.trim();
        if (!text) return null;
        const url = safeUrl(text);
        return url
          ? '<a href="' +
              esc(url) +
              '" target="_blank" rel="noopener noreferrer">' +
              esc(text) +
              '</a>'
          : '<span>' + esc(text) + '</span>';
      }
      if (!source || typeof source !== 'object') return null;
      const name =
        source.name != null && String(source.name).trim() !== ''
          ? String(source.name).trim()
          : source.url != null
            ? String(source.url).trim()
            : '';
      if (!name) return null;
      const url = safeUrl(source.url);
      return url
        ? '<a href="' +
            esc(url) +
            '" target="_blank" rel="noopener noreferrer">' +
            esc(name) +
            '</a>'
        : '<span>' + esc(name) + '</span>';
    }

    /* --------------------------- reports ------------------------------ */

    function readFusionReport() {
      try {
        if (typeof fusionReport !== 'undefined') return fusionReport;
      } catch (err) {
        /* fall through */
      }
      try {
        return globalThis.fusionReport || null;
      } catch (err) {
        return null;
      }
    }
    function readJointReport() {
      try {
        if (typeof jointReport !== 'undefined') return jointReport;
      } catch (err) {
        /* fall through */
      }
      try {
        return globalThis.jointReport || null;
      } catch (err) {
        return null;
      }
    }

    /* -------------------------- svg builders -------------------------- */

    function detectDotSVG(cell) {
      const W = 205,
        H = 22,
        L = 6,
        R = 46;
      const plotW = W - L - R;
      const cy = 11;
      const sx = (v) => L + clamp01(v) * plotW;
      let out =
        '<svg class="inline-chart" viewBox="0 0 ' +
        W +
        ' ' +
        H +
        '" aria-hidden="true" focusable="false">';
      out +=
        '<line x1="' +
        L +
        '" y1="' +
        cy +
        '" x2="' +
        (L + plotW) +
        '" y2="' +
        cy +
        '" class="chart-axis-line"></line>';
      const pr = cell.foundPlanet && cell.foundPlanet.rate != null ? cell.foundPlanet : null;
      const tr = cell.foundTwin && cell.foundTwin.rate != null ? cell.foundTwin : null;
      const pRate = pr ? pr.rate : cell.found.rate;
      const tRate = tr ? tr.rate : null;
      const ci = pr && pr.ci ? pr.ci : cell.found.ci;
      if (pRate != null && ci) {
        out +=
          '<line x1="' +
          round2(sx(ci[0])) +
          '" y1="' +
          cy +
          '" x2="' +
          round2(sx(ci[1])) +
          '" y2="' +
          cy +
          '" class="chart-whisker"></line>';
      }
      if (tRate != null) {
        out +=
          '<circle cx="' +
          round2(sx(tRate)) +
          '" cy="' +
          cy +
          '" r="4.6" class="fusion-dot--twin"></circle>';
      }
      if (pRate != null) {
        out +=
          '<circle cx="' +
          round2(sx(pRate)) +
          '" cy="' +
          cy +
          '" r="3.4" class="fusion-dot--planet"></circle>';
      }
      const label = pRate == null ? DASH : fmtPct(pRate);
      out +=
        '<text x="' +
        (L + plotW + 8) +
        '" y="' +
        (cy + 4) +
        '" class="chart-val' +
        (pRate == null ? ' chart-val--muted' : '') +
        '">' +
        esc(label) +
        '</text>';
      return out + '</svg>';
    }

    function detectHeaderAxisSVG() {
      const W = 205,
        H = 12,
        L = 6,
        R = 46;
      const plotW = W - L - R;
      const sx = (v) => L + v * plotW;
      return (
        '<svg class="inline-chart" viewBox="0 0 ' +
        W +
        ' ' +
        H +
        '" aria-hidden="true" focusable="false">' +
        '<text x="' +
        round2(sx(0)) +
        '" y="10" text-anchor="start" class="chart-tick">0%</text>' +
        '<text x="' +
        round2(sx(0.5)) +
        '" y="10" text-anchor="middle" class="chart-tick">50%</text>' +
        '<text x="' +
        round2(sx(1)) +
        '" y="10" text-anchor="end" class="chart-tick">100%</text>' +
        '</svg>'
      );
    }

    function aucDotSVG(auc) {
      const W = 162,
        H = 22,
        L = 8,
        R = 44;
      const plotW = W - L - R;
      const cy = 11;
      const sx = (v) => L + clamp01((v - 0.5) / 0.5) * plotW;
      let out =
        '<svg class="inline-chart" viewBox="0 0 ' +
        W +
        ' ' +
        H +
        '" aria-hidden="true" focusable="false">';
      out +=
        '<line x1="' +
        L +
        '" y1="' +
        cy +
        '" x2="' +
        (L + plotW) +
        '" y2="' +
        cy +
        '" class="chart-axis-line"></line>';
      out +=
        '<line x1="' +
        L +
        '" y1="' +
        (cy - 6) +
        '" x2="' +
        L +
        '" y2="' +
        (cy + 6) +
        '" class="chart-chance"></line>';
      if (auc != null) {
        const clamped = Math.max(0.5, Math.min(1, auc));
        const x = round2(sx(clamped));
        out +=
          '<line x1="' +
          L +
          '" y1="' +
          cy +
          '" x2="' +
          x +
          '" y2="' +
          cy +
          '" stroke="' +
          (clamped > 0.6 ? '#1b1b18' : '#8a8a82') +
          '" stroke-width="2"></line>';
        out +=
          '<circle cx="' +
          x +
          '" cy="' +
          cy +
          '" r="3.6" fill="' +
          (clamped > 0.6 ? '#1b1b18' : '#76766f') +
          '"></circle>';
      }
      out +=
        '<text x="' +
        (L + plotW + 8) +
        '" y="' +
        (cy + 4) +
        '" class="chart-val' +
        (auc == null || auc <= 0.55 ? ' chart-val--muted' : '') +
        '">' +
        esc(fmtAuc(auc)) +
        '</text>';
      return out + '</svg>';
    }

    function aucHeaderAxisSVG() {
      const W = 162,
        H = 12,
        L = 8,
        R = 44;
      const plotW = W - L - R;
      const sx = (v) => L + ((v - 0.5) / 0.5) * plotW;
      return (
        '<svg class="inline-chart" viewBox="0 0 ' +
        W +
        ' ' +
        H +
        '" aria-hidden="true" focusable="false">' +
        '<text x="' +
        round2(sx(0.5)) +
        '" y="10" text-anchor="start" class="chart-tick">0.5</text>' +
        '<text x="' +
        round2(sx(0.75)) +
        '" y="10" text-anchor="middle" class="chart-tick">0.75</text>' +
        '<text x="' +
        round2(sx(1)) +
        '" y="10" text-anchor="end" class="chart-tick">1.0</text>' +
        '</svg>'
      );
    }

    function panelSVG(series, label) {
      const W = 260,
        H = 185,
        L = 40,
        R = 8,
        T = 20,
        B = 26;
      const open =
        '<svg viewBox="0 0 ' +
        W +
        ' ' +
        H +
        '" role="img" aria-label="' +
        esc(label) +
        '" focusable="false">';
      const points = series.planet.concat(series.twin);
      if (!points.length)
        return (
          open +
          '<text x="' +
          W / 2 +
          '" y="' +
          H / 2 +
          '" text-anchor="middle" class="fusion-svg-empty">No data</text></svg>'
        );
      const xr = extent(points.map((p) => p[0])),
        yr = extent(points.map((p) => p[1]));
      const xd = padRange(xr[0], xr[1], 0.03, 1),
        yd = padRange(yr[0], yr[1], 0.11, 1);
      const x0 = xd[0],
        x1 = xd[1],
        y0 = yd[0],
        y1 = yd[1];
      const sx = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R);
      const sy = (v) => T + ((y1 - v) / (y1 - y0)) * (H - T - B);
      let out = open;
      for (const tick of niceTicks(y0, y1, 4)) {
        const y = round2(sy(tick.value));
        if (y < T - 0.5 || y > H - B + 0.5) continue;
        out +=
          '<line x1="' +
          L +
          '" y1="' +
          y +
          '" x2="' +
          (W - R) +
          '" y2="' +
          y +
          '" class="fusion-svg-grid"></line>';
        out +=
          '<text x="' +
          (L - 5) +
          '" y="' +
          round2(y + 3.5) +
          '" text-anchor="end" class="fusion-svg-tick">' +
          esc(tick.text) +
          '</text>';
      }
      for (const tick of niceTicks(x0, x1, 3)) {
        const x = round2(sx(tick.value));
        if (x < L - 0.5 || x > W - R + 0.5) continue;
        out +=
          '<text x="' +
          x +
          '" y="' +
          (H - B + 15) +
          '" text-anchor="middle" class="fusion-svg-tick">' +
          esc(tick.text) +
          '</text>';
      }
      if (y0 < 0 && y1 > 0) {
        const zy = round2(sy(0));
        out +=
          '<line x1="' +
          L +
          '" y1="' +
          zy +
          '" x2="' +
          (W - R) +
          '" y2="' +
          zy +
          '" class="fusion-svg-zero"></line>';
      }
      out +=
        '<line x1="' +
        L +
        '" y1="' +
        (H - B) +
        '" x2="' +
        (W - R) +
        '" y2="' +
        (H - B) +
        '" class="fusion-svg-zero"></line>';
      out += '<text x="' + L + '" y="12" class="fusion-svg-unit">' + esc(series.unit) + '</text>';
      out +=
        '<text x="' + (W - R) + '" y="12" text-anchor="end" class="fusion-svg-unit">Day</text>';
      for (const p of series.twin)
        out +=
          '<circle cx="' +
          round2(sx(p[0])) +
          '" cy="' +
          round2(sy(p[1])) +
          '" r="3.4" class="fusion-dot fusion-dot--twin"></circle>';
      for (const p of series.planet)
        out +=
          '<circle cx="' +
          round2(sx(p[0])) +
          '" cy="' +
          round2(sy(p[1])) +
          '" r="2.5" class="fusion-dot fusion-dot--planet"></circle>';
      return out + '</svg>';
    }

    function markerSVG(shape, color, cx, cy, r) {
      const stroke = ' stroke="#ffffff" stroke-width="0.9"';
      switch (shape % 4) {
        case 1:
          return (
            '<rect x="' +
            round2(cx - r) +
            '" y="' +
            round2(cy - r) +
            '" width="' +
            round2(2 * r) +
            '" height="' +
            round2(2 * r) +
            '" rx="0.6" fill="' +
            color +
            '"' +
            stroke +
            '></rect>'
          );
        case 2:
          return (
            '<path d="M' +
            round2(cx) +
            ' ' +
            round2(cy - r - 0.7) +
            'L' +
            round2(cx + r + 0.7) +
            ' ' +
            round2(cy) +
            'L' +
            round2(cx) +
            ' ' +
            round2(cy + r + 0.7) +
            'L' +
            round2(cx - r - 0.7) +
            ' ' +
            round2(cy) +
            'Z" fill="' +
            color +
            '"' +
            stroke +
            '></path>'
          );
        case 3:
          return (
            '<path d="M' +
            round2(cx) +
            ' ' +
            round2(cy - r - 0.5) +
            'L' +
            round2(cx + r + 0.5) +
            ' ' +
            round2(cy + r) +
            'L' +
            round2(cx - r - 0.5) +
            ' ' +
            round2(cy + r) +
            'Z" fill="' +
            color +
            '"' +
            stroke +
            '></path>'
          );
        default:
          return (
            '<circle cx="' +
            round2(cx) +
            '" cy="' +
            round2(cy) +
            '" r="' +
            r +
            '" fill="' +
            color +
            '"' +
            stroke +
            '></circle>'
          );
      }
    }

    function jointPlotSVG(joint, width) {
      const info = jointSummary(joint);
      const w = Math.max(280, Math.round(finite(width) || 640));
      const h = w < 460 ? 250 : 300;
      const M = { l: w < 460 ? 44 : 52, r: 10, t: 24, b: 34 };
      const curves = info.jointCurve.concat(info.astroCurve);
      if (!info.points.length && !curves.length) {
        return (
          '<svg viewBox="0 0 ' +
          w +
          ' ' +
          h +
          '" role="img" aria-label="No velocity data available" focusable="false"><text x="' +
          w / 2 +
          '" y="' +
          h / 2 +
          '" text-anchor="middle" class="fusion-svg-empty">No velocity data available</text></svg>'
        );
      }
      const xs = [],
        ys = [];
      for (const p of info.points) {
        xs.push(p.t);
        ys.push(p.v);
        const e = p.e || 0;
        ys.push(p.v - e, p.v + e);
      }
      for (const c of curves) {
        xs.push(c[0]);
        ys.push(c[1]);
      }
      const xr = extent(xs),
        yr = extent(ys);
      const xd = padRange(xr[0], xr[1], 0.025, 10),
        yd = padRange(yr[0], yr[1], 0.09, 1);
      const x0 = xd[0],
        x1 = xd[1],
        y0 = yd[0],
        y1 = yd[1];
      const sx = (v) => M.l + ((v - x0) / (x1 - x0)) * (w - M.l - M.r);
      const sy = (v) => M.t + ((y1 - v) / (y1 - y0)) * (h - M.t - M.b);
      const names = info.instruments.map((i) => i.name).join(', ');
      let label =
        'Velocity in metres per second against day for HD 81040. ' +
        info.points.length +
        ' measurements with error bars';
      if (names) label += ' from ' + names;
      label += '.';
      if (info.jointCurve.length) label += ' The joint-fit curve is solid green.';
      if (info.astroCurve.length)
        label += ' The curve predicted from position data alone is dashed blue.';
      let out =
        '<svg viewBox="0 0 ' +
        w +
        ' ' +
        h +
        '" role="img" aria-label="' +
        esc(label) +
        '" focusable="false">';
      for (const tick of niceTicks(y0, y1, w < 460 ? 4 : 5)) {
        const y = round2(sy(tick.value));
        if (y < M.t - 0.5 || y > h - M.b + 0.5) continue;
        out +=
          '<line x1="' +
          M.l +
          '" y1="' +
          y +
          '" x2="' +
          (w - M.r) +
          '" y2="' +
          y +
          '" class="fusion-svg-grid"></line>';
        out +=
          '<text x="' +
          (M.l - 7) +
          '" y="' +
          round2(y + 4) +
          '" text-anchor="end" class="fusion-svg-tick">' +
          esc(tick.text) +
          '</text>';
      }
      for (const tick of niceTicks(x0, x1, w < 460 ? 4 : 6)) {
        const x = round2(sx(tick.value));
        if (x < M.l - 0.5 || x > w - M.r + 0.5) continue;
        out +=
          '<text x="' +
          x +
          '" y="' +
          (h - M.b + 17) +
          '" text-anchor="middle" class="fusion-svg-tick">' +
          esc(tick.text) +
          '</text>';
      }
      if (y0 < 0 && y1 > 0)
        out +=
          '<line x1="' +
          M.l +
          '" y1="' +
          round2(sy(0)) +
          '" x2="' +
          (w - M.r) +
          '" y2="' +
          round2(sy(0)) +
          '" class="fusion-svg-zero"></line>';
      out +=
        '<line x1="' +
        M.l +
        '" y1="' +
        (h - M.b) +
        '" x2="' +
        (w - M.r) +
        '" y2="' +
        (h - M.b) +
        '" class="fusion-svg-zero"></line>';
      out += '<text x="' + M.l + '" y="14" class="fusion-svg-unit">Velocity (m/s)</text>';
      out +=
        '<text x="' + (w - M.r) + '" y="14" text-anchor="end" class="fusion-svg-unit">Day</text>';
      const path = (curve) =>
        'M' + curve.map((c) => round2(sx(c[0])) + ' ' + round2(sy(c[1]))).join(' L');
      if (info.astroCurve.length > 1)
        out +=
          '<path d="' +
          path(info.astroCurve) +
          '" class="fusion-curve fusion-curve--astro"></path>';
      if (info.jointCurve.length > 1)
        out +=
          '<path d="' +
          path(info.jointCurve) +
          '" class="fusion-curve fusion-curve--joint"></path>';
      const radius = w < 460 ? 3 : 3.3;
      for (const p of info.points) {
        const inst = info.instruments.find((i) => i.name === p.inst) || info.instruments[0];
        const cx = round2(sx(p.t)),
          cy = round2(sy(p.v));
        if (p.e && p.e > 0) {
          const top = round2(sy(p.v + p.e)),
            bot = round2(sy(p.v - p.e));
          const cap = round2(radius);
          out +=
            '<line x1="' +
            cx +
            '" y1="' +
            top +
            '" x2="' +
            cx +
            '" y2="' +
            bot +
            '" stroke="' +
            inst.color +
            '" stroke-width="1.2" opacity="0.85"></line>';
          out +=
            '<line x1="' +
            round2(cx - cap) +
            '" y1="' +
            top +
            '" x2="' +
            round2(cx + cap) +
            '" y2="' +
            top +
            '" stroke="' +
            inst.color +
            '" stroke-width="1.2" opacity="0.85"></line>';
          out +=
            '<line x1="' +
            round2(cx - cap) +
            '" y1="' +
            bot +
            '" x2="' +
            round2(cx + cap) +
            '" y2="' +
            bot +
            '" stroke="' +
            inst.color +
            '" stroke-width="1.2" opacity="0.85"></line>';
        }
        out += markerSVG(inst.shape, inst.color, cx, cy, radius);
      }
      return out + '</svg>';
    }

    /* -------------------------- mount & boot -------------------------- */

    function boot() {
      if (typeof document === 'undefined') return null;
      const container = document.getElementById('fusionView');
      if (!container) return null;
      if (container.__fusionApp) return container.__fusionApp;
      const app = mount({
        document: document,
        container: container,
        window: typeof window !== 'undefined' ? window : null,
      });
      try {
        container.__fusionApp = app;
      } catch (err) {
        /* ignore */
      }
      return app;
    }

    function mount(env) {
      const doc = env.document;
      const container = env.container || env.dialog;
      const win = env.window || null;
      const getFusion =
        typeof env.getFusionReport === 'function' ? env.getFusionReport : readFusionReport;
      const getJoint =
        typeof env.getJointReport === 'function' ? env.getJointReport : readJointReport;

      const state = {
        results: null,
        examples: [],
        precision: [],
        joint: null,
        divisor: 1,
        fpr: { max: 0.02, label: '2%' },
        toggles: togglesFromSubset('APVW'),
        background: 'all',
        method: 'network',
        exampleIndex: 0,
      };

      const get = (id) => container.querySelector('#' + id);

      function segHTML(attr, items, current) {
        return items
          .map(
            (item) =>
              '<button type="button" data-fusion-' +
              attr +
              '="' +
              esc(item.key) +
              '" aria-pressed="' +
              (item.key === current ? 'true' : 'false') +
              '">' +
              esc(item.label) +
              '</button>',
          )
          .join('');
      }

      function sensorTogglesHTML() {
        return SENSORS.map((s) => {
          const checked = s.always ? true : !!state.toggles[s.key];
          return (
            '<label class="sensor-toggle' +
            (s.always ? ' is-locked' : '') +
            '">' +
            '<input type="checkbox" data-fusion-sensor="' +
            s.key +
            '"' +
            (checked ? ' checked' : '') +
            (s.always ? ' disabled' : '') +
            ' />' +
            '<span>' +
            esc(s.name) +
            '</span>' +
            '</label>'
          );
        }).join('');
      }

      function resultsMarkup() {
        return (
          '<h2 id="fusionH1">Sensor comparison</h2>' +
          '<p class="section-lead">Each test set has 1,536 planets, 1,536 equal-mass binaries and 1,536 single stars on eight Gaia schedules not used for training. Select a row to inspect that measurement set in the example below.</p>' +
          '<div class="empty-state" id="fusionEmpty" hidden><strong>Simulation results are not available.</strong> Add the generated <code>fusionReport</code> before <code>fusion.js</code>.</div>' +
          '<div id="fusionLab">' +
          '<div class="controls-row">' +
          '<div class="control-group">' +
          '<span class="control-label" id="fusionBgLabel">Background</span>' +
          '<div class="seg-inline" role="group" aria-labelledby="fusionBgLabel" id="fusionBg">' +
          segHTML('bg', BACKGROUNDS, state.background) +
          '</div>' +
          '</div>' +
          '<div class="control-group">' +
          '<span class="control-label" id="fusionMethodLabel">Classifier</span>' +
          '<div class="seg-inline" role="group" aria-labelledby="fusionMethodLabel" id="fusionMethod">' +
          segHTML('method', METHODS, state.method) +
          '</div>' +
          '</div>' +
          '</div>' +
          '<p class="muted-note fusion-bg-note" id="fusionBgNote"></p>' +
          '<p class="fusion-summary-line sr-only" id="fusionSentence" aria-live="polite" aria-atomic="true"></p>' +
          '<div class="table-scroll fusion-table-wrap">' +
          '<table class="data-table fusion-table-main" id="fusionMainTable">' +
          '<caption class="sr-only">Detection and classification rates by measurement set</caption>' +
          '<thead><tr>' +
          '<th scope="col">Measurements</th>' +
          '<th scope="col" class="fusion-axis-cell"><span class="fusion-th-axis"><span>Found (planet / binary)</span>' +
          detectHeaderAxisSVG() +
          '</span></th>' +
          '<th scope="col" class="num">False alarms</th>' +
          '<th scope="col" class="num">Binaries called planets</th>' +
          '<th scope="col" class="fusion-auc-cell"><span class="fusion-th-axis"><span>Planet vs binary AUC</span>' +
          aucHeaderAxisSVG() +
          '</span></th>' +
          '</tr></thead>' +
          '<tbody id="fusionRows"></tbody>' +
          '</table>' +
          '</div>' +
          '<p class="legend-line">' +
          '<span class="legend-item"><i class="swatch swatch--planet" aria-hidden="true"></i>Planets found (label, 95% interval)</span>' +
          '<span class="legend-item"><i class="swatch swatch--ring-binary" aria-hidden="true"></i>Binaries found</span>' +
          '<span class="muted">AUC 0.5 = guessing, 1.0 = perfect.</span>' +
          '</p>' +
          '<p class="caption" id="fusionPrecision"></p>' +
          '<p class="caption">Velocity raises detection because it constrains the orbit. The blended mean velocity follows the photocentre, so it matches for both systems. Only line width separates them. On all four measurements with similar false-alarm rates, the transformer finds 1,379 planets, a small neural network (MLP) finds 1,344 and logistic regression finds 1,256.</p>' +
          '</div>'
        );
      }

      function exampleMarkup() {
        return (
          '<h2 id="fusionH2">One orbit, two systems</h2>' +
          '<p class="section-lead">One simulated orbit shown for a dark planet and an equal-mass binary tuned to trace the same path on the sky. Toggle measurements to dim panels.</p>' +
          '<div class="empty-state" id="fusionExEmpty" hidden><strong>Example data is not available.</strong> Add <code>fusionReport.examples</code> to view the four panels.</div>' +
          '<div id="fusionExampleBox">' +
          '<div class="controls-row example-controls">' +
          '<label class="field" for="fusionExample"><span>Simulated example</span><select id="fusionExample"></select></label>' +
          '<div class="control-group" role="group" aria-label="Visible measurements">' +
          '<span class="control-label">Measurements</span>' +
          '<div class="sensor-toggles" id="fusionSensors">' +
          sensorTogglesHTML() +
          '</div>' +
          '</div>' +
          '</div>' +
          '<dl class="meta-strip" id="fusionExMeta"></dl>' +
          '<div class="example-grid" id="fusionExGrid"></div>' +
          '<p class="legend-line">' +
          '<span class="legend-item"><i class="swatch swatch--planet" aria-hidden="true"></i>Planet</span>' +
          '<span class="legend-item"><i class="swatch swatch--ring-binary" aria-hidden="true"></i>Binary</span>' +
          '<span class="muted">Simulated visits on a real Gaia DR4 schedule.</span>' +
          '</p>' +
          '<p class="caption">Position, brightness and mean velocity match for both systems. In a binary, the two stars move in opposite directions and broaden the blended spectral line. Line width is the only simulated measurement that differs.</p>' +
          '</div>'
        );
      }

      function jointMarkup() {
        return (
          '<h2 id="fusionH3">Real star: HD 81040</h2>' +
          '<p class="section-lead">The same orbital model fitted to real observations of HD 81040, a star with a known planet: 58 Gaia DR4 visits and 34 ground-based radial velocities. The classifier above was not applied to this star.</p>' +
          '<div class="joint-layout">' +
          '<div class="joint-plot">' +
          '<div class="joint-legend" id="fusionJointLegend"></div>' +
          '<div id="fusionJointPlot"></div>' +
          '</div>' +
          '<div id="fusionJointTable"></div>' +
          '</div>' +
          '<div id="fusionJointFoot"></div>'
        );
      }

      function buildSkeleton() {
        const resMount = get('fusionResultsMount');
        const exMount = get('fusionExampleMount');
        const jointMount = get('fusionJointMount');
        if (resMount && exMount && jointMount) {
          resMount.innerHTML = resultsMarkup();
          exMount.innerHTML = exampleMarkup();
          jointMount.innerHTML = jointMarkup();
        } else {
          container.innerHTML =
            '<section class="section" aria-labelledby="fusionH1">' +
            resultsMarkup() +
            '</section>' +
            '<section class="section" aria-labelledby="fusionH2">' +
            exampleMarkup() +
            '</section>' +
            '<section class="section" id="hd81040" aria-labelledby="fusionH3">' +
            jointMarkup() +
            '</section>';
        }
      }

      function syncControls() {
        container.querySelectorAll('[data-fusion-sensor]').forEach((input) => {
          const key = input.getAttribute('data-fusion-sensor');
          const on = key === 'A' ? true : !!state.toggles[key];
          input.checked = on;
        });
        container
          .querySelectorAll('[data-fusion-bg]')
          .forEach((btn) =>
            btn.setAttribute(
              'aria-pressed',
              btn.getAttribute('data-fusion-bg') === state.background ? 'true' : 'false',
            ),
          );
        container
          .querySelectorAll('[data-fusion-method]')
          .forEach((btn) =>
            btn.setAttribute(
              'aria-pressed',
              btn.getAttribute('data-fusion-method') === state.method ? 'true' : 'false',
            ),
          );
        const note = get('fusionBgNote');
        if (note) note.textContent = metaFor(BACKGROUNDS, state.background).note;
      }

      function renderTable(focusSubset) {
        const subset = subsetFromToggles(state.toggles);
        const activeCell = normalizeCell(
          state.results,
          state.method,
          subset,
          state.background,
          state.divisor,
        );
        const sentenceEl = get('fusionSentence');
        if (sentenceEl)
          sentenceEl.textContent = sentence(
            { subset: subset, background: state.background, method: state.method },
            activeCell,
          );

        const body = get('fusionRows');
        if (body) {
          body.innerHTML = SUBSETS.map((key) => {
            const cell = normalizeCell(
              state.results,
              state.method,
              key,
              state.background,
              state.divisor,
            );
            const isSel = key === subset;
            const label = SUBSET_LABELS[key] || key;
            const pl = cell.foundPlanet;
            const tw = cell.foundTwin;
            const foundTitle =
              pl && pl.rate != null && tw && tw.rate != null && pl.rate !== tw.rate
                ? 'Planets: ' +
                  fmtPct(pl.rate) +
                  ' (' +
                  fmtCount(pl.tp) +
                  '/' +
                  fmtCount(pl.pos) +
                  '). Binaries: ' +
                  fmtPct(tw.rate) +
                  ' (' +
                  fmtCount(tw.tp) +
                  '/' +
                  fmtCount(tw.pos) +
                  ').'
                : 'Companions found: ' +
                  fmtPct(cell.found.rate) +
                  ' (' +
                  fmtCount(cell.found.tp) +
                  '/' +
                  fmtCount(cell.found.pos) +
                  ')';
            const splitNote =
              pl && pl.rate != null && tw && tw.rate != null && Math.abs(pl.rate - tw.rate) > 0.005
                ? '<span class="fusion-subcount">Planet ' +
                  esc(fmtPct(pl.rate)) +
                  ', binary ' +
                  esc(fmtPct(tw.rate)) +
                  '</span>'
                : '';
            const alarmSub =
              cell.alarm.fp != null && cell.alarm.neg != null
                ? fmtCount(cell.alarm.fp) + ' / ' + fmtCount(cell.alarm.neg)
                : DASH;
            const twinSub =
              cell.twin.count != null && cell.twin.total != null
                ? fmtCount(cell.twin.count) + ' / ' + fmtCount(cell.twin.total)
                : DASH;
            return (
              '<tr class="fusion-row' +
              (isSel ? ' is-selected' : '') +
              '">' +
              '<th scope="row">' +
              '<button type="button" class="fusion-row-btn" data-fusion-subset="' +
              key +
              '" aria-pressed="' +
              (isSel ? 'true' : 'false') +
              '" aria-label="' +
              esc(
                label + ': ' + fmtPct(cell.found.rate) + ' found, AUC ' + fmtAuc(cell.typingAuc),
              ) +
              '">' +
              '<span class="fusion-row-marker" aria-hidden="true"></span>' +
              '<span>' +
              esc(label) +
              splitNote +
              '</span>' +
              '</button>' +
              '</th>' +
              '<td class="fusion-axis-cell" data-label="Found" title="' +
              esc(foundTitle) +
              '">' +
              detectDotSVG(cell) +
              '</td>' +
              '<td class="num fusion-stat-cell" data-label="False alarms" title="False alarms on single stars, 95% interval ' +
              esc(fmtCi(cell.alarm.ci)) +
              '">' +
              esc(fmtPct(cell.alarm.rate)) +
              '<span class="fusion-subcount">' +
              esc(alarmSub) +
              '</span></td>' +
              '<td class="num fusion-stat-cell" data-label="Binaries called planets" title="Equal-mass binaries classified as planets, 95% interval ' +
              esc(fmtCi(cell.twin.ci)) +
              '">' +
              esc(fmtPct(cell.twin.rate)) +
              '<span class="fusion-subcount">' +
              esc(twinSub) +
              '</span></td>' +
              '<td class="fusion-auc-cell" data-label="Planet vs binary AUC">' +
              aucDotSVG(cell.typingAuc) +
              '</td>' +
              '</tr>'
            );
          }).join('');

          if (focusSubset) {
            const again = body.querySelector('[data-fusion-subset="' + subset + '"]');
            if (again && typeof again.focus === 'function') again.focus();
          }
        }

        const precisionEl = get('fusionPrecision');
        if (precisionEl) {
          if (state.precision.length) {
            precisionEl.textContent =
              'With all four measurements, planet vs binary AUC by line-width error per spectrum: ' +
              state.precision
                .map((b) => fmtAuc(b[state.method]) + ' at ' + b.low + '\u2013' + b.high + ' m/s')
                .join(', ') +
              '.';
          } else {
            precisionEl.textContent = '';
          }
        }
      }

      function exampleName(ex, index) {
        const name = ex && ex.name != null ? String(ex.name).trim() : '';
        return name || 'Simulated example ' + (index + 1);
      }

      function renderExampleOptions() {
        const sel = get('fusionExample');
        if (!sel) return;
        sel.innerHTML = state.examples
          .map((ex, i) => '<option value="' + i + '">' + esc(exampleName(ex, i)) + '</option>')
          .join('');
        sel.value = String(state.exampleIndex);
      }

      function renderExampleMeta() {
        const host = get('fusionExMeta');
        if (!host) return;
        const ex = state.examples[state.exampleIndex];
        if (!ex) {
          host.innerHTML = '';
          return;
        }
        const m = exampleMeta(ex);
        const items = [
          ['Period', m.period],
          ['Planet mass', m.mass],
          ['Distance', m.distance],
          ['Secondary light', m.light],
        ];
        if (m.background) items.unshift(['Background', m.background]);
        host.innerHTML = items
          .map(([k, v]) => '<div><dt>' + esc(k) + '</dt><dd>' + esc(v) + '</dd></div>')
          .join('');
      }

      function renderExamplePanels() {
        const grid = get('fusionExGrid');
        if (!grid) return;
        const ex = state.examples[state.exampleIndex];
        if (!ex) {
          grid.innerHTML = '';
          return;
        }
        grid.innerHTML = PANELS.map((panel) => {
          const on = panel.sensor === 'A' ? true : !!state.toggles[panel.sensor];
          const series = exampleSeries(ex, panel.key);
          const sensor = metaFor(SENSORS, panel.sensor, { name: panel.title });
          const label =
            panel.title +
            ' in ' +
            panel.unit +
            ' against day for a simulated planet and equal-mass binary.' +
            (on ? ' Visible.' : ' Switched off and dimmed.');
          return (
            '<figure class="ex-panel' +
            (on ? '' : ' is-off') +
            '" data-panel="' +
            panel.key +
            '">' +
            '<figcaption><b>' +
            esc(panel.title) +
            '</b></figcaption>' +
            panelSVG(series, label) +
            (on ? '' : '<span class="ex-off-note">' + esc(sensor.name) + ' off</span>') +
            '</figure>'
          );
        }).join('');
      }

      function renderJointPlot() {
        const host = get('fusionJointPlot');
        if (!host || !state.joint) return;
        const width =
          typeof host.clientWidth === 'number' && host.clientWidth > 0 ? host.clientWidth : 640;
        host.innerHTML = jointPlotSVG(state.joint, width);
      }

      function renderJoint() {
        const section =
          container.querySelector('#hd81040') ||
          (get('fusionJointMount') ? get('fusionJointMount').parentElement : null);
        const target = get('fusionJointMount') || section;
        if (!target) return;
        if (!state.joint) {
          if (section) section.hidden = true;
          return;
        }
        if (section) section.hidden = false;
        const joint = state.joint;
        const compRows = jointComparisonRows(joint);
        const tableHost = get('fusionJointTable');
        if (tableHost) {
          tableHost.innerHTML =
            '<table class="data-table data-table--compact">' +
            '<caption class="sr-only">HD 81040 orbital fit comparison</caption>' +
            '<thead><tr>' +
            '<th scope="col">Parameter</th>' +
            '<th scope="col" class="num">Position</th>' +
            '<th scope="col" class="num">Velocity</th>' +
            '<th scope="col" class="num">Joint</th>' +
            '</tr></thead>' +
            '<tbody>' +
            compRows
              .map(
                (r) =>
                  '<tr><th scope="row">' +
                  esc(r.label) +
                  '</th><td class="num">' +
                  esc(r.astro) +
                  '</td><td class="num">' +
                  esc(r.rv) +
                  '</td><td class="num">' +
                  esc(r.joint) +
                  '</td></tr>',
              )
              .join('') +
            '</tbody></table>' +
            '<p class="caption">Companion mass assumes a dark companion and a host star of 0.96 \u00b1 0.04 solar masses (68% interval in brackets).</p>';
        }

        const info = jointSummary(joint);
        const legendHost = get('fusionJointLegend');
        if (legendHost) {
          const parts = info.instruments.map(
            (inst) =>
              '<span class="joint-lg"><svg width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true" focusable="false">' +
              markerSVG(inst.shape, inst.color, 0, 0, 3.2) +
              '</svg>' +
              esc(inst.name) +
              '</span>',
          );
          if (info.jointCurve.length)
            parts.push(
              '<span class="joint-lg"><i class="swatch swatch--line-joint" aria-hidden="true"></i>Joint fit</span>',
            );
          if (info.astroCurve.length)
            parts.push(
              '<span class="joint-lg"><i class="swatch swatch--line-astro" aria-hidden="true"></i>Position only</span>',
            );
          legendHost.innerHTML = parts.join('');
        }

        const notesList = Array.isArray(joint.notes)
          ? joint.notes
          : typeof joint.notes === 'string'
            ? [joint.notes]
            : [];
        const sourcesList = Array.isArray(joint.sources)
          ? joint.sources
          : joint.sources && typeof joint.sources === 'object'
            ? [joint.sources]
            : [];
        const notes = notesList.map(noteText).filter(Boolean);
        const sources = sourcesList.map(sourceItem).filter(Boolean);
        const foot = [];
        const alone = finite(joint.astrometry && joint.astrometry.K_pred_ms);
        const seen = finite(joint.rv_fit && joint.rv_fit.K_ms);
        if (alone != null && seen != null) {
          foot.push(
            '<p class="caption joint-notes">Gaia positions alone predict a velocity amplitude of ' +
              fmtDecimal(alone, 0) +
              ' m/s; ground-based spectra give ' +
              fmtDecimal(seen, 0) +
              ' m/s. Most velocities were measured about 15 years before the Gaia data, so a small period difference shifts the curves in timing. The joint fit is in mild tension with the separate fits (p \u2248 0.14).</p>',
          );
        }
        if (notes.length) {
          foot.push(
            '<details class="disclosure"><summary>Method, data and caveats</summary><div class="disclosure-body"><ul>' +
              notes.map((n) => '<li>' + esc(n) + '</li>').join('') +
              '</ul></div></details>',
          );
        }
        if (sources.length) {
          foot.push(
            '<details class="disclosure"><summary>Data sources</summary><div class="disclosure-body"><ul class="joint-sources">' +
              sources.map((s) => '<li>' + s + '</li>').join('') +
              '</ul></div></details>',
          );
        }
        const footHost = get('fusionJointFoot');
        if (footHost) footHost.innerHTML = foot.join('');
        renderJointPlot();
      }

      function update(focusSubset) {
        syncControls();
        renderTable(focusSubset);
        renderExamplePanels();
      }

      function refresh() {
        let report = null,
          joint = null;
        try {
          report = getFusion();
        } catch (err) {
          report = null;
        }
        try {
          joint = getJoint();
        } catch (err) {
          joint = null;
        }
        const hasReport = !!report && typeof report === 'object';
        state.results =
          hasReport && report.results && typeof report.results === 'object' ? report.results : null;
        state.examples =
          hasReport && Array.isArray(report.examples)
            ? report.examples.filter((ex) => ex && typeof ex === 'object')
            : [];
        state.precision = hasReport && Array.isArray(report.precision) ? report.precision : [];
        state.joint = joint && typeof joint === 'object' ? joint : null;
        state.divisor = rateDivisor(state.results);
        state.fpr = fprScaleFor(state.results);

        const hasLab = !!state.results && Object.keys(state.results).length > 0;
        const lab = get('fusionLab'),
          empty = get('fusionEmpty');
        if (lab) lab.hidden = !hasLab;
        if (empty) empty.hidden = hasLab;
        if (hasLab) update(false);

        const hasEx = state.examples.length > 0;
        const box = get('fusionExampleBox'),
          exEmpty = get('fusionExEmpty');
        if (box) box.hidden = !hasEx;
        if (exEmpty) exEmpty.hidden = hasEx;
        if (hasEx) {
          if (!(
            Number.isInteger(state.exampleIndex) &&
            state.exampleIndex >= 0 &&
            state.exampleIndex < state.examples.length
          )) {
            state.exampleIndex = 0;
          }
          renderExampleOptions();
          renderExampleMeta();
          renderExamplePanels();
        }
        renderJoint();
      }

      function pickSensor(key) {
        const current = togglesFromSubset(subsetFromToggles(state.toggles));
        const next = toggleSensor(state.toggles, key);
        if (JSON.stringify(next) === JSON.stringify(current)) return;
        state.toggles = next;
        update(false);
      }

      function pickBackground(key) {
        if (!BACKGROUNDS.some((b) => b.key === key) || key === state.background) return;
        state.background = key;
        update(false);
      }

      function pickMethod(key) {
        if (!METHODS.some((m) => m.key === key) || key === state.method) return;
        state.method = key;
        update(false);
      }

      function pickSubset(subset, focus) {
        if (SUBSETS.indexOf(subset) < 0) return;
        const next = togglesFromSubset(subset);
        const changed =
          JSON.stringify(next) !==
          JSON.stringify(togglesFromSubset(subsetFromToggles(state.toggles)));
        if (!changed && !focus) return;
        state.toggles = next;
        update(!!focus);
      }

      buildSkeleton();

      container.addEventListener('click', (event) => {
        const target = event.target;
        const closest = (selector) =>
          target && typeof target.closest === 'function' ? target.closest(selector) : null;
        const bg = closest('[data-fusion-bg]');
        if (bg && container.contains(bg)) {
          pickBackground(bg.getAttribute('data-fusion-bg'));
          return;
        }
        const method = closest('[data-fusion-method]');
        if (method && container.contains(method)) {
          pickMethod(method.getAttribute('data-fusion-method'));
          return;
        }
        const rowBtn = closest('[data-fusion-subset]');
        if (rowBtn && container.contains(rowBtn)) {
          pickSubset(rowBtn.getAttribute('data-fusion-subset'), true);
        }
      });

      container.addEventListener('change', (event) => {
        const target = event.target;
        if (!target) return;
        if (target.id === 'fusionExample') {
          const index = parseInt(target.value, 10);
          if (!Number.isFinite(index) || !state.examples.length) return;
          state.exampleIndex = Math.max(0, Math.min(state.examples.length - 1, index));
          renderExampleMeta();
          renderExamplePanels();
          return;
        }
        const sensor =
          typeof target.getAttribute === 'function'
            ? target.getAttribute('data-fusion-sensor')
            : null;
        if (sensor) pickSensor(sensor);
      });

      container.addEventListener('keydown', (event) => {
        const target = event.target;
        if (!target || typeof target.getAttribute !== 'function') return;
        const currentKey = target.getAttribute('data-fusion-subset');
        if (!currentKey) return;
        const idx = SUBSETS.indexOf(currentKey);
        if (idx < 0) return;
        let next = idx;
        if (event.key === 'ArrowDown' || event.key === 'ArrowRight')
          next = (idx + 1) % SUBSETS.length;
        else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft')
          next = (idx - 1 + SUBSETS.length) % SUBSETS.length;
        else if (event.key === 'Home') next = 0;
        else if (event.key === 'End') next = SUBSETS.length - 1;
        else return;
        event.preventDefault();
        pickSubset(SUBSETS[next], true);
      });

      if (win && typeof win.addEventListener === 'function') {
        let pending = false;
        const raf =
          typeof root.requestAnimationFrame === 'function'
            ? root.requestAnimationFrame.bind(root)
            : null;
        win.addEventListener('resize', () => {
          if (!state.joint) return;
          if (!raf) {
            renderJointPlot();
            return;
          }
          if (pending) return;
          pending = true;
          raf(() => {
            pending = false;
            if (state.joint) renderJointPlot();
          });
        });
      }

      refresh();

      return {
        refresh: refresh,
        pickSensor: pickSensor,
        pickBackground: pickBackground,
        pickMethod: pickMethod,
        pickSubset: pickSubset,
        state: state,
        plotWidthUsed: () => {
          const host = get('fusionJointPlot');
          return host ? host.clientWidth || 0 : 0;
        },
      };
    }

    return {
      SUBSETS: SUBSETS,
      SUBSET_LABELS: SUBSET_LABELS,
      SENSORS: SENSORS,
      BACKGROUNDS: BACKGROUNDS,
      METHODS: METHODS,
      PANELS: PANELS,
      FPR_STEPS: FPR_STEPS,
      TARGET_ALARM: TARGET_ALARM,
      esc: esc,
      finite: finite,
      clamp01: clamp01,
      coord: coord,
      round2: round2,
      fmtCount: fmtCount,
      fmtDecimal: fmtDecimal,
      fmtGrouped: fmtGrouped,
      fmtPct: fmtPct,
      fmtPctCompact: fmtPctCompact,
      fmtAuc: fmtAuc,
      fmtCi: fmtCi,
      fmtScale: fmtScale,
      fmtMass: fmtMass,
      joinWords: joinWords,
      safeUrl: safeUrl,
      togglesFromSubset: togglesFromSubset,
      subsetFromToggles: subsetFromToggles,
      validSubset: validSubset,
      toggleSensor: toggleSensor,
      subsetPhrase: subsetPhrase,
      rawCell: rawCell,
      rateDivisor: rateDivisor,
      normalizeRawCell: normalizeRawCell,
      normalizeCell: normalizeCell,
      fprScaleFor: fprScaleFor,
      sentence: sentence,
      exampleSeries: exampleSeries,
      exampleMeta: exampleMeta,
      extent: extent,
      padRange: padRange,
      niceTicks: niceTicks,
      fmtTickText: fmtTickText,
      jointSummary: jointSummary,
      jointRows: jointRows,
      jointComparisonRows: jointComparisonRows,
      noteText: noteText,
      sourceItem: sourceItem,
      panelSVG: panelSVG,
      jointPlotSVG: jointPlotSVG,
      markerSVG: markerSVG,
      readFusionReport: readFusionReport,
      readJointReport: readJointReport,
      boot: boot,
      mount: mount,
    };
  },
);
