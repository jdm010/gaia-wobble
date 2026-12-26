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
    const SENSORS = [
      { key: 'A', name: 'Star position', status: 'always on', always: true },
      { key: 'P', name: 'Brightness', status: 'photometry' },
      { key: 'V', name: 'Velocity', status: 'radial velocity' },
      { key: 'W', name: 'Line shape', status: 'needs velocity' },
    ];
    const BACKGROUNDS = [
      {
        key: 'all',
        label: 'All',
        phrase: 'all backgrounds',
        note: 'All backgrounds pooled. Every sensor mix is scored on the same simulated trials.',
      },
      {
        key: 'quiet',
        label: 'Quiet',
        phrase: 'quiet backgrounds',
        note: 'Quiet background: measurement noise only. Starspots, scan systematics and long orbits are switched off.',
      },
      {
        key: 'activity',
        label: 'Activity',
        phrase: 'activity backgrounds',
        note: 'Activity background: starspots rotate across the disc and shift the centre of light.',
      },
      {
        key: 'instrument',
        label: 'Instrument',
        phrase: 'instrument backgrounds',
        note: 'Instrument background: scan-angle bias and sudden calibration jumps affect the position.',
      },
    ];
    const METHODS = [
      { key: 'network', label: 'Network', phrase: 'the network' },
      { key: 'classical', label: 'Classical', phrase: 'the classical classifier' },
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
    const INST_COLORS = [
      '#b5480f',
      '#6a4c93',
      '#2f7d6b',
      '#1f5f99',
      '#8a6d00',
      '#9c2f55',
      '#4d4d49',
      '#3b7ea1',
    ];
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
        const base = fmtDecimal(m, 1) + ' Jupiters';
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
          fmtDecimal(Math.min(a, b), 1) + '\u2013' + fmtDecimal(Math.max(a, b), 1) + ' Jupiters'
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
      const words = ['star position'];
      if (t.P) words.push('brightness');
      if (t.V) words.push('velocity');
      if (t.W) words.push('line shape');
      if (words.length === 1) return 'star position alone';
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
        'In these simulations, ' +
        method.phrase +
        ' using ' +
        subsetPhrase(subset) +
        ' on ' +
        bg.phrase;
      const parts = [];
      if (r.found.rate != null) parts.push('finds ' + fmtPct(r.found.rate) + ' of companions');
      if (r.alarm.rate != null)
        parts.push('raises false alarms on ' + fmtPct(r.alarm.rate) + ' of lone stars');
      if (r.twin.rate != null) parts.push('calls ' + fmtPct(r.twin.rate) + ' of binaries planets');
      if (!parts.length) return head + ' has no result for this mix.';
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
            ? fmtDecimal(meta.planet_mass_mjup, 2) + ' M_Jup'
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
          label: 'Orbital period',
          value: finite(fit.period) != null ? fmtGrouped(fit.period, 0) + ' d' : DASH,
        },
        { label: 'Eccentricity', value: finite(fit.ecc) != null ? fmtDecimal(fit.ecc, 3) : DASH },
        {
          label: 'Velocity semi-amplitude K',
          value: finite(fit.K) != null ? fmtDecimal(fit.K, 0) + ' m/s' : DASH,
        },
        {
          label: 'Inclination',
          value: finite(fit.inclination) != null ? fmtDecimal(fit.inclination, 0) + '\u00b0' : DASH,
        },
        { label: 'Companion mass', value: fmtMass(fit.mass_mjup, fit.mass_lo, fit.mass_hi) },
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

    function panelSVG(series, label) {
      const W = 280,
        H = 180,
        L = 44,
        R = 10,
        T = 22,
        B = 28;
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
          (L - 6) +
          '" y="' +
          round2(y + 4) +
          '" text-anchor="end" class="fusion-svg-tick">' +
          esc(tick.text) +
          '</text>';
      }
      for (const tick of niceTicks(x0, x1, 4)) {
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
        T +
        '" x2="' +
        L +
        '" y2="' +
        (H - B) +
        '" class="fusion-svg-zero"></line>';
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
      out += '<text x="' + L + '" y="13" class="fusion-svg-unit">' + esc(series.unit) + '</text>';
      out +=
        '<text x="' + (W - R) + '" y="13" text-anchor="end" class="fusion-svg-unit">Day</text>';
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
          '" r="2.6" class="fusion-dot fusion-dot--planet"></circle>';
      return out + '</svg>';
    }

    function markerSVG(shape, color, cx, cy, r) {
      const stroke = ' stroke="#f5f5f2" stroke-width="0.9"';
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
            '" rx="0.7" fill="' +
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
      const w = Math.max(280, Math.round(finite(width) || 720));
      const h = w < 480 ? 270 : 330;
      const M = { l: w < 480 ? 48 : 58, r: 14, t: 26, b: 38 };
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
      if (info.jointCurve.length) label += ' The joint-fit curve is solid mint.';
      if (info.astroCurve.length)
        label += ' The curve predicted from astrometry alone is dashed blue.';
      let out =
        '<svg viewBox="0 0 ' +
        w +
        ' ' +
        h +
        '" role="img" aria-label="' +
        esc(label) +
        '" focusable="false">';
      out +=
        '<rect x="' +
        M.l +
        '" y="' +
        M.t +
        '" width="' +
        (w - M.l - M.r) +
        '" height="' +
        (h - M.t - M.b) +
        '" fill="#f5f5f2"></rect>';
      for (const tick of niceTicks(y0, y1, w < 480 ? 4 : 5)) {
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
      for (const tick of niceTicks(x0, x1, w < 480 ? 4 : 7)) {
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
        M.t +
        '" x2="' +
        M.l +
        '" y2="' +
        (h - M.b) +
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
      out += '<text x="' + M.l + '" y="17" class="fusion-svg-unit">Velocity (m/s)</text>';
      out +=
        '<text x="' + (w - M.r) + '" y="17" text-anchor="end" class="fusion-svg-unit">Day</text>';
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
      const radius = w < 480 ? 3 : 3.4;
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
            '" stroke-width="1.4" opacity="0.85"></line>';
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
            '" stroke-width="1.4" opacity="0.85"></line>';
        }
        out += markerSVG(inst.shape, inst.color, cx, cy, radius);
      }
      return out + '</svg>';
    }

    /* -------------------------- the dialog ---------------------------- */

    function boot() {
      if (typeof document === 'undefined') return null;
      const button = document.getElementById('fusionButton');
      const dialog = document.getElementById('fusionView');
      if (!button || !dialog) return null;
      if (dialog.__fusionApp) return dialog.__fusionApp;
      const app = mount({
        document: document,
        button: button,
        dialog: dialog,
        window: typeof window !== 'undefined' ? window : null,
      });
      try {
        dialog.__fusionApp = app;
      } catch (err) {
        /* ignore */
      }
      return app;
    }

    function mount(env) {
      const doc = env.document,
        button = env.button,
        dialog = env.dialog,
        win = env.window || null;
      const getFusion =
        typeof env.getFusionReport === 'function' ? env.getFusionReport : readFusionReport;
      const getJoint =
        typeof env.getJointReport === 'function' ? env.getJointReport : readJointReport;
      const state = {
        results: null,
        examples: [],
        joint: null,
        divisor: 1,
        fpr: { max: 0.02, label: '2%' },
        toggles: togglesFromSubset('A'),
        background: 'all',
        method: 'network',
        exampleIndex: 0,
        open: false,
      };
      const previous = new Map();

      const get = (id) => dialog.querySelector('#' + id);
      const getMeta = (list, key) => metaFor(list, key);

      /* ------------------------- bar animation ------------------------ */

      function barInner(key, kind, value, ci, scale) {
        if (value == null) {
          previous.set(key + ':w', '0%');
          previous.set(key + ':l', '0%');
          return '';
        }
        const w = coord(value, scale);
        let out =
          '<span class="fusion-fill" data-bar="' +
          esc(key) +
          ':w" data-target="' +
          w +
          '" style="width:' +
          (previous.get(key + ':w') || '0%') +
          '"></span>';
        if (ci) {
          const left = coord(ci[0], scale);
          const cw = coord(Math.max(0, ci[1] - ci[0]), scale);
          const from = previous.get(key + ':l') || '0%';
          out +=
            '<span class="fusion-ci-band" data-bar="' +
            esc(key) +
            ':l" data-target="' +
            left +
            '" style="left:' +
            from +
            ';width:' +
            cw +
            '"></span>';
          out +=
            '<span class="fusion-ci-whisker" data-bar="' +
            esc(key) +
            ':l" data-target="' +
            left +
            '" style="left:' +
            from +
            ';width:' +
            cw +
            '"></span>';
        }
        if (kind === 'auc') out += '<span class="fusion-chance"></span>';
        return out;
      }
      function miniFill(key, kind, value, scale) {
        if (value == null) {
          previous.set(key, '0%');
          return '';
        }
        const target = coord(value, scale);
        return (
          '<span class="fusion-mini-fill fusion-mini-fill--' +
          kind +
          '" data-bar="' +
          esc(key) +
          '" data-target="' +
          target +
          '" style="width:' +
          (previous.get(key) || '0%') +
          '"></span>'
        );
      }
      function animateBars(container) {
        if (!container) return;
        const nodes = Array.from(container.querySelectorAll('[data-target]'));
        if (!nodes.length) return;
        const apply = () =>
          nodes.forEach((node) => {
            const key = node.getAttribute('data-bar'),
              target = node.getAttribute('data-target');
            if (!key || target == null) return;
            if (
              node.classList.contains('fusion-fill') ||
              node.classList.contains('fusion-mini-fill')
            )
              node.style.width = target;
            else node.style.left = target;
            previous.set(key, target);
          });
        const raf =
          root && typeof root.requestAnimationFrame === 'function'
            ? root.requestAnimationFrame.bind(root)
            : null;
        const hidden = doc && doc.visibilityState === 'hidden';
        if (raf && !hidden) raf(() => raf(apply));
        else apply();
      }

      /* --------------------------- skeleton --------------------------- */

      function sensorsHTML() {
        return SENSORS.map((s) => {
          const title = s.always
            ? ' title="Star position is always on"'
            : s.key === 'W'
              ? ' title="Line shape needs velocity. Turning it on also turns velocity on."'
              : '';
          return (
            '<button type="button" class="fusion-toggle" data-fusion-sensor="' +
            s.key +
            '" aria-pressed="' +
            (s.always ? 'true' : 'false') +
            '"' +
            (s.always ? ' aria-disabled="true"' : '') +
            title +
            '>' +
            '<span class="fusion-dot" aria-hidden="true"></span>' +
            '<span class="fusion-toggle-text"><b>' +
            esc(s.name) +
            '</b><small>' +
            s.key +
            ': ' +
            esc(s.status) +
            '</small></span></button>'
          );
        }).join('');
      }
      function segHTML(attr, items, current) {
        return items
          .map(
            (item) =>
              '<button type="button" class="fusion-seg-btn" data-fusion-' +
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
      function buildSkeleton() {
        dialog.setAttribute('aria-labelledby', 'fusionTitle');
        dialog.setAttribute('aria-describedby', 'fusionLead');
        dialog.innerHTML =
          '<div class="fusion-shell">' +
          '<div class="fusion-bar">' +
          '<button type="button" class="close" data-fusion-close aria-label="Close evidence fusion">Close \u00d7</button>' +
          '</div>' +
          '<div class="fusion-scroll" id="fusionScroll">' +
          '<div class="fusion-intro">' +
          '<h2 id="fusionTitle">Sensor comparison</h2>' +
          '<p id="fusionLead">A planet and a binary can produce the same photocentre orbit. This page compares how well four measurements separate them in simulation, then fits a real star, HD 81040.</p>' +
          '</div>' +
          '<section class="fusion-part" id="fusionPart1" aria-labelledby="fusionH1">' +
          '<div class="fusion-part-head"><h3 id="fusionH1">Detection and classification</h3></div>' +
          '<p class="fusion-sub">Scores on simulated stars. Select the measurements available to the classifier.</p>' +
          '<div class="fusion-empty" id="fusionEmpty" hidden><strong>Simulation results are not available.</strong><p>Add the generated <code>fusionReport</code> before <code>fusion.js</code> to compare the sensor mixes.</p></div>' +
          '<div id="fusionLab">' +
          '<div class="fusion-controls">' +
          '<div class="fusion-ctl fusion-ctl--sensors">' +
          '<span class="fusion-ctl-label" id="fusionSensorsLabel">Evidence used</span>' +
          '<div class="fusion-sensors" role="group" aria-labelledby="fusionSensorsLabel" id="fusionSensors">' +
          sensorsHTML() +
          '</div>' +
          '</div>' +
          '<div class="fusion-ctl">' +
          '<span class="fusion-ctl-label" id="fusionBgLabel">Background</span>' +
          '<div class="fusion-seg fusion-seg--bg" role="group" aria-labelledby="fusionBgLabel" id="fusionBg">' +
          segHTML('bg', BACKGROUNDS, 'all') +
          '</div>' +
          '</div>' +
          '<div class="fusion-ctl">' +
          '<span class="fusion-ctl-label" id="fusionMethodLabel">Method</span>' +
          '<div class="fusion-seg fusion-seg--method" role="group" aria-labelledby="fusionMethodLabel" id="fusionMethod">' +
          segHTML('method', METHODS, 'network') +
          '</div>' +
          '</div>' +
          '<p class="fusion-bg-note" id="fusionBgNote"></p>' +
          '</div>' +
          '<p class="fusion-sentence" id="fusionSentence" aria-live="polite" aria-atomic="true"></p>' +
          '<div class="fusion-readings" id="fusionReadings"></div>' +
          '<div class="fusion-secondary" id="fusionSecondary"></div>' +
          '<div class="fusion-strip-wrap">' +
          '<div class="fusion-strip-head"><h4>All six sensor mixes</h4><span>Same scales as above. Bottom line is typing AUC (0.5 = chance). Select a card to switch mix.</span></div>' +
          '<div class="fusion-strip" id="fusionStrip" role="group" aria-label="All six sensor mixes for the current background and method"></div>' +
          '</div>' +
          '<p class="fusion-ex-note" id="fusionPrecision"></p>' +
          '<p class="fusion-caveat"><b>Simulation only.</b> Every star in this part is synthetic. The sensor toggles change which simulated measurements are classified, not a real observation.</p>' +
          '</div>' +
          '</section>' +
          '<section class="fusion-part" id="fusionPart2" aria-labelledby="fusionH2">' +
          '<div class="fusion-part-head"><h3 id="fusionH2">One orbit, two systems</h3></div>' +
          '<p class="fusion-sub">One simulated orbit, shown for a dark planet and for a twin binary tuned to follow the same path across the sky. Each dot is one simulated visit. Panels dim when their sensor is switched off above.</p>' +
          '<div class="fusion-empty" id="fusionExEmpty" hidden><strong>Example data is not available.</strong><p>Add <code>fusionReport.examples</code> to view the four sensor panels.</p></div>' +
          '<div id="fusionExampleBox">' +
          '<div class="fusion-ex-top">' +
          '<label class="fusion-select" for="fusionExample"><span>Simulated example</span><select id="fusionExample"></select></label>' +
          '<div class="fusion-legend" aria-label="Legend"><span><i class="fusion-key fusion-key--planet" aria-hidden="true"></i>Planet</span><span><i class="fusion-key fusion-key--twin" aria-hidden="true"></i>Twin binary</span></div>' +
          '</div>' +
          '<div class="fusion-meta" id="fusionExMeta"></div>' +
          '<div class="fusion-ex-grid" id="fusionExGrid"></div>' +
          '<p class="fusion-ex-note">Star position sees the same path for both. Brightness and velocity match too, because the average velocity of blended light follows the same shared orbit. Only line width differs: the two stars move in opposite directions and broaden the blended line. All measurements here are simulated.</p>' +
          '</div>' +
          '</section>' +
          '<section class="fusion-part fusion-part--real" id="fusionJoint" aria-labelledby="fusionH3" hidden>' +
          '<div class="fusion-part-head"><h3 id="fusionH3">HD 81040</h3></div>' +
          '<p class="fusion-sub">Measured velocities for HD 81040 with their error bars. Compare the joint fit to the velocity curve predicted from astrometry alone.</p>' +
          '<div class="fusion-joint-grid">' +
          '<div class="fusion-joint-plot">' +
          '<div class="fusion-joint-legend" id="fusionJointLegend"></div>' +
          '<div class="fusion-joint-svg" id="fusionJointPlot"></div>' +
          '</div>' +
          '<div class="fusion-side" id="fusionJointTable"></div>' +
          '</div>' +
          '<div class="fusion-joint-foot" id="fusionJointFoot"></div>' +
          '</section>' +
          '</div>' +
          '</div>';
      }

      function readFusionReportPrecision() {
        let report = null;
        try {
          report = getFusion();
        } catch (err) {
          report = null;
        }
        return report && Array.isArray(report.precision) ? report.precision : [];
      }

      /* ------------------------- part 1 render ------------------------ */

      function syncControls() {
        dialog.querySelectorAll('[data-fusion-sensor]').forEach((btn) => {
          const key = btn.getAttribute('data-fusion-sensor');
          const on = key === 'A' ? true : !!state.toggles[key];
          btn.setAttribute('aria-pressed', on ? 'true' : 'false');
          btn.classList.toggle('is-on', on);
          btn.classList.toggle('is-waiting', key === 'W' && !state.toggles.V);
        });
        dialog
          .querySelectorAll('[data-fusion-bg]')
          .forEach((btn) =>
            btn.setAttribute(
              'aria-pressed',
              btn.getAttribute('data-fusion-bg') === state.background ? 'true' : 'false',
            ),
          );
        dialog
          .querySelectorAll('[data-fusion-method]')
          .forEach((btn) =>
            btn.setAttribute(
              'aria-pressed',
              btn.getAttribute('data-fusion-method') === state.method ? 'true' : 'false',
            ),
          );
        const note = get('fusionBgNote');
        if (note) note.textContent = getMeta(BACKGROUNDS, state.background).note;
      }

      function readingsHTML(cell, scale) {
        const cards = [
          {
            cls: 'found',
            label: 'Companions found',
            tag: 'TPR',
            rate: cell.found.rate,
            ci: cell.found.ci,
            n: cell.found.tp,
            total: cell.found.pos,
            what: 'injected companions',
            tip: 'Companions found / companions injected',
            scaleText: '0\u2013100% scale',
            scaleTitle: 'Fixed 0\u2013100% scale, shared by every state',
          },
          {
            cls: 'alarm',
            label: 'False alarms on lone stars',
            tag: 'FPR',
            rate: cell.alarm.rate,
            ci: cell.alarm.ci,
            n: cell.alarm.fp,
            total: cell.alarm.neg,
            what: 'lone stars',
            tip: 'False alarms / simulated lone stars',
            scaleText: '0\u2013' + scale.label + ' zoomed',
            scaleTitle:
              'False-alarm bars use a zoomed 0\u2013' +
              scale.label +
              ' scale, fixed across states so bars stay comparable',
          },
          {
            cls: 'twin',
            label: 'Binaries mistaken for planets',
            tag: 'rate',
            rate: cell.twin.rate,
            ci: cell.twin.ci,
            n: cell.twin.count,
            total: cell.twin.total,
            what: 'injected binaries',
            tip: 'Binaries called planets / injected binaries',
            scaleText: '0\u2013100% scale',
            scaleTitle: 'Fixed 0\u2013100% scale, shared by every state',
          },
        ];
        return cards
          .map((c) => {
            const empty = c.rate == null;
            return (
              '<article class="fusion-read fusion-read--' +
              c.cls +
              '">' +
              '<h4 class="fusion-read-label">' +
              esc(c.label) +
              ' <small aria-hidden="true">' +
              esc(c.tag) +
              '</small></h4>' +
              '<strong class="fusion-read-big">' +
              (empty ? DASH : fmtPct(c.rate)) +
              '</strong>' +
              '<div class="fusion-read-count" title="' +
              esc(c.tip) +
              '"><b>' +
              esc(fmtCount(c.n)) +
              '</b> / ' +
              esc(fmtCount(c.total)) +
              ' <span>' +
              esc(c.what) +
              '</span></div>' +
              '<div class="fusion-track fusion-track--' +
              c.cls +
              (empty ? ' is-empty' : '') +
              '" aria-hidden="true">' +
              barInner('read:' + c.cls, c.cls, c.rate, c.ci, c.cls === 'alarm' ? scale.max : 1) +
              '</div>' +
              '<div class="fusion-read-foot"><span>95% CI ' +
              esc(fmtCi(c.ci)) +
              '</span><span title="' +
              esc(c.scaleTitle) +
              '">' +
              esc(c.scaleText) +
              '</span></div>' +
              '</article>'
            );
          })
          .join('');
      }

      function secondaryHTML(cell) {
        const rateCard = (cls, label, tip, c, tail) => {
          const empty = c.rate == null;
          return (
            '<div class="fusion-mini-card fusion-mini-card--' +
            cls +
            '">' +
            '<div class="fusion-mini-head"><span class="fusion-mini-name" title="' +
            esc(tip) +
            '">' +
            esc(label) +
            '</span><span class="fusion-mini-value">' +
            (empty ? DASH : fmtPct(c.rate)) +
            '</span></div>' +
            '<div class="fusion-track' +
            (empty ? ' is-empty' : '') +
            '" aria-hidden="true">' +
            barInner('sec:' + cls, cls, c.rate, c.ci, 1) +
            '</div>' +
            '<div class="fusion-read-foot"><span>95% CI ' +
            esc(fmtCi(c.ci)) +
            '</span><span>' +
            esc(fmtCount(c.count)) +
            ' / ' +
            esc(fmtCount(c.total)) +
            ' ' +
            esc(tail) +
            '</span></div>' +
            '</div>'
          );
        };
        const auc = cell.typingAuc;
        const aucCard =
          '<div class="fusion-mini-card fusion-mini-card--auc">' +
          '<div class="fusion-mini-head"><span class="fusion-mini-name" title="Area under the ROC curve for calling a detected companion a planet rather than a twin binary">Typing AUC</span><span class="fusion-mini-value">' +
          (auc == null ? DASH : fmtAuc(auc)) +
          '</span></div>' +
          '<div class="fusion-track' +
          (auc == null ? ' is-empty' : '') +
          '" aria-hidden="true">' +
          barInner('sec:auc', 'auc', auc, null, 1) +
          '</div>' +
          '<div class="fusion-read-foot"><span>0.5 = chance</span><span>0\u20131 scale</span></div>' +
          '</div>';
        return (
          rateCard(
            'planet',
            'Planets called planets',
            'Planets called planets / injected planets',
            cell.planet,
            'injected planets',
          ) +
          rateCard(
            'none',
            'Lone stars called planets',
            'Lone stars called planets / simulated lone stars',
            cell.none,
            'lone stars',
          ) +
          aucCard
        );
      }

      function stripHTML(selected, background, method, divisor, scale) {
        return SUBSETS.map((subset) => {
          const cell = normalizeCell(state.results, method, subset, background, divisor);
          const isSel = subset === selected;
          const rows = [
            {
              kind: 'found',
              label: 'Found',
              value: cell.found.rate,
              scale: 1,
              tip: 'Companions found, 0\u2013100% scale',
            },
            {
              kind: 'alarm',
              label: 'False alarms',
              value: cell.alarm.rate,
              scale: scale.max,
              tip: 'False alarms on lone stars, zoomed 0\u2013' + scale.label + ' scale',
            },
            {
              kind: 'twin',
              label: 'Twin calls',
              value: cell.twin.rate,
              scale: 1,
              tip: 'Binaries called planets, 0\u2013100% scale',
            },
          ];
          const aria =
            subset +
            ', ' +
            subsetPhrase(subset) +
            ': ' +
            fmtPct(cell.found.rate) +
            ' of companions found, ' +
            fmtPct(cell.alarm.rate) +
            ' of lone stars flagged, ' +
            fmtPct(cell.twin.rate) +
            ' of binaries called planets, typing AUC ' +
            fmtAuc(cell.typingAuc) +
            '.' +
            (isSel ? ' Selected.' : ' Select this mix.');
          return (
            '<button type="button" class="fusion-cell' +
            (isSel ? ' is-selected' : '') +
            '" data-fusion-subset="' +
            subset +
            '" aria-pressed="' +
            (isSel ? 'true' : 'false') +
            '" aria-label="' +
            esc(aria) +
            '">' +
            '<span class="fusion-cell-head"><b>' +
            subset +
            '</b>' +
            (isSel ? '<span class="fusion-cell-tag">Selected</span>' : '') +
            '</span>' +
            rows
              .map(
                (row) =>
                  '<span class="fusion-mini fusion-mini--' +
                  row.kind +
                  '"><span class="fusion-mini-top"><span title="' +
                  esc(row.tip) +
                  '">' +
                  esc(row.label) +
                  '</span><b>' +
                  esc(fmtPctCompact(row.value)) +
                  '</b></span><span class="fusion-mini-track">' +
                  miniFill('strip:' + subset + ':' + row.kind, row.kind, row.value, row.scale) +
                  '</span></span>',
              )
              .join('') +
            '<span class="fusion-cell-auc"><span>AUC</span><b>' +
            esc(fmtAuc(cell.typingAuc)) +
            '</b></span>' +
            '</button>'
          );
        }).join('');
      }

      function renderLab(focusSubset) {
        const subset = subsetFromToggles(state.toggles);
        const cell = normalizeCell(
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
            cell,
          );
        const readingsEl = get('fusionReadings');
        if (readingsEl) {
          readingsEl.innerHTML = readingsHTML(cell, state.fpr);
          animateBars(readingsEl);
        }
        const secondaryEl = get('fusionSecondary');
        if (secondaryEl) {
          secondaryEl.innerHTML = secondaryHTML(cell);
          animateBars(secondaryEl);
        }
        const sharp = get('fusionPrecision'),
          bins = readFusionReportPrecision();
        if (sharp && bins.length)
          sharp.textContent =
            'With all four sensors, planet versus binary AUC by line-width error per spectrum: ' +
            bins
              .map((b) => fmtAuc(b[state.method]) + ' at ' + b.low + '\u2013' + b.high + ' m/s')
              .join(', ') +
            '.';
        const stripEl = get('fusionStrip');
        if (stripEl) {
          stripEl.innerHTML = stripHTML(
            subset,
            state.background,
            state.method,
            state.divisor,
            state.fpr,
          );
          animateBars(stripEl);
          if (focusSubset) {
            const again = stripEl.querySelector('[data-fusion-subset="' + subset + '"]');
            if (again && typeof again.focus === 'function') again.focus();
          }
        }
      }

      /* ------------------------- part 2 render ------------------------ */

      function exampleName(ex, index) {
        const name = ex && ex.name != null ? String(ex.name).trim() : '';
        return name || 'Simulated example ' + (index + 1);
      }
      function sensorOn(toggles, key) {
        if (key === 'A') return true;
        const t = togglesFromSubset(subsetFromToggles(toggles));
        return !!t[key];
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
        const chips = [
          ['Background', m.background || DASH],
          ['Period', m.period],
          ['Planet mass', m.mass],
          ['Distance', m.distance],
          ['Companion light', m.light],
        ];
        host.innerHTML = chips
          .map(
            (c) =>
              '<span class="fusion-chip"><small>' +
              esc(c[0]) +
              '</small><b>' +
              esc(c[1]) +
              '</b></span>',
          )
          .join('');
      }
      function panelLabel(panel, series, on) {
        const sensor = metaFor(SENSORS, panel.sensor, { name: panel.title });
        let text =
          panel.title +
          ' in ' +
          panel.unit +
          ' against day for a simulated planet and a twin binary.';
        text += on
          ? ' ' + sensor.name + ' sensor on.'
          : ' ' + sensor.name + ' sensor off, panel dimmed.';
        if (!series.planet.length && !series.twin.length) text += ' No data.';
        return text;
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
          const on = sensorOn(state.toggles, panel.sensor);
          const series = exampleSeries(ex, panel.key);
          return (
            '<figure class="fusion-ex-panel fusion-ex-panel--' +
            panel.key +
            (on ? '' : ' is-off') +
            '" data-panel="' +
            panel.key +
            '">' +
            '<figcaption class="fusion-ex-cap"><b>' +
            esc(panel.title) +
            '</b><span>' +
            esc(panel.unit) +
            '</span></figcaption>' +
            '<div class="fusion-ex-plot">' +
            panelSVG(series, panelLabel(panel, series, on)) +
            '</div>' +
            (on ? '' : '<span class="fusion-off-tag" aria-hidden="true">Sensor off</span>') +
            '</figure>'
          );
        }).join('');
      }

      /* ------------------------- part 3 render ------------------------ */

      function jointLegendHTML(info) {
        const parts = [];
        info.instruments.forEach((inst) => {
          parts.push(
            '<span class="fusion-lg"><svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true" focusable="false">' +
              markerSVG(inst.shape, inst.color, 0, 0, 3.4) +
              '</svg>' +
              esc(inst.name) +
              '</span>',
          );
        });
        if (info.jointCurve.length)
          parts.push(
            '<span class="fusion-lg"><i class="fusion-lg-line" aria-hidden="true"></i>Joint fit</span>',
          );
        if (info.astroCurve.length)
          parts.push(
            '<span class="fusion-lg"><i class="fusion-lg-line fusion-lg-line--astro" aria-hidden="true"></i>From astrometry alone</span>',
          );
        return parts.join('');
      }
      function renderJointPlot() {
        const host = get('fusionJointPlot');
        if (!host || !state.joint) return;
        let width = 0;
        if (typeof host.clientWidth === 'number') width = host.clientWidth;
        if (!width && typeof host.getBoundingClientRect === 'function') {
          try {
            width = host.getBoundingClientRect().width || 0;
          } catch (err) {
            width = 0;
          }
        }
        host.innerHTML = jointPlotSVG(state.joint, width || 720);
      }
      function renderJoint() {
        const section = get('fusionJoint');
        if (!section) return;
        if (!state.joint) {
          section.hidden = true;
          return;
        }
        section.hidden = false;
        const joint = state.joint;
        const rows = jointRows(joint);
        const tableHost = get('fusionJointTable');
        if (tableHost) {
          tableHost.innerHTML =
            '<div class="fusion-table-wrap" role="group" aria-labelledby="fusionFitLabel">' +
            '<h4 class="fusion-side-title" id="fusionFitLabel">Joint fit</h4>' +
            '<table class="fusion-table"><caption class="fusion-sr">Joint-fit parameters for HD 81040</caption><tbody>' +
            rows
              .map(
                (r) =>
                  '<tr><th scope="row">' + esc(r.label) + '</th><td>' + esc(r.value) + '</td></tr>',
              )
              .join('') +
            '</tbody></table></div>';
        }
        const legendHost = get('fusionJointLegend');
        if (legendHost) legendHost.innerHTML = jointLegendHTML(jointSummary(joint));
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
        const alone = finite(joint.astrometry && joint.astrometry.K_pred_ms),
          seen = finite(joint.rv_fit && joint.rv_fit.K_ms);
        if (alone != null && seen != null)
          foot.push(
            '<p class="fusion-sentence">Position data alone predicts a velocity amplitude of ' +
              fmtDecimal(alone, 0) +
              ' m/s. The velocities themselves give ' +
              fmtDecimal(seen, 0) +
              ' m/s. The two curves drift in timing because the orbit is projected back about 15 years.</p>',
          );
        if (notes.length)
          foot.push(
            '<details class="fusion-joint-block"><summary>Method, data and caveats</summary><ul class="fusion-notes">' +
              notes.map((n) => '<li>' + esc(n) + '</li>').join('') +
              '</ul></details>',
          );
        if (sources.length)
          foot.push(
            '<div class="fusion-joint-block"><h4>Sources</h4><ul class="fusion-sources">' +
              sources.map((s) => '<li>' + s + '</li>').join('') +
              '</ul></div>',
          );
        foot.push(
          '<p class="fusion-caveat fusion-caveat--real"><b>Real star.</b> These velocities were measured, not simulated.</p>',
        );
        const footHost = get('fusionJointFoot');
        if (footHost) footHost.innerHTML = foot.join('');
        renderJointPlot();
      }

      /* --------------------------- state ------------------------------ */

      function update(focusSubset) {
        syncControls();
        renderLab(focusSubset);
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
          ))
            state.exampleIndex = 0;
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
      function pickSubset(subset) {
        if (SUBSETS.indexOf(subset) < 0) return;
        const next = togglesFromSubset(subset);
        const changed =
          JSON.stringify(next) !==
          JSON.stringify(togglesFromSubset(subsetFromToggles(state.toggles)));
        if (!changed) return;
        state.toggles = next;
        update(true);
      }

      /* ------------------------ open and close ------------------------ */

      function showDialog() {
        if (typeof dialog.showModal === 'function') {
          if (!dialog.open) dialog.showModal();
        } else {
          dialog.setAttribute('open', '');
          dialog.setAttribute('aria-modal', 'true');
        }
        state.open = true;
        button.setAttribute('aria-pressed', 'true');
        button.setAttribute('aria-expanded', 'true');
      }
      function closeDialog() {
        if (typeof dialog.close === 'function') {
          if (dialog.open) dialog.close();
        } else {
          dialog.removeAttribute('open');
          dialog.removeAttribute('aria-modal');
        }
        state.open = false;
        button.setAttribute('aria-pressed', 'false');
        button.setAttribute('aria-expanded', 'false');
        if (typeof button.focus === 'function') button.focus();
      }

      /* --------------------------- events ----------------------------- */

      button.setAttribute('aria-haspopup', 'dialog');
      button.setAttribute('aria-controls', 'fusionView');
      button.setAttribute('aria-pressed', 'false');
      button.setAttribute('aria-expanded', 'false');

      button.addEventListener('click', () => {
        refresh();
        showDialog();
        renderJointPlot();
      });
      dialog.addEventListener('close', () => {
        state.open = false;
        button.setAttribute('aria-pressed', 'false');
        button.setAttribute('aria-expanded', 'false');
      });
      dialog.addEventListener('cancel', (event) => {
        event.preventDefault();
        closeDialog();
      });
      dialog.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && typeof dialog.showModal !== 'function') {
          event.preventDefault();
          closeDialog();
        }
      });
      dialog.addEventListener('click', (event) => {
        const target = event.target;
        const closest = (selector) =>
          target && typeof target.closest === 'function' ? target.closest(selector) : null;
        if (target === dialog) {
          closeDialog();
          return;
        }
        const closer = closest('[data-fusion-close]');
        if (closer && dialog.contains(closer)) {
          closeDialog();
          return;
        }
        const sensor = closest('[data-fusion-sensor]');
        if (sensor && dialog.contains(sensor)) {
          pickSensor(sensor.getAttribute('data-fusion-sensor'));
          return;
        }
        const bg = closest('[data-fusion-bg]');
        if (bg && dialog.contains(bg)) {
          pickBackground(bg.getAttribute('data-fusion-bg'));
          return;
        }
        const method = closest('[data-fusion-method]');
        if (method && dialog.contains(method)) {
          pickMethod(method.getAttribute('data-fusion-method'));
          return;
        }
        const cell = closest('[data-fusion-subset]');
        if (cell && dialog.contains(cell)) pickSubset(cell.getAttribute('data-fusion-subset'));
      });
      if (win && typeof win.addEventListener === 'function') {
        let pending = false;
        const raf =
          typeof root.requestAnimationFrame === 'function'
            ? root.requestAnimationFrame.bind(root)
            : null;
        win.addEventListener('resize', () => {
          if (!state.open || !state.joint) return;
          if (!raf) {
            renderJointPlot();
            return;
          }
          if (pending) return;
          pending = true;
          raf(() => {
            pending = false;
            if (state.open && state.joint) renderJointPlot();
          });
        });
      }

      buildSkeleton();
      const exampleSelect = get('fusionExample');
      if (exampleSelect) {
        exampleSelect.addEventListener('change', () => {
          const index = parseInt(exampleSelect.value, 10);
          if (!Number.isFinite(index) || !state.examples.length) return;
          state.exampleIndex = Math.max(0, Math.min(state.examples.length - 1, index));
          renderExampleMeta();
          renderExamplePanels();
        });
      }
      refresh();

      return {
        refresh: refresh,
        open: () => {
          refresh();
          showDialog();
          renderJointPlot();
        },
        close: closeDialog,
        state: state,
        plotWidthUsed: () => {
          const host = get('fusionJointPlot');
          return host ? host.clientWidth || 0 : 0;
        },
      };
    }

    return {
      SUBSETS: SUBSETS,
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
