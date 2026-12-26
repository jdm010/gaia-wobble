'use strict';

/*
 * Tests for web/fusion.js and web/fusion.css.
 * Run with: node --test test_fusion_ui.cjs
 *
 * All numbers in this file are mock data for tests. None are real results.
 */

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.join(__dirname, '..');
const FUSION_JS = path.join(ROOT, 'web', 'fusion.js');
const STYLE_CSS = path.join(ROOT, 'web', 'style.css');
const DASH = '\u2013';
const ENDASH = '\u2013';
const EMDASH = '\u2014';

/* ------------------------------------------------------------------ *
 * Minimal fake DOM
 * ------------------------------------------------------------------ */

const VOID_TAGS = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'source',
  'track',
  'wbr',
]);

function decodeEntities(text) {
  return String(text).replace(/&(#x[0-9a-f]+|#\d+|amp|lt|gt|quot|apos);/gi, (match, code) => {
    const key = code.toLowerCase();
    if (key === 'amp') return '&';
    if (key === 'lt') return '<';
    if (key === 'gt') return '>';
    if (key === 'quot') return '"';
    if (key === 'apos') return "'";
    if (key.startsWith('#x')) return String.fromCodePoint(parseInt(key.slice(2), 16));
    if (key.startsWith('#')) return String.fromCodePoint(parseInt(key.slice(1), 10));
    return match;
  });
}

class FakeText {
  constructor(text) {
    this.nodeType = 3;
    this.text = String(text);
    this.parentNode = null;
  }
  get textContent() {
    return this.text;
  }
}

function makeEvent(type, bubbles) {
  return {
    type: type,
    bubbles: bubbles !== false,
    defaultPrevented: false,
    target: null,
    currentTarget: null,
    preventDefault() {
      this.defaultPrevented = true;
    },
  };
}

function camelToData(prop) {
  return 'data-' + String(prop).replace(/[A-Z]/g, (ch) => '-' + ch.toLowerCase());
}

class FakeElement {
  constructor(tag, doc) {
    this.nodeType = 1;
    this.tagName = String(tag).toUpperCase();
    this.ownerDocument = doc;
    this.attributes = new Map();
    this.childNodes = [];
    this.parentNode = null;
    this.style = {};
    this._listeners = new Map();
    this.value = '';
    const el = this;
    this.dataset = new Proxy(
      {},
      {
        get(target, prop) {
          if (typeof prop !== 'string') return undefined;
          const raw = el.getAttribute(camelToData(prop));
          return raw == null ? undefined : raw;
        },
        set(target, prop, value) {
          el.setAttribute(camelToData(prop), String(value));
          return true;
        },
      },
    );
    this.classList = {
      add() {
        const set = new Set(el._classList());
        for (const name of arguments) set.add(name);
        el.setAttribute('class', Array.from(set).join(' '));
      },
      remove() {
        const set = new Set(el._classList());
        for (const name of arguments) set.delete(name);
        el.setAttribute('class', Array.from(set).join(' '));
      },
      toggle(name, force) {
        const on = force === undefined ? !this.contains(name) : !!force;
        if (on) this.add(name);
        else this.remove(name);
        return on;
      },
      contains(name) {
        return el._classList().indexOf(name) >= 0;
      },
    };
  }
  _classList() {
    return (this.getAttribute('class') || '').split(/\s+/).filter(Boolean);
  }
  get className() {
    return this.getAttribute('class') || '';
  }
  set className(value) {
    this.setAttribute('class', String(value));
  }
  get id() {
    return this.getAttribute('id') || '';
  }
  set id(value) {
    this.setAttribute('id', String(value));
  }
  get hidden() {
    return this.hasAttribute('hidden');
  }
  set hidden(value) {
    if (value) this.setAttribute('hidden', '');
    else this.removeAttribute('hidden');
  }
  get open() {
    return this.hasAttribute('open');
  }
  set open(value) {
    if (value) this.setAttribute('open', '');
    else this.removeAttribute('open');
  }
  get children() {
    return this.childNodes.filter((node) => node.nodeType === 1);
  }
  get textContent() {
    return this.childNodes.map((node) => node.textContent).join('');
  }
  set textContent(value) {
    for (const node of this.childNodes) node.parentNode = null;
    this.childNodes = [];
    if (value !== '' && value != null) this.appendChild(new FakeText(String(value)));
  }
  set innerHTML(html) {
    for (const node of this.childNodes) node.parentNode = null;
    this.childNodes = [];
    for (const node of parseHTML(html == null ? '' : String(html), this.ownerDocument))
      this.appendChild(node);
  }
  setAttribute(name, value) {
    const key = String(name).toLowerCase();
    const text = value == null ? '' : String(value);
    this.attributes.set(key, text);
    if (key === 'style') {
      for (const part of text.split(';')) {
        const index = part.indexOf(':');
        if (index < 0) continue;
        const prop = part.slice(0, index).trim();
        if (prop) this.style[prop] = part.slice(index + 1).trim();
      }
    }
  }
  getAttribute(name) {
    const key = String(name).toLowerCase();
    return this.attributes.has(key) ? this.attributes.get(key) : null;
  }
  hasAttribute(name) {
    return this.attributes.has(String(name).toLowerCase());
  }
  removeAttribute(name) {
    this.attributes.delete(String(name).toLowerCase());
  }
  appendChild(node) {
    if (node == null) return node;
    if (Array.isArray(node)) {
      node.forEach((child) => this.appendChild(child));
      return node;
    }
    if (typeof node === 'string') node = new FakeText(node);
    node.parentNode = this;
    this.childNodes.push(node);
    return node;
  }
  contains(node) {
    let current = node;
    while (current) {
      if (current === this) return true;
      current = current.parentNode;
    }
    return false;
  }
  matches(selector) {
    return matchesSelector(this, selector);
  }
  closest(selector) {
    let current = this;
    while (current && current.nodeType === 1) {
      if (matchesSelector(current, selector)) return current;
      current = current.parentNode;
    }
    return null;
  }
  _walk(out) {
    for (const child of this.childNodes) {
      if (child.nodeType === 1) {
        out.push(child);
        child._walk(out);
      }
    }
    return out;
  }
  querySelectorAll(selector) {
    return this._walk([]).filter((node) => matchesSelector(node, selector));
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
  addEventListener(type, handler) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(handler);
  }
  removeEventListener(type, handler) {
    const list = this._listeners.get(type);
    if (list)
      this._listeners.set(
        type,
        list.filter((fn) => fn !== handler),
      );
  }
  dispatchEvent(event) {
    if (!event.target) event.target = this;
    let node = this;
    while (node) {
      event.currentTarget = node;
      const list = node._listeners && node._listeners.get(event.type);
      if (list) for (const handler of list.slice()) handler.call(node, event);
      if (event.bubbles === false) break;
      node = node.parentNode;
    }
    return !event.defaultPrevented;
  }
  focus() {
    this.ownerDocument.activeElement = this;
  }
  click() {
    this.dispatchEvent(makeEvent('click'));
  }
  showModal() {
    if (this.open) throw new Error('dialog already open');
    this.open = true;
    this.ownerDocument.modal = this;
  }
  close() {
    if (!this.open) return;
    this.removeAttribute('open');
    this.dispatchEvent(makeEvent('close', false));
  }
}

class FakeDocument {
  constructor() {
    this.readyState = 'complete';
    this.activeElement = null;
    this.modal = null;
    this.documentElement = new FakeElement('html', this);
    this.body = new FakeElement('body', this);
    this.documentElement.appendChild(this.body);
  }
  createElement(tag) {
    return new FakeElement(tag, this);
  }
  getElementById(id) {
    return this.body.querySelector('#' + id);
  }
  querySelector(selector) {
    return this.body.querySelector(selector);
  }
  querySelectorAll(selector) {
    return this.body.querySelectorAll(selector);
  }
  addEventListener() {}
}

const ATTR_TOKEN = /#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\]]*)))?\]/g;

function matchesSimple(el, part) {
  if (!el || el.nodeType !== 1) return false;
  let rest = part;
  const tag = rest.match(/^([a-zA-Z][\w-]*)/);
  if (tag) {
    if (el.tagName !== tag[1].toUpperCase()) return false;
    rest = rest.slice(tag[0].length);
  }
  let consumed = 0;
  ATTR_TOKEN.lastIndex = 0;
  let m;
  while ((m = ATTR_TOKEN.exec(rest))) {
    if (m.index !== consumed) return false;
    consumed = ATTR_TOKEN.lastIndex;
    if (m[1] != null) {
      if (el.getAttribute('id') !== m[1]) return false;
    } else if (m[2] != null) {
      if (!el.classList.contains(m[2])) return false;
    } else {
      const name = m[3].toLowerCase();
      if (!el.hasAttribute(name)) return false;
      const want = m[4] != null ? m[4] : m[5] != null ? m[5] : m[6];
      if (want != null && el.getAttribute(name) !== want) return false;
    }
  }
  return consumed === rest.length;
}

function matchesSelector(el, selector) {
  const parts = String(selector).trim().split(/\s+/);
  if (!matchesSimple(el, parts[parts.length - 1])) return false;
  let node = el.parentNode;
  let index = parts.length - 2;
  while (index >= 0 && node) {
    if (node.nodeType === 1 && matchesSimple(node, parts[index])) index -= 1;
    node = node.parentNode;
  }
  return index < 0;
}

function parseHTML(html, doc) {
  const fragment = new FakeElement('#fragment', doc);
  const stack = [fragment];
  const re =
    /<!--[\s\S]*?-->|<\/([a-zA-Z][\w:-]*)\s*>|<([a-zA-Z][\w:-]*)((?:"[^"]*"|'[^']*'|[^>"'])*)>|([^<]+)/g;
  let m;
  while ((m = re.exec(html))) {
    const top = stack[stack.length - 1];
    if (m[4] != null) {
      if (m[4]) top.appendChild(new FakeText(decodeEntities(m[4])));
    } else if (m[1]) {
      const tag = m[1].toUpperCase();
      for (let i = stack.length - 1; i > 0; i -= 1) {
        if (stack[i].tagName === tag) {
          stack.length = i;
          break;
        }
      }
    } else if (m[2]) {
      const tag = m[2];
      let attrText = m[3] || '';
      let selfClose = false;
      if (/\/\s*$/.test(attrText)) {
        selfClose = true;
        attrText = attrText.replace(/\/\s*$/, '');
      }
      const el = new FakeElement(tag, doc);
      const attrRe = /([^\s=\/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g;
      let a;
      while ((a = attrRe.exec(attrText))) {
        const name = a[1];
        const value = a[2] != null ? a[2] : a[3] != null ? a[3] : a[4] != null ? a[4] : '';
        el.setAttribute(name, decodeEntities(value));
      }
      top.appendChild(el);
      if (!selfClose && !VOID_TAGS.has(tag.toLowerCase())) stack.push(el);
    }
  }
  return fragment.childNodes.slice();
}

/* ------------------------------------------------------------------ *
 * Mock data (tests only)
 * ------------------------------------------------------------------ */

const clamp = (value, lo, hi) => Math.max(lo, Math.min(hi, value));
const clamp01 = (value) => clamp(value, 0, 1);

function ciFor(p, n) {
  const w = 1.96 * Math.sqrt(Math.max(p * (1 - p), 0.01) / n);
  return [Math.max(0, p - w), Math.min(1, p + w)];
}

function explicitCell(s) {
  const call = (list) =>
    list ? { count: list[0], total: list[1], rate: list[2], ci: list[3] } : undefined;
  return {
    detect: {
      tp: s.tp,
      pos: s.pos,
      tpr: s.tpr,
      tpr_ci: s.tpr_ci,
      fp: s.fp,
      neg: s.neg,
      fpr: s.fpr,
      fpr_ci: s.fpr_ci,
      auc: s.auc,
    },
    typing_auc: s.typing,
    planet_called: call(s.planet),
    twin_called: call(s.twin),
    none_called: call(s.none),
  };
}

function autoCell(method, subset, background) {
  const base = {
    A: [0.62, 0.58, 0.58],
    AP: [0.7, 0.41, 0.7],
    AV: [0.76, 0.22, 0.8],
    APV: [0.81, 0.16, 0.85],
    AVW: [0.84, 0.09, 0.9],
    APVW: [0.88, 0.05, 0.93],
  }[subset];
  const shift = { all: 0, quiet: 0.02, activity: -0.035, instrument: -0.01 }[background];
  const baseFpr = { all: 0.02, quiet: 0.011, activity: 0.032, instrument: 0.019 }[background];
  const m = method === 'classical' ? -0.07 : 0;
  const tpr = clamp01(base[0] + m + shift);
  const twin = clamp01(base[1] + m * 1.5 + shift * 0.5);
  const fpr = clamp01(baseFpr + (method === 'classical' ? 0.028 : 0));
  const typing = clamp01(base[2] + m + shift * 0.4);
  const pos = 2048,
    neg = 2048,
    total = 2048;
  const tp = Math.round(tpr * pos),
    fp = Math.round(fpr * neg);
  const twinCount = Math.round(twin * total),
    planetCount = Math.round(typing * tp);
  const planetRate = clamp01(planetCount / tp);
  return explicitCell({
    tp: tp,
    pos: pos,
    tpr: tpr,
    tpr_ci: ciFor(tpr, pos),
    fp: fp,
    neg: neg,
    fpr: fpr,
    fpr_ci: ciFor(fpr, neg),
    auc: clamp01(0.6 + (tpr - 0.5) * 0.6),
    typing: typing,
    planet: [planetCount, tp, planetRate, ciFor(planetRate, tp)],
    twin: [twinCount, total, twin, ciFor(twin, total)],
    none: [neg - fp, neg, clamp01(1 - fpr), ciFor(clamp01(1 - fpr), neg)],
  });
}

function makeResults() {
  const subs = ['A', 'AP', 'AV', 'APV', 'AVW', 'APVW'];
  const bgs = ['all', 'quiet', 'activity', 'instrument'];
  const overrides = {
    'network/A/all': explicitCell({
      tp: 1278,
      pos: 2048,
      tpr: 0.624,
      tpr_ci: [0.603, 0.645],
      fp: 41,
      neg: 2048,
      fpr: 0.02,
      fpr_ci: [0.015, 0.027],
      auc: 0.901,
      typing: 0.612,
      planet: [905, 1278, 0.708, [0.682, 0.733]],
      twin: [1180, 2048, 0.576, [0.555, 0.597]],
      none: [1998, 2048, 0.976, [0.968, 0.982]],
    }),
    'network/AP/all': explicitCell({
      tp: 1434,
      pos: 2048,
      tpr: 0.7,
      tpr_ci: [0.68, 0.719],
      fp: 49,
      neg: 2048,
      fpr: 0.024,
      fpr_ci: [0.018, 0.032],
      auc: 0.84,
      typing: 0.7,
      planet: [1076, 1434, 0.75, [0.725, 0.772]],
      twin: [840, 2048, 0.41, [0.389, 0.431]],
      none: [1996, 2048, 0.975, [0.966, 0.981]],
    }),
    'network/AVW/all': explicitCell({
      tp: 1720,
      pos: 2048,
      tpr: 0.84,
      tpr_ci: [0.824, 0.854],
      fp: 31,
      neg: 2048,
      fpr: 0.015,
      fpr_ci: [0.011, 0.022],
      auc: 0.93,
      typing: 0.9,
      planet: [1565, 1720, 0.91, [0.896, 0.922]],
      twin: [184, 2048, 0.09, [0.078, 0.103]],
      none: [2010, 2048, 0.981, [0.973, 0.987]],
    }),
    'network/AVW/activity': explicitCell({
      tp: 1680,
      pos: 2048,
      tpr: 0.82,
      tpr_ci: [0.803, 0.835],
      fp: 66,
      neg: 2048,
      fpr: 0.032,
      fpr_ci: [0.025, 0.041],
      auc: 0.91,
      typing: 0.89,
      planet: [1529, 1680, 0.91, [0.896, 0.922]],
      twin: [205, 2048, 0.1, [0.087, 0.114]],
      none: [1982, 2048, 0.968, [0.959, 0.976]],
    }),
    'network/APVW/all': explicitCell({
      tp: 1802,
      pos: 2048,
      tpr: 0.88,
      tpr_ci: [0.866, 0.893],
      fp: 39,
      neg: 2048,
      fpr: 0.019,
      fpr_ci: [0.014, 0.026],
      auc: 0.95,
      typing: 0.931,
      planet: [1640, 1802, 0.91, [0.896, 0.922]],
      twin: [102, 2048, 0.05, [0.041, 0.06]],
      none: [2007, 2048, 0.98, [0.973, 0.986]],
    }),
    'classical/AVW/instrument': explicitCell({
      tp: null,
      pos: null,
      tpr: null,
      tpr_ci: null,
      fp: null,
      neg: null,
      fpr: null,
      fpr_ci: null,
      auc: null,
      typing: null,
      planet: [null, null, null, null],
      twin: [null, null, null, null],
      none: [null, null, null, null],
    }),
  };
  const results = {};
  for (const method of ['network', 'classical']) {
    results[method] = {};
    for (const subset of subs) {
      results[method][subset] = {};
      for (const background of bgs) {
        const key = method + '/' + subset + '/' + background;
        results[method][subset][background] = Object.prototype.hasOwnProperty.call(overrides, key)
          ? overrides[key]
          : autoCell(method, subset, background);
      }
    }
  }
  return results;
}

function makeExamples() {
  return [
    {
      name: '900 d orbit at 20 pc',
      background: 'quiet',
      days: [0, 30, 60, 90, 120],
      y: [
        [0, 0.1, -0.05, 0.08, -0.1],
        [0, 0.12, -0.06, 0.09, -0.08],
        [0, 0.12, -0.06, 0.09, -0.08],
      ],
      mag: [0, 2.1, -1.4, 3.2, -2.6],
      rv_days: [0, 45, 90, 135],
      rv: [
        [0, 0.2, -0.1, 0.05],
        [0, 18.2, 1.1, -16.4],
        [0, 36.7, 2.4, -33.1],
      ],
      width: [
        [2.1, 2.2, 2.0, 2.1],
        [2.1, 2.3, 2.0, 2.2],
        [2.1, 5.4, 2.4, 7.9],
      ],
      meta: { period: 900, planet_mass_mjup: 3.14, distance_pc: 20, light_fraction: 0.497 },
    },
    {
      name: '<img src=x onerror=alert(1)> twin "quoted"',
      background: '<b>activity</b>',
      days: [0, 10, 20],
      y: [
        [0, 0.5, -0.5],
        [0, 0.4, -0.4],
        [0, 0.4, -0.4],
      ],
      mag: [
        [0, 0, 0],
        [0, 1.5, -1.5],
        [0, 1.4, -1.6],
      ],
      rv_days: [0, 20, 40],
      rv: [
        [0, 0, 0],
        [0, 10, -10],
        [0, 20, -20],
      ],
      width: [
        [2, 2, 2],
        [2, 2, 2],
        [2, 3, 2],
      ],
      meta: { period: null, planet_mass_mjup: 7.5, distance_pc: null, light_fraction: 49.7 },
    },
  ];
}

function makeJoint() {
  return {
    rv: [
      { t: 0, v: 12.5, e: 1.8, inst: 'Lick' },
      { t: 120, v: -8.2, e: 1.5, inst: 'HIRES' },
      { t: 260, v: 21.4, e: 2.2, inst: 'HIRES' },
      { t: 420, v: -15.8, e: 1.1, inst: 'Lick' },
      { t: 610, v: 6.4, e: 0, inst: 'CORALIE' },
      { t: 700, v: null, e: 0.5, inst: 'HIRES' },
      null,
    ],
    joint: {
      period: 1001.25,
      ecc: 0.305,
      K: 42.65,
      inclination: 67,
      mass_mjup: 7.12,
      mass_lo: 6.2,
      mass_hi: 8.34,
    },
    curve_joint: [
      [0, 10],
      [100, -5],
      [250, -12],
      [400, 2],
      [700, 11],
    ],
    curve_astrometry: [
      [0, 9.5],
      [100, -4.2],
      [250, -11.1],
      [400, 1.4],
      [700, 10.2],
    ],
    notes: [
      'Velocities come from several instruments.',
      '<script>alert(1)</script> is shown as plain text',
    ],
    sources: [
      { name: 'Sozzetti et al. 2006', url: 'https://example.org/hd81040' },
      { name: 'Unsafe link', url: 'javascript:alert(1)' },
    ],
  };
}

/* ------------------------------------------------------------------ *
 * Mount the real script against the fake DOM before rendering tests
 * ------------------------------------------------------------------ */

const doc = new FakeDocument();
const container = doc.createElement('div');
container.id = 'fusionView';
doc.body.appendChild(container);

globalThis.document = doc;
globalThis.fusionReport = { results: makeResults(), examples: makeExamples() };
globalThis.jointReport = makeJoint();

const fusion = require(FUSION_JS);

const q = (selector) => container.querySelector(selector);
const qa = (selector) => container.querySelectorAll(selector);
const text = (id) => {
  const node = q('#' + id);
  return node ? node.textContent : '';
};
const click = (element) => {
  assert.ok(element, 'expected an element to click');
  element.click();
};
const sensorEl = (key) => q('[data-fusion-sensor="' + key + '"]');
const toggleSensorBox = (key) => {
  const el = sensorEl(key);
  assert.ok(el, 'expected checkbox for ' + key);
  if (el.hasAttribute('disabled')) return;
  el.checked = !el.checked;
  el.dispatchEvent(makeEvent('change'));
};
const clickBg = (key) => click(q('[data-fusion-bg="' + key + '"]'));
const clickMethod = (key) => click(q('[data-fusion-method="' + key + '"]'));
const clickSubset = (subset) => click(q('[data-fusion-subset="' + subset + '"]'));
const selectedRows = () =>
  qa('[data-fusion-subset]').filter((row) => row.getAttribute('aria-pressed') === 'true');
const app = doc.getElementById('fusionView').__fusionApp;
const refreshApp = () => app.refresh();
const ensure = (subset, bg, method) => {
  if (app.state.background !== bg) clickBg(bg);
  if (app.state.method !== method) clickMethod(method);
  if (fusion.subsetFromToggles(app.state.toggles) !== subset) clickSubset(subset);
  assert.equal(fusion.subsetFromToggles(app.state.toggles), subset);
  assert.equal(app.state.background, bg);
  assert.equal(app.state.method, method);
};

/* ------------------------------------------------------------------ *
 * Pure helper tests
 * ------------------------------------------------------------------ */

test('subset helpers: toggle combinations, rules and round trips', () => {
  const seen = new Set();
  for (const P of [false, true]) {
    for (const V of [false, true]) {
      for (const W of [false, true]) {
        const subset = fusion.subsetFromToggles({ P, V, W });
        assert.ok(
          fusion.SUBSETS.includes(subset),
          'valid subset for ' + JSON.stringify({ P, V, W }),
        );
        assert.equal(/W/.test(subset) && !/V/.test(subset), false, 'W never appears without V');
        seen.add(subset);
      }
    }
  }
  assert.deepEqual(Array.from(seen).sort(), fusion.SUBSETS.slice().sort());
  assert.deepEqual(fusion.SUBSETS, ['A', 'AP', 'AV', 'APV', 'AVW', 'APVW']);
  assert.equal(fusion.subsetFromToggles({}), 'A');
  assert.equal(fusion.subsetFromToggles({ A: false, P: true }), 'AP', 'star position is always on');
  assert.equal(fusion.subsetFromToggles({ V: false, W: true }), 'A', 'W needs V');

  let t = fusion.togglesFromSubset('A');
  t = fusion.toggleSensor(t, 'W');
  assert.deepEqual(t, { A: true, P: false, V: true, W: true });
  assert.equal(fusion.subsetFromToggles(t), 'AVW');
  t = fusion.toggleSensor(t, 'V');
  assert.deepEqual(t, { A: true, P: false, V: false, W: false });
  assert.equal(fusion.subsetFromToggles(t), 'A', 'turning velocity off also turns line shape off');

  let u = fusion.togglesFromSubset('APV');
  u = fusion.toggleSensor(u, 'W');
  assert.equal(fusion.subsetFromToggles(u), 'APVW');
  u = fusion.toggleSensor(u, 'V');
  assert.equal(fusion.subsetFromToggles(u), 'AP');

  const before = fusion.togglesFromSubset('AVW');
  const snapshot = Object.assign({}, before);
  assert.deepEqual(
    fusion.toggleSensor(before, 'A'),
    snapshot,
    'star position cannot be switched off',
  );
  assert.deepEqual(before, snapshot, 'toggleSensor does not mutate its input');
  assert.equal(fusion.subsetFromToggles(fusion.toggleSensor(before, 'V')), 'A');

  const p = fusion.togglesFromSubset('AP');
  fusion.toggleSensor(p, 'V');
  assert.deepEqual(p, { A: true, P: true, V: false, W: false });

  for (const subset of fusion.SUBSETS)
    assert.equal(fusion.subsetFromToggles(fusion.togglesFromSubset(subset)), subset);
  assert.equal(fusion.validSubset('AW'), 'AVW');
  assert.equal(fusion.validSubset('APVW'), 'APVW');
});

test('subset phrases', () => {
  assert.equal(fusion.subsetPhrase('A'), 'position alone');
  assert.equal(fusion.subsetPhrase('AP'), 'position and brightness');
  assert.equal(fusion.subsetPhrase('AV'), 'position and velocity');
  assert.equal(fusion.subsetPhrase('APV'), 'position, brightness and velocity');
  assert.equal(fusion.subsetPhrase('AVW'), 'position, velocity and line width');
  assert.equal(fusion.subsetPhrase('APVW'), 'position, brightness, velocity and line width');
  for (const subset of fusion.SUBSETS)
    assert.equal(fusion.subsetPhrase(subset).includes(EMDASH), false);
});

test('formatting and scale helpers', () => {
  assert.equal(fusion.coord(0.624, 1), '62.4%');
  assert.equal(fusion.coord(0.033, 0.04), '82.5%');
  assert.equal(fusion.coord(-1, 1), '0%');
  assert.equal(fusion.coord(2, 1), '100%');
  assert.equal(fusion.coord(null, 1), '0%');
  assert.equal(fusion.coord(0.5, 0), '50%');
  assert.equal(fusion.coord(0.5), '50%');

  assert.equal(fusion.fmtCount(1234), '1,234');
  assert.equal(fusion.fmtCount(12.6), '13');
  assert.equal(fusion.fmtCount(0), '0');
  assert.equal(fusion.fmtCount(null), DASH);
  assert.equal(fusion.fmtCount(undefined), DASH);
  assert.equal(fusion.fmtCount(NaN), DASH);

  assert.equal(fusion.fmtPct(0.624), '62.4%');
  assert.equal(fusion.fmtPct(1), '100.0%');
  assert.equal(fusion.fmtPct(null), DASH);
  assert.equal(fusion.fmtPctCompact(0.024), '2.4%');
  assert.equal(fusion.fmtPctCompact(0.62), '62%');
  assert.equal(fusion.fmtPctCompact(0), '0%');
  assert.equal(fusion.fmtPctCompact(1), '100%');
  assert.equal(fusion.fmtPctCompact(null), DASH);

  assert.equal(fusion.fmtAuc(0.8342), '0.834');
  assert.equal(fusion.fmtAuc(null), DASH);
  assert.equal(fusion.fmtCi([0.581, 0.665]), '58.1' + ENDASH + '66.5%');
  assert.equal(fusion.fmtCi([0.7, 0.3]), '30.0' + ENDASH + '70.0%');
  assert.equal(fusion.fmtCi(null), DASH);
  assert.equal(fusion.fmtCi([null, 0.5]), DASH);

  assert.equal(fusion.fmtScale(0.04), '4%');
  assert.equal(fusion.fmtScale(0.025), '2.5%');
  assert.equal(fusion.fmtDecimal(3.1, 2), '3.1');
  assert.equal(fusion.fmtDecimal(-0.0001, 2), '0');
  assert.equal(fusion.fmtDecimal(null, 2), DASH);
  assert.equal(fusion.fmtGrouped(1001.25, 3), '1,001.25');
  assert.equal(fusion.fmtGrouped(900, 2), '900');
  assert.equal(fusion.fmtMass(7.12, 6.2, 8.34), '7.1 Jupiter masses (6.2' + ENDASH + '8.3)');
  assert.equal(fusion.fmtMass(null, 6.2, 8.3), '6.2' + ENDASH + '8.3 Jupiter masses');
  assert.equal(fusion.fmtMass(null, null, null), DASH);

  assert.equal(
    fusion.esc('<img src=x onerror="a&b">'),
    '&lt;img src=x onerror=&quot;a&amp;b&quot;&gt;',
  );
  assert.equal(fusion.esc(null), 'null');
  assert.equal(fusion.esc(undefined), 'undefined');
});

test('safe URLs and note helpers reject unsafe markup', () => {
  assert.equal(fusion.safeUrl('https://example.org/a?b=1'), 'https://example.org/a?b=1');
  assert.equal(fusion.safeUrl(' http://example.org '), 'http://example.org');
  assert.equal(fusion.safeUrl('javascript:alert(1)'), null);
  assert.equal(fusion.safeUrl('data:text/html,<script>'), null);
  assert.equal(fusion.safeUrl('https://example.org/a b'), null);
  assert.equal(fusion.safeUrl(null), null);
  assert.equal(fusion.safeUrl(42), null);
  const link = fusion.sourceItem({ name: 'Paper', url: 'https://example.org/p' });
  assert.ok(link.includes('href="https://example.org/p"'));
  assert.ok(link.includes('rel="noopener noreferrer"'));
  const blocked = fusion.sourceItem({ name: '<b>Bad</b>', url: 'javascript:alert(1)' });
  assert.equal(blocked, '<span>&lt;b&gt;Bad&lt;/b&gt;</span>');
  assert.equal(fusion.sourceItem('https://example.org/x').includes('<a href='), true);
  assert.equal(fusion.sourceItem({ name: '', url: '' }), null);
  assert.equal(fusion.noteText('  note  '), 'note');
  assert.equal(fusion.noteText({ text: 'object note' }), 'object note');
  assert.equal(fusion.noteText(null), '');
});

test('false-alarm zoom scale is pooled across every state', () => {
  const results = makeResults();
  assert.equal(fusion.rateDivisor(results), 1);
  assert.deepEqual(fusion.fprScaleFor(results), { max: 0.08, label: '8%' });
  assert.deepEqual(fusion.fprScaleFor(null), { max: 0.02, label: '2%' });
  const small = { network: { A: { all: { detect: { fpr: 0.012, fpr_ci: [0.008, 0.0125] } } } } };
  assert.deepEqual(fusion.fprScaleFor(small), { max: 0.02, label: '2%' });
  const mid = { network: { A: { all: { detect: { fpr: 0.03, fpr_ci: [0.02, 0.04] } } } } };
  assert.deepEqual(fusion.fprScaleFor(mid), { max: 0.05, label: '5%' });
  const huge = { network: { A: { all: { detect: { fpr: 0.95, fpr_ci: [0.9, 0.99] } } } } };
  assert.deepEqual(fusion.fprScaleFor(huge), { max: 1, label: '100%' });
});

test('normalization tolerates nulls, missing keys and percent scales', () => {
  const results = makeResults();
  const cell = fusion.normalizeCell(results, 'network', 'A', 'all');
  assert.equal(cell.present, true);
  assert.equal(cell.found.tp, 1278);
  assert.equal(cell.found.pos, 2048);
  assert.equal(cell.found.rate, 0.624);
  assert.deepEqual(cell.found.ci, [0.603, 0.645]);
  assert.equal(cell.alarm.fp, 41);
  assert.equal(cell.alarm.neg, 2048);
  assert.equal(cell.alarm.rate, 0.02);
  assert.deepEqual(cell.alarm.ci, [0.015, 0.027]);
  assert.equal(cell.twin.count, 1180);
  assert.equal(cell.twin.total, 2048);
  assert.equal(cell.twin.rate, 0.576);
  assert.equal(cell.planet.rate, 0.708);
  assert.equal(cell.none.rate, 0.976);
  assert.equal(cell.typingAuc, 0.612);
  assert.equal(cell.detectAuc, 0.901);

  const missing = fusion.normalizeCell(results, 'classical', 'AVW', 'instrument');
  assert.equal(missing.present, true);
  assert.equal(missing.found.rate, null);
  assert.equal(missing.found.tp, null);
  assert.equal(missing.alarm.ci, null);
  assert.equal(missing.twin.rate, null);
  assert.equal(missing.planet.count, null);
  assert.equal(missing.none.ci, null);
  assert.equal(missing.typingAuc, null);

  const absent = fusion.normalizeCell(results, 'network', 'APVW', 'nope');
  assert.equal(absent.present, false);
  assert.equal(absent.found.rate, null);
  assert.equal(fusion.rawCell(null, 'network', 'A', 'all'), null);

  const derived = fusion.normalizeRawCell({ detect: { tp: 30, pos: 50, fp: 5, neg: 100 } }, 1);
  assert.equal(derived.found.rate, 0.6);
  assert.equal(derived.alarm.rate, 0.05);

  const percentRaw = {
    detect: {
      tp: 30,
      pos: 50,
      tpr: 60,
      tpr_ci: [55, 65],
      fp: 5,
      neg: 100,
      fpr: 5,
      fpr_ci: [2, 8],
      auc: 0.8,
    },
    typing_auc: 0.7,
    twin_called: { count: 20, total: 100, rate: 20, ci: [12, 28] },
    planet_called: { count: 15, total: 30, rate: 50, ci: [32, 68] },
  };
  assert.equal(fusion.rateDivisor({ network: { A: { all: percentRaw } } }), 100);
  const percent = fusion.normalizeRawCell(percentRaw, 100);
  assert.equal(percent.found.rate, 0.6);
  assert.deepEqual(percent.found.ci, [0.55, 0.65]);
  assert.equal(percent.alarm.rate, 0.05);
  assert.deepEqual(percent.alarm.ci, [0.02, 0.08]);
  assert.equal(percent.twin.rate, 0.2);
  assert.equal(percent.planet.rate, 0.5);
  assert.equal(percent.typingAuc, 0.7);
  assert.equal(percent.detectAuc, 0.8);

  const swapped = fusion.normalizeRawCell(
    { detect: { tpr: 0.5, tpr_ci: [0.7, 0.3] }, twin_called: { count: 4, total: 10 } },
    1,
  );
  assert.deepEqual(swapped.found.ci, [0.3, 0.7]);
  assert.equal(swapped.twin.rate, 0.4);
  const fromRate = fusion.normalizeRawCell(
    { twin_called: { total: 100, rate: 0.25, ci: [0.18, 0.33] } },
    1,
  );
  assert.equal(fromRate.twin.count, 25);
  const fromCount = fusion.normalizeRawCell({ twin_called: { count: 25, total: 100 } }, 1);
  assert.equal(fromCount.twin.rate, 0.25);
});

test('sentence is plain, always mentions simulations and changes with state', () => {
  const results = makeResults();
  const cell = fusion.normalizeCell(results, 'network', 'A', 'all');
  const state = { subset: 'A', background: 'all', method: 'network' };
  const expected =
    'Simulated test, the transformer with position alone on all backgrounds: finds 62.4% of companions, flags 2.0% of single stars and planet vs binary AUC 0.612.';
  assert.equal(fusion.sentence(state, cell), expected);
  assert.equal(
    fusion.sentence(state, fusion.rawCell(results, 'network', 'A', 'all')),
    expected,
    'raw cells are accepted too',
  );

  const s2 = fusion.sentence(
    { subset: 'APVW', background: 'activity', method: 'classical' },
    fusion.normalizeCell(results, 'classical', 'APVW', 'activity'),
  );
  assert.ok(
    s2.startsWith(
      'Simulated test, logistic regression with position, brightness, velocity and line width on activity backgrounds: ',
    ),
  );
  assert.notEqual(s2, expected);

  const variants = new Set();
  for (const subset of fusion.SUBSETS) {
    for (const background of ['all', 'quiet', 'activity', 'instrument']) {
      for (const method of ['network', 'classical']) {
        const line = fusion.sentence(
          { subset, background, method },
          fusion.normalizeCell(results, method, subset, background),
        );
        assert.ok(line.startsWith('Simulated test,'), line);
        assert.equal(line.includes(EMDASH), false, line);
        assert.equal(line.endsWith('.'), true, line);
        variants.add(line);
      }
    }
  }
  assert.ok(variants.size >= 45, 'sentences vary with the state, got ' + variants.size);

  const missing = fusion.normalizeCell(results, 'classical', 'AVW', 'instrument');
  assert.equal(
    fusion.sentence({ subset: 'AVW', background: 'instrument', method: 'classical' }, missing),
    'Simulated test, logistic regression with position, velocity and line width on instrument backgrounds: no result for this mix.',
  );

  const partial = fusion.sentence(
    { subset: 'A', background: 'all', method: 'network' },
    { found: { rate: 0.5 }, alarm: { rate: null }, twin: { rate: null }, typingAuc: null },
  );
  assert.equal(
    partial,
    'Simulated test, the transformer with position alone on all backgrounds: finds 50.0% of companions.',
  );
  assert.equal(
    fusion
      .sentence({ subset: 'AP', background: 'quiet', method: 'network' }, null)
      .includes('no result'),
    true,
  );
});

test('example series pair the planet and twin correctly', () => {
  const examples = makeExamples();
  const ex1 = examples[0];
  const residual = fusion.exampleSeries(ex1, 'residual');
  assert.equal(residual.unit, 'mas');
  assert.equal(residual.sensor, 'A');
  assert.deepEqual(residual.planet, [
    [0, 0],
    [30, 0.12],
    [60, -0.06],
    [90, 0.09],
    [120, -0.08],
  ]);
  assert.deepEqual(
    residual.twin,
    residual.planet,
    'the twin follows the same path in star position',
  );

  const bright = fusion.exampleSeries(ex1, 'brightness');
  assert.deepEqual(bright.planet, [], 'a flat brightness array is the twin signal only');
  assert.deepEqual(bright.twin, [
    [0, 0],
    [30, 2.1],
    [60, -1.4],
    [90, 3.2],
    [120, -2.6],
  ]);
  assert.equal(bright.unit, 'mmag');

  const velocity = fusion.exampleSeries(ex1, 'velocity');
  assert.equal(velocity.planet.length, 4);
  assert.equal(velocity.twin.length, 4);
  assert.equal(velocity.planet[1][0], 45);
  assert.equal(velocity.twin[3][1], -33.1);
  assert.equal(velocity.unit, 'm/s');

  const width = fusion.exampleSeries(ex1, 'width');
  assert.equal(width.unit, 'km/s');
  assert.equal(width.planet[1][1], 2.3);
  assert.equal(width.twin[3][1], 7.9);

  const ex2 = examples[1];
  const nestedBright = fusion.exampleSeries(ex2, 'brightness');
  assert.equal(nestedBright.planet.length, 3);
  assert.equal(nestedBright.twin.length, 3);
  assert.equal(nestedBright.planet[1][1], 1.5);
  assert.equal(nestedBright.twin[2][1], -1.6);

  const empty = fusion.exampleSeries({}, 'velocity');
  assert.deepEqual(empty.planet, []);
  assert.deepEqual(empty.twin, []);

  const fallbackDays = fusion.exampleSeries(
    {
      days: [0, 1, 2],
      rv_days: [0, 1],
      rv: [
        [0, 0, 0],
        [1, 2, 3],
        [4, 5, 6],
      ],
    },
    'velocity',
  );
  assert.equal(fallbackDays.twin.length, 3);
  assert.equal(fallbackDays.twin[2][0], 2);

  const withNulls = fusion.exampleSeries(
    {
      days: [0, 1, 2, 3],
      y: [
        [0, 1, 2, 3],
        [0, null, 'x', 3],
        [0, 1, 2, null],
      ],
    },
    'residual',
  );
  assert.deepEqual(withNulls.planet, [
    [0, 0],
    [3, 3],
  ]);
  assert.deepEqual(withNulls.twin, [
    [0, 0],
    [1, 1],
    [2, 2],
  ]);

  const widthList = fusion.exampleSeries({ rv_days: [0, 1], width: [5, 6] }, 'width');
  assert.deepEqual(widthList.planet, []);
  assert.deepEqual(widthList.twin, [
    [0, 5],
    [1, 6],
  ]);
});

test('example metadata formatting', () => {
  const examples = makeExamples();
  assert.deepEqual(fusion.exampleMeta(examples[0]), {
    name: '900 d orbit at 20 pc',
    background: 'quiet',
    period: '900 d',
    mass: '3.14 Jupiter masses',
    distance: '20 pc',
    light: '49.7%',
  });
  const second = fusion.exampleMeta(examples[1]);
  assert.equal(second.period, DASH);
  assert.equal(second.distance, DASH);
  assert.equal(second.mass, '7.5 Jupiter masses');
  assert.equal(second.light, '49.7%');
  const bare = fusion.exampleMeta(null);
  assert.equal(bare.name, 'Simulated example');
  assert.equal(bare.background, null);
  assert.equal(bare.period, DASH);
  assert.equal(bare.light, DASH);
});

test('nice ticks cover the domain with readable labels', () => {
  const ticks = fusion.niceTicks(0, 100, 5);
  assert.deepEqual(
    ticks.map((t) => t.text),
    ['0', '20', '40', '60', '80', '100'],
  );
  assert.deepEqual(
    fusion.niceTicks(-0.3, 0.3, 4).map((t) => t.text),
    ['-0.2', '0', '0.2'],
  );
  assert.deepEqual(
    fusion.niceTicks(0, 2500, 5).map((t) => t.text),
    ['0', '500', '1,000', '1,500', '2,000', '2,500'],
  );
  assert.equal(fusion.niceTicks(5, 5, 4).length, 1);
  assert.deepEqual(fusion.niceTicks(null, 5, 4), []);
  assert.deepEqual(fusion.niceTicks(3, 1, 4), []);
  assert.deepEqual(fusion.extent([3, null, '7', 'x', -2]), [-2, 7]);
  assert.deepEqual(fusion.extent([]), [null, null]);
  assert.deepEqual(
    fusion.padRange(4, 4, 0.1, 1),
    [2, 6],
    'flat non-zero data gets a half-value pad',
  );
  assert.deepEqual(
    fusion.padRange(0, 0, 0.1, 1),
    [-1, 1],
    'flat zero data falls back to the minimum span',
  );
  assert.deepEqual(fusion.padRange(0, 10, 0.1, 1), [-1, 11]);
});

test('joint report helpers tolerate missing fields', () => {
  const joint = makeJoint();
  const rows = fusion.jointRows(joint);
  assert.deepEqual(
    rows.map((r) => r.value),
    ['1,001 d', '0.305', '43 m/s', '67\u00b0', '7.1 Jupiter masses (6.2' + ENDASH + '8.3)'],
  );
  assert.deepEqual(
    fusion.jointRows({}).map((r) => r.value),
    [DASH, DASH, DASH, DASH, DASH],
  );
  assert.deepEqual(fusion.jointRows(null).map((r) => r.label).length, 5);

  const info = fusion.jointSummary(joint);
  assert.equal(info.points.length, 5, 'rows without v are skipped');
  assert.deepEqual(
    info.instruments.map((i) => i.name),
    ['Lick', 'HIRES', 'CORALIE'],
  );
  assert.equal(info.jointCurve.length, 5);
  assert.equal(info.astroCurve.length, 5);
  assert.deepEqual(fusion.jointSummary(null), {
    points: [],
    instruments: [],
    jointCurve: [],
    astroCurve: [],
  });
  const odd = fusion.jointSummary({
    rv: [
      { t: '1', v: '2.5', inst: '' },
      { t: 3, v: 4 },
    ],
    curve_joint: [
      { t: 2, v: 1 },
      { t: 0, v: 0 },
    ],
    curve_astrometry: [
      [1, 2],
      [null, 3],
    ],
  });
  assert.equal(odd.points.length, 2);
  assert.equal(odd.instruments[0].name, 'Instrument');
  assert.equal(odd.instruments.length, 1);
  assert.deepEqual(odd.jointCurve, [
    [0, 0],
    [2, 1],
  ]);
  assert.deepEqual(odd.astroCurve, [[1, 2]]);

  assert.ok(fusion.jointPlotSVG({}, 720).includes('No velocity data available'));
  assert.ok(fusion.jointPlotSVG(joint, 360).includes('viewBox="0 0 360 250"'));
  assert.ok(fusion.jointPlotSVG(joint, 720).includes('viewBox="0 0 720 300"'));
  assert.ok(fusion.jointPlotSVG(joint, 0).includes('viewBox="0 0 640 300"'));
  assert.ok(fusion.jointPlotSVG(joint, 720).includes('class="fusion-curve fusion-curve--joint"'));
  assert.ok(fusion.jointPlotSVG(joint, 720).includes('class="fusion-curve fusion-curve--astro"'));
  assert.equal(
    (fusion.jointPlotSVG(joint, 720).match(/opacity="0\.85"/g) || []).length,
    12,
    'four error bars, three strokes each',
  );

  const panel = fusion.panelSVG(
    fusion.exampleSeries(makeExamples()[0], 'residual'),
    'Test label "quoted" <x>',
  );
  assert.ok(panel.includes('aria-label="Test label &quot;quoted&quot; &lt;x&gt;"'));
  assert.equal((panel.match(/fusion-dot--planet/g) || []).length, 5);
  assert.equal((panel.match(/fusion-dot--twin/g) || []).length, 5);
  assert.ok(fusion.panelSVG({ planet: [], twin: [], unit: 'mas' }, 'Empty').includes('No data'));
});

test('no em dashes in the shipped web files or tests', () => {
  const webFiles = [
    'index.html',
    'style.css',
    'app.js',
    'fusion.js',
    'mimic.js',
    'transfer.js',
    'report.js',
    'schedule.js',
    'twins.js',
    'scene.js',
  ].map((name) => path.join(ROOT, 'web', name));
  for (const file of webFiles.concat([__filename])) {
    const source = fs.readFileSync(file, 'utf8');
    assert.equal(
      source.includes(EMDASH),
      false,
      path.basename(file) + ' must not contain an em dash',
    );
  }
});

/* ------------------------------------------------------------------ *
 * Rendering tests against the fake DOM
 * ------------------------------------------------------------------ */

test('inline view boots with all four measurements visible by default', () => {
  assert.ok(app, 'the script boots itself when a document exists');
  assert.equal(fusion.subsetFromToggles(app.state.toggles), 'APVW');
  assert.equal(sensorEl('A').checked, true);
  assert.equal(sensorEl('A').hasAttribute('disabled'), true);
  for (const key of ['P', 'V', 'W']) assert.equal(sensorEl(key).checked, true);

  assert.equal(q('#fusionSentence').getAttribute('aria-live'), 'polite');
  assert.equal(
    text('fusionSentence'),
    'Simulated test, the transformer with position, brightness, velocity and line width on all backgrounds: finds 88.0% of companions, flags 1.9% of single stars and planet vs binary AUC 0.931.',
  );
  assert.ok(text('fusionBgNote').includes('pooled'));

  const rows = qa('[data-fusion-subset]');
  assert.deepEqual(
    rows.map((r) => r.getAttribute('data-fusion-subset')),
    ['A', 'AP', 'AV', 'APV', 'AVW', 'APVW'],
  );
  assert.equal(selectedRows().length, 1);
  assert.equal(selectedRows()[0].getAttribute('data-fusion-subset'), 'APVW');
  assert.ok(rows[5].textContent.includes('All four'));
  assert.ok(rows[0].textContent.includes('Position'));
  assert.ok(rows[4].textContent.includes('Position, velocity, line width'));

  const tableRows = qa('#fusionRows tr');
  assert.equal(tableRows.length, 6);
  assert.ok(tableRows[0].textContent.includes('2.0%'));
  assert.ok(tableRows[0].textContent.includes('41 / 2,048'));
  assert.ok(tableRows[0].textContent.includes('57.6%'));
  assert.ok(tableRows[0].textContent.includes('1,180 / 2,048'));
  assert.ok(tableRows[0].textContent.includes('0.612'));
  assert.ok(tableRows[5].textContent.includes('88.0%'));
  assert.ok(tableRows[5].textContent.includes('0.931'));

  const panels = qa('.ex-panel');
  assert.equal(panels.length, 4);
  assert.deepEqual(
    panels.map((panel) => panel.classList.contains('is-off')),
    [false, false, false, false],
    'all four example panels including line width are visible by default',
  );
});

test('sensor checkboxes obey dependency rules and dim matching panels', () => {
  ensure('A', 'all', 'network');
  toggleSensorBox('P');
  assert.equal(fusion.subsetFromToggles(app.state.toggles), 'AP');
  assert.equal(selectedRows()[0].getAttribute('data-fusion-subset'), 'AP');
  assert.ok(text('fusionSentence').includes('position and brightness'));
  assert.ok(text('fusionSentence').includes('finds 70.0%'));

  toggleSensorBox('W');
  assert.equal(sensorEl('V').checked, true, 'line width turns velocity on');
  assert.equal(sensorEl('W').checked, true);
  assert.equal(fusion.subsetFromToggles(app.state.toggles), 'APVW');

  toggleSensorBox('V');
  assert.equal(sensorEl('V').checked, false);
  assert.equal(sensorEl('W').checked, false, 'turning velocity off turns line width off');
  assert.equal(fusion.subsetFromToggles(app.state.toggles), 'AP');

  ensure('A', 'all', 'network');
  toggleSensorBox('A');
  assert.equal(fusion.subsetFromToggles(app.state.toggles), 'A', 'position stays locked on');
});

test('table rows select a subset, support keyboard arrows and keep focus', () => {
  ensure('A', 'all', 'network');
  const rowBtn = q('[data-fusion-subset="AVW"]');
  rowBtn.focus();
  click(rowBtn);
  assert.deepEqual(app.state.toggles, { A: true, P: false, V: true, W: true });
  assert.equal(doc.activeElement, q('[data-fusion-subset="AVW"]'));
  assert.equal(q('[data-fusion-subset="AVW"]').getAttribute('aria-pressed'), 'true');
  assert.equal(selectedRows().length, 1);

  const down = makeEvent('keydown');
  down.key = 'ArrowDown';
  q('[data-fusion-subset="AVW"]').dispatchEvent(down);
  assert.equal(down.defaultPrevented, true);
  assert.equal(fusion.subsetFromToggles(app.state.toggles), 'APVW');
  assert.equal(doc.activeElement, q('[data-fusion-subset="APVW"]'));

  const home = makeEvent('keydown');
  home.key = 'Home';
  q('[data-fusion-subset="APVW"]').dispatchEvent(home);
  assert.equal(fusion.subsetFromToggles(app.state.toggles), 'A');

  const end = makeEvent('keydown');
  end.key = 'End';
  q('[data-fusion-subset="A"]').dispatchEvent(end);
  assert.equal(fusion.subsetFromToggles(app.state.toggles), 'APVW');

  const up = makeEvent('keydown');
  up.key = 'ArrowUp';
  q('[data-fusion-subset="APVW"]').dispatchEvent(up);
  assert.equal(fusion.subsetFromToggles(app.state.toggles), 'AVW');
});

test('background and classifier controls update table and show dashes for nulls', () => {
  ensure('AVW', 'activity', 'network');
  assert.equal(q('[data-fusion-bg="activity"]').getAttribute('aria-pressed'), 'true');
  assert.ok(text('fusionBgNote').includes('Starspots'));
  assert.ok(text('fusionSentence').includes('82.0%'));

  clickMethod('classical');
  clickBg('instrument');
  assert.equal(q('[data-fusion-method="classical"]').getAttribute('aria-pressed'), 'true');
  assert.equal(q('[data-fusion-bg="instrument"]').getAttribute('aria-pressed'), 'true');
  assert.ok(text('fusionBgNote').includes('Scan-angle'));
  assert.equal(
    text('fusionSentence'),
    'Simulated test, logistic regression with position, velocity and line width on instrument backgrounds: no result for this mix.',
  );

  const avwRow = qa('#fusionRows tr')[4];
  assert.ok(avwRow.textContent.includes(DASH));
  assert.equal(avwRow.textContent.includes('NaN'), false);
  assert.equal(avwRow.textContent.includes('undefined'), false);
  assert.equal(avwRow.querySelectorAll('.fusion-dot--planet').length, 0);

  ensure('APVW', 'all', 'network');
});

test('example viewer renders four panels, dims switched-off ones and escapes markup', () => {
  ensure('A', 'all', 'network');
  const select = q('#fusionExample');
  assert.ok(select);
  const options = select.querySelectorAll('option');
  assert.equal(options.length, 2);
  assert.equal(options[0].textContent, '900 d orbit at 20 pc');
  assert.equal(options[1].textContent, '<img src=x onerror=alert(1)> twin "quoted"');
  assert.equal(qa('img').length, 0);

  const meta = text('fusionExMeta');
  for (const expected of ['quiet', '900 d', '3.14 Jupiter masses', '20 pc', '49.7%'])
    assert.ok(meta.includes(expected), 'meta missing ' + expected);

  let panels = qa('.ex-panel');
  assert.deepEqual(
    panels.map((p) => p.getAttribute('data-panel')),
    ['residual', 'brightness', 'velocity', 'width'],
  );
  assert.deepEqual(
    panels.map((p) => p.classList.contains('is-off')),
    [false, true, true, true],
  );
  assert.equal(panels.filter((p) => p.querySelector('.ex-off-note')).length, 3);
  assert.equal(panels[0].querySelectorAll('.fusion-dot--planet').length, 5);
  assert.equal(panels[0].querySelectorAll('.fusion-dot--twin').length, 5);
  assert.equal(panels[1].querySelectorAll('.fusion-dot--planet').length, 0);
  assert.equal(panels[1].querySelectorAll('.fusion-dot--twin').length, 5);

  toggleSensorBox('W');
  panels = qa('.ex-panel');
  assert.deepEqual(
    panels.map((p) => p.classList.contains('is-off')),
    [false, true, false, false],
  );

  select.value = '1';
  select.dispatchEvent(makeEvent('change'));
  assert.ok(text('fusionExMeta').includes('7.5 Jupiter masses'));
  assert.ok(
    q('#fusionExMeta')
      .querySelectorAll('dd')
      .some((node) => node.textContent === '<b>activity</b>'),
  );
  assert.equal(qa('img').length, 0);

  select.value = '0';
  select.dispatchEvent(makeEvent('change'));
  ensure('APVW', 'all', 'network');
});

test('HD 81040 section renders velocities, comparison table, escaped notes and safe links', () => {
  refreshApp();
  const section = q('#hd81040');
  assert.equal(section.hidden, false);
  const legend = text('fusionJointLegend');
  for (const expected of ['Lick', 'HIRES', 'CORALIE', 'Joint fit', 'Position only'])
    assert.ok(legend.includes(expected), 'legend missing ' + expected);

  const svg = q('#fusionJointPlot').querySelector('svg');
  assert.ok(svg);
  assert.equal(svg.querySelectorAll('.fusion-curve--joint').length, 1);
  assert.equal(svg.querySelectorAll('.fusion-curve--astro').length, 1);
  assert.equal(svg.querySelectorAll('line[opacity="0.85"]').length, 12);
  assert.equal(svg.querySelectorAll('rect').length, 2, 'two square HIRES markers');
  assert.equal(svg.querySelectorAll('circle').length, 2, 'two round Lick markers');
  assert.equal(svg.querySelectorAll('path').length, 3, 'two curves plus one diamond marker');

  const table = text('fusionJointTable');
  for (const expected of ['1,001', '0.3', '43', '67°', '7.1 Jupiter masses (6.2' + ENDASH + '8.3)'])
    assert.ok(table.includes(expected), 'table missing ' + expected);

  const notes = qa('#fusionJointFoot .disclosure-body li');
  assert.ok(
    notes.some((li) => li.textContent === '<script>alert(1)</script> is shown as plain text'),
  );
  assert.equal(qa('#fusionJointFoot script').length, 0);

  const links = qa('.joint-sources a');
  assert.equal(links.length, 1);
  assert.equal(links[0].getAttribute('href'), 'https://example.org/hd81040');
  assert.equal(links[0].getAttribute('rel'), 'noopener noreferrer');
  assert.equal(qa('.joint-sources span').length, 1);
  assert.equal(qa('.joint-sources span')[0].textContent, 'Unsafe link');
});

test('missing joint fields are tolerated and undefined jointReport hides HD 81040', () => {
  globalThis.jointReport = {
    joint: { period: 500 },
    rv: [{ t: 1, v: 2 }],
    notes: ['Only one note'],
  };
  refreshApp();
  assert.equal(q('#hd81040').hidden, false);
  assert.ok(text('fusionJointTable').includes('500'));
  assert.ok(text('fusionJointTable').includes(DASH));
  assert.equal(qa('.fusion-curve').length, 0);
  assert.ok(text('fusionJointLegend').includes('Instrument'));

  delete globalThis.jointReport;
  refreshApp();
  assert.equal(q('#hd81040').hidden, true);

  globalThis.jointReport = makeJoint();
  refreshApp();
  assert.equal(q('#hd81040').hidden, false);
});

test('missing fusionReport shows empty states without breaking HD 81040', () => {
  const saved = globalThis.fusionReport;
  delete globalThis.fusionReport;
  refreshApp();
  assert.equal(q('#fusionLab').hidden, true);
  assert.equal(q('#fusionEmpty').hidden, false);
  assert.equal(q('#fusionExampleBox').hidden, true);
  assert.equal(q('#fusionExEmpty').hidden, false);
  assert.equal(q('#hd81040').hidden, false);

  globalThis.fusionReport = { results: saved.results, examples: [] };
  refreshApp();
  assert.equal(q('#fusionLab').hidden, false);
  assert.equal(q('#fusionExampleBox').hidden, true);
  assert.equal(q('#fusionExEmpty').hidden, false);

  globalThis.fusionReport = saved;
  refreshApp();
  assert.equal(q('#fusionLab').hidden, false);
  assert.equal(q('#fusionExampleBox').hidden, false);
  assert.equal(q('#fusionExEmpty').hidden, true);
  ensure('APVW', 'all', 'network');
});

test('mount accepts injected reports and normalizes percent-scaled rates', () => {
  const doc2 = new FakeDocument();
  const host2 = doc2.createElement('div');
  host2.id = 'fusionView';
  doc2.body.appendChild(host2);
  const report = {
    results: {
      network: {
        A: {
          all: {
            detect: {
              tp: 30,
              pos: 50,
              tpr: 60,
              tpr_ci: [45, 74],
              fp: 5,
              neg: 100,
              fpr: 5,
              fpr_ci: [2, 11],
              auc: 0.8,
            },
            typing_auc: 0.7,
            twin_called: { count: 20, total: 100, rate: 20, ci: [12, 28] },
          },
        },
      },
    },
    examples: [],
  };
  const app2 = fusion.mount({
    document: doc2,
    container: host2,
    window: null,
    getFusionReport: () => report,
    getJointReport: () => null,
  });
  const firstRow = host2.querySelectorAll('#fusionRows tr')[0];
  assert.ok(firstRow.textContent.includes('60.0%'));
  assert.ok(firstRow.textContent.includes('5.0%'));
  assert.ok(firstRow.textContent.includes('20.0%'));
  assert.ok(firstRow.textContent.includes('0.700'));
  assert.equal(host2.querySelector('#hd81040').hidden, true);
  assert.equal(host2.querySelector('#fusionExampleBox').hidden, true);
  assert.equal(host2.querySelector('#fusionLab').hidden, false);
  assert.equal(app2.state.fpr.max, 0.12);
});

test('stylesheet respects reduced motion and avoids banned decoration', () => {
  const css = fs.readFileSync(STYLE_CSS, 'utf8');
  assert.ok(css.includes('prefers-reduced-motion: reduce'));
  assert.equal(/box-shadow|text-shadow|linear-gradient|radial-gradient/i.test(css), false);
  assert.equal(/text-transform\s*:\s*uppercase/i.test(css), false);
  assert.equal(/border-radius\s*:\s*999/i.test(css), false);
  const js = fs.readFileSync(FUSION_JS, 'utf8');
  assert.ok(js.includes('aria-live="polite"'));
  assert.ok(js.includes('aria-pressed'));
  assert.equal(js.includes('showModal'), false);
});
