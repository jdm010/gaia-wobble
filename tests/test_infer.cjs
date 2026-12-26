'use strict';

/*
 * Node checks for the browser-side transformer inference (plain JS, no deps).
 * Run with: node test_infer.cjs
 *
 * Real synthetic systems are generated with experiment.simulate() and scored
 * by the PyTorch checkpoint through transformer.py. The exported weights and
 * web/infer.js are then loaded into a bare Node vm context (browser-like:
 * separate classic scripts, no CommonJS) and classifySequence() must match
 * PyTorch on every case.
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { spawnSync } = require('node:child_process');

const ROOT = path.join(__dirname, '..');
const VENV_PYTHON = path.join(ROOT, '.venv', 'bin', 'python');
const PYTHON = process.env.PYTHON || (fs.existsSync(VENV_PYTHON) ? VENV_PYTHON : 'python3');
const WEIGHTS_PATH = path.join(ROOT, 'web', 'weights.js');
const INFER_PATH = path.join(ROOT, 'web', 'infer.js');

let cachedPytorchCases = null;

function pytorchCases() {
  if (cachedPytorchCases) return cachedPytorchCases;
  const script = `
import json
import numpy as np
from gaia_wobble import transformer as T
from gaia_wobble.experiment import simulate

model, ckpt = T.load_checkpoint()
mean, std = ckpt["mean"].numpy(), ckpt["std"].numpy()

specs = [
    ("demo-seed-14-strong-orbit", 14, .78, 672, .46, .17),
    ("demo-seed-55-weak-orbit", 55, .39, 343, .69, .29),
    ("demo-seed-31-short-orbit", 31, .19, 1240, .33, .38),
    ("demo-seed-89-pure-null", 89, 0, 0.1, 0, .21),
    ("synthetic-seed-123-mid", 123, .8, 770, .6, .12),
    ("synthetic-seed-7-null", 7, 0, 0.1, 0, .21),
    ("synthetic-seed-99-long", 99, 1.05, 1400, -.8, .1),
    ("synthetic-seed-5-short", 5, .15, 130, .5, .45),
    ("synthetic-seed-2024-mid", 2024, .45, 512, .25, .3),
    ("synthetic-seed-77-low-amp", 77, .1, 900, -.35, .15),
]

cases = []
for name, seed, amp, period, tilt, noise in specs:
    data = simulate(np.random.default_rng(seed), amp, period, tilt, noise)
    seq = T.sequence_for_data(data)
    prob = T.score_data(model, mean, std, data)
    cases.append({
        "name": name,
        "tokens": seq.tolist(),
        "expected": float(prob),
    })

stored = [float(v) for v in ckpt["demo_scores"].numpy()]
print(json.dumps({"cases": cases, "demoScores": stored}, allow_nan=False))
`;
  const run = spawnSync(PYTHON, ['-c', script], {
    cwd: ROOT,
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
  });
  assert.equal(run.status, 0, `python failed (${run.status}): ${run.stderr || run.error}`);
  cachedPytorchCases = JSON.parse(run.stdout);
  return cachedPytorchCases;
}

function loadBrowserContext() {
  // Browser-like: classic scripts sharing a global lexical scope, no module,
  // no require, no process, no pre-populated neuralWeights/classifySequence.
  const context = vm.createContext({ console });
  const weightsSource = fs.readFileSync(WEIGHTS_PATH, 'utf8');
  const inferSource = fs.readFileSync(INFER_PATH, 'utf8');
  vm.runInContext(weightsSource, context, { filename: 'web/weights.js' });
  vm.runInContext(inferSource, context, { filename: 'web/infer.js' });
  return context;
}

test('web/weights.js exports plain neuralWeights data for the checkpoint', () => {
  const text = fs.readFileSync(WEIGHTS_PATH, 'utf8');
  assert.match(text, /(^|\n)const neuralWeights = \{/);
  const context = vm.createContext({});
  vm.runInContext(text, context, { filename: 'web/weights.js' });
  const weights = vm.runInContext('neuralWeights', context);
  assert.deepEqual(
    Object.keys(weights.config).sort(),
    [
      'activation',
      'dimFf',
      'dModel',
      'dropout',
      'inDim',
      'layerNormEps',
      'layers',
      'nHead',
      'normFirst',
      'seqLen',
    ].sort(),
  );
  assert.equal(weights.config.inDim, 12);
  assert.equal(weights.config.dModel, 32);
  assert.equal(weights.config.nHead, 4);
  assert.equal(weights.config.layers, 2);
  assert.equal(weights.config.dimFf, 64);
  assert.equal(weights.config.seqLen, 84);
  assert.equal(weights.mean.length, 12);
  assert.equal(weights.std.length, 12);
  assert.equal(weights.layers.length, 2);
  assert.equal(weights.layers[0].attn.inProjWeight.length, 96);
  assert.equal(weights.layers[0].attn.inProjWeight[0].length, 32);
  assert.equal(weights.inProj.weight.length, 32);
  assert.equal(weights.inProj.weight[0].length, 12);
  assert.equal(weights.head.weight.length, 32);
  for (const name of ['neuralWeights', 'classifySequence']) {
    assert.equal(
      Object.prototype.hasOwnProperty.call(context, name),
      false,
      `${name} should stay a lexical/global script binding, not be required`,
    );
  }
  assert.equal(weights.features.length, 12);
});

test('browser vm classifySequence matches PyTorch on real synthetic systems', () => {
  const { cases, demoScores } = pytorchCases();
  assert.ok(cases.length >= 8);
  const context = loadBrowserContext();
  assert.equal(
    typeof context.classifySequence,
    'function',
    'web/infer.js must expose classifySequence as browser global',
  );
  assert.equal(
    Object.prototype.hasOwnProperty.call(context, 'neuralWeights'),
    false,
    'const neuralWeights is lexical, supplied by web/weights.js',
  );

  let worst = 0;
  for (const testCase of cases) {
    assert.equal(testCase.tokens.length, 84, testCase.name);
    for (const row of testCase.tokens) {
      assert.equal(row.length, 12, testCase.name);
      assert.ok(row.every(Number.isFinite), testCase.name);
    }
    const got = context.classifySequence(testCase.tokens);
    assert.equal(typeof got, 'number', testCase.name);
    assert.ok(
      Number.isFinite(got) && got > 0 && got < 1,
      `${testCase.name}: probability out of range: ${got}`,
    );
    const diff = Math.abs(got - testCase.expected);
    worst = Math.max(worst, diff);
    assert.ok(
      diff <= 1e-5,
      `${testCase.name}: JS ${got} vs PyTorch ${testCase.expected} (diff ${diff})`,
    );
  }
  // Demo cases appear first, in experiment.py order; they equal the stored
  // checkpoint demo scores and the four published browser demo scores.
  for (let i = 0; i < demoScores.length; i++) {
    // The saved scores are float32 results from another CPU, so allow rounding differences.
    assert.ok(Math.abs(cases[i].expected - demoScores[i]) < 1e-5);
  }
  assert.ok(
    worst < 1e-6,
    `expected float64 inference to track float32 PyTorch closely; worst diff ${worst}`,
  );
});

test('classifySequence handles repeats/determinism and rejects malformed tokens', () => {
  const { cases } = pytorchCases();
  const context = loadBrowserContext();

  const tokens = cases[4].tokens;
  const first = context.classifySequence(tokens);
  const second = context.classifySequence(tokens);
  assert.equal(first, second, 'inference must be deterministic');
  assert.deepEqual(tokens, cases[4].tokens, 'input tokens must not be mutated');

  assert.throws(() => context.classifySequence([]), /84 x 12/);
  assert.throws(() => context.classifySequence(tokens.slice(0, 83)), /84 x 12/);
  const shortRow = tokens.map((row) => row.slice());
  shortRow[17] = shortRow[17].slice(0, 11);
  assert.throws(() => context.classifySequence(shortRow), /row 17/);
  const badValue = tokens.map((row) => row.slice());
  badValue[3][2] = NaN;
  assert.throws(() => context.classifySequence(badValue), /finite/);
  const stringValue = tokens.map((row) => row.slice());
  stringValue[0][0] = '0.5';
  assert.throws(() => context.classifySequence(stringValue), /finite/);
});

test('web/infer.js also works as a CommonJS module', () => {
  const { classifySequence } = require(INFER_PATH);
  assert.equal(typeof classifySequence, 'function');
  const { cases } = pytorchCases();
  const got = classifySequence(cases[0].tokens);
  assert.ok(Math.abs(got - cases[0].expected) <= 1e-5);
});
