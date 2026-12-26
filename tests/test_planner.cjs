'use strict';

/*
 * Node checks for the observation planner (plain JS, no deps).
 * Run with: node --test test_planner.cjs
 *
 * The tests cover the browser-global/CommonJS interface, the weekly candidate
 * grid, the 28-day separation rule, greedy conditioning against analytic and
 * independent covariance references, the uniform baseline, invariances, and
 * input validation. Real clouds come from web/clouds.js.
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const ROOT = path.join(__dirname, '..');
const CLOUDS_PATH = path.join(ROOT, 'web', 'clouds.js');
const PLANNER_PATH = path.join(ROOT, 'web', 'planner.js');
const { planVisits } = require(PLANNER_PATH);

const TAU = 2 * Math.PI;
const STEP = 7;
const FIRST = 7;
const HORIZON = 730;
const MIN_SEPARATION = 28;
const CURVE_LENGTH = 104; // offsets 7, 14, ..., 728
const TIE_EPS = 1e-12;

function loadClouds() {
  const text = fs.readFileSync(CLOUDS_PATH, 'utf8').trim();
  const start = text.indexOf('[');
  const end = text.lastIndexOf(']');
  assert.ok(start >= 0 && end > start, 'web/clouds.js must contain the clouds array');
  return JSON.parse(text.slice(start, end + 1));
}

const CLOUDS = loadClouds();

function candidateDays(startDay) {
  const days = [];
  for (let offset = FIRST; offset <= HORIZON; offset += STEP) days.push(startDay + offset);
  return days;
}

function uniformDays(startDay, count) {
  const first = startDay + FIRST;
  const last = startDay + HORIZON;
  if (count === 1) return [0.5 * (first + last)];
  const days = [];
  for (let i = 0; i < count; i++) days.push(first + ((last - first) * i) / (count - 1));
  days[0] = first;
  days[days.length - 1] = last;
  return days;
}

function assertClose(actual, expected, tolerance, label) {
  assert.ok(Number.isFinite(actual), `${label || 'value'}: not finite (${actual})`);
  const scale = Math.max(1, Math.abs(expected));
  assert.ok(
    Math.abs(actual - expected) <= tolerance * scale,
    `${label || 'value'}: got ${actual}, expected ${expected} (tol ${tolerance * scale})`,
  );
}

function assertPlanShape(plan, count, startDay) {
  assert.deepEqual(Object.keys(plan).sort(), ['curve', 'total', 'uniform', 'visits']);
  assert.ok(Array.isArray(plan.visits));
  assert.equal(plan.visits.length, count);
  for (const visit of plan.visits) {
    assert.deepEqual(Object.keys(visit).sort(), ['day', 'gain']);
    assert.ok(Number.isFinite(visit.day));
    assert.ok(Number.isFinite(visit.gain) && visit.gain >= 0);
  }
  assert.ok(Number.isFinite(plan.total) && plan.total >= 0);
  assert.ok(Number.isFinite(plan.uniform) && plan.uniform >= 0);
  assert.ok(Array.isArray(plan.curve));
  assert.equal(plan.curve.length, CURVE_LENGTH);
  for (let j = 0; j < plan.curve.length; j++) {
    const point = plan.curve[j];
    assert.ok(Array.isArray(point) && point.length === 2);
    assert.equal(point[0], startDay + FIRST + STEP * j);
    assert.ok(Number.isFinite(point[1]) && point[1] >= 0);
  }
}

function assertPlanClose(actual, expected, tolerance, label) {
  assert.equal(actual.visits.length, expected.visits.length, label + ': visit count');
  for (let i = 0; i < expected.visits.length; i++) {
    assert.equal(actual.visits[i].day, expected.visits[i].day, `${label}: visit ${i} day`);
    assertClose(
      actual.visits[i].gain,
      expected.visits[i].gain,
      tolerance,
      `${label}: visit ${i} gain`,
    );
  }
  assertClose(actual.total, expected.total, tolerance, label + ': total');
  assertClose(actual.uniform, expected.uniform, tolerance, label + ': uniform');
  assert.equal(actual.curve.length, expected.curve.length, label + ': curve length');
  for (let j = 0; j < expected.curve.length; j++) {
    assert.equal(actual.curve[j][0], expected.curve[j][0], `${label}: curve day ${j}`);
    assertClose(actual.curve[j][1], expected.curve[j][1], tolerance, `${label}: curve gain ${j}`);
  }
}

/* ---- Independent reference implementation (dense matrices, logdet) ---- */

function referenceCovariance(samples, days) {
  const n = samples.length;
  const dim = 2 * days.length;
  const X = Array.from({ length: n }, () => new Float64Array(dim));
  for (let i = 0; i < n; i++) {
    const [period, a, b, f, g] = samples[i];
    for (let j = 0; j < days.length; j++) {
      const phase = (TAU * days[j]) / period;
      const co = Math.cos(phase);
      const si = Math.sin(phase);
      X[i][2 * j] = a * co + f * si;
      X[i][2 * j + 1] = b * co + g * si;
    }
  }
  const mean = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < dim; c++) mean[c] += X[i][c];
  }
  for (let c = 0; c < dim; c++) mean[c] /= n;

  const K = Array.from({ length: dim }, () => new Float64Array(dim));
  for (let i = 0; i < n; i++) {
    for (let r = 0; r < dim; r++) {
      const dr = X[i][r] - mean[r];
      for (let c = 0; c < dim; c++) K[r][c] += dr * (X[i][c] - mean[c]);
    }
  }
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < dim; c++) K[r][c] /= n - 1;
  }
  return K;
}

function referenceSingleGain(K, j, noise) {
  const sig2 = noise * noise;
  const i = 2 * j;
  const a = 1 + K[i][i] / sig2;
  const d = 1 + K[i + 1][i + 1] / sig2;
  const b = K[i][i + 1] / sig2;
  return 0.5 * Math.log2(a * d - b * b);
}

function logDetSPD(matrix) {
  const n = matrix.length;
  const L = Array.from({ length: n }, () => new Float64Array(n));
  let logdet = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let value = matrix[i][j];
      for (let k = 0; k < j; k++) value -= L[i][k] * L[j][k];
      if (i === j) {
        assert.ok(value > 0, 'reference covariance plus noise must be positive definite');
        L[i][j] = Math.sqrt(value);
        logdet += 2 * Math.log(L[i][j]);
      } else {
        L[i][j] = value / L[j][j];
      }
    }
  }
  return logdet;
}

function referenceJointGain(samples, days, noise) {
  const K = referenceCovariance(samples, days);
  const dim = 2 * days.length;
  const sig2 = noise * noise;
  const A = Array.from({ length: dim }, (_, i) =>
    Array.from({ length: dim }, (_, j) => K[i][j] + (i === j ? sig2 : 0)),
  );
  return (0.5 * (logDetSPD(A) - dim * Math.log(sig2))) / Math.LN2;
}

function withField(row, index, value) {
  const out = row.slice();
  out[index] = value;
  return out;
}

/* ----------------------------------------------------------------------- */

test('planner loads as a browser global and as a CommonJS export', () => {
  const source = fs.readFileSync(PLANNER_PATH, 'utf8');

  const context = vm.createContext({ console });
  const before = new Set(Object.keys(context));
  vm.runInContext(source, context, { filename: 'web/planner.js' });
  const added = Object.keys(context).filter((key) => !before.has(key));
  assert.deepEqual(added, ['planVisits'], 'the script must expose only planVisits');
  assert.equal(typeof context.planVisits, 'function');

  // Browser-like: separate classic scripts, no module/require/process, clouds
  // loaded first exactly as in the app.
  const page = vm.createContext({ console });
  vm.runInContext(fs.readFileSync(CLOUDS_PATH, 'utf8'), page, { filename: 'web/clouds.js' });
  vm.runInContext(source, page, { filename: 'web/planner.js' });
  const plan = JSON.parse(
    JSON.stringify(vm.runInContext('planVisits(clouds[2].samples, 0.15, 3, 2009)', page)),
  );
  assertPlanShape(plan, 3, 2009);

  assert.equal(typeof planVisits, 'function');
  assert.equal(globalThis.planVisits, planVisits);
  // The browser result equals the CommonJS result.
  const direct = planVisits(CLOUDS[2].samples, 0.15, 3, 2009);
  assert.deepEqual(plan, JSON.parse(JSON.stringify(direct)));
});

test('real clouds: weekly grid, separation, first-visit curve and nested budgets', () => {
  const startDay = 2009;
  const noise = 0.15;
  const candidates = candidateDays(startDay);
  assert.equal(candidates.length, CURVE_LENGTH);
  assert.equal(candidates[0], startDay + 7);
  assert.equal(candidates[candidates.length - 1], startDay + 728);

  for (let ci = 0; ci < CLOUDS.length; ci++) {
    const samples = CLOUDS[ci].samples;
    assert.equal(samples.length, 80);
    let previous = null;

    for (let count = 1; count <= 5; count++) {
      const plan = planVisits(samples, noise, count, startDay);
      assertPlanShape(plan, count, startDay);

      plan.visits.forEach((visit, i) => {
        const index = candidates.indexOf(visit.day);
        assert.ok(index >= 0, `cloud ${ci}: day ${visit.day} is not on the weekly grid`);
        for (let k = 0; k < i; k++) {
          assert.ok(
            Math.abs(visit.day - plan.visits[k].day) >= MIN_SEPARATION - 1e-9,
            `cloud ${ci}: visits ${k} and ${i} violate 28 d separation`,
          );
        }
      });

      assertClose(
        plan.total,
        plan.visits.reduce((sum, v) => sum + v.gain, 0),
        1e-12,
        `cloud ${ci} count ${count} total`,
      );
      assert.ok(
        plan.total + 1e-10 >= plan.uniform,
        `cloud ${ci} count ${count}: greedy total ${plan.total} below uniform ${plan.uniform}`,
      );

      // The first visit must be an earliest maximum of the first-visit curve,
      // and its reported gain must be exactly the curve value at that day.
      const maxCurve = Math.max(...plan.curve.map((point) => point[1]));
      const expectedFirst = plan.curve.find((point) => point[1] >= maxCurve - TIE_EPS);
      assert.equal(
        plan.visits[0].day,
        expectedFirst[0],
        `cloud ${ci} count ${count}: first pick differs from earliest curve maximum`,
      );
      const curveAtPick = plan.curve.find((point) => point[0] === plan.visits[0].day)[1];
      assert.equal(plan.visits[0].gain, curveAtPick);

      // Running with a larger budget must retain the earlier greedy prefix.
      if (previous) {
        for (let i = 0; i < previous.visits.length; i++) {
          assert.equal(plan.visits[i].day, previous.visits[i].day);
          assert.equal(plan.visits[i].gain, previous.visits[i].gain);
        }
        assert.ok(plan.total >= previous.total - 1e-12);
        // Common-prefix curve is identical across budgets.
        for (let j = 0; j < CURVE_LENGTH; j++) {
          assert.equal(plan.curve[j][1], previous.curve[j][1]);
        }
      }
      previous = plan;
    }
  }
});

test('analytic rank-one cloud matches Gaussian gain and sequential conditioning', () => {
  const period = 310;
  const startDay = 137.25; // non-zero, fractional mission epoch checks absolute phase
  const noise = 0.5;
  const sig2 = noise * noise;
  const count = 3;
  // Only the cosine-x coefficient varies. With sample variance 2.5 mas^2,
  // the latent signal is scalar: x(t) = A cos(2*pi*t/P), y(t) = 0.
  const samples = [-2, -1, 0, 1, 2].map((a) => [period, a, 0, 0, 0]);
  const priorVar = 2.5; // unbiased sample variance of [-2,-1,0,1,2]

  const days = candidateDays(startDay);
  const cos2 = days.map((day) => Math.cos((TAU * day) / period) ** 2);

  // Analytic greedy: after a noisy scalar observation, the posterior
  // variance is V <- V / (1 + V*cos^2/sig2); chain-rule gains sum to total.
  const expectedDays = [];
  const expectedGains = [];
  const selected = [];
  let conditionalVar = priorVar;
  for (let step = 0; step < count; step++) {
    let bestIndex = -1;
    let bestGain = -1;
    for (let j = 0; j < days.length; j++) {
      if (selected.some((s) => Math.abs(j - s) * STEP < MIN_SEPARATION - 1e-9)) continue;
      const gain = 0.5 * Math.log2(1 + (conditionalVar * cos2[j]) / sig2);
      if (bestIndex < 0 || gain > bestGain + TIE_EPS) {
        bestIndex = j;
        bestGain = gain;
      }
    }
    selected.push(bestIndex);
    expectedDays.push(days[bestIndex]);
    expectedGains.push(bestGain);
    conditionalVar = conditionalVar / (1 + (conditionalVar * cos2[bestIndex]) / sig2);
  }
  const expectedTotal = expectedGains.reduce((sum, gain) => sum + gain, 0);

  const plan = planVisits(samples, noise, count, startDay);
  assertPlanShape(plan, count, startDay);
  assert.deepEqual(
    plan.visits.map((v) => v.day),
    expectedDays,
  );
  for (let i = 0; i < count; i++) {
    assertClose(plan.visits[i].gain, expectedGains[i], 1e-11, `analytic visit ${i} gain`);
  }
  assertClose(plan.total, expectedTotal, 1e-11, 'analytic total');
  assert.ok(plan.total > 0);

  // The whole first-visit curve has a closed form.
  for (let j = 0; j < days.length; j++) {
    const expected = 0.5 * Math.log2(1 + (priorVar * cos2[j]) / sig2);
    assertClose(plan.curve[j][1], expected, 1e-11, `analytic curve ${j}`);
  }

  // Greedy total equals the joint Gaussian information of the selected days.
  const jointPicked = referenceJointGain(samples, expectedDays, noise);
  assertClose(plan.total, jointPicked, 1e-10, 'analytic joint picked gain');

  // Uniform baseline: count evenly spaced visits across [start+7, start+730].
  const expectedUniform = referenceJointGain(samples, uniformDays(startDay, count), noise);
  assertClose(plan.uniform, expectedUniform, 1e-10, 'analytic uniform gain');
  // For this rank-one model the joint gain also has a direct closed form:
  const uniformCos2Sum = uniformDays(startDay, count).reduce(
    (sum, day) => sum + Math.cos((TAU * day) / period) ** 2,
    0,
  );
  const closedUniform = 0.5 * Math.log2(1 + (priorVar * uniformCos2Sum) / sig2);
  assertClose(plan.uniform, closedUniform, 1e-10, 'analytic uniform closed form');

  // Shifting startDay by one whole common period shifts every returned day
  // by that period and leaves all gains unchanged (absolute mission days).
  const shifted = planVisits(samples, noise, count, startDay + period);
  assert.deepEqual(
    shifted.visits.map((v) => v.day),
    plan.visits.map((v) => v.day + period),
  );
  assert.deepEqual(
    shifted.curve.map((p) => p[0]),
    plan.curve.map((p) => p[0] + period),
  );
  assertClose(shifted.total, plan.total, 1e-11, 'shifted total');
  assertClose(shifted.uniform, plan.uniform, 1e-11, 'shifted uniform');
});

test('identical trajectories give exact zero gain and earliest legal picks', () => {
  const row = [500, 0.5, -0.2, 0.1, 0.3];
  const samples = Array.from({ length: 80 }, () => row.slice());
  const startDay = 123.5;
  const plan = planVisits(samples, 0.2, 5, startDay);
  assertPlanShape(plan, 5, startDay);

  assert.deepEqual(plan.visits, [
    { day: startDay + 7, gain: 0 },
    { day: startDay + 35, gain: 0 },
    { day: startDay + 63, gain: 0 },
    { day: startDay + 91, gain: 0 },
    { day: startDay + 119, gain: 0 },
  ]);
  assert.equal(plan.total, 0);
  assert.equal(plan.uniform, 0);
  assert.ok(plan.curve.every((point) => point[1] === 0));
});

test('real-cloud reference: curve, greedy total and uniform gain', () => {
  const samples = CLOUDS[2].samples;
  const noise = 0.15;
  const count = 3;
  const startDay = 2009;
  const plan = planVisits(samples, noise, count, startDay);
  assertPlanShape(plan, count, startDay);

  const candidates = candidateDays(startDay);
  const K = referenceCovariance(samples, candidates);
  for (let j = 0; j < candidates.length; j++) {
    const expected = referenceSingleGain(K, j, noise);
    assertClose(plan.curve[j][1], expected, 1e-10, `reference curve ${j}`);
  }

  // Chain-rule sum of greedy gains == joint MI of the picked visits vs an
  // independent log-determinant built from the sample trajectories.
  const pickedDays = plan.visits.map((visit) => visit.day);
  const referenceTotal = referenceJointGain(samples, pickedDays, noise);
  assertClose(plan.total, referenceTotal, 1e-9, 'reference greedy total');

  const referenceUniform = referenceJointGain(samples, uniformDays(startDay, count), noise);
  assertClose(plan.uniform, referenceUniform, 1e-9, 'reference uniform gain');
  assert.ok(plan.total > plan.uniform, 'greedy should beat even spacing on this cloud');
});

test('scale, reflection, common-offset, order invariances and no mutation', () => {
  const samples = CLOUDS[1].samples.map((row) => row.slice());
  const snapshot = JSON.stringify(samples);
  const base = planVisits(samples, 0.15, 3, 2009);
  assertPlanShape(base, 3, 2009);
  assert.equal(JSON.stringify(samples), snapshot, 'input samples must not be mutated');
  assert.deepEqual(planVisits(samples, 0.15, 3, 2009), base, 'must be deterministic');

  // Multiplying every displacement and the noise by 10 leaves bits unchanged.
  const scaled = samples.map(([p, a, b, f, g]) => [p, 10 * a, 10 * b, 10 * f, 10 * g]);
  const scaledPlan = planVisits(scaled, 1.5, 3, 2009);
  assertPlanClose(scaledPlan, base, 1e-11, 'scaled x10');

  // Reversing the cloud order leaves the sample covariance unchanged.
  const reversedPlan = planVisits(samples.slice().reverse(), 0.15, 3, 2009);
  assertPlanClose(reversedPlan, base, 1e-11, 'sample-order reversed');

  // For a common period, adding one trajectory offset to every draw changes
  // only the mean, which must cancel from the centred covariance.
  const period = 310;
  const common = [
    [period, -2.0, 0.5, 1.0, -0.3],
    [period, -1.0, -0.7, 0.0, 0.9],
    [period, 0.0, 0.2, -1.0, 0.1],
    [period, 1.0, 0.9, 2.0, -0.8],
    [period, 2.0, -0.4, -0.5, 0.6],
  ];
  const offset = [7.5, -3.25, 5.0, 2.125]; // added to a, b, f, g
  const shiftedCloud = common.map(([p, a, b, f, g]) => [
    p,
    a + offset[0],
    b + offset[1],
    f + offset[2],
    g + offset[3],
  ]);
  const commonPlan = planVisits(common, 0.4, 4, 2009);
  const shiftedCloudPlan = planVisits(shiftedCloud, 0.4, 4, 2009);
  assertPlanClose(shiftedCloudPlan, commonPlan, 1e-11, 'common trajectory offset');
});

test('more noise lowers information; larger budgets extend the greedy prefix', () => {
  const samples = CLOUDS[0].samples;
  let previous = null;
  for (const noise of [0.05, 0.15, 0.3, 0.6]) {
    const plan = planVisits(samples, noise, 3, 2009);
    if (previous) {
      for (let j = 0; j < CURVE_LENGTH; j++) {
        assert.ok(
          plan.curve[j][1] <= previous.curve[j][1] + 1e-12,
          `curve gain increased with noise at slot ${j}`,
        );
      }
      assert.ok(plan.total <= previous.total + 1e-11, 'greedy total increased with noise');
      assert.ok(plan.uniform <= previous.uniform + 1e-11, 'uniform gain increased with noise');
    }
    previous = plan;
  }

  let prefix = null;
  for (let count = 1; count <= 5; count++) {
    const plan = planVisits(CLOUDS[2].samples, 0.15, count, 2009);
    if (prefix) {
      for (let i = 0; i < prefix.visits.length; i++) {
        assert.deepEqual(plan.visits[i], prefix.visits[i]);
      }
      assert.ok(plan.total >= prefix.total - 1e-12);
    }
    prefix = plan;
  }
});

test('rejects malformed samples, noise, count and startDay', () => {
  const good = CLOUDS[0].samples;
  const row = good[0];
  const two = (mutated) => [mutated, good[1]];

  const badCalls = [
    [() => planVisits(null, 0.15, 1, 0), /samples must be an array/],
    [() => planVisits({ samples: good }, 0.15, 1, 0), /samples must be an array/],
    [() => planVisits([], 0.15, 1, 0), /at least two/],
    [() => planVisits([row], 0.15, 1, 0), /at least two/],
    [() => planVisits([null, good[1]], 0.15, 1, 0), /sample 0 must have 5 values/],
    [() => planVisits(two(row.slice(0, 4)), 0.15, 1, 0), /sample 0 must have 5 values/],
    [() => planVisits(two([...row, 1]), 0.15, 1, 0), /sample 0 must have 5 values/],
    [() => planVisits(two(withField(row, 0, 0)), 0.15, 1, 0), /period must be positive/],
    [() => planVisits(two(withField(row, 0, -12)), 0.15, 1, 0), /period must be positive/],
    [() => planVisits(two(withField(row, 1, NaN)), 0.15, 1, 0), /finite number/],
    [() => planVisits(two(withField(row, 2, Infinity)), 0.15, 1, 0), /finite number/],
    [() => planVisits(two(withField(row, 3, '0.5')), 0.15, 1, 0), /finite number/],
    [() => planVisits(two(withField(row, 4, undefined)), 0.15, 1, 0), /finite number/],
    [
      () =>
        planVisits(
          [
            [100, 1e308, 0, 0, 0],
            [100, -1e308, 0, 0, 0],
          ],
          0.1,
          1,
          0,
        ),
      /non-finite covariance/,
    ],
    [() => planVisits(good, 0, 1, 0), /noise must be a positive finite number/],
    [() => planVisits(good, -0.15, 1, 0), /noise must be a positive finite number/],
    [() => planVisits(good, NaN, 1, 0), /noise must be a positive finite number/],
    [() => planVisits(good, Infinity, 1, 0), /noise must be a positive finite number/],
    [() => planVisits(good, '0.15', 1, 0), /noise must be a positive finite number/],
    [() => planVisits(good, Number.MIN_VALUE, 1, 0), /representable range/],
    [() => planVisits(good, 1e200, 1, 0), /representable range/],
    [() => planVisits(good, 0.15, 0, 0), /integer from 1 to 5/],
    [() => planVisits(good, 0.15, 6, 0), /integer from 1 to 5/],
    [() => planVisits(good, 0.15, 1.5, 0), /integer from 1 to 5/],
    [() => planVisits(good, 0.15, '3', 0), /integer from 1 to 5/],
    [() => planVisits(good, 0.15, true, 0), /integer from 1 to 5/],
    [() => planVisits(good, 0.15, 1, NaN), /startDay must be a finite number/],
    [() => planVisits(good, 0.15, 1, Infinity), /startDay must be a finite number/],
    [() => planVisits(good, 0.15, 1, '2009'), /startDay must be a finite number/],
  ];

  for (const [call, pattern] of badCalls) {
    assert.throws(call, pattern);
  }
});
