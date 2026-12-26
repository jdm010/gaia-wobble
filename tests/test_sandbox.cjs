'use strict';

/*
 * Node checks for web/sandbox.js (no browser, DOM, or third-party packages).
 * Run with: node test_sandbox.cjs
 */
const test = require('node:test');
const assert = require('node:assert/strict');

const globalsBefore = new Set(Object.getOwnPropertyNames(globalThis));
const sandbox = require('../web/sandbox.js');
const addedGlobals = Object.getOwnPropertyNames(globalThis)
  .filter(function (name) {
    return !globalsBefore.has(name);
  })
  .sort();

const simulateSandbox = sandbox.simulateSandbox;
const keplerXY = sandbox.keplerXY;

const TAU = 2 * Math.PI;
const MJUP_PER_MSUN = 1047.348644;
const PARALLAX_MAS = 50; /* 1,000 mas / 20 pc */

function wrapPi(angle) {
  return angle - TAU * Math.round(angle / TAU);
}

function expectedAmplitude(mass, period) {
  const totalMsun = 1 + mass / MJUP_PER_MSUN;
  const periodYears = period / 365.25;
  const aRelativeAu = Math.cbrt(totalMsun * periodYears * periodYears);
  const aStarAu = (aRelativeAu * (mass / MJUP_PER_MSUN)) / totalMsun;
  return aStarAu * PARALLAX_MAS;
}

function checkResultShape(result, options) {
  assert.deepEqual(
    Object.keys(result).sort(),
    [
      'amplitude',
      'coeff',
      'held',
      'node',
      'nullRms',
      'period',
      'phase',
      'rms',
      'scans',
      'tokens',
      'truth',
    ].sort(),
  );
  assert.equal(result.held, 12);
  assert.equal(result.tokens.length, 84);
  assert(result.tokens.every((row) => row.length === 12 && row.every(Number.isFinite)));
  assert.equal(result.truth, options.mass > 0 ? options.period : null);
  assert.equal(result.scans.length, 96);
  assert.equal(result.coeff.length, 4);
  assert.ok(Number.isFinite(result.period) && result.period > 0);
  assert.ok(Number.isFinite(result.rms) && result.rms >= 0);
  assert.ok(Number.isFinite(result.nullRms) && result.nullRms >= 0);
  assert.ok(Number.isFinite(result.amplitude) && result.amplitude >= 0);
  assert.ok(result.coeff.every(Number.isFinite), 'coeff must be finite');
  assert.ok(result.period >= 110 * 0.97 && result.period <= 1600 * 1.03);

  let previousTime = -Infinity;
  for (let i = 0; i < result.scans.length; i++) {
    const row = result.scans[i];
    assert.equal(row.length, 5);
    assert.ok(row.every(Number.isFinite), 'scan values must be finite');
    const t = row[0];
    const theta = row[1];
    const sigma = row[4];
    assert.ok(t >= 0 && t < 2009);
    assert.ok(t >= previousTime, 'scans must be sorted by time');
    previousTime = t;
    assert.ok(theta >= 0 && theta <= TAU);
    assert.ok(sigma >= 0.8 * options.noise - 1e-6);
    assert.ok(sigma <= 1.2 * options.noise + 1e-6);
  }

  /* Held-out rms is the RMSE of (measured - null terms) - orbit model
     over the earliest 12 scans; scan values are rounded to 6 decimals. */
  let sumSq = 0;
  for (let i = 0; i < 12; i++) {
    const diff = result.scans[i][2] - result.scans[i][3];
    sumSq += diff * diff;
  }
  const rmsFromScans = Math.sqrt(sumSq / 12);
  assert.ok(
    Math.abs(result.rms - rmsFromScans) < 3e-6,
    'rms should agree with the first 12 scan rows',
  );
}

test('IIFE exposes only the two documented globals', function () {
  assert.deepEqual(addedGlobals, ['keplerXY', 'simulateSandbox']);
  assert.equal(typeof globalThis.simulateSandbox, 'function');
  assert.equal(typeof globalThis.keplerXY, 'function');
  assert.equal(globalThis.simulateSandbox, simulateSandbox);
  assert.equal(globalThis.keplerXY, keplerXY);
  assert.deepEqual(Object.keys(sandbox).sort(), ['keplerXY', 'simulateSandbox']);
});

test("keplerXY solves Kepler's equation on the focus-origin ellipse", function () {
  const anomalies = [0, 1e-8, 0.4, Math.PI / 2, 2.7, Math.PI, -0.3, -2.1, 7.5, -11.25, 1000];
  const eccs = [0, 0.1, 0.35, 0.6, 0.75, 0.9, 0.99];

  for (const e of eccs) {
    const b = Math.sqrt(1 - e * e);
    for (const M of anomalies) {
      const xy = keplerXY(M, e);
      assert.equal(xy.length, 2);
      assert.ok(xy.every(Number.isFinite));
      const X = xy[0];
      const Y = xy[1];

      /* cos(E) = X + e, sin(E) = Y / sqrt(1-e^2) */
      const E = Math.atan2(Y / b, X + e);
      const residual = wrapPi(E - e * Math.sin(E) - M);
      assert.ok(Math.abs(residual) < 1e-10, 'Kepler residual for M=' + M + ', e=' + e);

      /* (X + e)^2 + Y^2/(1-e^2) = 1 */
      const focus = (X + e) * (X + e) + (Y * Y) / (b * b);
      assert.ok(Math.abs(focus - 1) < 1e-10, 'ellipse focus equation');
    }
  }
});

test('keplerXY matches circular orbits and special anomalies', function () {
  for (const M of [-7, -1, 0, 0.7, Math.PI / 2, Math.PI, 9]) {
    const xy = keplerXY(M, 0);
    assert.ok(Math.abs(xy[0] - Math.cos(M)) < 1e-12);
    assert.ok(Math.abs(xy[1] - Math.sin(M)) < 1e-12);
  }

  for (const e of [0.25, 0.75, 0.95]) {
    const peri = keplerXY(0, e);
    assert.ok(Math.abs(peri[0] - (1 - e)) < 1e-12);
    assert.ok(Math.abs(peri[1]) < 1e-12);

    const apo = keplerXY(Math.PI, e);
    assert.ok(Math.abs(apo[0] - (-1 - e)) < 1e-10);
    assert.ok(Math.abs(apo[1]) < 1e-10);

    const nextOrbit = keplerXY(TAU, e);
    assert.ok(Math.abs(nextOrbit[0] - peri[0]) < 1e-12);
    assert.ok(Math.abs(nextOrbit[1] - peri[1]) < 1e-12);
  }
});

test('keplerXY rejects invalid arguments', function () {
  assert.throws(function () {
    keplerXY(1, -0.01);
  }, RangeError);
  assert.throws(function () {
    keplerXY(1, 1);
  }, RangeError);
  assert.throws(function () {
    keplerXY(1, 1.5);
  }, RangeError);
  assert.throws(function () {
    keplerXY(1, NaN);
  }, TypeError);
  assert.throws(function () {
    keplerXY(Infinity, 0.2);
  }, TypeError);
  assert.throws(function () {
    keplerXY('1', 0.2);
  }, TypeError);
});

test("amplitude follows Kepler's third law for a solar host at 20 pc", function () {
  const base = { ecc: 0.2, tilt: 45, noise: 0.1, seed: 1 };
  const oneJupiter = simulateSandbox(Object.assign({}, base, { mass: 1, period: 365.25 }));
  const tenJupiter = simulateSandbox(Object.assign({}, base, { mass: 10, period: 300 }));
  const longPeriod = simulateSandbox(Object.assign({}, base, { mass: 10, period: 1200 }));
  const zeroMass = simulateSandbox(Object.assign({}, base, { mass: 0, period: 365.25 }));

  assert.ok(Math.abs(oneJupiter.amplitude - expectedAmplitude(1, 365.25)) < 1e-12);
  assert.ok(Math.abs(tenJupiter.amplitude - expectedAmplitude(10, 300)) < 1e-12);
  assert.ok(Math.abs(longPeriod.amplitude - expectedAmplitude(10, 1200)) < 1e-12);
  assert.equal(zeroMass.amplitude, 0);

  /* Jupiter at 1 AU viewed from 20 pc: ~0.0477 mas reflex motion. */
  assert.ok(oneJupiter.amplitude > 0.0477 && oneJupiter.amplitude < 0.0478);
  /* With a fixed mass, amplitude scales as P^(2/3). */
  const ratio = longPeriod.amplitude / tenJupiter.amplitude;
  assert.ok(Math.abs(ratio - Math.pow(4, 2 / 3)) < 1e-12);
  /* Roughly linear in mass at small mass ratios. */
  const tenAtOneYear = expectedAmplitude(10, 365.25);
  assert.ok(tenAtOneYear / oneJupiter.amplitude > 9.9);
  assert.ok(tenAtOneYear / oneJupiter.amplitude < 10.0);
});

test('result shape, units, scan layout, and determinism', function () {
  const options = { mass: 8, period: 500, ecc: 0.15, tilt: 30, noise: 0.05, seed: 2 };
  const first = simulateSandbox(options);
  const second = simulateSandbox(Object.assign({}, options));

  checkResultShape(first, options);
  assert.deepEqual(second, first, 'same inputs must reproduce identical output');
  assert.equal(first.truth, 500);
  assert.ok(first.period > 450 && first.period < 550);

  const differentSeed = simulateSandbox(Object.assign({}, options, { seed: 3 }));
  assert.notDeepEqual(differentSeed.scans, first.scans);
  checkResultShape(differentSeed, Object.assign({}, options, { seed: 3 }));

  /* First 12 rows are the earliest scans; their times are the held-out ones. */
  const times = first.scans.map(function (row) {
    return row[0];
  });
  const sorted = times.slice().sort(function (a, b) {
    return a - b;
  });
  assert.deepEqual(times, sorted);
});

test('a clear circular orbit is recovered, including tilt projection', function () {
  const options = { mass: 15, period: 400, ecc: 0, tilt: 40, noise: 0.03, seed: 1 };
  const result = simulateSandbox(options);
  checkResultShape(result, options);

  assert.ok(Math.abs(result.period / 400 - 1) < 0.01);
  assert.ok(result.rms < 0.25 * result.nullRms, 'orbit should predict held-out scans far better');

  const a = result.coeff[0];
  const b = result.coeff[1];
  const f = result.coeff[2];
  const g = result.coeff[3];
  const q = Math.cos((40 * Math.PI) / 180);
  const amp2 = result.amplitude * result.amplitude;

  /* For a face-on ellipse of reflex amplitude A, compressed by q = cos(tilt),
     the fitted linear map [[a,f],[b,g]] has det = A^2 q and
     Frobenius norm^2 = A^2 (1 + q^2). */
  assert.ok(Math.abs((a * g - b * f) / (amp2 * q) - 1) < 0.08);
  assert.ok(Math.abs((a * a + b * b + f * f + g * g) / (amp2 * (1 + q * q)) - 1) < 0.08);

  /* Null terms (including 50 mas parallax and proper motion) are removed. */
  const later = result.scans.slice(12);
  const maxOrbitModel = Math.max.apply(
    null,
    later.map(function (row) {
      return Math.abs(row[3]);
    }),
  );
  const maxNullResidual = Math.max.apply(
    null,
    later.map(function (row) {
      return Math.abs(row[2]);
    }),
  );
  const maxFitResidual = Math.max.apply(
    null,
    later.map(function (row) {
      return Math.abs(row[2] - row[3]);
    }),
  );
  assert.ok(maxOrbitModel > 0.5 && maxOrbitModel < 1.0);
  assert.ok(maxNullResidual > 0.5, 'scan column 2 should contain the fitted orbital motion');
  assert.ok(maxFitResidual < 0.12, 'fitted circular model should leave only noise on fitted scans');
});

test('tilt 0 is face-on and tilt 90 is edge-on', function () {
  const common = { mass: 15, period: 400, ecc: 0, noise: 0.03, seed: 1 };

  const faceOn = simulateSandbox(Object.assign({}, common, { tilt: 0 }));
  const edgeOn = simulateSandbox(Object.assign({}, common, { tilt: 90 }));
  const A2 = faceOn.amplitude * faceOn.amplitude;

  const faceCoeff = faceOn.coeff;
  const faceDet = faceCoeff[0] * faceCoeff[3] - faceCoeff[1] * faceCoeff[2];
  const faceFrob = faceCoeff.reduce(function (sum, value) {
    return sum + value * value;
  }, 0);
  assert.ok(Math.abs(faceDet / A2 - 1) < 0.08);
  assert.ok(Math.abs(faceFrob / (2 * A2) - 1) < 0.08);

  const edgeCoeff = edgeOn.coeff;
  const edgeDet = edgeCoeff[0] * edgeCoeff[3] - edgeCoeff[1] * edgeCoeff[2];
  const edgeFrob = edgeCoeff.reduce(function (sum, value) {
    return sum + value * value;
  }, 0);
  assert.ok(Math.abs(edgeDet) / A2 < 0.08);
  assert.ok(Math.abs(edgeFrob / A2 - 1) < 0.08);
});

test('an eccentric orbit still yields a circular fit and held-out test', function () {
  const options = { mass: 12, period: 700, ecc: 0.5, tilt: 55, noise: 0.05, seed: 2 };
  const result = simulateSandbox(options);
  checkResultShape(result, options);

  assert.equal(result.truth, 700);
  assert.ok(Math.abs(result.period / 700 - 1) < 0.03);
  assert.ok(result.rms < result.nullRms);
  assert.ok(Math.abs(result.amplitude - expectedAmplitude(12, 700)) < 1e-12);

  /* Changing eccentricity changes the measured scan motion. */
  const circular = simulateSandbox(Object.assign({}, options, { ecc: 0 }));
  assert.notDeepEqual(circular.scans, result.scans);
});

test('zero mass is a single-star control with no truth period', function () {
  const options = { mass: 0, period: 500, ecc: 0.4, tilt: 30, noise: 0.1, seed: 4 };
  const result = simulateSandbox(options);
  checkResultShape(result, options);

  assert.equal(result.amplitude, 0);
  assert.equal(result.truth, null);

  /* With no planet, held-out error is just the ~0.1 mas noise, not the
     50 mas parallax or the proper motion. */
  assert.ok(result.rms > 0.04 && result.rms < 0.18);
  assert.ok(result.nullRms > 0.04 && result.nullRms < 0.18);
  assert.ok(Math.abs(result.rms - result.nullRms) < 0.05);

  const maxResidual = Math.max.apply(
    null,
    result.scans.slice(12).map(function (row) {
      return Math.abs(row[2]);
    }),
  );
  assert.ok(maxResidual < 1.0, 'proper motion and parallax must be removed by the null fit');
});

test('inclusive input bounds are accepted and remain finite', function () {
  const cases = [
    { mass: 0, period: 120, ecc: 0, tilt: 0, noise: 0.03, seed: 0 },
    { mass: 15, period: 1500, ecc: 0.75, tilt: 90, noise: 0.6, seed: -7 },
    { mass: 1, period: 365.25, ecc: 0.2, tilt: 180, noise: 0.3, seed: 9007199254740991 },
  ];
  for (const options of cases) {
    const result = simulateSandbox(options);
    checkResultShape(result, options);
    assert.ok(result.rms < 20 && result.nullRms < 20, 'results must not be dominated by parallax');
  }
});

test('invalid inputs are rejected instead of producing NaN', function () {
  const valid = { mass: 5, period: 500, ecc: 0.2, tilt: 30, noise: 0.1, seed: 1 };
  const invalid = [
    null,
    undefined,
    'not an object',
    Object.assign({}, valid, { mass: -0.01 }),
    Object.assign({}, valid, { mass: 15.01 }),
    Object.assign({}, valid, { mass: NaN }),
    Object.assign({}, valid, { period: 119.9 }),
    Object.assign({}, valid, { period: 1500.1 }),
    Object.assign({}, valid, { ecc: -0.01 }),
    Object.assign({}, valid, { ecc: 0.751 }),
    Object.assign({}, valid, { ecc: 1 }),
    Object.assign({}, valid, { tilt: Infinity }),
    Object.assign({}, valid, { noise: 0.029 }),
    Object.assign({}, valid, { noise: 0.601 }),
    Object.assign({}, valid, { seed: 1.5 }),
    Object.assign({}, valid, { seed: '1' }),
    { mass: 5, period: 500, ecc: 0.2, tilt: 30, noise: 0.1 },
  ];
  for (const options of invalid) {
    assert.throws(function () {
      simulateSandbox(options);
    }, Error);
  }
});
