/*
 * Orbit simulation for the sandbox.
 *
 * Self-contained, DOM-free, dependency-free. Loading this file defines exactly
 * two globals:
 *
 *   keplerXY(meanAnomaly, ecc) -> [X, Y]
 *   simulateSandbox({mass, period, ecc, tilt, noise, seed}) -> result
 *
 * Units: mass in Jupiter masses, period/time in days, tilt in degrees
 * (0 = face-on, 90 = edge-on), angles in radians, sky/along-scan quantities
 * and noise in milliarcseconds (mas).
 */
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module === 'object' && module !== null && module.exports) module.exports = api;
  if (root) {
    root.keplerXY = api.keplerXY;
    root.simulateSandbox = api.simulateSandbox;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  var TAU = 2 * Math.PI;
  var DEG = Math.PI / 180;
  var YEAR_DAYS = 365.25;
  var MJUP_PER_MSUN = 1047.348644;
  var HOST_DISTANCE_PC = 20;
  var PARALLAX_MAS = 1000 / HOST_DISTANCE_PC;
  var N_SCANS = 96;
  var HELD = 12;
  var SEARCH_MIN = 110;
  var SEARCH_MAX = 1600;
  var COARSE_COUNT = 96;
  var REFINE_COUNT = 121;
  var REFINE_SPAN = 0.03;

  /* --------------------------------------------------------------------- *
   * Kepler orbit
   * --------------------------------------------------------------------- */

  /* Solve E - ecc*sin(E) = M for E, with M folded to [-pi, pi]. */
  function solveKepler(meanAnomaly, ecc) {
    var M = meanAnomaly - TAU * Math.round(meanAnomaly / TAU);
    if (ecc === 0) return M;

    var lo = M - ecc;
    var hi = M + ecc;
    var E;
    if (ecc < 0.8) {
      E = M + ecc * Math.sin(M) + 0.5 * ecc * ecc * Math.sin(2 * M);
    } else {
      E = M + (Math.sin(M) >= 0 ? 1 : -1) * 0.85 * ecc;
    }
    if (!(E > lo && E < hi)) E = M;

    for (var i = 0; i < 60; i++) {
      var f = E - ecc * Math.sin(E) - M;
      if (Math.abs(f) <= 1e-15) break;
      if (f > 0) hi = E;
      else lo = E;
      var fp = 1 - ecc * Math.cos(E);
      var next = E - f / fp;
      if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
      var step = next - E;
      E = next;
      if (Math.abs(step) <= 1e-14 * (1 + Math.abs(E))) break;
    }
    return E;
  }

  /*
   * Relative orbit in units of the semi-major axis, with the focus at the
   * origin: X = cos(E) - ecc, Y = sqrt(1 - ecc^2) * sin(E).
   */
  function keplerXY(meanAnomaly, ecc) {
    if (typeof meanAnomaly !== 'number' || !Number.isFinite(meanAnomaly)) {
      throw new TypeError('meanAnomaly must be a finite number');
    }
    if (typeof ecc !== 'number' || !Number.isFinite(ecc)) {
      throw new TypeError('ecc must be a finite number');
    }
    if (ecc < 0 || ecc >= 1) {
      throw new RangeError('ecc must satisfy 0 <= ecc < 1');
    }
    var E = solveKepler(meanAnomaly, ecc);
    return [Math.cos(E) - ecc, Math.sqrt(1 - ecc * ecc) * Math.sin(E)];
  }

  /* --------------------------------------------------------------------- *
   * Seeded randomness
   * --------------------------------------------------------------------- */

  /* Mulberry32, seeded from the whole safe integer (not just its low bits). */
  function createRng(seed) {
    var lo = seed >>> 0;
    var hi = Math.floor(seed / 4294967296) | 0;
    var state = (lo ^ Math.imul(hi, 0x9e3779b1) ^ 0x85ebca6b) >>> 0;
    return function () {
      state = (state + 0x6d2b79f5) >>> 0;
      var t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussian(rng) {
    var u1 = 1 - rng(); /* (0, 1], so the logarithm is always finite */
    var u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(TAU * u2);
  }

  /* --------------------------------------------------------------------- *
   * Small dense linear algebra (weighted least squares via re-orthogonalised
   * modified Gram-Schmidt; no normal equations).
   * --------------------------------------------------------------------- */

  function dot(a, b) {
    var s = 0;
    for (var i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function norm(a) {
    return Math.sqrt(dot(a, a));
  }

  function orthonormalBasis(columns) {
    var q = [];
    for (var k = 0; k < columns.length; k++) {
      var v = Float64Array.from(columns[k]);
      var original = norm(v);
      if (!(original > 0)) continue;
      for (var pass = 0; pass < 2; pass++) {
        for (var i = 0; i < q.length; i++) {
          var d = dot(q[i], v);
          for (var j = 0; j < v.length; j++) v[j] -= d * q[i][j];
        }
      }
      var length = norm(v);
      if (length > 1e-12 * original) {
        for (var j2 = 0; j2 < v.length; j2++) v[j2] /= length;
        q.push(v);
      }
    }
    return q;
  }

  /* Weighted linear least squares. A is an array of rows (n x p). */
  function leastSquares(A, y, sigma) {
    var n = y.length;
    var p = A[0].length;
    var inv = new Float64Array(n);
    var z = new Float64Array(n);
    for (var j = 0; j < n; j++) {
      inv[j] = 1 / sigma[j];
      z[j] = y[j] * inv[j];
    }

    var q = [];
    var active = [];
    var R = [];
    for (var k = 0; k < p; k++) {
      var v = new Float64Array(n);
      for (var r = 0; r < n; r++) v[r] = A[r][k] * inv[r];
      var original = norm(v);
      if (!(original > 0)) continue;

      for (var pass = 0; pass < 2; pass++) {
        for (var i = 0; i < q.length; i++) {
          var d = dot(q[i], v);
          R[i][k] += d; /* R[i, k], with row i belonging to the i-th basis vector */
          for (var c = 0; c < n; c++) v[c] -= d * q[i][c];
        }
      }
      var length = norm(v);
      if (length > 1e-11 * original) {
        for (var c2 = 0; c2 < n; c2++) v[c2] /= length;
        var newRow = new Float64Array(p);
        newRow[k] = length;
        q.push(v);
        active.push(k);
        R.push(newRow);
      }
    }

    var coeff = new Float64Array(p);
    var rhs = new Float64Array(q.length);
    for (var m = 0; m < q.length; m++) rhs[m] = dot(q[m], z);
    for (var m2 = q.length - 1; m2 >= 0; m2--) {
      var sum = rhs[m2];
      for (var t = m2 + 1; t < q.length; t++) sum -= R[m2][active[t]] * coeff[active[t]];
      coeff[active[m2]] = sum / R[m2][active[m2]];
    }

    var chi2 = 0;
    for (var rowIndex = 0; rowIndex < n; rowIndex++) {
      var fitted = 0;
      for (var col = 0; col < p; col++) fitted += A[rowIndex][col] * coeff[col];
      var residual = (y[rowIndex] - fitted) * inv[rowIndex];
      chi2 += residual * residual;
    }
    return { coeff: coeff, chi2: chi2 };
  }

  /* --------------------------------------------------------------------- *
   * Circular-orbit period search (profile the 5 linear columns out)
   * --------------------------------------------------------------------- */

  function logGrid(start, stop, count) {
    var grid = new Float64Array(count);
    var ratio = Math.log(stop / start) / (count - 1);
    for (var i = 0; i < count; i++) {
      grid[i] = i === 0 ? start : i === count - 1 ? stop : start * Math.exp(ratio * i);
    }
    return grid;
  }

  var COARSE_GRID = logGrid(SEARCH_MIN, SEARCH_MAX, COARSE_COUNT);

  /*
   * Chi-square gain from adding the four circular-orbit columns
   * [cos*sin(th), cos*cos(th), sin*sin(th), sin*cos(th)] to the weighted
   * five-column null model. qBase spans the null model and residual is the
   * null-model weighted residual; both are computed once per search.
   */
  function profileGain(period, t, sinTheta, cosTheta, invSigma, qBase, residual) {
    var n = t.length;
    var cols = [new Float64Array(n), new Float64Array(n), new Float64Array(n), new Float64Array(n)];
    var scale = TAU / period;
    for (var j = 0; j < n; j++) {
      var phase = scale * t[j];
      var wc = Math.cos(phase) * invSigma[j];
      var ws = Math.sin(phase) * invSigma[j];
      cols[0][j] = wc * sinTheta[j];
      cols[1][j] = wc * cosTheta[j];
      cols[2][j] = ws * sinTheta[j];
      cols[3][j] = ws * cosTheta[j];
    }

    var q = [];
    var gain = 0;
    for (var k = 0; k < 4; k++) {
      var v = cols[k];
      var original = norm(v);
      if (!(original > 0)) continue;
      for (var pass = 0; pass < 2; pass++) {
        for (var i = 0; i < qBase.length; i++) {
          var d0 = dot(qBase[i], v);
          for (var j0 = 0; j0 < n; j0++) v[j0] -= d0 * qBase[i][j0];
        }
        for (var i1 = 0; i1 < q.length; i1++) {
          var d1 = dot(q[i1], v);
          for (var j1 = 0; j1 < n; j1++) v[j1] -= d1 * q[i1][j1];
        }
      }
      var length = norm(v);
      if (length > 1e-12 * original) {
        for (var j2 = 0; j2 < n; j2++) v[j2] /= length;
        q.push(v);
        var projection = dot(v, residual);
        gain += projection * projection;
      }
    }
    return gain;
  }

  function searchPeriod(t, sinTheta, cosTheta, pf, invSigma, y) {
    var n = t.length;
    var z = new Float64Array(n);
    for (var i = 0; i < n; i++) z[i] = y[i] * invSigma[i];

    var tau = new Float64Array(n);
    for (var i2 = 0; i2 < n; i2++) tau[i2] = t[i2] / YEAR_DAYS;

    /* Null design: [sin(th), cos(th), tau*sin(th), tau*cos(th), parallax]. */
    var nullColumns = [];
    for (var k = 0; k < 5; k++) nullColumns.push(new Float64Array(n));
    for (var j = 0; j < n; j++) {
      var w = invSigma[j];
      var s = sinTheta[j];
      var c = cosTheta[j];
      nullColumns[0][j] = s * w;
      nullColumns[1][j] = c * w;
      nullColumns[2][j] = tau[j] * s * w;
      nullColumns[3][j] = tau[j] * c * w;
      nullColumns[4][j] = pf[j] * w;
    }
    var qBase = orthonormalBasis(nullColumns);

    var residual = new Float64Array(z);
    for (var pass = 0; pass < 2; pass++) {
      for (var q = 0; q < qBase.length; q++) {
        var d = dot(qBase[q], residual);
        for (var r = 0; r < n; r++) residual[r] -= d * qBase[q][r];
      }
    }

    var bestCoarse = COARSE_GRID[0];
    var bestGain = -1;
    for (var a = 0; a < COARSE_GRID.length; a++) {
      var gain = profileGain(COARSE_GRID[a], t, sinTheta, cosTheta, invSigma, qBase, residual);
      if (gain > bestGain) {
        bestGain = gain;
        bestCoarse = COARSE_GRID[a];
      }
    }

    var lo = (1 - REFINE_SPAN) * bestCoarse;
    var hi = (1 + REFINE_SPAN) * bestCoarse;
    var best = bestCoarse;
    var bestFineGain = -1;
    for (var b = 0; b < REFINE_COUNT; b++) {
      var candidate = lo + ((hi - lo) * b) / (REFINE_COUNT - 1);
      var fineGain = profileGain(candidate, t, sinTheta, cosTheta, invSigma, qBase, residual);
      if (fineGain > bestFineGain) {
        bestFineGain = fineGain;
        best = candidate;
      }
    }
    return best;
  }

  /* --------------------------------------------------------------------- *
   * Astrometric simulation
   * --------------------------------------------------------------------- */

  function parallaxFactor(time, theta) {
    return Math.sin((TAU * time) / YEAR_DAYS + theta);
  }

  function reflexAmplitudeMas(mass, period) {
    if (mass === 0) return 0; /* also normalises -0 */
    /* Kepler's third law in AU, years and solar masses. */
    var totalMsun = 1 + mass / MJUP_PER_MSUN;
    var periodYears = period / YEAR_DAYS;
    var relativeSemiMajorAu = Math.cbrt(totalMsun * periodYears * periodYears);
    var stellarSemiMajorAu = (relativeSemiMajorAu * (mass / MJUP_PER_MSUN)) / totalMsun;
    return stellarSemiMajorAu * PARALLAX_MAS;
  }

  function requireFinite(options, name, min, max) {
    var value = options[name];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new TypeError(name + ' must be a finite number');
    }
    if (value < min || value > max) {
      throw new RangeError(name + ' must be between ' + min + ' and ' + max);
    }
    return value;
  }

  function round6(value) {
    var rounded = Math.round(value * 1e6) / 1e6;
    return rounded === 0 ? 0 : rounded;
  }

  function nullRow(t, sinTheta, cosTheta, pf) {
    var tau = t / YEAR_DAYS;
    return [sinTheta, cosTheta, tau * sinTheta, tau * cosTheta, pf];
  }

  function simulateSandbox(options) {
    if (options === null || typeof options !== 'object') {
      throw new TypeError('simulateSandbox expects an options object');
    }

    var mass = requireFinite(options, 'mass', 0, 15);
    var period = requireFinite(options, 'period', 120, 1500);
    var ecc = requireFinite(options, 'ecc', 0, 0.75);
    var tilt = options.tilt;
    if (typeof tilt !== 'number' || !Number.isFinite(tilt)) {
      throw new TypeError('tilt must be a finite number of degrees');
    }
    var noise = requireFinite(options, 'noise', 0.03, 0.6);
    var seed = options.seed;
    if (typeof seed !== 'number' || !Number.isSafeInteger(seed)) {
      throw new TypeError('seed must be an integer');
    }

    var rng = createRng(seed);

    /* 96 irregular scan epochs over the 2,009-day mission. */
    var t = new Array(N_SCANS);
    for (var i = 0; i < N_SCANS; i++) t[i] = rng() * 2009;
    t.sort(function (a, b) {
      return a - b;
    });

    var theta = new Array(N_SCANS);
    var sinTheta = new Array(N_SCANS);
    var cosTheta = new Array(N_SCANS);
    var pf = new Array(N_SCANS);
    var sigma = new Array(N_SCANS);
    for (var j = 0; j < N_SCANS; j++) {
      theta[j] = rng() * TAU;
      sinTheta[j] = Math.sin(theta[j]);
      cosTheta[j] = Math.cos(theta[j]);
      pf[j] = parallaxFactor(t[j], theta[j]);
      sigma[j] = noise * (0.8 + 0.4 * rng());
    }

    /* Nuisance astrometry: sky offset, proper motion, parallax. */
    var node = rng() * TAU;
    var cosNode = Math.cos(node);
    var sinNode = Math.sin(node);
    var linear = [8 * gaussian(rng), 8 * gaussian(rng), 8 * gaussian(rng), 8 * gaussian(rng)];
    var phase = rng() * TAU;

    var amplitude = reflexAmplitudeMas(mass, period);
    var compression = Math.cos(tilt * DEG);
    if (Math.abs(compression) < 1e-15) compression = 0;

    var y = new Array(N_SCANS);
    for (var k = 0; k < N_SCANS; k++) {
      /* Eccentric stellar reflex orbit, projected on the sky and then onto
         the scan direction (the columns used by the circular fit below). */
      var xy = keplerXY((TAU * t[k]) / period + phase, ecc);
      var X = xy[0];
      var Y = xy[1];
      var skyX = amplitude * (X * cosNode - Y * compression * sinNode);
      var skyY = amplitude * (X * sinNode + Y * compression * cosNode);
      var orbital = skyX * sinTheta[k] + skyY * cosTheta[k];

      var tau = t[k] / YEAR_DAYS;
      var baseline =
        linear[0] * sinTheta[k] +
        linear[1] * cosTheta[k] +
        linear[2] * tau * sinTheta[k] +
        linear[3] * tau * cosTheta[k] +
        PARALLAX_MAS * pf[k];

      y[k] = baseline + orbital + sigma[k] * gaussian(rng);
    }

    /* Five-column null design for all scans. */
    var A5 = new Array(N_SCANS);
    for (var m = 0; m < N_SCANS; m++) {
      A5[m] = nullRow(t[m], sinTheta[m], cosTheta[m], pf[m]);
    }

    /* Period search uses only the 84 later scans; the earliest 12 stay held out. */
    var nLate = N_SCANS - HELD;
    var tLate = new Array(nLate);
    var sinLate = new Array(nLate);
    var cosLate = new Array(nLate);
    var pfLate = new Array(nLate);
    var invLate = new Array(nLate);
    var yLate = new Array(nLate);
    for (var p = 0; p < nLate; p++) {
      var idx = p + HELD;
      tLate[p] = t[idx];
      sinLate[p] = sinTheta[idx];
      cosLate[p] = cosTheta[idx];
      pfLate[p] = pf[idx];
      invLate[p] = 1 / sigma[idx];
      yLate[p] = y[idx];
    }
    var bestPeriod = searchPeriod(tLate, sinLate, cosLate, pfLate, invLate, yLate);

    /* Circular design at the selected period: columns 5..8 are a, b, f, g. */
    var A9 = new Array(N_SCANS);
    var rate = TAU / bestPeriod;
    for (var q = 0; q < N_SCANS; q++) {
      var phaseQ = rate * t[q];
      var xc = Math.cos(phaseQ);
      var yc = Math.sin(phaseQ);
      var base = A5[q];
      A9[q] = [
        base[0],
        base[1],
        base[2],
        base[3],
        base[4],
        xc * base[0],
        xc * base[1],
        yc * base[0],
        yc * base[1],
      ];
    }

    var A5Late = A5.slice(HELD);
    var A9Late = A9.slice(HELD);
    var fullFit = leastSquares(A9Late, yLate, sigma.slice(HELD));
    var nullFit = leastSquares(A5Late, yLate, sigma.slice(HELD));

    var sqOrbit = 0;
    var sqNull = 0;
    for (var h = 0; h < HELD; h++) {
      var fullPrediction = 0;
      for (var c1 = 0; c1 < 9; c1++) fullPrediction += A9[h][c1] * fullFit.coeff[c1];
      var nullPrediction = 0;
      for (var c2 = 0; c2 < 5; c2++) nullPrediction += A5[h][c2] * nullFit.coeff[c2];
      var errOrbit = fullPrediction - y[h];
      var errNull = nullPrediction - y[h];
      sqOrbit += errOrbit * errOrbit;
      sqNull += errNull * errNull;
    }

    /* Row layout matches experiment.reconstruct:
       [t, theta, measured - fitted null terms, fitted circular orbit, sigma]. */
    var scans = new Array(N_SCANS);
    for (var s = 0; s < N_SCANS; s++) {
      var fittedNull = 0;
      for (var c3 = 0; c3 < 5; c3++) fittedNull += A5[s][c3] * fullFit.coeff[c3];
      var fittedOrbit = 0;
      for (var c4 = 5; c4 < 9; c4++) fittedOrbit += A9[s][c4] * fullFit.coeff[c4];
      scans[s] = [
        round6(t[s]),
        round6(theta[s]),
        round6(y[s] - fittedNull),
        round6(fittedOrbit),
        round6(sigma[s]),
      ];
    }

    // Match transformer.sequence. Residuals are normalized by scan uncertainty.
    const clip = (z) => Math.max(-8, Math.min(8, z));
    const tokens = A9Late.map((row, j) => {
      const k = j + HELD;
      const residual = (coeff) =>
        clip((y[k] - coeff.reduce((total, v, i) => total + v * row[i], 0)) / sigma[k]);
      return [
        Math.cos(rate * t[k]),
        Math.sin(rate * t[k]),
        row[0],
        row[1],
        ...row.slice(5),
        t[k] / 2009 - 0.5,
        residual(nullFit.coeff),
        residual(fullFit.coeff),
        (sigma[k] - 0.3) / 0.2,
      ];
    });
    return {
      phase,
      node,
      tokens,
      period: bestPeriod,
      coeff: [fullFit.coeff[5], fullFit.coeff[6], fullFit.coeff[7], fullFit.coeff[8]],
      scans: scans,
      rms: Math.sqrt(sqOrbit / HELD),
      nullRms: Math.sqrt(sqNull / HELD),
      held: HELD,
      truth: mass > 0 ? period : null,
      amplitude: amplitude,
    };
  }

  return {
    keplerXY: keplerXY,
    simulateSandbox: simulateSandbox,
  };
});
