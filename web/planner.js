/*
 * Observation planner.
 *
 * Plain, DOM-free JavaScript. Loading this file defines one browser global:
 *
 *   planVisits(samples, noise, count, startDay) -> {
 *     visits: [{day, gain}, ...],
 *     total, uniform,
 *     curve: [[day, gain], ...]
 *   }
 *
 * Model and assumptions
 * ---------------------
 * - `samples` is the posterior cloud: rows [period, a, b, f, g], with period
 *   and time in days and a, b, f, g in mas. Every row is an equally weighted
 *   circular-orbit draw. At absolute mission day t it predicts the two-axis
 *   stellar displacement (matching web/app.js):
 *
 *       x(t) = a cos(2*pi*t/period) + f sin(2*pi*t/period)
 *       y(t) = b cos(2*pi*t/period) + g sin(2*pi*t/period)
 *
 * - Gaussian-process approximation: the latent displacement curve is treated
 *   as Gaussian. Its covariance is the unbiased (n-1 denominator) sample
 *   covariance of the trajectory vectors [x(t_1), y(t_1), ...], centred on
 *   the sample-mean trajectory. This keeps the nonlinear period spread as
 *   curve scatter instead of linearising around a single period.
 *
 * - A future visit on day t measures both axes with independent Gaussian
 *   noise of standard deviation `noise` mas per axis: N(0, noise^2 I_2).
 *
 * - Candidate visits are startDay + 7*k for k = 1..104, i.e. weekly from
 *   startDay+7 through startDay+728 (the last grid point not after +730).
 *
 * - Expected information gain of a visit, conditioned on earlier visits, is
 *
 *       I(X(t); Y(t) | earlier) = 0.5 log2 det(I_2 + C(t)/noise^2) bits,
 *
 *   where C(t) is the 2x2 conditional covariance of X(t)=(x(t), y(t)).
 *
 * - Greedy selection picks the eligible candidate with maximum gain, then
 *   conditions the full trajectory covariance on that noisy observation.
 *   Visits are at least 28 days apart. Exact ties pick the earliest day.
 *
 * - `total` is the sum of the greedy picks' conditional gains (by the chain
 *   rule this is the joint information gain of those observations).
 * - `uniform` is the joint gain of `count` visits evenly spaced across
 *   [startDay+7, startDay+730], endpoints included (the midpoint for one
 *   visit), evaluated with the same covariance, noise and conditioning.
 * - `curve` lists [day, first-visit gain] for every candidate day.
 * - `visits` and `curve` use absolute mission days; `visits` are in greedy
 *   pick order. All gains are in bits.
 */
(function (global) {
  'use strict';

  var STEP_DAYS = 7;
  var FIRST_OFFSET_DAYS = 7;
  var HORIZON_DAYS = 730;
  var MIN_SEPARATION_DAYS = 28;
  var MAX_VISITS = 5;
  var TAU = 2 * Math.PI;
  var LN2 = Math.LN2;
  var GAIN_TIE_EPS = 1e-12;

  function isFiniteNumber(value) {
    return typeof value === 'number' && Number.isFinite(value);
  }

  function validate(samples, noise, count, startDay) {
    if (!Array.isArray(samples)) {
      throw new TypeError('planVisits: samples must be an array of [period, a, b, f, g] rows');
    }
    if (samples.length < 2) {
      throw new RangeError('planVisits: at least two posterior samples are required');
    }
    for (var i = 0; i < samples.length; i++) {
      var row = samples[i];
      if (row === null || typeof row !== 'object' || row.length !== 5) {
        throw new TypeError('planVisits: sample ' + i + ' must have 5 values');
      }
      for (var j = 0; j < 5; j++) {
        if (!isFiniteNumber(row[j])) {
          throw new TypeError(
            'planVisits: sample ' + i + ' value ' + j + ' must be a finite number',
          );
        }
      }
      if (!(row[0] > 0)) {
        throw new RangeError('planVisits: sample ' + i + ' period must be positive');
      }
    }
    if (!isFiniteNumber(noise) || !(noise > 0)) {
      throw new RangeError('planVisits: noise must be a positive finite number');
    }
    var variance = noise * noise;
    if (!(variance > 0) || !Number.isFinite(variance) || !Number.isFinite(1 / variance)) {
      throw new RangeError('planVisits: noise is outside the numerically representable range');
    }
    if (!Number.isInteger(count) || count < 1 || count > MAX_VISITS) {
      throw new RangeError('planVisits: count must be an integer from 1 to 5');
    }
    if (!isFiniteNumber(startDay) || !Number.isFinite(startDay + HORIZON_DAYS)) {
      throw new RangeError('planVisits: startDay must be a finite number');
    }
    return variance;
  }

  function candidateDays(startDay) {
    var days = [];
    for (var offset = FIRST_OFFSET_DAYS; offset <= HORIZON_DAYS; offset += STEP_DAYS) {
      days.push(startDay + offset);
    }
    return days;
  }

  function uniformDays(startDay, count) {
    var first = startDay + FIRST_OFFSET_DAYS;
    var last = startDay + HORIZON_DAYS;
    var days = new Array(count);
    if (count === 1) {
      days[0] = 0.5 * (first + last);
      return days;
    }
    for (var i = 0; i < count; i++) {
      days[i] = first + (last - first) * (i / (count - 1));
    }
    days[0] = first;
    days[count - 1] = last;
    return days;
  }

  /*
   * Sample covariance of the 2D displacement trajectories at `days`.
   * Row/column 2*j is x(day_j), 2*j+1 is y(day_j). Returns a dense,
   * row-major dim x dim Float64Array with dim = 2 * days.length.
   */
  function trajectoryCovariance(samples, days) {
    var n = samples.length;
    var m = days.length;
    var dim = 2 * m;
    var X = new Float64Array(n * dim);
    var i, j, r, c;

    for (i = 0; i < n; i++) {
      var row = samples[i];
      var period = row[0];
      var a = row[1],
        b = row[2],
        f = row[3],
        g = row[4];
      var base = i * dim;
      for (j = 0; j < m; j++) {
        var phase = (TAU * days[j]) / period;
        var co = Math.cos(phase);
        var si = Math.sin(phase);
        X[base + 2 * j] = a * co + f * si;
        X[base + 2 * j + 1] = b * co + g * si;
      }
    }

    // Anchor at the first trajectory before centring: identical draws then
    // have exactly zero scatter, and a common trajectory offset cancels
    // before it can lose precision. The covariance is mathematically the
    // usual unbiased sample covariance.
    var anchor = X.slice(0, dim);
    for (i = 0; i < n; i++) {
      var base2 = i * dim;
      for (c = 0; c < dim; c++) X[base2 + c] -= anchor[c];
    }

    var mean = new Float64Array(dim);
    for (i = 1; i < n; i++) {
      var rowBase = i * dim;
      for (c = 0; c < dim; c++) mean[c] += X[rowBase + c];
    }
    for (c = 0; c < dim; c++) mean[c] /= n;

    for (i = 0; i < n; i++) {
      var base3 = i * dim;
      for (c = 0; c < dim; c++) X[base3 + c] -= mean[c];
    }

    var K = new Float64Array(dim * dim);
    for (i = 0; i < n; i++) {
      var trajBase = i * dim;
      for (r = 0; r < dim; r++) {
        var xr = X[trajBase + r];
        if (xr === 0) continue;
        var kBase = r * dim;
        for (c = 0; c < dim; c++) K[kBase + c] += xr * X[trajBase + c];
      }
    }
    var denominator = n - 1;
    for (r = 0; r < K.length; r++) {
      K[r] /= denominator;
      if (!Number.isFinite(K[r])) {
        throw new RangeError('planVisits: samples produce a non-finite covariance');
      }
    }
    return K;
  }

  /*
   * Eigendecomposition of a symmetric 2x2 conditional covariance block.
   * Returns normalised eigenvalues (multiply by `scale` for mas^2), the
   * scale itself, and the orthogonal eigenvectors (cos, sin) / (-sin, cos).
   */
  function blockSpectrum(cxx, cyy, cxy) {
    var scale = Math.max(Math.abs(cxx), Math.abs(cyy), Math.abs(cxy));
    if (!(scale > 0)) {
      return { scale: 0, high: 0, low: 0, cos: 1, sin: 0 };
    }
    var xx = cxx / scale;
    var yy = cyy / scale;
    var xy = cxy / scale;
    var theta = 0.5 * Math.atan2(2 * xy, xx - yy);
    var co = Math.cos(theta);
    var si = Math.sin(theta);
    var high = xx * co * co + 2 * xy * co * si + yy * si * si;
    var low = xx * si * si - 2 * xy * co * si + yy * co * co;
    if (!(high > 0)) high = 0;
    if (!(low > 0)) low = 0;
    return { scale: scale, high: high, low: low, cos: co, sin: si };
  }

  /* log(1 + mantissa * scale / variance), avoiding ratio overflow. */
  function logOnePlusProduct(mantissa, scale, variance) {
    if (!(mantissa > 0) || !(scale > 0)) return 0;
    var value = mantissa * scale;
    if (value === 0) return 0;
    var ratio = value / variance;
    if (ratio > 0 && Number.isFinite(ratio)) return Math.log1p(ratio);
    if (ratio === Infinity) {
      return Math.log(mantissa) + Math.log(scale) - Math.log(variance);
    }
    return 0;
  }

  /* EIG in bits for observing the 2D block of candidate j. */
  function blockGain(K, dim, j, variance) {
    var i = 2 * j;
    var spec = blockSpectrum(K[i * dim + i], K[(i + 1) * dim + i + 1], K[i * dim + i + 1]);
    if (!(spec.high > 0) && !(spec.low > 0)) return 0;
    var gain =
      (0.5 *
        (logOnePlusProduct(spec.high, spec.scale, variance) +
          logOnePlusProduct(spec.low, spec.scale, variance))) /
      LN2;
    return gain > 0 ? gain : 0;
  }

  /*
   * Condition K on observing candidate `j` with isotropic variance.
   *
   * Writing the 2x2 block as C = V diag(lambda_1, lambda_2) V^T, the
   * Gaussian conditioning update is
   *
   *   K <- K - sum_k (K[:, j-block] v_k)(K[:, j-block] v_k)^T
   *                    / (lambda_k + variance).
   *
   * This spectral form is symmetric and avoids inverting a nearly singular
   * 2x2 matrix when the prior variance is large compared with the noise.
   */
  function conditionOnVisit(K, dim, j, variance) {
    var i = 2 * j;
    var spec = blockSpectrum(K[i * dim + i], K[(i + 1) * dim + i + 1], K[i * dim + i + 1]);
    if (!(spec.scale > 0)) return;

    var lambda1 = spec.high * spec.scale;
    var lambda2 = spec.low * spec.scale;
    var inv1 = 1 / (lambda1 + variance);
    var inv2 = 1 / (lambda2 + variance);
    var co = spec.cos,
      si = spec.sin;

    var w1 = new Float64Array(dim);
    var w2 = new Float64Array(dim);
    var r, c;
    for (r = 0; r < dim; r++) {
      var c0 = K[r * dim + i];
      var c1 = K[r * dim + i + 1];
      w1[r] = c0 * co + c1 * si;
      w2[r] = -c0 * si + c1 * co;
    }
    for (r = 0; r < dim; r++) {
      var a1 = w1[r] * inv1;
      var a2 = w2[r] * inv2;
      if (a1 === 0 && a2 === 0) continue;
      var base = r * dim;
      for (c = 0; c < dim; c++) {
        K[base + c] -= a1 * w1[c] + a2 * w2[c];
      }
    }
  }

  function tooCloseToSelected(j, selected) {
    for (var s = 0; s < selected.length; s++) {
      if (Math.abs(j - selected[s]) * STEP_DAYS < MIN_SEPARATION_DAYS - 1e-9) {
        return true;
      }
    }
    return false;
  }

  /* Joint gain of an ordered set of visits (same model and conditioning). */
  function sequenceGain(samples, days, variance) {
    var K = trajectoryCovariance(samples, days);
    var dim = 2 * days.length;
    var total = 0;
    for (var j = 0; j < days.length; j++) {
      total += blockGain(K, dim, j, variance);
      if (j + 1 < days.length) conditionOnVisit(K, dim, j, variance);
    }
    return total;
  }

  /**
   * Plan future two-axis displacement visits under a Gaussian trajectory model.
   *
   * @param {Array<Array<number>>} samples Posterior rows [period, a, b, f, g].
   * @param {number} noise Measurement standard deviation in mas per axis.
   * @param {number} count Integer number of visits, 1 through 5.
   * @param {number} startDay Current absolute mission day.
   * @returns {{visits: Array<{day:number,gain:number}>, total:number,
   *            uniform:number, curve: Array<[number,number]>}}
   *          Visits and curve days are absolute; gains, total and uniform are bits.
   */
  function planVisits(samples, noise, count, startDay) {
    var variance = validate(samples, noise, count, startDay);
    var days = candidateDays(startDay);
    var slotCount = days.length;
    var dim = 2 * slotCount;
    var prior = trajectoryCovariance(samples, days);
    var conditional = prior.slice();

    var curve = new Array(slotCount);
    for (var j = 0; j < slotCount; j++) {
      curve[j] = [days[j], blockGain(prior, dim, j, variance)];
    }

    var selected = [];
    var visits = [];
    var total = 0;
    for (var step = 0; step < count; step++) {
      var bestIndex = -1;
      var bestGain = -1;
      for (var cand = 0; cand < slotCount; cand++) {
        if (tooCloseToSelected(cand, selected)) continue;
        var gain = blockGain(conditional, dim, cand, variance);
        if (bestIndex < 0 || gain > bestGain + GAIN_TIE_EPS) {
          bestIndex = cand;
          bestGain = gain;
        }
      }
      visits.push({ day: days[bestIndex], gain: bestGain });
      total += bestGain;
      selected.push(bestIndex);
      if (step + 1 < count) conditionOnVisit(conditional, dim, bestIndex, variance);
    }

    var uniform = sequenceGain(samples, uniformDays(startDay, count), variance);
    return { visits: visits, total: total, uniform: uniform, curve: curve };
  }

  global.planVisits = planVisits;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { planVisits: planVisits };
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
