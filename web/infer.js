/*
 * Plain-JS browser inference for the trained TinyTransformer (transformer.pt).
 *
 * Load web/weights.js first (it defines `neuralWeights`), then:
 *
 *     const p = classifySequence(tokens);
 *
 * `tokens` is the 84 x 12 array of raw, unstandardised per-scan features from
 * transformer.sequence(data, period). Standardisation, the CLS-pooled
 * norm-first encoder (exact GELU, multi-head self-attention), final LayerNorm,
 * linear head and sigmoid are reproduced here with no dependencies.
 */
(function (global) {
  'use strict';

  function loadWeights() {
    if (typeof neuralWeights !== 'undefined') return neuralWeights;
    if (typeof require === 'function') {
      try {
        return require('./weights.js');
      } catch (err) {
        /* fall through */
      }
    }
    if (global && global.neuralWeights) return global.neuralWeights;
    throw new Error('neuralWeights is not loaded; include weights.js before infer.js');
  }

  function vector(values, expected, name) {
    if (!values || values.length !== expected) {
      throw new Error('weights: bad vector ' + name);
    }
    var out = new Float64Array(expected);
    for (var i = 0; i < expected; i++) out[i] = values[i];
    return out;
  }

  function matrix(rows, expectedRows, expectedCols, name) {
    if (!rows || rows.length !== expectedRows) {
      throw new Error('weights: bad matrix ' + name);
    }
    var out = new Float64Array(expectedRows * expectedCols);
    for (var r = 0; r < expectedRows; r++) {
      var row = rows[r];
      if (!row || row.length !== expectedCols) {
        throw new Error('weights: bad matrix row ' + name + '[' + r + ']');
      }
      var base = r * expectedCols;
      for (var c = 0; c < expectedCols; c++) out[base + c] = row[c];
    }
    return out;
  }

  var weights = loadWeights();
  var cfg = weights.config || {};
  var IN = cfg.inDim,
    D = cfg.dModel,
    HEADS = cfg.nHead,
    FF = cfg.dimFf;
  var SEQ = cfg.seqLen,
    LAYERS = cfg.layers;
  if (IN !== 12 || D !== 32 || HEADS !== 4 || FF !== 64 || SEQ !== 84 || LAYERS !== 2) {
    throw new Error('weights: unsupported transformer configuration');
  }
  var HD = D / HEADS;
  var LN_EPS = typeof cfg.layerNormEps === 'number' ? cfg.layerNormEps : 1e-5;

  var mean = vector(weights.mean, IN, 'mean');
  var std = vector(weights.std, IN, 'std');
  var cls = vector(weights.cls, D, 'cls');
  var inW = matrix(weights.inProj.weight, D, IN, 'inProj.weight');
  var inB = vector(weights.inProj.bias, D, 'inProj.bias');

  var layers = [];
  for (var li = 0; li < LAYERS; li++) {
    var src = weights.layers[li];
    layers.push({
      qkvW: matrix(src.attn.inProjWeight, 3 * D, D, 'attn.inProjWeight'),
      qkvB: vector(src.attn.inProjBias, 3 * D, 'attn.inProjBias'),
      outW: matrix(src.attn.outProjWeight, D, D, 'attn.outProjWeight'),
      outB: vector(src.attn.outProjBias, D, 'attn.outProjBias'),
      ff1W: matrix(src.linear1.weight, FF, D, 'linear1.weight'),
      ff1B: vector(src.linear1.bias, FF, 'linear1.bias'),
      ff2W: matrix(src.linear2.weight, D, FF, 'linear2.weight'),
      ff2B: vector(src.linear2.bias, D, 'linear2.bias'),
      norm1W: vector(src.norm1.weight, D, 'norm1.weight'),
      norm1B: vector(src.norm1.bias, D, 'norm1.bias'),
      norm2W: vector(src.norm2.weight, D, 'norm2.weight'),
      norm2B: vector(src.norm2.bias, D, 'norm2.bias'),
    });
  }
  var finalNormW = vector(weights.norm.weight, D, 'norm.weight');
  var finalNormB = vector(weights.norm.bias, D, 'norm.bias');
  var headW = vector(weights.head.weight, D, 'head.weight');
  var headB = weights.head.bias;

  /* Applies y = x W^T + b to n row vectors (x is n x cols, output n x rows). */
  function linear(x, n, rows, cols, w, b) {
    var out = new Float64Array(n * rows);
    for (var t = 0; t < n; t++) {
      var xBase = t * cols;
      var yBase = t * rows;
      for (var o = 0; o < rows; o++) {
        var sum = b[o];
        var wBase = o * cols;
        for (var c = 0; c < cols; c++) sum += w[wBase + c] * x[xBase + c];
        out[yBase + o] = sum;
      }
    }
    return out;
  }

  function layerNorm(x, n, w, b) {
    var out = new Float64Array(n * D);
    for (var t = 0; t < n; t++) {
      var base = t * D;
      var sum = 0;
      for (var j = 0; j < D; j++) sum += x[base + j];
      var mu = sum / D;
      var sq = 0;
      for (var k = 0; k < D; k++) {
        var diff = x[base + k] - mu;
        sq += diff * diff;
      }
      var inv = 1 / Math.sqrt(sq / D + LN_EPS);
      for (var m = 0; m < D; m++) {
        out[base + m] = (x[base + m] - mu) * inv * w[m] + b[m];
      }
    }
    return out;
  }

  /* Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))). */
  var INV_SQRT2 = 0.70710678118654752440084436210485;

  function erf(x) {
    var z = Math.abs(x);
    var t = 1 / (1 + 0.5 * z);
    var r =
      t *
      Math.exp(
        -z * z -
          1.26551223 +
          t *
            (1.00002368 +
              t *
                (0.37409196 +
                  t *
                    (0.09678418 +
                      t *
                        (-0.18628806 +
                          t *
                            (0.27886807 +
                              t *
                                (-1.13520398 +
                                  t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
      );
    return x >= 0 ? 1 - r : r - 1;
  }

  function geluInPlace(x) {
    for (var i = 0; i < x.length; i++) {
      var v = x[i];
      x[i] = 0.5 * v * (1 + erf(v * INV_SQRT2));
    }
  }

  /* Multi-head self-attention over qkv = [Q | K | V] per token. */
  function attention(qkv, n) {
    var out = new Float64Array(n * D);
    var stride = 3 * D;
    var scale = 1 / Math.sqrt(HD);
    var scores = new Float64Array(n);
    for (var h = 0; h < HEADS; h++) {
      var off = h * HD;
      for (var i = 0; i < n; i++) {
        var qBase = i * stride + off;
        var maxScore = -Infinity;
        for (var j = 0; j < n; j++) {
          var kBase = j * stride + D + off;
          var dot = 0;
          for (var k = 0; k < HD; k++) dot += qkv[qBase + k] * qkv[kBase + k];
          dot *= scale;
          scores[j] = dot;
          if (dot > maxScore) maxScore = dot;
        }
        var denom = 0;
        for (var j2 = 0; j2 < n; j2++) {
          var ex = Math.exp(scores[j2] - maxScore);
          scores[j2] = ex;
          denom += ex;
        }
        var invDenom = 1 / denom;
        var outBase = i * D + off;
        for (var d = 0; d < HD; d++) {
          var acc = 0;
          for (var j3 = 0; j3 < n; j3++) {
            acc += scores[j3] * qkv[j3 * stride + 2 * D + off + d];
          }
          out[outBase + d] = acc * invDenom;
        }
      }
    }
    return out;
  }

  function addInPlace(a, b) {
    for (var i = 0; i < a.length; i++) a[i] += b[i];
  }

  function sigmoid(z) {
    if (z >= 0) return 1 / (1 + Math.exp(-z));
    var e = Math.exp(z);
    return e / (1 + e);
  }

  function validate(tokens) {
    if (tokens === null || typeof tokens !== 'object' || tokens.length !== SEQ) {
      throw new TypeError('classifySequence expects a ' + SEQ + ' x ' + IN + ' array');
    }
    for (var i = 0; i < SEQ; i++) {
      var row = tokens[i];
      if (row === null || typeof row !== 'object' || row.length !== IN) {
        throw new RangeError('classifySequence: token row ' + i + ' must have ' + IN + ' features');
      }
      for (var j = 0; j < IN; j++) {
        var v = row[j];
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          throw new TypeError(
            'classifySequence: token [' + i + '][' + j + '] is not a finite number',
          );
        }
      }
    }
  }

  /**
   * Probability in (0, 1) that a system has an orbiting companion.
   *
   * @param {Array<Array<number>>} tokens 84 x 12 raw features from sequence().
   * @returns {number} sigmoid(logit) from the trained transformer.
   */
  function classifySequence(tokens) {
    validate(tokens);

    // Standardise tokens as training did (float32 arithmetic). The CLS token
    // is a learned embedding and bypasses input projection and standardisation.
    var tokIn = new Float64Array(SEQ * IN);
    for (var t = 0; t < SEQ; t++) {
      var row = tokens[t];
      var off = t * IN;
      for (var c = 0; c < IN; c++) {
        tokIn[off + c] = Math.fround((Math.fround(row[c]) - mean[c]) / std[c]);
      }
    }

    var N = SEQ + 1;
    var projected = linear(tokIn, SEQ, D, IN, inW, inB);
    var h = new Float64Array(N * D);
    h.set(cls, 0);
    h.set(projected, D);

    for (var l = 0; l < LAYERS; l++) {
      var layer = layers[l];
      var normed = layerNorm(h, N, layer.norm1W, layer.norm1B);
      var qkv = linear(normed, N, 3 * D, D, layer.qkvW, layer.qkvB);
      var ctx = attention(qkv, N);
      var attn = linear(ctx, N, D, D, layer.outW, layer.outB);
      addInPlace(h, attn);

      var normed2 = layerNorm(h, N, layer.norm2W, layer.norm2B);
      var ff = linear(normed2, N, FF, D, layer.ff1W, layer.ff1B);
      geluInPlace(ff);
      var ffOut = linear(ff, N, D, FF, layer.ff2W, layer.ff2B);
      addInPlace(h, ffOut);
    }

    var finalH = layerNorm(h, N, finalNormW, finalNormB);
    var logit = headB;
    for (var d = 0; d < D; d++) logit += finalH[d] * headW[d];
    return sigmoid(logit);
  }

  global.classifySequence = classifySequence;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { classifySequence: classifySequence };
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
