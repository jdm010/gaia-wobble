"""Thresholds, Wilson intervals and ROC AUC.

The threshold is the m-th largest null score with m = floor(alpha (n + 1)), or
infinity when m = 0. A score is flagged only if it is strictly greater. For
exchangeable scores the false-alarm probability is then at most alpha.
"""

from __future__ import annotations

import math
import numbers
from fractions import Fraction

import numpy as np

DEFAULT_ALPHA = 0.02
WILSON_Z = 1.959963984540054


def _scores(values, name="scores"):
    if values is None or isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a non-empty 1-D numeric sequence")
    try:
        arr = np.asarray(values)
    except Exception as exc:
        raise ValueError(f"{name} must be a non-empty 1-D numeric sequence") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain finite real numbers")
    arr = arr.astype(float, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _labels(values):
    if values is None or isinstance(values, (str, bytes)):
        raise ValueError("labels must be a non-empty 1-D binary sequence")
    try:
        arr = np.asarray(values)
    except Exception as exc:
        raise ValueError("labels must be a non-empty 1-D binary sequence") from exc
    if arr.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if arr.size == 0:
        raise ValueError("labels must not be empty")
    if arr.dtype.kind not in "iufb":
        raise ValueError("labels must contain only 0/1 values")
    arr = arr.astype(float, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("labels must contain only finite values")
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError("labels must contain only 0/1 values")
    return arr.astype(int, copy=False)


def _cut(value, name="cut"):
    if value is None or isinstance(value, (str, bytes, bool, np.bool_)):
        raise ValueError(f"{name} must be a real number (not NaN)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise ValueError(f"{name} must be a real number (not NaN)")
        value = value.item()
    if not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number (not NaN)")
    value = float(value)
    if math.isnan(value):
        raise ValueError(f"{name} must be a real number (not NaN)")
    return value


def _alpha(value):
    if value is None or isinstance(value, (str, bytes, bool, np.bool_)):
        raise ValueError("alpha must be a finite real number in (0, 1)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise ValueError("alpha must be a finite real number in (0, 1)")
        value = value.item()
    if not isinstance(value, numbers.Real):
        raise ValueError("alpha must be a finite real number in (0, 1)")
    value = float(value)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("alpha must be a finite real number in (0, 1)")
    return value


def threshold(null_scores, alpha=DEFAULT_ALPHA):
    """Return the conservative finite-sample order-statistic threshold.

    For ``n`` null controls and false-alarm level ``alpha``, let
    ``m = floor(alpha * (n + 1))``.  The threshold is the ``m``-th largest
    null score; if ``m == 0`` even the largest null score cannot certify the
    requested level, so ``+inf`` is returned.  The result is always a float.
    """
    scores = _scores(null_scores, "null_scores")
    alpha = _alpha(alpha)
    n = scores.size
    # Decimal interpretation of alpha keeps boundary cases (e.g. 0.02 * 50)
    # from slipping just below an integer through binary rounding.
    m = math.floor(Fraction(str(alpha)) * (n + 1))
    if m <= 0:
        return float("inf")
    ordered = np.sort(scores, kind="mergesort")
    return float(ordered[n - m])


def classify(scores, cut):
    """Return booleans flagging scores strictly greater than ``cut``."""
    values = _scores(scores)
    cut = _cut(cut)
    return [bool(score > cut) for score in values]


def _wilson(successes, trials, z=WILSON_Z):
    p = successes / trials
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    margin = float(z) * math.sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials * trials)) / denom
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    if successes == 0:
        low = 0.0
    if successes == trials:
        high = 1.0
    return low, high


def _auc(labels, scores):
    """Rank-based AUC with half credit for tied positive/negative scores."""
    n = labels.size
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    start = 0
    while start < n:
        end = start + 1
        while end < n and scores[order[end]] == scores[order[start]]:
            end += 1
        # 1-based ranks start+1 .. end have mean (start + 1 + end) / 2.
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positives = labels == 1
    pos = int(positives.sum())
    neg = n - pos
    rank_sum = float(ranks[positives].sum())
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def metrics(labels, scores, cut):
    """Compute classification metrics at a strictly-greater threshold.

    Returns a JSON-native dict with ``auc``, ``fpr``, ``tpr``, ``fp``, ``tp``,
    ``neg``, ``pos``, ``fpr_ci`` and ``tpr_ci``.  Confidence intervals are
    95% Wilson score intervals returned as ``[low, high]`` lists.
    """
    y = _labels(labels)
    s = _scores(scores)
    if y.size != s.size:
        raise ValueError("labels and scores must have the same length")
    cut = _cut(cut)
    pos = int(y.sum())
    neg = int(y.size - pos)
    if pos == 0 or neg == 0:
        raise ValueError("labels must include both positives and negatives")

    flagged = s > cut
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fpr = fp / neg
    tpr = tp / pos
    fpr_low, fpr_high = _wilson(fp, neg)
    tpr_low, tpr_high = _wilson(tp, pos)
    return {
        "auc": float(_auc(y, s)),
        "fpr": float(fpr),
        "tpr": float(tpr),
        "fp": fp,
        "tp": tp,
        "neg": neg,
        "pos": pos,
        "fpr_ci": [float(fpr_low), float(fpr_high)],
        "tpr_ci": [float(tpr_low), float(tpr_high)],
    }
