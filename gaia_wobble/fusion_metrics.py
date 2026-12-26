"""Detection and classification metrics for the sensor-fusion experiment.

``summarize`` sets each threshold on calibration rows and scores the test rows
per model, sensor subset and background. ``paired_bootstrap`` compares two
detectors by resampling whole test stars, then triplets within each star.
``LogisticBaseline`` is the classical comparison.

Outputs contain only JSON types. A rate with a zero denominator is ``None``.
A threshold of infinity is reported as ``None`` with an ``*_infinite`` flag.
"Called planet" means both scores are strictly above their thresholds.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping

import numpy as np

from gaia_wobble import transfer_metrics as tm

DEFAULT_ALPHA = tm.DEFAULT_ALPHA
DARK_ALPHA = 0.05

SUBSETS = ("A", "AP", "AV", "APV", "AVW", "APVW")
MODELS = ("network", "classical")
BACKGROUNDS = ("quiet", "activity", "instrument")
SUMMARY_BACKGROUNDS = ("all",) + BACKGROUNDS
SPLITS = ("cal", "test")
SYSTEMS = ("none", "planet", "twin")
REQUIRED_FIELDS = (
    "split",
    "source",
    "background",
    "triplet",
    "system",
    "subset",
    "model",
    "detect",
    "dark",
)
KEY_FIELDS = ("split", "source", "background", "triplet", "system", "subset", "model")

BOOTSTRAP_METRICS = (
    "detect_tpr",
    "detect_tpr_planet",
    "detect_tpr_twin",
    "detect_fpr",
    "typing_auc_all",
    "typing_auc_detected",
    "called_planet_planet",
    "called_planet_twin",
    "called_planet_none",
)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _finite_score(value, name, where):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{where}: {name} must be a finite real number, got {value!r}")
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise ValueError(f"{where}: {name} must be a real scalar, not an array")
        value = value.item()
    if isinstance(value, (str, bytes)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{where}: {name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{where}: {name} must be finite (no NaN or inf), got {value!r}")
    return out


def _validate_rows(rows):
    """Return normalised copies of ``rows`` or raise ValueError with row context."""
    if rows is None or isinstance(rows, (str, bytes, Mapping)):
        raise ValueError("rows must be a non-empty sequence of row dicts")
    try:
        rows_list = list(rows)
    except TypeError as exc:
        raise ValueError("rows must be a non-empty sequence of row dicts") from exc
    if not rows_list:
        raise ValueError("rows must not be empty")

    out = []
    seen = {}
    for index, row in enumerate(rows_list):
        where = f"row {index}"
        if not isinstance(row, Mapping):
            raise ValueError(f"{where}: each row must be a dict, got {type(row).__name__}")
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise ValueError(f"{where}: missing required field(s): {', '.join(missing)}")

        split = row["split"]
        if not isinstance(split, str) or split not in SPLITS:
            raise ValueError(f"{where}: invalid split {split!r}; expected one of {SPLITS}")
        system = row["system"]
        if not isinstance(system, str) or system not in SYSTEMS:
            raise ValueError(f"{where}: invalid system {system!r}; expected one of {SYSTEMS}")
        background = row["background"]
        if not isinstance(background, str) or background not in BACKGROUNDS:
            raise ValueError(
                f"{where}: invalid background {background!r}; expected one of {BACKGROUNDS}"
            )
        subset = row["subset"]
        if not isinstance(subset, str) or subset not in SUBSETS:
            raise ValueError(f"{where}: invalid subset {subset!r}; expected one of {SUBSETS}")
        model = row["model"]
        if not isinstance(model, str) or model not in MODELS:
            raise ValueError(f"{where}: invalid model {model!r}; expected one of {MODELS}")

        source = row["source"]
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{where}: source must be a non-empty string, got {source!r}")
        triplet = row["triplet"]
        if isinstance(triplet, (bool, np.bool_)) or not isinstance(triplet, numbers.Integral):
            raise ValueError(f"{where}: triplet must be an integer, got {triplet!r}")
        triplet = int(triplet)

        detect = _finite_score(row["detect"], "detect", where)
        dark = _finite_score(row["dark"], "dark", where)

        normalised = {
            "split": split,
            "source": source,
            "background": background,
            "triplet": triplet,
            "system": system,
            "subset": subset,
            "model": model,
            "detect": detect,
            "dark": dark,
        }
        key = tuple(normalised[field] for field in KEY_FIELDS)
        if key in seen:
            key_text = ", ".join(f"{field}={normalised[field]!r}" for field in KEY_FIELDS)
            raise ValueError(
                f"{where}: duplicate row for key ({key_text}); first seen at row {seen[key]}"
            )
        seen[key] = index
        out.append(normalised)
    return out


def _cut_json(cut):
    value = float(cut)
    return value if math.isfinite(value) else None


def _cut_infinite(cut):
    return not math.isfinite(float(cut))


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------


def _rate_ci(count, total):
    if total <= 0:
        return None, None
    low, high = tm._wilson(int(count), int(total))
    return float(count) / float(total), [float(low), float(high)]


def _system_rate(rows, cut):
    total = len(rows)
    tp = sum(1 for row in rows if row["detect"] > cut)
    rate, ci = _rate_ci(tp, total)
    return {"pos": int(total), "tp": int(tp), "tpr": rate, "tpr_ci": ci}


def _typing_auc(planets, twins):
    if not planets or not twins:
        return None
    labels = np.array([1] * len(planets) + [0] * len(twins), dtype=int)
    scores = np.array(
        [row["dark"] for row in planets] + [row["dark"] for row in twins], dtype=float
    )
    return float(tm._auc(labels, scores))


def _background_block(rows, cut, dark_cut):
    none_rows = [row for row in rows if row["system"] == "none"]
    planet_rows = [row for row in rows if row["system"] == "planet"]
    twin_rows = [row for row in rows if row["system"] == "twin"]
    companion_rows = planet_rows + twin_rows

    planet_block = _system_rate(planet_rows, cut)
    twin_block = _system_rate(twin_rows, cut)
    tp_all = planet_block["tp"] + twin_block["tp"]
    pos_all = planet_block["pos"] + twin_block["pos"]
    fp = sum(1 for row in none_rows if row["detect"] > cut)
    neg = len(none_rows)

    if companion_rows and none_rows:
        # Reuse transfer_metrics.metrics when both classes are present.
        labels = [0 if row["system"] == "none" else 1 for row in rows]
        scores = [row["detect"] for row in rows]
        core = tm.metrics(labels, scores, cut)
        tpr, tpr_ci = core["tpr"], core["tpr_ci"]
        fpr, fpr_ci = core["fpr"], core["fpr_ci"]
        auc = core["auc"]
        tp_all, pos_all, fp, neg = core["tp"], core["pos"], core["fp"], core["neg"]
    else:
        tpr, tpr_ci = _rate_ci(tp_all, pos_all)
        fpr, fpr_ci = _rate_ci(fp, neg)
        auc = None

    detection = {
        "cut": _cut_json(cut),
        "cut_infinite": _cut_infinite(cut),
        "pos": int(pos_all),
        "tp": int(tp_all),
        "tpr": None if tpr is None else float(tpr),
        "tpr_ci": None if tpr_ci is None else [float(tpr_ci[0]), float(tpr_ci[1])],
        "planet": planet_block,
        "twin": twin_block,
        "neg": int(neg),
        "fp": int(fp),
        "fpr": None if fpr is None else float(fpr),
        "fpr_ci": None if fpr_ci is None else [float(fpr_ci[0]), float(fpr_ci[1])],
        "auc": None if auc is None else float(auc),
    }

    detected_planets = [row for row in planet_rows if row["detect"] > cut]
    detected_twins = [row for row in twin_rows if row["detect"] > cut]
    typing = {
        "dark_cut": _cut_json(dark_cut),
        "dark_cut_infinite": _cut_infinite(dark_cut),
        "all": {
            "pos": len(planet_rows),
            "neg": len(twin_rows),
            "auc": _typing_auc(planet_rows, twin_rows),
        },
        "detected": {
            "pos": len(detected_planets),
            "neg": len(detected_twins),
            "auc": _typing_auc(detected_planets, detected_twins),
        },
    }

    def call_block(system_rows):
        total = len(system_rows)
        called = sum(1 for row in system_rows if row["detect"] > cut and row["dark"] > dark_cut)
        rate, ci = _rate_ci(called, total)
        return {
            "called_planet": int(called),
            "total": int(total),
            "rate": rate,
            "ci": ci,
        }

    end_to_end = {
        "planet": call_block(planet_rows),
        "twin": call_block(twin_rows),
        "none": call_block(none_rows),
    }

    return {"detection": detection, "typing": typing, "end_to_end": end_to_end}


def summarize(rows, alpha=DEFAULT_ALPHA):
    """Summarise detection, typing and end-to-end rates per (model, subset).

    Detection cut per (model, subset) is ``transfer_metrics.threshold`` applied
    to calibration ``none`` detect scores (backgrounds pooled).  The dark cut is
    the same threshold at ``DARK_ALPHA = 0.05`` applied to calibration twins'
    dark scores.  Both decisions are strict ``>``.  See the module docstring for
    the exact output schema.
    """
    validated = _validate_rows(rows)
    alpha = tm._alpha(alpha)

    cal_by_cell = {}
    test_by_cell = {}
    for row in validated:
        cell = (row["model"], row["subset"])
        if row["split"] == "cal":
            cal_by_cell.setdefault(cell, []).append(row)
        else:
            test_by_cell.setdefault(cell, []).append(row)
    if not test_by_cell:
        raise ValueError("summarize requires at least one test row")

    ordered_cells = sorted(test_by_cell, key=lambda c: (MODELS.index(c[0]), SUBSETS.index(c[1])))
    cells_out = []
    for cell in ordered_cells:
        model, subset = cell
        cal_rows = cal_by_cell.get(cell, [])
        if not cal_rows:
            raise ValueError(f"no calibration rows for model={model!r}, subset={subset!r}")
        none_detect = [row["detect"] for row in cal_rows if row["system"] == "none"]
        twin_dark = [row["dark"] for row in cal_rows if row["system"] == "twin"]
        if not none_detect:
            raise ValueError(f"no calibration 'none' rows for model={model!r}, subset={subset!r}")
        if not twin_dark:
            raise ValueError(f"no calibration 'twin' rows for model={model!r}, subset={subset!r}")

        cut = tm.threshold(none_detect, alpha)
        dark_cut = tm.threshold(twin_dark, DARK_ALPHA)

        test_rows = test_by_cell[cell]
        blocks = {}
        for background in SUMMARY_BACKGROUNDS:
            if background == "all":
                bg_rows = test_rows
            else:
                bg_rows = [row for row in test_rows if row["background"] == background]
            blocks[background] = _background_block(bg_rows, cut, dark_cut)

        cal_counts = {
            system: sum(1 for row in cal_rows if row["system"] == system) for system in SYSTEMS
        }
        cells_out.append(
            {
                "model": model,
                "subset": subset,
                "calibration": cal_counts,
                "detect_cut": _cut_json(cut),
                "detect_cut_infinite": _cut_infinite(cut),
                "dark_cut": _cut_json(dark_cut),
                "dark_cut_infinite": _cut_infinite(dark_cut),
                "test": blocks,
            }
        )

    return {"alpha": float(alpha), "dark_alpha": float(DARK_ALPHA), "cells": cells_out}


# ---------------------------------------------------------------------------
# paired_bootstrap
# ---------------------------------------------------------------------------


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _seed_value(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"seed must be a non-negative integer, got {value!r}")
    value = int(value)
    if value < 0:
        raise ValueError(f"seed must be a non-negative integer, got {value!r}")
    return value


def _cell_cuts(validated, model, subset):
    none_detect = [
        row["detect"]
        for row in validated
        if row["split"] == "cal"
        and row["model"] == model
        and row["subset"] == subset
        and row["system"] == "none"
    ]
    twin_dark = [
        row["dark"]
        for row in validated
        if row["split"] == "cal"
        and row["model"] == model
        and row["subset"] == subset
        and row["system"] == "twin"
    ]
    if not none_detect:
        raise ValueError(f"no calibration 'none' rows for model={model!r}, subset={subset!r}")
    if not twin_dark:
        raise ValueError(f"no calibration 'twin' rows for model={model!r}, subset={subset!r}")
    return tm.threshold(none_detect, DEFAULT_ALPHA), tm.threshold(twin_dark, DARK_ALPHA)


def _bootstrap_stat(metric, detect, dark, cut, dark_cut):
    """Sufficient statistics over all test triplets for one cell.

    A linear metric is ``(hits, trials)`` vectors over triplets.  An AUC metric
    is ``(credit, n_planet, n_twin)`` where ``credit[i, j]`` is the half-credit
    comparison of planet i's dark score against twin j's dark score, so that
    for triplet multiplicities ``c`` the AUC is
    ``(c @ credit @ c) / ((c @ n_planet) * (c @ n_twin))``.
    """
    flagged = detect > cut
    called = flagged & (dark > dark_cut)
    t = detect.shape[0]
    if metric == "detect_tpr":
        return (
            "linear",
            flagged[:, 1].astype(float) + flagged[:, 2].astype(float),
            np.full(t, 2.0),
        )
    if metric == "detect_tpr_planet":
        return ("linear", flagged[:, 1].astype(float), np.ones(t))
    if metric == "detect_tpr_twin":
        return ("linear", flagged[:, 2].astype(float), np.ones(t))
    if metric == "detect_fpr":
        return ("linear", flagged[:, 0].astype(float), np.ones(t))
    if metric == "called_planet_planet":
        return ("linear", called[:, 1].astype(float), np.ones(t))
    if metric == "called_planet_twin":
        return ("linear", called[:, 2].astype(float), np.ones(t))
    if metric == "called_planet_none":
        return ("linear", called[:, 0].astype(float), np.ones(t))

    # Typing AUC: planet i (dark) vs twin j (dark), half credit for exact ties.
    planet_dark = dark[:, 1]
    twin_dark = dark[:, 2]
    credit = (planet_dark[:, None] > twin_dark[None, :]).astype(float) + 0.5 * (
        planet_dark[:, None] == twin_dark[None, :]
    ).astype(float)
    if metric == "typing_auc_all":
        return ("auc", credit, np.ones(t), np.ones(t))
    # typing_auc_detected: only companions with detect > cut enter the ranking.
    mask = flagged[:, 1][:, None] & flagged[:, 2][None, :]
    return (
        "auc",
        credit * mask.astype(float),
        flagged[:, 1].astype(float),
        flagged[:, 2].astype(float),
    )


def _evaluate_stats(stat, counts):
    """Evaluate one cell for a batch of replicates (rows of triplet counts)."""
    m = counts.shape[0]
    if stat[0] == "linear":
        _, hits, trials = stat
        numerator = counts @ hits
        denominator = counts @ trials
    else:
        _, credit, n_planet, n_twin = stat
        numerator = np.empty(m, dtype=float)
        # Chunk replicates to bound the (batch x triplets x triplets) work array.
        total = counts.shape[1]
        batch = max(1, min(m, 2_000_000 // max(total, 1)))
        for start in range(0, m, batch):
            block = counts[start : start + batch]
            numerator[start : start + batch] = ((block @ credit) * block).sum(axis=1)
        denominator = (counts @ n_planet) * (counts @ n_twin)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = numerator / denominator
    values[denominator <= 0.0] = np.nan
    return values


def _json_number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def paired_bootstrap(
    rows, model_a, subset_a, model_b, subset_b, metric="detect_tpr", n=1000, seed=0
):
    """Paired source-then-triplet bootstrap of a metric difference (a - b).

    Test sources are resampled with replacement; within each drawn source its
    triplets are resampled with replacement (all three systems of a triplet
    stay together).  Thresholds are frozen from the calibration rows exactly as
    in :func:`summarize`.  Replicates are deterministic for a given ``seed`` and
    invariant to row order.
    """
    for name, model in (("model_a", model_a), ("model_b", model_b)):
        if not isinstance(model, str) or model not in MODELS:
            raise ValueError(f"{name} must be one of {MODELS}, got {model!r}")
    for name, subset in (("subset_a", subset_a), ("subset_b", subset_b)):
        if not isinstance(subset, str) or subset not in SUBSETS:
            raise ValueError(f"{name} must be one of {SUBSETS}, got {subset!r}")
    if not isinstance(metric, str) or metric not in BOOTSTRAP_METRICS:
        raise ValueError(f"metric must be one of {BOOTSTRAP_METRICS}, got {metric!r}")
    n = _positive_int(n, "n")
    seed = _seed_value(seed)

    validated = _validate_rows(rows)

    cells = ((model_a, subset_a), (model_b, subset_b))
    cell_rows = []
    for model, subset in cells:
        rows_by_key = {}
        for row in validated:
            if row["split"] == "test" and row["model"] == model and row["subset"] == subset:
                key = (row["source"], row["background"], row["triplet"], row["system"])
                rows_by_key[key] = row
        if not rows_by_key:
            raise ValueError(f"no test rows for model={model!r}, subset={subset!r}")
        cell_rows.append(rows_by_key)

    keys_a = set(cell_rows[0])
    keys_b = set(cell_rows[1])
    if keys_a != keys_b:
        only_a = len(keys_a - keys_b)
        only_b = len(keys_b - keys_a)
        raise ValueError(
            "paired_bootstrap requires both cells to cover the same test rows "
            f"keyed by (source, background, triplet, system); "
            f"{only_a} key(s) only in a, {only_b} key(s) only in b"
        )

    cuts = [_cell_cuts(validated, model, subset) for model, subset in cells]

    # Group rows into triplets; every triplet must carry all three systems.
    triplets = {}
    for source, background, triplet, system in keys_a:
        triplets.setdefault((source, background, triplet), {})[system] = True
    for key in sorted(triplets):
        missing = [system for system in SYSTEMS if system not in triplets[key]]
        if missing:
            raise ValueError(
                "test triplet "
                f"(source={key[0]!r}, background={key[1]!r}, triplet={key[2]!r}) "
                f"is missing system(s): {', '.join(missing)}"
            )

    # Global triplet order: sorted by (source, background, triplet), so units of
    # a source are contiguous and the order is independent of input row order.
    units = sorted(triplets)
    n_units = len(units)
    sources = sorted({key[0] for key in triplets})
    source_triplets = {source: [] for source in sources}
    for key in units:
        source_triplets[key[0]].append((key[1], key[2]))
    triplet_counts = [len(source_triplets[source]) for source in sources]

    stats = []
    for cell_index, (model, subset) in enumerate(cells):
        cut, dark_cut = cuts[cell_index]
        rows_by_key = cell_rows[cell_index]
        detect = np.empty((n_units, len(SYSTEMS)), dtype=float)
        dark = np.empty((n_units, len(SYSTEMS)), dtype=float)
        for unit_index, (source, background, triplet) in enumerate(units):
            for system_index, system in enumerate(SYSTEMS):
                row = rows_by_key[(source, background, triplet, system)]
                detect[unit_index, system_index] = row["detect"]
                dark[unit_index, system_index] = row["dark"]
        stats.append(_bootstrap_stat(metric, detect, dark, cut, dark_cut))

    rng = np.random.default_rng(seed)
    # First draw how often each whole source appears, then redraw its triplets.
    # Source multiplicity must vary or between-star scatter is left out.
    picks = rng.multinomial(len(sources), np.full(len(sources), 1.0 / len(sources)), size=n)
    counts = np.concatenate(
        [
            rng.multinomial(picks[:, i] * count, np.full(count, 1.0 / count))
            for i, count in enumerate(triplet_counts)
        ],
        axis=1,
    ).astype(float)
    ones = np.ones((1, n_units), dtype=float)

    values_a = _evaluate_stats(stats[0], counts)
    values_b = _evaluate_stats(stats[1], counts)
    differences = values_a - values_b
    finite = np.isfinite(differences)
    valid_replicates = int(finite.sum())
    if valid_replicates:
        low, high = np.percentile(differences[finite], [2.5, 97.5])
        ci = [float(low), float(high)]
    else:
        ci = [None, None]

    point_a = _json_number(_evaluate_stats(stats[0], ones)[0])
    point_b = _json_number(_evaluate_stats(stats[1], ones)[0])
    if point_a is None or point_b is None:
        difference = None
    else:
        difference = float(point_a - point_b)

    cut_a, dark_cut_a = cuts[0]
    cut_b, dark_cut_b = cuts[1]
    return {
        "metric": metric,
        "model_a": model_a,
        "subset_a": subset_a,
        "model_b": model_b,
        "subset_b": subset_b,
        "estimate_a": point_a,
        "estimate_b": point_b,
        "difference": difference,
        "ci": ci,
        "n": int(n),
        "seed": int(seed),
        "valid_replicates": valid_replicates,
        "n_sources": len(sources),
        "n_triplets": int(sum(triplet_counts)),
        "cut_a": _cut_json(cut_a),
        "cut_a_infinite": _cut_infinite(cut_a),
        "cut_b": _cut_json(cut_b),
        "cut_b_infinite": _cut_infinite(cut_b),
        "dark_cut_a": _cut_json(dark_cut_a),
        "dark_cut_a_infinite": _cut_infinite(dark_cut_a),
        "dark_cut_b": _cut_json(dark_cut_b),
        "dark_cut_b_infinite": _cut_infinite(dark_cut_b),
    }


# ---------------------------------------------------------------------------
# LogisticBaseline
# ---------------------------------------------------------------------------


def _feature_matrix(X, name="X"):
    if X is None or isinstance(X, (str, bytes)):
        raise ValueError(f"{name} must be a non-empty 2-D numeric array")
    try:
        arr = np.asarray(X)
    except Exception as exc:
        raise ValueError(f"{name} must be a non-empty 2-D numeric array") from exc
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (samples x features), got {arr.ndim}-D")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must have at least one row and one feature")
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain only finite real numbers (no bool/str)")
    arr = arr.astype(float, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"{name} must contain only finite values (NaN/inf are rejected, not imputed)"
        )
    return arr


def _sigmoid(z):
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0.0, -z))


def _l2_value(l2):
    if isinstance(l2, (bool, np.bool_)) or isinstance(l2, (str, bytes)):
        raise ValueError(f"l2 must be a finite positive real number, got {l2!r}")
    if isinstance(l2, np.ndarray):
        if l2.ndim != 0:
            raise ValueError(f"l2 must be a finite positive real number, got {l2!r}")
        l2 = l2.item()
    if not isinstance(l2, numbers.Real):
        raise ValueError(f"l2 must be a finite positive real number, got {l2!r}")
    value = float(l2)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"l2 must be a finite positive real number, got {l2!r}")
    return value


class LogisticBaseline:
    """Standardised L2-penalised logistic regression fitted by Newton/IRLS.

    The objective is mean negative log-likelihood plus ``0.5 * l2 * ||w||^2``
    on the standardised coefficients ``w`` (the intercept is unpenalised).  The
    penalty makes the objective strictly convex in ``w``, so separable training
    data still has a finite, unique optimum.  Features are standardised with the
    training mean and population standard deviation (constant columns become
    zero and get coefficient 0).  NaN/inf in ``X`` or ``y`` raise ValueError;
    nothing is imputed.  ``score(X)`` returns probabilities in [0, 1].
    """

    MAX_ITER = 200
    TOL = 1e-10

    def __init__(self):
        self.coef_ = None
        self.intercept_ = None
        self.mean_ = None
        self.scale_ = None
        self.l2_ = None
        self.n_iter_ = 0
        self.converged_ = False

    def fit(self, X, y, l2=1e-2):
        features = _feature_matrix(X, "X").astype(float, copy=True)
        l2 = _l2_value(l2)
        if y is None or isinstance(y, (str, bytes)):
            raise ValueError("y must be a binary 0/1 sequence")
        try:
            labels = tm._labels(y)
        except ValueError as exc:
            raise ValueError(f"y {exc}") from exc
        n, d = features.shape
        if labels.size != n:
            raise ValueError(
                f"X and y must have the same number of rows (got {n} and {labels.size})"
            )
        classes = np.unique(labels)
        if classes.size != 2:
            raise ValueError("y must contain both classes 0 and 1")

        target = labels.astype(float)
        mean = features.mean(axis=0)
        std = features.std(axis=0)
        scale = np.where(std > 0.0, std, 1.0)
        Z = (features - mean) / scale

        w = np.zeros(d, dtype=float)
        positive_rate = float(np.clip(target.mean(), 1e-6, 1.0 - 1e-6))
        b = float(math.log(positive_rate / (1.0 - positive_rate)))

        def objective(wv, bv):
            z = Z @ wv + bv
            return float(np.mean(np.logaddexp(0.0, z) - target * z) + 0.5 * l2 * float(wv @ wv))

        current = objective(w, b)
        converged = False
        n_iter = 0
        eye = np.eye(d + 1)
        for iteration in range(1, self.MAX_ITER + 1):
            n_iter = iteration
            z = Z @ w + b
            p = _sigmoid(z)
            residual = p - target
            grad_w = (Z.T @ residual) / n + l2 * w
            grad_b = float(residual.mean())
            gradient = np.concatenate([grad_w, [grad_b]])
            if float(np.max(np.abs(gradient))) <= self.TOL:
                converged = True
                break

            weights = p * (1.0 - p)
            hessian = np.empty((d + 1, d + 1), dtype=float)
            hessian[:d, :d] = (Z.T * weights) @ Z / n + l2 * np.eye(d)
            cross = (Z.T @ weights) / n
            hessian[:d, d] = cross
            hessian[d, :d] = cross
            hessian[d, d] = float(weights.mean())

            step = None
            jitter = 0.0
            for _ in range(10):
                candidate_matrix = hessian + jitter * eye if jitter > 0.0 else hessian
                try:
                    candidate = np.linalg.solve(candidate_matrix, gradient)
                except np.linalg.LinAlgError:
                    candidate = None
                if (
                    candidate is not None
                    and np.all(np.isfinite(candidate))
                    and float(gradient @ candidate) > 0.0
                ):
                    step = candidate
                    break
                jitter = 1e-12 if jitter == 0.0 else jitter * 100.0
            if step is None:
                # Steepest-descent fallback (always a descent direction).
                step = gradient.copy()
            curvature = float(gradient @ step)

            t = 1.0
            accepted = False
            for _ in range(60):
                trial_w = w - t * step[:d]
                trial_b = b - t * float(step[d])
                trial_value = objective(trial_w, trial_b)
                if math.isfinite(trial_value) and trial_value <= current - 1e-4 * t * curvature:
                    accepted = True
                    break
                t *= 0.5
            if not accepted:
                # Machine-precision floor: no further decrease is representable.
                converged = True
                break
            w = trial_w
            b = trial_b
            current = trial_value
            if float(np.max(np.abs(t * step))) <= 1e-12 * (
                1.0 + float(np.max(np.abs(np.concatenate([w, [b]]))))
            ):
                converged = True
                break

        coef = w / scale
        intercept = float(b - mean @ coef)
        self.coef_ = coef
        self.intercept_ = intercept
        self.mean_ = mean
        self.scale_ = scale
        self.l2_ = l2
        self.n_iter_ = n_iter
        self.converged_ = bool(converged)
        return self

    def score(self, X):
        if self.coef_ is None:
            raise ValueError("LogisticBaseline must be fitted before calling score")
        features = _feature_matrix(X, "X")
        if features.shape[1] != self.coef_.size:
            raise ValueError(f"X has {features.shape[1]} features; expected {self.coef_.size}")
        return _sigmoid(features @ self.coef_ + self.intercept_)
