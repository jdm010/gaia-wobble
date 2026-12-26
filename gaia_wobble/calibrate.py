"""Calibrate the first transformer's scores and decision threshold.

Platt scaling is fitted on 1,200 simulated systems and evaluated on another
1,200. Both sets are balanced and use seeds not used in training. The threshold
is the 12th largest calibrated score among 600 calibration controls, which
targets a 2% false-alarm rate. The peak statistic gets its own threshold in the
same way. Results go to ``web/calibration.js``.
"""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit

from gaia_wobble.experiment import search, simulate
from gaia_wobble.transformer import HELD, load_checkpoint, score_sequences, sequence

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/transformer.pt"
EXPORT = ROOT / "web" / "calibration.js"

CALIBRATION_SEED = 20261227
EVALUATION_SEED = 20261228
N_SPLIT = 1200
TARGET_FPR = 0.02
RAW_THRESHOLD = 0.5
PROB_EPS = 1e-6


def load_frozen(path=CHECKPOINT):
    """Load the frozen transformer plus its training-split input statistics."""
    model, checkpoint = load_checkpoint(path)
    mean = checkpoint["mean"].numpy()
    std = checkpoint["std"].numpy()
    return model, mean, std


def build_split(seed, n, model, mean, std):
    """Simulate ``n`` fresh systems and score them with the frozen transformer."""
    rng = np.random.default_rng(seed)
    tokens, peaks, labels = [], [], []
    for i in range(n):
        amp = rng.uniform(0.08, 1.1) if i % 2 else 0.0
        period = np.exp(rng.uniform(np.log(120), np.log(1500)))
        data = simulate(
            rng, amp, period, rng.uniform(-1, 1), rng.uniform(0.1, 0.5), rng.uniform(0, 0.35)
        )
        best, features = search(data[:, HELD:])
        refined, _ = search(data[:, HELD:], np.linspace(0.97 * best, 1.03 * best, 121))
        tokens.append(sequence(data, refined))
        peaks.append(float(features[1]))
        labels.append(i % 2)
    raw = score_sequences(model, mean, std, np.stack(tokens))
    return dict(
        raw=np.asarray(raw, dtype=np.float64),
        peak=np.asarray(peaks, dtype=np.float64),
        labels=np.asarray(labels, dtype=np.int64),
    )


def calibrated_probability(raw, slope, intercept, eps=PROB_EPS):
    """sigmoid(slope * logit(raw) + intercept) with clipped raw scores."""
    raw = np.clip(np.asarray(raw, dtype=np.float64), eps, 1.0 - eps)
    return expit(slope * logit(raw) + intercept)


def fit_platt(raw, labels, eps=PROB_EPS):
    """Fit Platt slope and intercept by minimising negative log-likelihood."""
    x = logit(np.clip(np.asarray(raw, dtype=np.float64), eps, 1.0 - eps))
    y = np.asarray(labels, dtype=np.float64)

    def objective(theta):
        slope, intercept = theta
        z = slope * x + intercept
        loss = np.mean(np.logaddexp(0.0, z) - y * z)
        residual = (expit(z) - y) / len(y)
        grad = np.array([residual @ x, residual.sum()])
        return float(loss), grad

    result = minimize(
        objective,
        np.array([1.0, 0.0]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1000, ftol=1e-15, gtol=1e-10),
    )
    if not result.success:
        raise RuntimeError(f"Platt fit did not converge: {result.message}")
    return float(result.x[0]), float(result.x[1])


def fpr_threshold(negative_scores, target_fpr):
    """k-th largest negative score, k = ceil(target_fpr * n_negatives)."""
    negatives = np.sort(np.asarray(negative_scores, dtype=np.float64))[::-1]
    if negatives.size == 0:
        raise ValueError("need at least one negative example")
    k = int(np.ceil(target_fpr * negatives.size))
    k = min(max(k, 1), negatives.size)
    return float(negatives[k - 1])


def decision_metrics(scores, labels, threshold):
    """Accuracy, recall (TPR) and false-positive rate at ``score >= threshold``."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    predicted = scores >= threshold
    return dict(
        accuracy=float(np.mean(predicted == labels)),
        recall=float(np.mean(predicted[labels])),
        fpr=float(np.mean(predicted[~labels])),
    )


def brier_score(scores, labels):
    """Mean squared error of probabilities against 0/1 labels."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    return float(np.mean((scores - labels) ** 2))


def write_export(payload, path=EXPORT):
    Path(path).write_text("const calibration = " + json.dumps(payload, allow_nan=False) + ";\n")


def run(
    calibration_seed=CALIBRATION_SEED,
    evaluation_seed=EVALUATION_SEED,
    n=N_SPLIT,
    target_fpr=TARGET_FPR,
    export=EXPORT,
):
    torch.set_num_threads(3)
    model, mean, std = load_frozen()

    cal = build_split(calibration_seed, n, model, mean, std)
    ev = build_split(evaluation_seed, n, model, mean, std)

    slope, intercept = fit_platt(cal["raw"], cal["labels"])
    cal_scores = calibrated_probability(cal["raw"], slope, intercept)
    threshold = fpr_threshold(cal_scores[cal["labels"] == 0], target_fpr)
    peak_threshold = fpr_threshold(cal["peak"][cal["labels"] == 0], target_fpr)

    calibrated = decision_metrics(cal_scores, cal["labels"], threshold)
    peak_calibrated = decision_metrics(cal["peak"], cal["labels"], peak_threshold)

    raw_metrics = decision_metrics(ev["raw"], ev["labels"], RAW_THRESHOLD)
    raw_metrics["brier"] = brier_score(ev["raw"], ev["labels"])
    calibrated_eval = calibrated_probability(ev["raw"], slope, intercept)
    cal_metrics = decision_metrics(calibrated_eval, ev["labels"], threshold)
    cal_metrics["brier"] = brier_score(calibrated_eval, ev["labels"])
    peak_metrics = decision_metrics(ev["peak"], ev["labels"], peak_threshold)

    payload = dict(
        slope=slope,
        intercept=intercept,
        threshold=threshold,
        raw=raw_metrics,
        calibrated=cal_metrics,
        peak=peak_metrics,
    )
    write_export(payload, export)

    print(f"Frozen transformer: {CHECKPOINT.name}; torch CPU threads: {torch.get_num_threads()}")
    print(
        f"Calibration: n={n} (seed {calibration_seed}); evaluation: n={n} (seed {evaluation_seed})"
    )
    print(f"Platt: slope={slope:.6f}  intercept={intercept:.6f}")
    print(
        f"Threshold (calibrated space): {threshold:.6f}; calibration FPR "
        f"{calibrated['fpr']:.4f} (target {target_fpr:.2%})"
    )
    print(
        f"Peak baseline threshold: {peak_threshold:.6f}; calibration FPR "
        f"{peak_calibrated['fpr']:.4f} (target {target_fpr:.2%})"
    )
    print("Evaluation (1200 untouched systems):")
    for name, m in (("raw", raw_metrics), ("calibrated", cal_metrics), ("peak", peak_metrics)):
        brier = f"  brier {m['brier']:.4f}" if "brier" in m else ""
        print(
            f"  {name:<10} acc {m['accuracy']:.4f}  recall {m['recall']:.4f}  "
            f"fpr {m['fpr']:.4f}{brier}"
        )
    print(f"Wrote {export}")
    return payload


if __name__ == "__main__":
    run()
