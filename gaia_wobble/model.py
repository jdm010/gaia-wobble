"""Small NumPy-only MLP for synthetic Gaia orbit detection.

The public API is intentionally tiny:

    model = train(X, y, seed=42)
    proba = predict(model, X)

``X`` has four summary features per source (periodogram and residual
features), ``y`` contains 0/1 labels, and ``train`` returns a JSON-friendly
dictionary whose values are all plain lists.
"""

import numpy as np

N_FEATURES = 4
HIDDEN_UNITS = 16
EPOCHS = 800
LEARNING_RATE = 0.01
L2_PENALTY = 1e-3
Z_CLIP = 8.0
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

_MODEL_KEYS = ("mean", "scale", "clip", "W1", "b1", "W2", "b2")


def _validate_features(X, *, allow_empty):
    """Return ``X`` as a finite float64 array with exactly four columns."""
    try:
        X_arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a numeric 2D array") from exc

    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_samples, 4)")
    if X_arr.shape[1] != N_FEATURES:
        raise ValueError(f"X must have exactly {N_FEATURES} columns")
    if not allow_empty and X_arr.shape[0] == 0:
        raise ValueError("X must contain at least one sample")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values")
    return X_arr


def _validate_labels(y, n_samples):
    try:
        y_arr = np.asarray(y, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a numeric 1D array") from exc

    if y_arr.ndim != 1:
        raise ValueError("y must be a 1D array")
    if y_arr.shape[0] != n_samples:
        raise ValueError("X and y must contain the same number of samples")
    if not np.all((y_arr == 0.0) | (y_arr == 1.0)):
        raise ValueError("y must contain only 0/1 labels")
    return y_arr


def _sigmoid(x):
    """Numerically stable logistic function for arrays of any shape."""
    x_arr = np.asarray(x, dtype=np.float64)
    e = np.exp(-np.abs(x_arr))
    return np.where(x_arr >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))


def _standardize(X, mean, scale, clip):
    return np.clip((X - mean) / scale, -clip, clip)


def train(X, y, seed=42):
    """Train a one-hidden-layer MLP binary classifier from scratch.

    Parameters
    ----------
    X : array-like, shape (n_samples, 4)
        Summary features (periodogram and residual statistics).
    y : array-like, shape (n_samples,)
        Binary labels encoded as 0 and 1.
    seed : int, default=42
        Seed for weight initialisation.  Training itself is full-batch and
        therefore deterministic.

    Returns
    -------
    model : dict
        Plain Python lists for every value, suitable for JSON serialisation.
        Keys: ``mean``, ``scale``, ``clip``, ``W1``, ``b1``, ``W2``, ``b2``.
    """
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    X_arr = _validate_features(X, allow_empty=False)
    y_arr = _validate_labels(y, X_arr.shape[0])
    n_samples = X_arr.shape[0]

    # Standardize using training statistics.  Constant (or nearly constant)
    # columns map to zero instead of being divided by a tiny number.
    mean = X_arr.mean(axis=0)
    std = X_arr.std(axis=0)
    scale = np.where(std > 1e-8, std, 1.0)
    Z = _standardize(X_arr, mean, scale, Z_CLIP)

    # Glorot-style normal initialisation for tanh hidden units.
    rng = np.random.default_rng(int(seed))
    W1 = rng.normal(
        0.0,
        np.sqrt(2.0 / (N_FEATURES + HIDDEN_UNITS)),
        size=(N_FEATURES, HIDDEN_UNITS),
    )
    b1 = np.zeros(HIDDEN_UNITS, dtype=np.float64)
    W2 = rng.normal(
        0.0,
        np.sqrt(2.0 / (HIDDEN_UNITS + 1)),
        size=HIDDEN_UNITS,
    )
    # Start the output bias at the (smoothed) training base rate so that the
    # first gradients are well scaled even for imbalanced data.
    base_rate = (float(y_arr.sum()) + 0.5) / (n_samples + 1.0)
    b2 = np.array(np.log(base_rate / (1.0 - base_rate)), dtype=np.float64)

    # Full-batch Adam optimisation of mean binary cross-entropy + L2 penalty.
    params = [W1, b1, W2, b2]
    first_moments = [np.zeros_like(p) for p in params]
    second_moments = [np.zeros_like(p) for p in params]
    one_minus_beta1 = 1.0 - ADAM_BETA1
    one_minus_beta2 = 1.0 - ADAM_BETA2

    for step in range(1, EPOCHS + 1):
        W1, b1, W2, b2 = params

        hidden = np.tanh(Z @ W1 + b1)
        logits = hidden @ W2 + b2
        proba = _sigmoid(logits)

        # d(loss)/d(logits) for mean binary cross-entropy.
        d_logits = (proba - y_arr) / n_samples

        gW2 = hidden.T @ d_logits + L2_PENALTY * W2
        gb2 = np.asarray(d_logits.sum(), dtype=np.float64)
        d_hidden = np.outer(d_logits, W2) * (1.0 - hidden * hidden)
        gW1 = Z.T @ d_hidden + L2_PENALTY * W1
        gb1 = d_hidden.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2]

        # Decay the learning rate linearly to a small floor for a stable
        # final fit without an external scheduler.
        lr = LEARNING_RATE * (0.1 + 0.9 * (1.0 - (step - 1) / EPOCHS))
        bias_correction1 = 1.0 - ADAM_BETA1**step
        bias_correction2 = 1.0 - ADAM_BETA2**step

        for i, grad in enumerate(grads):
            first_moments[i] = ADAM_BETA1 * first_moments[i] + one_minus_beta1 * grad
            second_moments[i] = ADAM_BETA2 * second_moments[i] + one_minus_beta2 * (grad * grad)
            m_hat = first_moments[i] / bias_correction1
            v_hat = second_moments[i] / bias_correction2
            params[i] = params[i] - lr * m_hat / (np.sqrt(v_hat) + ADAM_EPS)

    W1, b1, W2, b2 = params
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "clip": [float(Z_CLIP)],
        "W1": W1.tolist(),
        "b1": b1.tolist(),
        "W2": W2.tolist(),
        "b2": [float(b2)],
    }


def _unpack_model(model):
    """Convert and validate a model dictionary for inference."""
    if not isinstance(model, dict):
        raise ValueError("model must be a dictionary returned by train()")
    missing = [key for key in _MODEL_KEYS if key not in model]
    if missing:
        raise ValueError("model is missing keys: " + ", ".join(missing))

    try:
        mean = np.asarray(model["mean"], dtype=np.float64)
        scale = np.asarray(model["scale"], dtype=np.float64)
        clip_arr = np.asarray(model["clip"], dtype=np.float64).reshape(-1)
        W1 = np.asarray(model["W1"], dtype=np.float64)
        b1 = np.asarray(model["b1"], dtype=np.float64)
        W2 = np.asarray(model["W2"], dtype=np.float64)
        b2_arr = np.asarray(model["b2"], dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("model parameters must be numeric lists") from exc

    if mean.shape != (N_FEATURES,) or scale.shape != (N_FEATURES,):
        raise ValueError("model mean and scale must each have 4 entries")
    if clip_arr.shape != (1,) or not np.isfinite(clip_arr[0]) or clip_arr[0] <= 0.0:
        raise ValueError("model clip must contain one positive value")
    if W1.ndim != 2 or W1.shape[0] != N_FEATURES or W1.shape[1] == 0:
        raise ValueError("model W1 must have shape (4, n_hidden)")
    n_hidden = W1.shape[1]
    if b1.shape != (n_hidden,):
        raise ValueError("model b1 shape does not match W1")
    if W2.shape != (n_hidden,):
        raise ValueError("model W2 shape does not match W1")
    if b2_arr.shape != (1,):
        raise ValueError("model b2 must contain one value")

    arrays = (mean, scale, clip_arr, W1, b1, W2, b2_arr)
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("model parameters must all be finite")
    if np.any(scale <= 0.0):
        raise ValueError("model scale values must be positive")
    return mean, scale, float(clip_arr[0]), W1, b1, W2, float(b2_arr[0])


def predict(model, X):
    """Return predicted orbital-companion probabilities for ``X``.

    Parameters
    ----------
    model : dict
        Dictionary returned by :func:`train`.
    X : array-like, shape (n_samples, 4)
        Summary features with the same column order as the training data.
        An empty ``(0, 4)`` array is allowed.

    Returns
    -------
    numpy.ndarray
        One-dimensional float64 array of probabilities in ``[0, 1]``.
    """
    mean, scale, clip, W1, b1, W2, b2 = _unpack_model(model)
    X_arr = _validate_features(X, allow_empty=True)
    if X_arr.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    Z = _standardize(X_arr, mean, scale, clip)
    hidden = np.tanh(Z @ W1 + b1)
    proba = _sigmoid(hidden @ W2 + b2)
    return np.asarray(proba, dtype=np.float64).reshape(-1)
