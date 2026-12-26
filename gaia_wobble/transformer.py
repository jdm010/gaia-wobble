"""Transformer classifier for sequences of astrometric scans.

Each simulated system has 96 scans, and the first 12 are dropped. The five
astrometric terms are projected out and a circular period search is run. Each
remaining scan becomes a 12-feature token: orbit phase, scan angle, their
products, time, both sets of normalised residuals and the relative error.
Residuals are clipped at 8 sigma.

The first 2,400 systems are used for training and the last 600 for testing.

    python -m gaia_wobble.transformer --epochs 24 --threads 4
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gaia_wobble.experiment import GRID, search, simulate
from gaia_wobble.physics import design

SEED = 73
N_SAMPLES = 3000
N_TRAIN = 2400
N_TEST = N_SAMPLES - N_TRAIN
HELD = 12
N_SCANS = 96
DEMO_CASES = [
    (14, 0.78, 672, 0.46, 0.17),
    (55, 0.39, 343, 0.69, 0.29),
    (31, 0.19, 1240, 0.33, 0.38),
    (89, 0, 0.1, 0, 0.21),
]
FEATURES = [
    "X",
    "Y",
    "sin_theta",
    "cos_theta",
    "X_sin_theta",
    "X_cos_theta",
    "Y_sin_theta",
    "Y_cos_theta",
    "tau",
    "resid_null_over_err",
    "resid_orb_over_err",
    "err_norm",
]
CLIP_Z = 8.0
CHECKPOINT = Path("models/transformer.pt")
WEB_EXPORT = Path("web/transformer.js")


# --------------------------------------------------------------------------
# Per-scan sequence construction
# --------------------------------------------------------------------------
def _weighted_projection_basis(A, err):
    """Orthonormal basis (in weighted space) for the nuisance columns."""
    return np.linalg.qr(A / err[:, None])[0]


def sequence(data, period):
    """Return the (84, 12) per-scan token features for ``data`` at ``period``.

    ``data`` is the full (5, 96) array from ``simulate``; the first 12 scans
    are dropped before anything is computed.  The period is supplied by the
    caller (from ``search`` on the later scans only).
    """
    later = np.asarray(data, dtype=np.float64)[:, HELD:]
    t, th, pf, y, err = later
    A0 = design(t, th, pf)
    Q = _weighted_projection_basis(A0, err)
    z = y / err
    z_null = z - Q @ (Q.T @ z)  # nuisance removed, weighted space
    phi = 2 * np.pi * t / period
    X, Y = np.cos(phi), np.sin(phi)
    s, c = np.sin(th), np.cos(th)
    B = np.column_stack([X * s, X * c, Y * s, Y * c]) / err[:, None]
    B = B - Q @ (Q.T @ B)
    coef, *_ = np.linalg.lstsq(B, z_null, rcond=None)
    z_orb = z_null - B @ coef
    r_null = z_null * err
    r_orb = z_orb * err
    feats = np.column_stack(
        [
            X,
            Y,
            s,
            c,
            X * s,
            X * c,
            Y * s,
            Y * c,
            t / 2009.0 - 0.5,
            np.clip(r_null / err, -CLIP_Z, CLIP_Z),
            np.clip(r_orb / err, -CLIP_Z, CLIP_Z),
            (err - 0.3) / 0.2,
        ]
    )
    return feats.astype(np.float32)


def search_period(data, grid=GRID):
    """Coarse + refined search on scans >= HELD, as in experiment.reconstruct."""
    later = np.asarray(data, dtype=np.float64)[:, HELD:]
    p0, features = search(later, grid)
    p, _ = search(later, np.linspace(0.97 * p0, 1.03 * p0, 121))
    return float(p), features


def sequence_for_data(data, grid=GRID):
    """Search the period and build the token sequence for one system."""
    period, _ = search_period(data, grid)
    return sequence(data, period)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class TinyTransformer(nn.Module):
    def __init__(self, in_dim, d_model=32, nhead=4, layers=2, dim_ff=64, dropout=0.0):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, seq, in_dim)
        h = self.in_proj(x)
        cls = self.cls.expand(h.shape[0], -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = self.norm(self.encoder(h))
        return self.head(h[:, 0]).squeeze(-1)


def build_model(config):
    return TinyTransformer(
        in_dim=config["in_dim"],
        d_model=config["d_model"],
        nhead=config["nhead"],
        layers=config["layers"],
        dim_ff=config["dim_ff"],
        dropout=config.get("dropout", 0.0),
    )


def load_checkpoint(path=CHECKPOINT):
    """Load the trained checkpoint (tensors + plain Python metadata only)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def normalize(seq, mean, std):
    return ((seq - mean) / std).astype(np.float32)


@torch.no_grad()
def score_sequences(model, mean, std, sequences, batch=256):
    """Return probabilities for an array/list of (84, 12) sequences."""
    model.eval()
    out = []
    for i in range(0, len(sequences), batch):
        chunk = np.stack(sequences[i : i + batch]).astype(np.float32)
        x = torch.from_numpy(normalize(chunk, mean, std))
        out.append(torch.sigmoid(model(x)).numpy())
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def score_data(model, mean, std, data, grid=GRID):
    """Score one simulated system (96 x 5 array); first 12 scans ignored."""
    return float(score_sequences(model, mean, std, [sequence_for_data(data, grid)])[0])


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def build_dataset(n=N_SAMPLES):
    """Regenerate the experiment.py dataset and per-scan sequences.

    RNG consumption is identical to experiment.main(), so systems, labels and
    the 2400/600 split match experiment.py exactly.
    """
    rng = np.random.default_rng(SEED)
    seqs = np.empty((n, N_SCANS - HELD, len(FEATURES)), dtype=np.float32)
    feats = np.empty((n, 4), dtype=np.float64)
    labels = np.empty(n, dtype=np.float64)
    periods = np.empty(n, dtype=np.float64)
    for i in range(n):
        amp = rng.uniform(0.08, 1.1) if i % 2 else 0.0
        period = np.exp(rng.uniform(np.log(120), np.log(1500)))
        data = simulate(
            rng, amp, period, rng.uniform(-1, 1), rng.uniform(0.1, 0.5), rng.uniform(0, 0.35)
        )
        p, features = search_period(data)
        seqs[i] = sequence(data, p)
        feats[i] = features
        labels[i] = i % 2
        periods[i] = period
        if (i + 1) % 500 == 0:
            print(f"  built {i + 1}/{n} sequences", flush=True)
    return dict(seqs=seqs, feats=feats, labels=labels, periods=periods)


def baseline_threshold(peak_train, y_train):
    """One-feature peak threshold learned on the training split only."""
    order = np.argsort(peak_train)
    cut = np.argmax(np.cumsum(1 - 2 * y_train[order]))
    return float(peak_train[order][cut])


def classification_metrics(scores, labels, threshold=0.5):
    pred = np.asarray(scores) >= threshold
    labels = np.asarray(labels).astype(bool)
    return dict(
        accuracy=float(np.mean(pred == labels)),
        recall=float(np.mean(pred[labels == 1])),
        falsePositive=float(np.mean(pred[labels == 0])),
    )


def demo_scores(model, mean, std):
    """Scores for the four experiment.py demo cases, in the same order."""
    out = []
    for seed, amp, period, tilt, noise in DEMO_CASES:
        data = simulate(np.random.default_rng(seed), amp, period, tilt, noise)
        out.append(score_data(model, mean, std, data))
    return out


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train_model(
    ds,
    epochs=24,
    batch_size=64,
    lr=3e-3,
    weight_decay=1e-2,
    torch_seed=0,
    threads=4,
    d_model=32,
    nhead=4,
    layers=2,
    dim_ff=64,
    verbose=True,
):
    torch.set_num_threads(threads)
    torch.manual_seed(torch_seed)
    np.random.seed(torch_seed)

    train_seqs = ds["seqs"][:N_TRAIN]
    y_train = ds["labels"][:N_TRAIN].astype(np.float32)
    # Channel statistics come from the training split only.
    flat = train_seqs.reshape(-1, train_seqs.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32)
    std = flat.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    x_train = torch.from_numpy(normalize(train_seqs, mean, std))
    y_train_t = torch.from_numpy(y_train)

    config = dict(
        in_dim=len(FEATURES),
        d_model=d_model,
        nhead=nhead,
        layers=layers,
        dim_ff=dim_ff,
        dropout=0.0,
        seq_len=int(train_seqs.shape[1]),
        features=FEATURES,
    )
    model = build_model(config)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(N_TRAIN / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps_per_epoch, eta_min=lr * 0.02
    )
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(torch_seed)

    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(
            f"  model params: {n_params}; threads: {torch.get_num_threads()}; "
            f"epochs: {epochs}; batch: {batch_size}",
            flush=True,
        )
    history = []
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(N_TRAIN, generator=gen)
        total = 0.0
        for start in range(0, N_TRAIN, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(x_train[idx])
            loss = loss_fn(logits, y_train_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.item()) * len(idx)
        train_loss = total / N_TRAIN
        history.append(train_loss)
        if verbose:
            print(
                f"  epoch {epoch + 1:2d}/{epochs}  loss {train_loss:.4f}  "
                f"lr {sched.get_last_lr()[0]:.5f}  {time.time() - t0:.1f}s",
                flush=True,
            )
    model.eval()
    return model, config, mean, std, history


# --------------------------------------------------------------------------
# Export + CLI
# --------------------------------------------------------------------------
def write_web_export(metrics, scores, path=WEB_EXPORT):
    payload = dict(
        accuracy=float(metrics["accuracy"]),
        recall=float(metrics["recall"]),
        falsePositive=float(metrics["falsePositive"]),
        scores=[float(s) for s in scores],
    )
    text = "const transformer = " + json.dumps(payload, allow_nan=False) + ";\n"
    Path(path).write_text(text)


def run(epochs=24, threads=4, batch_size=64, lr=3e-3, checkpoint=CHECKPOINT, web_export=WEB_EXPORT):
    t0 = time.time()
    print("Building sequences from experiment.py synthetic data (seed 73)...", flush=True)
    ds = build_dataset()
    print(f"Dataset built in {time.time() - t0:.1f}s", flush=True)

    model, config, mean, std, history = train_model(
        ds, epochs=epochs, batch_size=batch_size, lr=lr, threads=threads
    )

    y = ds["labels"]
    X = ds["feats"]  # four search features, identical to experiment.main()
    # --- untouched test split (last 600 systems) -------------------------
    test_seqs = ds["seqs"][N_TRAIN:]
    test_scores = score_sequences(model, mean, std, test_seqs)
    y_test = y[N_TRAIN:]
    metrics = classification_metrics(test_scores, y_test)

    # --- baselines, same train/test split --------------------------------
    threshold = baseline_threshold(X[:N_TRAIN, 1], y[:N_TRAIN])
    peak_pred = X[N_TRAIN:, 1] > threshold
    peak_baseline = float(np.mean(peak_pred == (y_test == 1)))
    # MLP baseline from model.py, trained on the same four search features.
    from gaia_wobble.model import predict as predict_mlp
    from gaia_wobble.model import train as train_mlp

    mlp = train_mlp(X[:N_TRAIN], y[:N_TRAIN])
    mlp_scores = predict_mlp(mlp, X[N_TRAIN:]).reshape(-1)
    mlp_metrics = classification_metrics(mlp_scores, y_test)

    # --- demo cases, experiment.py order ----------------------------------
    demos = demo_scores(model, mean, std)
    metrics = dict(
        accuracy=metrics["accuracy"],
        recall=metrics["recall"],
        falsePositive=metrics["falsePositive"],
        peakBaseline=peak_baseline,
        threshold=threshold,
        mlpBaselineAccuracy=mlp_metrics["accuracy"],
        mlpBaselineRecall=mlp_metrics["recall"],
        mlpBaselineFalsePositive=mlp_metrics["falsePositive"],
        trainLoss=history,
        epochs=epochs,
        seed=SEED,
        torchSeed=0,
    )
    ckpt = dict(
        state_dict=model.state_dict(),
        config=config,
        mean=torch.from_numpy(mean),
        std=torch.from_numpy(std),
        metrics={k: v for k, v in metrics.items() if k != "trainLoss"},
        test_scores=torch.from_numpy(test_scores.astype(np.float64)),
        test_labels=torch.from_numpy(y_test.astype(np.float64)),
        demo_scores=torch.tensor(demos, dtype=torch.float64),
    )
    torch.save(ckpt, checkpoint)
    write_web_export(metrics, demos, web_export)

    print("\n=== Test split (600 systems, never used for training) ===")
    print(f"  baseline peak threshold {threshold:.4g}  acc {peak_baseline:.4f}")
    print(
        f"  baseline MLP (model.py)            acc {mlp_metrics['accuracy']:.4f}  "
        f"recall {mlp_metrics['recall']:.4f}  fp {mlp_metrics['falsePositive']:.4f}"
    )
    print(
        f"  transformer                        acc {metrics['accuracy']:.4f}  "
        f"recall {metrics['recall']:.4f}  fp {metrics['falsePositive']:.4f}"
    )
    print("=== Demo case scores (experiment.py order) ===")
    for args, s in zip(DEMO_CASES, demos):
        print(f"  seed {args[0]:>2}: {s:.6f}")
    print(f"Saved {checkpoint} and {web_export}  (total {time.time() - t0:.1f}s)")
    return metrics, demos


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads (use 2-4)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()
    if not 1 <= args.threads <= 4:
        ap.error("--threads must be between 1 and 4 to keep CPU runtime bounded")
    run(epochs=args.epochs, threads=args.threads, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
