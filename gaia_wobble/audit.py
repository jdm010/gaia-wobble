"""Retrospective source-level evaluation with training-only noise estimates."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from gaia_wobble.experiment import search
from gaia_wobble.ingest import CUT, DAY, SOURCE, START
from gaia_wobble.physics import design


def evaluate(data, held, kind):
    t, th, pf, y, err = data
    train = slice(held, None)
    base = design(t, th, pf)
    jitter = 0.0
    period = None
    for iteration in range(4 if kind == "orbit" else 1):
        A = base
        if kind == "acceleration":
            A = np.c_[base, base[:, :2] * ((t - t[held]) / 365.25)[:, None] ** 2]
        if kind == "orbit":
            work = data[:, train].copy()
            work[4] = np.hypot(work[4], jitter)
            p, _ = search(work, 1 / np.linspace(1 / 1600, 1 / 110, 240))
            period = float(
                search(work, np.linspace(max(110, 0.97 * p), min(1600, 1.03 * p), 121))[0]
            )
            A = design(t, th, pf, period)

        def objective(j, details=False):
            sigma = np.hypot(err[train], j)
            B = A[train] / sigma[:, None]
            z = y[train] / sigma
            b, _, rank, _ = np.linalg.lstsq(B, z, rcond=None)
            if rank < B.shape[1]:
                raise ValueError("rank deficient")
            if details:
                return b, B
            return ((B @ b - z) ** 2).sum() + 2 * np.log(sigma).sum()

        sol = minimize_scalar(objective, bounds=(0, max(1.0, np.std(y[train]))), method="bounded")
        new = sol.x if sol.fun < objective(0) else 0.0
        if abs(new - jitter) < 1e-6:
            jitter = new
            break
        jitter = new
    result = dict(period=period, jitter=float(jitter), rmse=None, nll=None)
    if held:
        b, B = objective(jitter, True)
        U = A[:held]
        # At fixed period and jitter, propagate linear parameter uncertainty.
        proj = np.linalg.solve(np.linalg.qr(B)[1].T, U.T)
        C = np.diag(err[:held] ** 2 + jitter**2) + proj.T @ proj
        r = y[:held] - U @ b
        v = np.linalg.solve(np.linalg.cholesky(C), r)
        result.update(
            rmse=float(np.sqrt(np.mean(r**2))),
            nll=float((v @ v + np.linalg.slogdet(C)[1] + held * np.log(2 * np.pi)) / (2 * held)),
        )
    return result


def split(raw, mode):
    early = raw <= CUT
    if mode == "early":
        return early, ~early
    # Mission days 1644 onward are the final-year test. Purge neighbouring
    # visits and earlier commissioning data from training.
    boundary = (START + 1644) * DAY
    if mode != "final":
        raise ValueError(mode)
    test = raw >= boundary
    train = (~early) & (raw < boundary - 3 * DAY)
    return test, train


def audit(data, raw, mode="early"):
    if data.shape != (5, len(raw)) or np.any(np.diff(raw) < 0):
        raise ValueError("Bad visit order")
    test, train = split(raw, mode)
    test_times = raw[test]
    full = data
    data = np.concatenate([data[:, test], data[:, train]], axis=1)
    held = int(test.sum())
    if train.sum() < 20:
        return dict(status="Insufficient visits", held=held)
    out = {k: evaluate(data, held, k) for k in ("single", "acceleration", "orbit")}
    out.update(
        status="Scored" if held else "No test scans",
        held=held,
        span=float((test_times[-1] - test_times[0]) / 8.64e13) if held else None,
        fullPeriod=evaluate(full, 0, "orbit")["period"],
    )
    return out


def main():
    stats = json.loads(Path("survey/filters.json").read_text())
    rows = []
    with np.load("survey/epochs.npz") as f:
        for sid in sorted(stats, key=lambda x: (x != SOURCE, x)):
            for gate in ("4", "0"):
                key = sid + "_" + gate
                data, raw = f[key], f[key + "_tcb"]
                for mode in ("early", "final"):
                    results = audit(data, raw, mode)
                    tested, training = split(raw, mode)
                    rows.append(
                        dict(
                            id=sid,
                            gate=gate,
                            window=mode,
                            visits=len(raw),
                            training=int(training.sum()),
                            **results,
                        )
                    )
    Path("web/audit.js").write_text(
        "const auditRows = " + json.dumps(rows, allow_nan=False) + ";\n"
    )
    fields = ["id", "gate", "window", "training", "visits", "status", "held", "span", "fullPeriod"]
    flat = [
        dict(
            {k: r.get(k) for k in fields},
            **{
                k + "_" + metric: r.get(k, {}).get(metric)
                for k in ("orbit", "single", "acceleration")
                for metric in ("period", "jitter", "rmse", "nll")
            },
        )
        for r in rows
    ]
    with open("survey/audit.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=flat[0].keys())
        w.writeheader()
        w.writerows(flat)
    for mode in ("early", "final"):
        for gate in ("4", "0"):
            scored = [
                r
                for r in rows
                if r["gate"] == gate and r["window"] == mode and r["status"] == "Scored"
            ]
            print(
                mode,
                gate,
                len(rows) // 4,
                "scored",
                len(scored),
                "at least 5",
                sum(r["held"] >= 5 for r in scored),
                "orbit beats both by NLL",
                sum(
                    r["orbit"]["nll"] < min(r["single"]["nll"], r["acceleration"]["nll"])
                    for r in scored
                ),
            )


if __name__ == "__main__":
    main()
