"""DR4 NSS-inspired visit reduction. Preserve raw TCB for the holdout."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from gaia_wobble.catalogue import ROOT, candidates
from gaia_wobble.hd81040 import CACHE, SOURCE, START

CUT = 154999999999813535
DAY = 86_400_000_000_000
MIN_SEPARATION = 100 * 60 * 10**9  # approximate 106 min less six min margin


def vector(row, key, dtype=float):
    raw = row[key].strip().strip("()").split(",")
    if len(raw) != 10:
        raise ValueError(f"{key}: expected 10 CCDs")
    return np.array([dtype(v.strip()) for v in raw[1:]])


def reduce_visit(row, counts, gate=4):
    if row["blended"].strip().lower() != "false":
        counts["blend"] += 1
        return
    if not (float(row["g_class"] or "nan") > 1 or float(row["g_mag"] or "nan") <= 13.3):
        counts["class"] += 1
        return
    pf, bc = [float(row[k] or "nan") for k in ("parallax_factor_al", "obs_time_bary_corr")]
    if not np.isfinite(pf + bc):
        counts["missing"] += 1
        return
    t = vector(row, "obs_time_tcb", lambda s: int(s) if s.lstrip("-").isdigit() else 0)
    th = np.deg2rad(vector(row, "scan_pos_angle"))
    y, err, flags, gates = [
        vector(row, k)
        for k in ("centroid_pos_al", "centroid_pos_error_al", "ccd_proc_flags", "gates")
    ]
    valid = (t > 0) & np.isfinite(th + y + err) & (err > 0)
    extra = np.where(np.arange(9) == 0, np.isin(flags, [9024, 9040]), flags == 832)
    keep = valid & (np.isin(flags, [0, 8192]) | ((gates == gate) & extra))
    counts["ccd_invalid"] += int((~valid).sum())
    counts["ccd_flagged"] += int((valid & ~keep).sum())
    if keep.sum() < 5:
        counts["too_few"] += 1
        return
    delta = abs(y - np.median(y[keep]))
    clipped = keep & (delta > 3 * 1.4826 * np.median(delta[keep]))
    counts["ccd_clipped"] += int(clipped.sum())
    keep &= ~clipped
    if keep.sum() < 5:
        counts["clipping"] += 1
        return
    if t[keep].min() <= CUT < t[keep].max():
        counts["straddled"] += 1
        return
    w = err[keep] ** -2

    def mean(a):
        return np.average(a[keep], weights=w)

    origin = int(t[keep].min())
    raw = origin + round(mean(t - origin))
    theta = np.arctan2(mean(np.sin(th)), mean(np.cos(th)))
    return raw, [(raw + bc) / DAY - START, theta, pf, mean(y), 1 / np.sqrt(w.sum())]


def read(path, sid, gate=4):
    counts = Counter()
    visits = []
    with path.open() as file:
        for row in csv.DictReader(file):
            if row["source_id"] != sid:
                raise ValueError("Source mismatch")
            counts["raw"] += 1
            result = reduce_visit(row, counts, gate)
            if result:
                visits.append(result)
    visits.sort()
    close = set()
    for i in range(1, len(visits)):
        if visits[i][0] - visits[i - 1][0] < MIN_SEPARATION:
            close.update([i - 1, i])
    kept = [v for i, v in enumerate(visits) if i not in close]
    counts.update(close=len(close), retained=len(kept))
    return (
        np.array([v[0] for v in kept], dtype=np.int64),
        np.array([v[1] for v in kept], dtype=float).reshape(-1, 5).T,
        counts,
    )


def snapshot():
    import hashlib
    import json

    dest = Path("survey/epochs.npz")
    records = {}
    audit = Path("survey/filters.json")
    report = json.loads(audit.read_text()) if audit.exists() else {}
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            records = dict(f)
    for sid, path in [(SOURCE, CACHE)] + [(s, ROOT / (s + ".csv")) for s in candidates()]:
        if not path.exists():
            continue
        info = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for gate in (4, 0):
            raw, data, counts = read(path, sid, gate)
            key = sid + "_" + str(gate)
            records[key] = data
            records[key + "_tcb"] = raw
            info[str(gate)] = dict(counts)
        report[sid] = info
    if not records:
        raise RuntimeError("No cached epochs")
    np.savez_compressed(dest, **records)
    audit.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(len(report), "sources", sum(r["4"]["retained"] for r in report.values()), "gate-4 visits")


if __name__ == "__main__":
    snapshot()
