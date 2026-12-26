"""Exploratory Gaia DR4 circular fit. Simplified transit filtering and weights."""

import csv
import json
from datetime import date
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from gaia_wobble.experiment import reconstruct

SOURCE = "637329067477530368"
URL = (
    "https://gea.esac.esa.int/data-server/data?ID="
    + SOURCE
    + "&RELEASE=Gaia%20DR4&RETRIEVAL_TYPE=EPOCH_ASTROMETRY&DATA_STRUCTURE=DATAMODEL_STANDARD&FORMAT=csv"
)
CACHE = Path("data/hd81040.raw")
START = (date(2014, 7, 25) - date(2010, 1, 1)).days


def load(cache=CACHE, source=SOURCE):
    snapshot = Path("survey/hd.npy")
    if cache == CACHE and source == SOURCE and not cache.exists() and snapshot.exists():
        return np.load(snapshot, allow_pickle=False)
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        with urlopen(URL.replace(SOURCE, source), timeout=120) as response:
            raw = response.read()
        if not raw.startswith(b"solution_id,source_id"):
            raise ValueError("Expected Gaia epoch CSV")
        cache.write_bytes(raw)
    visits = []
    with cache.open() as f:
        for row in csv.DictReader(f):
            if row["source_id"] != source:
                raise ValueError("Wrong source")
            if not row["parallax_factor_al"] or "true" not in row["used_by_agis_al"]:
                continue
            # Drop Sky Mapper. Use one summary per transit, not independent CCDs.
            t, theta, y, sigma = np.array(
                [
                    np.fromstring(row[k].strip("()"), sep=",")[1:]
                    for k in (
                        "obs_time_tcb",
                        "scan_pos_angle",
                        "centroid_pos_al",
                        "centroid_pos_error_al",
                    )
                ]
            )
            ok = np.isfinite(t + theta + y + sigma) & (sigma > 0) & (abs(y) < 1e5)
            if ok.sum() < 5:
                continue

            def med(arr, ok=ok):
                return np.median(arr[ok])

            visits.append(
                [
                    (med(t) + float(row["obs_time_bary_corr"])) / 8.64e13 - START,
                    np.deg2rad(med(theta)),
                    float(row["parallax_factor_al"]),
                    med(y),
                    np.hypot(med(sigma) / np.sqrt(ok.sum()), 0.10),
                ]
            )
    return np.array(sorted(visits)).T


if __name__ == "__main__":
    data = load()
    count = int((data[0] < 127).sum())
    print(data.shape, count, data[0, :10])
    result = reconstruct(data, None, held=count)
    print({k: v for k, v in result.items() if k != "scans"})
    print(np.percentile(np.abs(np.array(result["scans"])[:, 2]), [0, 50, 95, 100]))
    Path("web/real.js").write_text(
        "const real = " + json.dumps(dict(result, held=count), allow_nan=False) + ";\n"
    )
