"""Fit each cached source independently. Preserve IDs as strings in JS."""

import csv
import json
from pathlib import Path

import numpy as np

from gaia_wobble.catalogue import ROOT
from gaia_wobble.experiment import reconstruct
from gaia_wobble.hd81040 import load


def analyse():
    def records(name):
        with Path("survey", name + ".csv").open() as f:
            return list(csv.DictReader(f))

    targets = records("targets")
    hits = {r["source_id"]: int(r["within_5_percent_of_10"]) for r in records("recovery")}
    cases = {}
    archive = Path("survey/visits.npz")
    visits = {}
    if archive.exists():
        with np.load(archive, allow_pickle=False) as cache:
            visits = {sid: cache[sid] for sid in cache.files}
    for row in targets:
        sid = row["source_id"]
        path = ROOT / (sid + ".csv")
        if (
            sid in cases
            or (archive.exists() and sid not in visits)
            or (not archive.exists() and not path.exists())
        ):
            continue
        try:
            data = visits[sid] if sid in visits else load(path, sid)
            if data.size == 0:
                continue
            held = int((data[0] < 127).sum())
            if data.shape[1] - held < 20 or not np.isfinite(data).all():
                continue
            result = reconstruct(data, None, held=held)
            case = dict(
                result,
                held=held,
                id=sid,
                name=row.get("known_system", ""),
                published=float(row["period"]) if row.get("period") else None,
            )
            json.dumps(case, allow_nan=False)
            cases[sid] = case
            visits[sid] = data
        except (ValueError, KeyError, np.linalg.LinAlgError) as err:
            print(sid, err)
    np.savez_compressed(archive, **visits)
    # Catalogue-only orbit visualisations are distinct from refits.
    for row in records("published"):
        sid = row["source_id"]
        if sid in cases:
            continue
        coeff = [float(row[k + "_thiele_innes"]) for k in "bagf"]
        ecc = float(row["eccentricity"])
        period = float(row["period"])
        if 0 <= ecc < 1 and np.isfinite(coeff).all():
            cases[sid] = dict(
                id=sid,
                name=row["known_system"],
                published=period,
                period=period,
                ecc=ecc,
                coeff=coeff,
                held=0,
                summary=True,
                hits=hits[sid],
                scans=[],
            )

    rows = sorted(cases.values(), key=lambda c: -c["held"])
    Path("web/catalogue.js").write_text(
        "const catalogue = " + json.dumps(rows, separators=(",", ":"), allow_nan=False) + ";\n"
    )
    tested = [r for r in rows if r["held"]]
    print(
        "Total",
        len(rows),
        "refitted",
        sum(not r.get("summary") for r in rows),
        "with early scans",
        len(tested),
        "orbit wins",
        sum(r["rms"] < r["nullRms"] for r in tested),
    )


if __name__ == "__main__":
    analyse()
