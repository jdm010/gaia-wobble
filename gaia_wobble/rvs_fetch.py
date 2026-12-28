"""Download Gaia DR4 RVS epoch spectra into data/rvs/, one zip per star.

    python -m gaia_wobble.rvs_fetch controls
    python -m gaia_wobble.rvs_fetch known_outcomes

Finished files are kept, so an interrupted download can be run again.
"""

import csv
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from gaia_wobble.rvs_feasibility import ROOT

SPECTRA = ROOT / "data/rvs"
SERVICE = "https://gea.esac.esa.int/data-server/data?"


def complete(path):
    try:
        with zipfile.ZipFile(path) as z:
            return bool(z.namelist()) and z.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def fetch(source_id, attempts=4):
    path = SPECTRA / f"{source_id}.zip"
    if complete(path):
        return True
    query = urlencode(
        dict(
            ID=source_id,
            RELEASE="Gaia DR4",
            RETRIEVAL_TYPE="EPOCH_SPECTRUM_RVS",
            DATA_STRUCTURE="DATAMODEL_STANDARD",
            FORMAT="csv",
        )
    )
    part = path.with_suffix(".part")
    for k in range(attempts):
        try:
            with urlopen(SERVICE + query, timeout=300) as r:
                part.write_bytes(r.read())
        except (URLError, TimeoutError, ConnectionError):
            pass
        if complete(part):
            part.replace(path)
            return True
        time.sleep(5 * (k + 1))
    part.unlink(missing_ok=True)
    return False


def sources(sample):
    if sample == "controls":
        with (ROOT / "survey/rvs_controls.csv").open() as f:
            return [r["source_id"] for r in csv.DictReader(f) if r["used"] == "yes"]
    return [s["source_id"] for s in json.loads((ROOT / f"survey/{sample}.json").read_text())]


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    SPECTRA.mkdir(parents=True, exist_ok=True)
    ids = sources(sys.argv[1])
    with ThreadPoolExecutor(4) as pool:
        done = list(pool.map(fetch, ids))
    missing = [i for i, ok in zip(ids, done, strict=True) if not ok]
    print(f"{len(ids) - len(missing)} of {len(ids)} stars downloaded")
    if missing:
        raise SystemExit("missing: " + " ".join(missing))


if __name__ == "__main__":
    main()
