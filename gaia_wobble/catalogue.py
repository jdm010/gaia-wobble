"""Download a small Gaia DR4 sample and fit circular orbits in batches."""

import csv
import gzip
import io
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path("data/catalogue")
ROOT.mkdir(parents=True, exist_ok=True)
QUERY = """SELECT TOP 260 c.source_id,c.known_system,n.period,n.eccentricity
FROM gaiadr4.gaia_exoplanet_candidates AS c
JOIN gaiadr4.nss_two_body_orbit AS n ON n.source_id=c.source_id
WHERE n.period BETWEEN 120 AND 1500 AND n.solution_type LIKE 'Orbital%'"""


def candidates():
    path = ROOT / "targets.csv"
    if ROOT == Path("data/catalogue") and Path("survey/targets.csv").exists():
        path = Path("survey/targets.csv")
    if not path.exists():
        payload = urlencode(
            dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", PHASE="RUN", QUERY=QUERY)
        )
        job = urlopen(
            "https://gea.esac.esa.int/tap-server/tap/async", payload.encode(), timeout=60
        ).geturl()
        print(job)
        for _ in range(30):
            phase = urlopen(job + "/phase", timeout=40).read().decode().strip()
            if phase == "COMPLETED":
                break
            if phase in ("ERROR", "ABORTED"):
                raise RuntimeError(urlopen(job + "/error").read()[:1500])
            time.sleep(3)
        else:
            raise TimeoutError(job)
        raw = urlopen(job + "/results/result", timeout=90).read()
        if not raw.startswith(b"source_id"):
            raise ValueError(raw[:200])
        path.write_bytes(raw)
    with path.open() as file:
        return {r["source_id"]: r for r in csv.DictReader(file)}


def fetch(ids):
    url = "https://gea.esac.esa.int/data-server/data?" + urlencode(
        dict(
            ID=",".join(ids),
            RELEASE="Gaia DR4",
            RETRIEVAL_TYPE="EPOCH_ASTROMETRY",
            DATA_STRUCTURE="DATAMODEL_STANDARD",
            FORMAT="csv",
        )
    )
    raw = urlopen(url, timeout=480).read()
    if raw.startswith(b"PK"):
        z = zipfile.ZipFile(io.BytesIO(raw))
        chunks = [z.read(n) for n in z.namelist() if not n.endswith("/")]
    else:
        chunks = [raw]
    groups = {}
    for chunk in chunks:
        if chunk.startswith(b"\x1f\x8b"):
            chunk = gzip.decompress(chunk)
        if not chunk.startswith(b"solution_id"):
            raise ValueError(chunk[:100])
        header, *lines = chunk.splitlines()
        for line in lines:
            if line:
                sid = line.split(b",", 2)[1].decode()
                if sid in ids:
                    groups.setdefault(sid, [header]).append(line)
    for sid, lines in groups.items():
        (ROOT / (sid + ".csv")).write_bytes(b"\n".join(lines) + b"\n")
    print("downloaded", len(groups), "of", len(ids))


if __name__ == "__main__":
    targets = candidates()
    missing = [s for s in targets if not (ROOT / (s + ".csv")).exists()]
    print(len(targets), len(missing))
    for i in range(0, len(missing), 6):
        fetch(missing[i : i + 6])
