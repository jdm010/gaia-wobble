"""Resume cached DataLink downloads in small batches. Re-run ingest.py and audit.py to include them."""

from concurrent.futures import ThreadPoolExecutor

from gaia_wobble.catalogue import ROOT, candidates, fetch


def run(ids):
    try:
        fetch(ids)
    except (OSError, ValueError) as error:
        print("Batch failed:", ids, error)
    return [sid for sid in ids if not (ROOT / (sid + ".csv")).exists()]


if __name__ == "__main__":
    ids = [i for i in candidates() if not (ROOT / (i + ".csv")).exists()]
    with ThreadPoolExecutor(3) as pool:
        missing = sum(pool.map(run, [ids[k : k + 6] for k in range(0, len(ids), 6)]), [])
    if missing:
        raise SystemExit(
            f"{len(missing)} archive sources still missing. Successful batches are cached."
        )
