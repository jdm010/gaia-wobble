"""Estimate the fraction of trusted candidates that are twin binaries.

    python -m gaia_wobble.rvs_fraction

Combines the search on the Gaia orbit with the search for a period from the spectra
alone. docs/rvs_protocol.md gives the method.
"""

import csv
import json

import numpy as np

from gaia_wobble import rvs_feasibility as rf

RED = 1.5  # BP-RP


def interval(found, rates):
    """Estimate and 95% range for a binomial count with a Jeffreys prior."""
    n, rate = len(rates), float(np.mean(rates))
    f = np.linspace(1e-6, 1, 400_001)
    p = f * rate
    log = (found - 0.5) * np.log(p) + (n - found - 0.5) * np.log1p(-p)
    total = np.cumsum(np.exp(log - log.max()))
    low, high = np.interp((0.025, 0.975), total / total[-1], f)
    return found / (n * rate), float(low), float(high)


def table(name):
    with (rf.ROOT / f"survey/{name}.csv").open() as f:
        return {r["label"]: r for r in csv.DictReader(f)}


def main():
    colour = {
        s["label"]: s["bp_rp"]
        for s in json.loads((rf.ROOT / "survey/planet_candidates.json").read_text())
    }
    hidden = table("rvs_completeness_trusted")
    survey = table("rvs_planet_candidates_survey")
    period = table("rvs_period_candidates")
    alone = {k: int(r["found"]) / int(r["trials"]) for k, r in hidden.items()}
    twins = table("rvs_completeness_orbit")
    orbit = {k: int(twins[k]["found"]) / int(twins[k]["trials"]) for k in hidden}
    confirmed = {
        k
        for k in hidden
        if period[k]["match"] == "True"
        and min(float(period[k]["gain"]), float(period[k]["margin"])) >= 10
    }
    flagged = {k for k in hidden if survey[k]["flagged"] == "True"}
    searches = {
        "spectra alone": (alone, confirmed),
        "Gaia orbit": (orbit, flagged),
        "either, confirmed": ({k: max(alone[k], orbit[k]) for k in hidden}, confirmed),
        "either, all flags": ({k: max(alone[k], orbit[k]) for k in hidden}, confirmed | flagged),
    }
    groups = {
        "all": list(hidden),
        "blue": [k for k in hidden if colour[k] <= RED],
        "red": [k for k in hidden if colour[k] > RED],
    }
    samples = table("gaia_samples")
    for name, column in (("Gold", "gold_sample"), ("metals", "metallicity_used")):
        groups[name] = [k for k in hidden if samples[k][column] == "true"]
        groups["not " + name] = [k for k in hidden if samples[k][column] == "false"]
    for name, (rate, found) in searches.items():
        for group, labels in groups.items():
            hits = sorted(found & set(labels))
            rates = [rate[k] for k in labels]
            best, low, high = interval(len(hits), rates)
            print(
                f"{name:18} {group:10} {len(labels):4} stars, recovery {np.mean(rates):.0%}, "
                f"fraction {best:.1%} ({low:.1%} to {high:.1%}) {' '.join(hits)}"
            )


if __name__ == "__main__":
    main()
