"""Train a network to see a second star in real Gaia RVS spectra.

    python -m gaia_wobble.rvs_net develop   # control stars only
    python -m gaia_wobble.rvs_net trusted   # five-fold test on trusted candidates; can be resumed
    python -m gaia_wobble.rvs_net report    # recovery of each method on the same cases
    python -m gaia_wobble.rvs_net known     # known binaries and other stars

Each star becomes a small image. The rows are the velocity separation that the Gaia
orbit predicts, and the columns are velocity in the residual line profile. A twin binary
draws a cross in this image. The network scores one image for each orbit drawn from the
Gaia errors and averages the evidence. docs/rvs_protocol.md gives the rules.
"""

import csv
import json
import sys

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn

from gaia_wobble import rvs_completeness as rc
from gaia_wobble import rvs_feasibility as rf
from gaia_wobble import rvs_search as rs

EDGES = np.arange(-90, 91, 6.0)  # km/s, predicted separation
N_BINS = len(EDGES) - 1
COLUMNS = np.arange(88, 213, 4)  # -62 to 62 km/s on rf.VGRID
TRAIN_DRAWS, TEST_DRAWS = 4, 24
FOLDS = 5
TEST_TRIALS = 8
EPOCHS = 10
PER_STAR = 40
N_NETS = 2
KNOWN_TWINS = ("S229", "S489", "S725", "S720")  # left out of training and hidden-twin tests


def best_template(data, weights, bank):
    mean = weights @ data / weights.sum()
    m, auto = max(bank, key=lambda b: (b[0][145:156] @ mean).max() / np.sqrt(b[1][0]))
    depth = max(float((m[145:156] @ mean).max()) / auto[0], 0.05)
    return m[COLUMNS], auto[0], depth


def images(star, t, data, weights, bank, draws, rng):
    """Residual line profiles stacked by predicted separation, one image per orbit draw."""
    m, power, depth = best_template(data, weights, bank)
    moving = data - weights @ data / weights.sum()
    profile = (moving @ m.T) * weights[:, None]
    out = np.zeros((draws, N_BINS, len(COLUMNS)), np.float32)
    signal = np.zeros((draws, N_BINS), np.float32)
    for k in range(draws):
        orbit = rf.draw_orbit(star["orbit"], rng) if k else rf.nominal(star["orbit"])
        mass = 2 * star["m1"] * (1 + 0.1 * rng.normal() * (k > 0))
        seps = rf.separation(t, orbit, mass)
        row = np.clip(np.digitize(seps, EDGES) - 1, 0, N_BINS - 1)
        member = np.zeros((N_BINS, len(t)))
        member[row, np.arange(len(t))] = 1
        total = member @ weights
        out[k] = member @ profile / np.sqrt(np.maximum(total, 1e-9) * power)[:, None]
        signal[k] = depth * np.sqrt(total * power)
    return np.arcsinh(out).astype(np.float16), np.log1p(signal).astype(np.float16)


class Net(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, width, 5, padding=2),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width, 5, padding=2),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(2 * width * (N_BINS // 8) * (len(COLUMNS) // 8), 48),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(48, 1),
        )

    def forward(self, image, signal):
        b, k, h, w = image.shape
        x = image.reshape(b * k, 1, h, w)
        s = signal.reshape(b * k, 1, h, 1).expand(-1, -1, -1, w)
        rows = torch.linspace(-1, 1, h).view(1, 1, h, 1).expand(b * k, 1, h, w)
        logit = self.body(torch.cat([x, s, rows], 1)).view(b, k)
        return torch.logsumexp(logit, 1) - np.log(k)


def load(stars):
    """Spectra of real stars, ready for hiding twins."""
    spec = rs.setup()["spec"]
    pool = []
    for s in stars:
        bank = rs.bank_for(spec, s["bp_rp"])
        ids, data, w = rs.load_star(rs.SPECTRA / f"{s['source_id']}.zip", bank)
        if len(ids) >= rs.MIN_TRANSITS:
            t = np.array([rs.visit(i)[0] for i in ids])
            pool.append(dict(star=s, t=t, data=data, w=w, bank=bank))
    return pool


def control_stars():
    with rs.CONTROLS.open() as f:
        rows = [r for r in csv.DictReader(f) if r["used"] == "yes"]
    return [dict(source_id=r["source_id"], bp_rp=float(r["bp_rp"])) for r in rows]


def noisier(data, weights, rng):
    """Copy of the spectra with extra noise, to cover fainter stars."""
    if rng.random() < 0.6:
        return data, weights
    extra = rng.uniform(0, 1.5) / np.sqrt(weights)
    data = data + rs.flatten(rng.normal(size=data.shape) * extra[:, None])
    return data, 1 / (1 / weights + extra**2)


def example(item, star, twin, rng):
    """One training case: the spectra of a real star, on the orbit of a candidate."""
    data, w = noisier(item["data"], item["w"], rng)
    if rng.random() < 0.5:
        order = rng.permutation(len(data))
        data, w = data[order], w[order]
    fake = rs.shifted(star, rng)
    q = rc.twin_mass_ratio(star["m1"], star["m2_dark"] or 10.0)
    if rng.random() < 0.4:
        q = rng.uniform(0.85, 1.0)
    mass = star["m1"] * (1 + q) * (1 + 0.1 * rng.normal())
    seps = rf.separation(item["t"], rf.draw_orbit(fake["orbit"], rng), mass)
    data = rc.split(data, w, seps, q) if twin else rs.wobble(data, seps, rng)
    return images(fake, item["t"], data, w, item["bank"], TRAIN_DRAWS, rng)


def make_set(items, orbits, per_star, seed):
    rng = np.random.default_rng(seed)
    x, s, y, who = [], [], [], []
    for i, item in enumerate(items):
        for k in range(per_star):
            a, b = example(item, orbits[rng.integers(len(orbits))], k % 2 == 1, rng)
            x.append(a), s.append(b), y.append(k % 2), who.append(i)
    return np.array(x), np.array(s), np.array(y, np.float32), np.array(who)


def tensors(image, signal, flip=False):
    image, signal = np.asarray(image, np.float32), np.asarray(signal, np.float32)
    if flip:
        image, signal = image[:, :, ::-1, ::-1].copy(), signal[:, :, ::-1].copy()
    return torch.from_numpy(image), torch.from_numpy(signal)


def train(x, s, y, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02)
    rng = np.random.default_rng(seed)
    steps = epochs * (len(y) // 128)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(epochs):
        order = rng.permutation(len(y))[: len(y) // 128 * 128].reshape(-1, 128)
        for j in order:
            # Swapping the two stars changes the sign of both axes.
            a, b = tensors(x[j], s[j], flip=rng.random() < 0.5)
            loss = nn.functional.binary_cross_entropy_with_logits(net(a, b), torch.from_numpy(y[j]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
    return net.eval()


@torch.no_grad()
def predict(nets, x, s):
    out = []
    for i in range(0, len(x), 128):
        views = [tensors(x[i : i + 128], s[i : i + 128], flip) for flip in (False, True)]
        both = [net(*view) for net in nets for view in views]
        out.append(torch.stack(both).mean(0).numpy())
    return np.concatenate(out)


def compare(null_a, twin_a, null_b, twin_b, rate=0.01):
    """Recovery of two scores at the same false-alarm rate on the same cases."""
    cut = [np.quantile(n, 1 - rate, method="higher") for n in (null_a, null_b)]
    return float((twin_a > cut[0]).mean()), float((twin_b > cut[1]).mean())


def candidates():
    return json.loads((rf.ROOT / "survey/planet_candidates.json").read_text())


def cases(item, rng, trials):
    """Hidden twins and single stars on the star's own orbit, scored by the existing search."""
    star, t, w, bank = item["star"], item["t"], item["w"], item["bank"]
    out = []
    for k in range(2 * trials):
        twin = k % 2 == 1
        # The orbit of a hidden twin is the star's own. A single star gets a wrong phase.
        orbit = star if twin else rs.shifted(star, rng)
        if twin:
            data = rc.hide(orbit, t, item["data"], w, rng)
        else:
            mass = 2 * star["m1"] * (1 + 0.1 * rng.normal())
            seps = rf.separation(t, rf.draw_orbit(orbit["orbit"], rng), mass)
            data = rs.wobble(item["data"], seps, rng)
        im = images(orbit, t, data, w, bank, TEST_DRAWS, rng)
        out.append((*im, twin, rs.score(orbit, t, data, w, bank, rng)))
    return out


def features(net, old):
    old = np.arcsinh(np.asarray(old) / 3)
    return np.c_[net, old, net * old, np.square(net), old**2, np.ones(len(old))]


def fit_blend(net, old, truth):
    """Logistic regression that combines the network with the existing search."""
    x, sign = features(net, old), 2 * np.asarray(truth) - 1

    def loss(w):
        return np.logaddexp(0, -sign * (x @ w)).mean() + 1e-4 * w @ w

    return minimize(loss, np.zeros(x.shape[1])).x


def stack(rows):
    x, s, truth, old = zip(*rows, strict=True)
    return x, s, np.array(truth, bool), np.array(old)


def run_fold(fold, items, controls, others):
    """Train without one fifth of the trusted stars, then test on them."""
    test = items[fold::FOLDS]
    rest = [x for k in range(FOLDS) if k != fold for x in items[k::FOLDS]]
    check, learn = rest[::6], [x for i, x in enumerate(rest) if i % 6]
    orbits = [x["star"] for x in learn] + others
    x, s, y, _ = make_set(learn + controls, orbits, PER_STAR, 100 + fold)
    print("fold", fold, "training cases", len(y), flush=True)
    nets = [train(x, s, y, 10 * fold + k) for k in range(N_NETS)]
    rng = np.random.default_rng([31, fold])
    vx, vs, truth, old = stack([c for i in check for c in cases(i, rng, 6)])
    net = predict(nets, vx, vs)
    blend = fit_blend(net, old, truth)
    values = features(net, old) @ blend
    cut = np.quantile(values[~truth], 0.99, method="higher")
    torch.save(
        dict(nets=[n.state_dict() for n in nets], blend=blend.tolist(), cut=float(cut)),
        rf.ROOT / f"data/net/fold{fold}.pt",
    )
    rows = []
    for item in test:
        tx, ts, truth, old = stack(cases(item, rng, TEST_TRIALS))
        net = predict(nets, tx, ts)
        both = features(net, old) @ blend
        for k in range(len(net)):
            rows.append(
                dict(
                    label=item["star"]["label"],
                    fold=fold,
                    twin=int(truth[k]),
                    network=round(float(net[k]), 3),
                    search=round(float(old[k]), 3),
                    combined=round(float(both[k]), 3),
                )
            )
    return rows


def write(name, rows):
    with (rf.ROOT / f"survey/{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trusted():
    folder = rf.ROOT / "data/net"
    folder.mkdir(exist_ok=True)
    stars = candidates()
    good = [s for s in stars if (s["p_dark"] or 0) >= rc.TRUSTED and s["label"] not in KNOWN_TWINS]
    others = [s for s in stars if (s["p_dark"] or 0) < rc.TRUSTED]
    items, controls = load(good), load(control_stars())
    order = np.random.default_rng(6).permutation(len(items))
    items = [items[i] for i in order]
    rows = []
    for fold in range(FOLDS):
        saved = folder / f"fold{fold}.json"
        if not saved.exists():
            saved.write_text(json.dumps(run_fold(fold, items, controls, others)))
        rows += json.loads(saved.read_text())
    write("rvs_net_trusted", rows)


def known():
    """Score the real spectra of the third-test stars with all five trained sets."""
    stars = json.loads((rf.ROOT / "survey/survey_binaries.json").read_text())
    saved = [torch.load(rf.ROOT / f"data/net/fold{k}.pt") for k in range(FOLDS)]
    rows = []
    for item in load(stars):
        star = item["star"]
        rng = np.random.default_rng([32, int(star["label"][1:])])
        args = (star, item["t"], item["data"], item["w"], item["bank"])
        x, s = images(*args, TEST_DRAWS, rng)
        old = rs.score(*args, rng)
        both, alone = [], []
        for fold in saved:
            nets = []
            for state in fold["nets"]:
                net = Net()
                net.load_state_dict(state)
                nets.append(net.eval())
            value = predict(nets, x[None], s[None])
            alone.append(value[0])
            both.append((features(value, [old]) @ fold["blend"])[0] - fold["cut"])
        rows.append(
            dict(
                label=star["label"],
                binary=int(star["binary"]),
                network=round(float(np.mean(alone)), 3),
                search=round(old, 3),
                margin=round(float(np.mean(both)), 3),
            )
        )
    write("rvs_net_known", rows)
    for value, name in ((1, "binaries"), (0, "others")):
        group = [r["margin"] > 0 for r in rows if r["binary"] == value]
        print(f"{name} flagged: {sum(group)} of {len(group)}")


def report(rate=0.01, draws=2000):
    with (rf.ROOT / "survey/rvs_net_trusted.csv").open() as f:
        rows = list(csv.DictReader(f))
    colour = {s["label"]: s["bp_rp"] for s in candidates()}
    with (rf.ROOT / "survey/rvs_planet_candidates_survey.csv").open() as f:
        cuts = {r["label"]: float(r["cut"]) for r in csv.DictReader(f)}
    labels = sorted({r["label"] for r in rows})
    row = np.array([labels.index(r["label"]) for r in rows])
    twin = np.array([r["twin"] == "1" for r in rows])
    red = np.array([colour[r["label"]] > 1.5 for r in rows])
    search = np.array([float(r["search"]) for r in rows])
    scores = {
        "search": search,
        "search, own thresholds": search / np.array([cuts[r["label"]] for r in rows]),
        "network": np.array([float(r["network"]) for r in rows]),
        "combined": np.array([float(r["combined"]) for r in rows]),
    }
    rng = np.random.default_rng(8)
    counts = [np.ones(len(labels))] + [
        np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
        for _ in range(draws)
    ]
    for group, keep in (("all", red | ~red), ("red", red), ("blue", ~red)):
        found = {}
        for name, score in scores.items():
            order = np.argsort(-score, kind="stable")
            value = []
            for c in counts:
                w = c[row][order]
                null = np.cumsum(w * ~twin[order])
                above = null <= rate * null[-1]
                hit = w * (twin & keep)[order]
                value.append((hit * above).sum() / hit.sum())
            found[name] = np.array(value)
        best = max(("search", "search, own thresholds"), key=lambda k: found[k][0])
        for name, value in found.items():
            low, high = np.quantile(value[1:] - found[best][1:], (0.025, 0.975))
            print(
                f"{group:5}{name:24}{value[0]:.1%}  against {best}: "
                f"{value[0] - found[best][0]:+.1%} ({low:+.1%} to {high:+.1%})"
            )


def develop():
    items = load(control_stars())
    orbits = [s for s in candidates() if (s["p_dark"] or 0) < rc.TRUSTED]
    order = np.random.default_rng(5).permutation(len(items))
    held, used = order[::3], np.setdiff1d(order, order[::3])
    x, s, y, _ = make_set([items[i] for i in used], orbits, 120, 1)
    print("training cases", len(y), flush=True)
    nets = [train(x, s, y, k) for k in range(N_NETS)]
    rng = np.random.default_rng(2)
    a, b, truth, old = [], [], [], []
    for i in held:
        item = items[i]
        for k in range(40):
            star = orbits[rng.integers(len(orbits))]
            fake = rs.shifted(star, rng)
            if k % 2:
                data = rc.hide(fake, item["t"], item["data"], item["w"], rng)
            else:
                mass = 2 * star["m1"]
                seps = rf.separation(item["t"], rf.draw_orbit(fake["orbit"], rng), mass)
                data = rs.wobble(item["data"], seps, rng)
            im = images(fake, item["t"], data, item["w"], item["bank"], TEST_DRAWS, rng)
            a.append(im[0]), b.append(im[1]), truth.append(k % 2)
            old.append(rs.score(fake, item["t"], data, item["w"], item["bank"], rng))
    truth, old = np.array(truth, bool), np.array(old)
    new = predict(nets, a, b)
    np.savez(rf.ROOT / "data/third/net_dev.npz", new=new, old=old, truth=truth)
    for rate in (0.005, 0.01, 0.02, 0.05):
        r = compare(new[~truth], new[truth], old[~truth], old[truth], rate)
        print(f"false alarms {rate:.1%}: network {r[0]:.1%}, existing search {r[1]:.1%}")


MODES = {"develop": develop, "trusted": trusted, "known": known, "report": report}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        raise SystemExit(__doc__)
    MODES[sys.argv[1]]()
