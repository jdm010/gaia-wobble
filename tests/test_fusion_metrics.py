"""Tests for the fusion metrics (summarize, paired bootstrap, logistic baseline)."""

import copy
import json
import math
import random
import unittest

import numpy as np

from gaia_wobble import fusion_metrics as fm
from gaia_wobble import transfer_metrics as tm

BG_CYCLE = ("quiet", "activity", "instrument")
SYSTEMS = ("none", "planet", "twin")


def _row(split, source, background, triplet, system, detect, dark, model="network", subset="AP"):
    return {
        "split": split,
        "source": source,
        "background": background,
        "triplet": triplet,
        "system": system,
        "subset": subset,
        "model": model,
        "detect": float(detect),
        "dark": float(dark),
    }


def _json_safe(testcase, obj):
    text = json.dumps(obj, allow_nan=False)
    testcase.assertNotIn("NaN", text)
    testcase.assertNotIn("Infinity", text)
    return json.loads(text)


# ---------------------------------------------------------------------------
# summarize fixture: hand-computed single cell (network, AP)
# ---------------------------------------------------------------------------


def summarize_rows():
    """Calibration: 49 none detect 0.00..0.48, 19 twin dark 0.00..0.18.

    alpha=.02, n=49: m=floor(.02*50)=1 -> detect_cut = largest none detect = 0.48.
    alpha=.05, n=19: m=floor(.05*20)=1 -> dark_cut  = largest twin dark  = 0.18.
    """
    rows = []
    for i in range(49):
        rows.append(_row("cal", "C", BG_CYCLE[i % 3], i, "none", i / 100.0, 0.0))
    for i in range(19):
        rows.append(_row("cal", "C", BG_CYCLE[i % 3], 1000 + i, "twin", 0.0, i / 100.0))
        rows.append(_row("cal", "C", BG_CYCLE[(i + 1) % 3], 2000 + i, "planet", 0.0, 0.5))

    test = {
        "quiet": {
            0: {"none": (0.50, 0.10), "planet": (0.60, 0.90), "twin": (0.70, 0.18)},
            1: {"none": (0.48, 0.05), "planet": (0.48, 0.80), "twin": (0.40, 0.10)},
            2: {"none": (0.20, 0.19), "planet": (0.90, 0.50), "twin": (0.80, 0.20)},
        },
        "activity": {
            0: {"none": (0.10, 0.50), "planet": (0.50, 0.50), "twin": (0.30, 0.50)},
            1: {"none": (0.20, 0.00), "planet": (0.30, 0.50), "twin": (0.10, 0.50)},
        },
        "instrument": {
            0: {"none": (0.00, 0.00), "planet": (0.10, 0.50), "twin": (0.20, 0.60)},
            1: {"none": (0.30, 0.70), "planet": (0.40, 0.70), "twin": (0.45, 0.80)},
        },
    }
    for background, triplets in test.items():
        for triplet, scores in triplets.items():
            for system in SYSTEMS:
                detect, dark = scores[system]
                rows.append(_row("test", "T", background, triplet, system, detect, dark))
    return rows


class SummarizeTests(unittest.TestCase):
    def setUp(self):
        self.rows = summarize_rows()
        self.summary = fm.summarize(self.rows)
        self.cell = self.summary["cells"][0]

    def test_top_level_schema_and_json(self):
        self.assertEqual(set(self.summary), {"alpha", "dark_alpha", "cells"})
        self.assertEqual(self.summary["alpha"], 0.02)
        self.assertEqual(self.summary["dark_alpha"], 0.05)
        self.assertEqual(len(self.summary["cells"]), 1)
        self.assertEqual(
            set(self.cell),
            {
                "model",
                "subset",
                "calibration",
                "detect_cut",
                "detect_cut_infinite",
                "dark_cut",
                "dark_cut_infinite",
                "test",
            },
        )
        self.assertEqual(self.cell["model"], "network")
        self.assertEqual(self.cell["subset"], "AP")
        self.assertEqual(set(self.cell["test"]), {"all", "quiet", "activity", "instrument"})
        self.assertEqual(self.cell["calibration"], {"none": 49, "planet": 19, "twin": 19})
        self.assertEqual(self.cell["detect_cut"], 0.48)
        self.assertFalse(self.cell["detect_cut_infinite"])
        self.assertEqual(self.cell["dark_cut"], 0.18)
        self.assertFalse(self.cell["dark_cut_infinite"])
        _json_safe(self, self.summary)

    def test_block_keys(self):
        block = self.cell["test"]["quiet"]
        self.assertEqual(set(block), {"detection", "typing", "end_to_end"})
        self.assertEqual(
            set(block["detection"]),
            {
                "cut",
                "cut_infinite",
                "pos",
                "tp",
                "tpr",
                "tpr_ci",
                "planet",
                "twin",
                "neg",
                "fp",
                "fpr",
                "fpr_ci",
                "auc",
            },
        )
        for name in ("planet", "twin"):
            self.assertEqual(set(block["detection"][name]), {"pos", "tp", "tpr", "tpr_ci"})
        self.assertEqual(set(block["typing"]), {"dark_cut", "dark_cut_infinite", "all", "detected"})
        for name in ("all", "detected"):
            self.assertEqual(set(block["typing"][name]), {"pos", "neg", "auc"})
        self.assertEqual(set(block["end_to_end"]), {"planet", "twin", "none"})
        for name in ("planet", "twin", "none"):
            self.assertEqual(
                set(block["end_to_end"][name]), {"called_planet", "total", "rate", "ci"}
            )

    def test_quiet_hand_computed(self):
        q = self.cell["test"]["quiet"]
        d = q["detection"]
        # none: [0.50, 0.48, 0.20] -> only 0.50 > 0.48
        self.assertEqual((d["neg"], d["fp"]), (3, 1))
        self.assertAlmostEqual(d["fpr"], 1 / 3)
        self.assertEqual(d["fpr_ci"], [float(x) for x in tm._wilson(1, 3)])
        # planets: 0.60, 0.48, 0.90 -> 2 detected; twins: 0.70, 0.40, 0.80 -> 2 detected
        self.assertEqual((d["planet"]["pos"], d["planet"]["tp"]), (3, 2))
        self.assertEqual((d["twin"]["pos"], d["twin"]["tp"]), (3, 2))
        self.assertEqual((d["pos"], d["tp"]), (6, 4))
        self.assertAlmostEqual(d["tpr"], 2 / 3)
        self.assertEqual(d["tpr_ci"], [float(x) for x in tm._wilson(4, 6)])
        self.assertEqual(d["planet"]["tpr_ci"], [float(x) for x in tm._wilson(2, 3)])
        self.assertEqual(d["twin"]["tpr_ci"], [float(x) for x in tm._wilson(2, 3)])
        # AUC: pairwise credits 3 + 1.5 (tie at 0.48) + 3 + 3 + 1 + 3 = 14.5 of 18
        self.assertAlmostEqual(d["auc"], 14.5 / 18.0)
        self.assertEqual(d["cut"], 0.48)
        self.assertFalse(d["cut_infinite"])

        t = q["typing"]
        self.assertEqual(t["dark_cut"], 0.18)
        self.assertEqual((t["all"]["pos"], t["all"]["neg"]), (3, 3))
        self.assertAlmostEqual(t["all"]["auc"], 1.0)
        self.assertEqual((t["detected"]["pos"], t["detected"]["neg"]), (2, 2))
        self.assertAlmostEqual(t["detected"]["auc"], 1.0)

        e = q["end_to_end"]
        # planet 0: 0.60>0.48 & 0.90>0.18 yes; planet 1: detect == cut -> no; planet 2: yes
        self.assertEqual(e["planet"]["called_planet"], 2)
        self.assertEqual(e["planet"]["total"], 3)
        self.assertAlmostEqual(e["planet"]["rate"], 2 / 3)
        # twin 0: dark == dark_cut is NOT >; twin 1: not detected; twin 2: both >
        self.assertEqual(e["twin"]["called_planet"], 1)
        self.assertEqual(e["twin"]["total"], 3)
        self.assertAlmostEqual(e["twin"]["rate"], 1 / 3)
        # none 0: detect > cut but dark 0.10 <= 0.18; others not detected
        self.assertEqual(e["none"]["called_planet"], 0)
        self.assertEqual(e["none"]["total"], 3)
        self.assertEqual(e["none"]["rate"], 0.0)
        self.assertEqual(e["none"]["ci"][0], 0.0)
        self.assertEqual(e["none"]["ci"], [float(x) for x in tm._wilson(0, 3)])

    def test_activity_ties_and_empty_detected_typing(self):
        a = self.cell["test"]["activity"]
        d = a["detection"]
        self.assertEqual((d["neg"], d["fp"]), (2, 0))
        self.assertEqual(d["fpr"], 0.0)
        self.assertEqual((d["planet"]["pos"], d["planet"]["tp"]), (2, 1))
        self.assertEqual((d["twin"]["pos"], d["twin"]["tp"]), (2, 0))
        self.assertEqual(d["twin"]["tpr"], 0.0)
        self.assertEqual(d["twin"]["tpr_ci"], [float(x) for x in tm._wilson(0, 2)])
        self.assertEqual((d["pos"], d["tp"]), (4, 1))
        self.assertAlmostEqual(d["tpr"], 0.25)
        # positives [0.50, 0.30, 0.30, 0.10] vs negatives [0.10, 0.20]:
        # credits 2 + 2 + 2 + 0.5 (tie at 0.10) = 6.5 of 8
        self.assertAlmostEqual(d["auc"], 6.5 / 8.0)

        t = a["typing"]
        # all four dark scores are exactly 0.50 -> exact tie gives AUC 0.5
        self.assertEqual(t["all"]["auc"], 0.5)
        self.assertEqual((t["all"]["pos"], t["all"]["neg"]), (2, 2))
        # only one planet detected and no twins detected -> undefined, not NaN
        self.assertEqual(t["detected"], {"pos": 1, "neg": 0, "auc": None})

        e = a["end_to_end"]
        self.assertEqual((e["planet"]["called_planet"], e["planet"]["total"]), (1, 2))
        self.assertEqual((e["twin"]["called_planet"], e["twin"]["total"]), (0, 2))
        self.assertEqual(e["twin"]["rate"], 0.0)
        self.assertEqual(e["twin"]["ci"], [float(x) for x in tm._wilson(0, 2)])
        self.assertEqual((e["none"]["called_planet"], e["none"]["total"]), (0, 2))

    def test_instrument_zero_detections(self):
        ins = self.cell["test"]["instrument"]
        d = ins["detection"]
        self.assertEqual((d["pos"], d["tp"]), (4, 0))
        self.assertEqual(d["tpr"], 0.0)
        self.assertEqual(d["tpr_ci"][0], 0.0)
        self.assertEqual(d["tpr_ci"][1], float(tm._wilson(0, 4)[1]))
        self.assertEqual(d["planet"]["tpr"], 0.0)
        self.assertEqual(d["twin"]["tpr"], 0.0)
        self.assertEqual((d["neg"], d["fp"], d["fpr"]), (2, 0, 0.0))
        # positives [0.10, 0.20, 0.40, 0.45] vs negatives [0.00, 0.30]: 1+1+2+2 = 6/8
        self.assertAlmostEqual(d["auc"], 0.75)

        t = ins["typing"]
        self.assertEqual((t["all"]["pos"], t["all"]["neg"]), (2, 2))
        # planets [0.50, 0.70] vs twins [0.60, 0.80]: only 0.70 beats 0.60 -> 1/4
        self.assertAlmostEqual(t["all"]["auc"], 0.25)
        self.assertEqual(t["detected"], {"pos": 0, "neg": 0, "auc": None})

        e = ins["end_to_end"]
        for name, total in (("planet", 2), ("twin", 2), ("none", 2)):
            self.assertEqual(e[name]["called_planet"], 0)
            self.assertEqual(e[name]["total"], total)
            self.assertEqual(e[name]["rate"], 0.0)
            self.assertEqual(e[name]["ci"][0], 0.0)

    def test_all_background_pools_test_rows(self):
        all_block = self.cell["test"]["all"]
        d = all_block["detection"]
        self.assertEqual((d["neg"], d["fp"]), (7, 1))
        self.assertAlmostEqual(d["fpr"], 1 / 7)
        self.assertEqual((d["planet"]["pos"], d["planet"]["tp"]), (7, 3))
        self.assertEqual((d["twin"]["pos"], d["twin"]["tp"]), (7, 2))
        self.assertEqual((d["pos"], d["tp"]), (14, 5))
        self.assertAlmostEqual(d["tpr"], 5 / 14)
        # pairwise credits over pooled rows: 70 of 14*7 = 98
        self.assertAlmostEqual(d["auc"], 70.0 / 98.0)

        t = all_block["typing"]
        self.assertEqual((t["all"]["pos"], t["all"]["neg"]), (7, 7))
        self.assertAlmostEqual(t["all"]["auc"], 35.5 / 49.0)
        self.assertEqual((t["detected"]["pos"], t["detected"]["neg"]), (3, 2))
        self.assertAlmostEqual(t["detected"]["auc"], 1.0)

        e = all_block["end_to_end"]
        self.assertEqual((e["planet"]["called_planet"], e["planet"]["total"]), (3, 7))
        self.assertAlmostEqual(e["planet"]["rate"], 3 / 7)
        self.assertEqual((e["twin"]["called_planet"], e["twin"]["total"]), (1, 7))
        self.assertAlmostEqual(e["twin"]["rate"], 1 / 7)
        self.assertEqual((e["none"]["called_planet"], e["none"]["total"]), (0, 7))
        self.assertEqual(e["none"]["rate"], 0.0)

    def test_order_invariance_and_generator_input(self):
        reference = json.dumps(self.summary, allow_nan=False, sort_keys=True)
        reversed_rows = list(reversed(self.rows))
        self.assertEqual(
            json.dumps(fm.summarize(reversed_rows), allow_nan=False, sort_keys=True), reference
        )
        shuffled = copy.deepcopy(self.rows)
        random.Random(1234).shuffle(shuffled)
        self.assertEqual(
            json.dumps(fm.summarize(shuffled), allow_nan=False, sort_keys=True), reference
        )
        self.assertEqual(
            json.dumps(fm.summarize(iter(self.rows)), allow_nan=False, sort_keys=True), reference
        )

    def test_custom_alpha_changes_detection_cut_only(self):
        summary = fm.summarize(self.rows, alpha=0.5)
        cell = summary["cells"][0]
        # n=49, alpha=.5 -> m=floor(.5*50)=25 -> ordered[49-25]=ordered[24]=0.24
        self.assertEqual(cell["detect_cut"], 0.24)
        self.assertEqual(cell["dark_cut"], 0.18)  # dark alpha stays 0.05
        self.assertEqual(summary["alpha"], 0.5)
        d = cell["test"]["quiet"]["detection"]
        # now none 0.50 & 0.48 detect; planets 0.60, 0.48, 0.90 detect; twins 0.70, 0.40, 0.80
        self.assertEqual((d["neg"], d["fp"]), (3, 2))
        self.assertEqual((d["pos"], d["tp"]), (6, 6))

    def test_cells_are_independent_and_ordered(self):
        rows = copy.deepcopy(self.rows)
        # second cell (classical, A) with cut 0.0 for both detect and dark
        for i in range(49):
            rows.append(
                _row(
                    "cal", "C2", BG_CYCLE[i % 3], i, "none", 0.0, 0.0, model="classical", subset="A"
                )
            )
        for i in range(19):
            rows.append(
                _row(
                    "cal",
                    "C2",
                    BG_CYCLE[i % 3],
                    1000 + i,
                    "twin",
                    0.0,
                    0.0,
                    model="classical",
                    subset="A",
                )
            )
        rows.append(_row("test", "T2", "quiet", 0, "none", 0.5, 0.0, model="classical", subset="A"))
        rows.append(
            _row("test", "T2", "quiet", 0, "planet", 0.5, 0.5, model="classical", subset="A")
        )
        rows.append(_row("test", "T2", "quiet", 0, "twin", 0.1, 0.1, model="classical", subset="A"))
        summary = fm.summarize(rows)
        # canonical order: MODELS then SUBSETS
        self.assertEqual(
            [(c["model"], c["subset"]) for c in summary["cells"]],
            [("network", "AP"), ("classical", "A")],
        )
        second = summary["cells"][1]
        self.assertEqual(second["detect_cut"], 0.0)
        self.assertEqual(second["dark_cut"], 0.0)
        d = second["test"]["quiet"]["detection"]
        self.assertEqual((d["neg"], d["fp"], d["fpr"]), (1, 1, 1.0))
        self.assertEqual((d["pos"], d["tp"], d["tpr"]), (2, 2, 1.0))
        e = second["test"]["quiet"]["end_to_end"]
        # none dark == 0.0 is not > 0.0; planet and twin both called
        self.assertEqual(e["none"]["called_planet"], 0)
        self.assertEqual(e["planet"]["called_planet"], 1)
        self.assertEqual(e["twin"]["called_planet"], 1)
        self.assertEqual(summary["cells"][0], self.cell)

    def test_infinite_thresholds_are_json_safe(self):
        rows = []
        # n=5 at alpha=.02 -> m=floor(.02*6)=0 -> +inf; n=3 twins -> m=0 -> +inf
        for i in range(5):
            rows.append(_row("cal", "C", "quiet", i, "none", 0.1 * i, 0.0))
        for i in range(3):
            rows.append(_row("cal", "C", "quiet", 100 + i, "twin", 0.0, 0.1 * i))
        for system, detect, dark in (
            ("none", 0.99, 0.99),
            ("planet", 0.99, 0.99),
            ("twin", 0.99, 0.99),
        ):
            rows.append(_row("test", "T", "quiet", 0, system, detect, dark))
        summary = fm.summarize(rows)
        _json_safe(self, summary)
        cell = summary["cells"][0]
        self.assertIsNone(cell["detect_cut"])
        self.assertTrue(cell["detect_cut_infinite"])
        self.assertIsNone(cell["dark_cut"])
        self.assertTrue(cell["dark_cut_infinite"])
        q = cell["test"]["quiet"]
        d = q["detection"]
        self.assertEqual(d["cut"], None)
        self.assertTrue(d["cut_infinite"])
        self.assertEqual((d["pos"], d["tp"], d["tpr"]), (2, 0, 0.0))
        self.assertEqual((d["neg"], d["fp"], d["fpr"]), (1, 0, 0.0))
        # pos>0 and neg>0, so AUC is still defined even though nothing is detected
        self.assertIsNotNone(d["auc"])
        self.assertEqual(q["typing"]["detected"], {"pos": 0, "neg": 0, "auc": None})
        for name in ("planet", "twin", "none"):
            self.assertEqual(q["end_to_end"][name]["called_planet"], 0)

    def test_missing_backgrounds_still_reported(self):
        rows = [row for row in self.rows if row["split"] == "cal" or row["background"] == "quiet"]
        summary = fm.summarize(rows)
        _json_safe(self, summary)
        test = summary["cells"][0]["test"]
        for background in ("activity", "instrument"):
            block = test[background]
            self.assertEqual(block["detection"]["pos"], 0)
            self.assertEqual(block["detection"]["neg"], 0)
            self.assertIsNone(block["detection"]["tpr"])
            self.assertIsNone(block["detection"]["fpr"])
            self.assertIsNone(block["detection"]["tpr_ci"])
            self.assertIsNone(block["detection"]["auc"])
            self.assertEqual(block["typing"]["all"], {"pos": 0, "neg": 0, "auc": None})
            self.assertEqual(block["typing"]["detected"], {"pos": 0, "neg": 0, "auc": None})
            for name in ("planet", "twin", "none"):
                self.assertEqual(
                    block["end_to_end"][name],
                    {
                        "called_planet": 0,
                        "total": 0,
                        "rate": None,
                        "ci": None,
                    },
                )

    def test_extra_row_keys_are_ignored(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            row["note"] = "extra"
        self.assertEqual(fm.summarize(rows), self.summary)


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


def minimal_rows():
    return [
        _row("cal", "C", "quiet", 0, "none", 0.1, 0.0),
        _row("cal", "C", "activity", 1, "none", 0.2, 0.0),
        _row("cal", "C", "instrument", 2, "none", 0.3, 0.0),
        _row("cal", "C", "quiet", 10, "twin", 0.0, 0.1),
        _row("cal", "C", "quiet", 11, "twin", 0.0, 0.2),
        _row("cal", "C", "quiet", 12, "twin", 0.0, 0.3),
        _row("test", "T", "quiet", 0, "none", 0.0, 0.0),
        _row("test", "T", "quiet", 0, "planet", 0.9, 0.9),
        _row("test", "T", "quiet", 0, "twin", 0.8, 0.1),
    ]


class ValidationTests(unittest.TestCase):
    def test_rows_container_errors(self):
        for bad in (None, [], (), "abc", b"abc", {"split": "cal"}, 5, [1], ["row"]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    fm.summarize(bad)

    def test_missing_field_is_named(self):
        for field in fm.REQUIRED_FIELDS:
            rows = minimal_rows()
            del rows[4][field]
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    fm.summarize(rows)

    def test_invalid_field_values(self):
        mutations = [
            ("split", "train"),
            ("split", 1),
            ("system", "star"),
            ("system", None),
            ("background", "dark"),
            ("background", 0),
            ("subset", "APW"),
            ("subset", "ap"),
            ("model", "neural"),
            ("model", 3),
            ("source", ""),
            ("source", "   "),
            ("source", 7),
            ("source", None),
            ("triplet", True),
            ("triplet", 1.0),
            ("triplet", "1"),
            ("triplet", None),
            ("detect", float("nan")),
            ("detect", float("inf")),
            ("detect", float("-inf")),
            ("detect", "0.5"),
            ("detect", None),
            ("detect", True),
            ("detect", [0.5]),
            ("dark", float("nan")),
            ("dark", float("inf")),
            ("dark", "0.1"),
            ("dark", None),
            ("dark", False),
            ("dark", [0.1, 0.2]),
        ]
        for field, value in mutations:
            rows = minimal_rows()
            rows[4][field] = value
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    fm.summarize(rows)

    def test_duplicate_key_is_rejected(self):
        rows = minimal_rows()
        rows.append(copy.deepcopy(rows[4]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fm.summarize(rows)
        rows = minimal_rows()
        duplicate = copy.deepcopy(rows[4])
        duplicate["detect"] = 0.99  # same key, different score
        rows.append(duplicate)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fm.summarize(rows)

    def test_non_duplicate_variations_are_allowed(self):
        rows = minimal_rows()
        test_rows = copy.deepcopy(rows[6:9])
        # same everything except split -> cal/test pair is allowed
        cal_copy = copy.deepcopy(rows[6])
        cal_copy["split"] = "cal"
        rows.append(cal_copy)
        # same everything except model -> different cell with its own calibration
        for row in copy.deepcopy(rows[:6]):  # the six calibration rows
            row["model"] = "classical"
            rows.append(row)
        for row in test_rows:
            row["model"] = "classical"
            rows.append(row)
        summary = fm.summarize(rows)
        self.assertEqual(len(summary["cells"]), 2)

    def test_validation_accepts_numpy_scalars(self):
        rows = minimal_rows()
        rows[0]["triplet"] = np.int64(0)
        rows[0]["detect"] = np.float64(0.1)
        rows[0]["dark"] = np.float32(0.0)
        fm.summarize(rows)

    def test_summarize_requires_calibration_data(self):
        rows = [row for row in minimal_rows() if row["split"] == "test"]
        with self.assertRaisesRegex(ValueError, "calibration"):
            fm.summarize(rows)

        rows = minimal_rows()
        rows = [row for row in rows if not (row["split"] == "cal" and row["system"] == "none")]
        with self.assertRaisesRegex(ValueError, "none"):
            fm.summarize(rows)

        rows = minimal_rows()
        rows = [row for row in rows if not (row["split"] == "cal" and row["system"] == "twin")]
        with self.assertRaisesRegex(ValueError, "twin"):
            fm.summarize(rows)

        rows = [row for row in minimal_rows() if row["split"] == "cal"]
        with self.assertRaisesRegex(ValueError, "test"):
            fm.summarize(rows)

    def test_invalid_alpha(self):
        rows = minimal_rows()
        for alpha in (0, 1, -0.01, 1.5, float("nan"), float("inf"), True, "0.05", None):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    fm.summarize(rows, alpha=alpha)


# ---------------------------------------------------------------------------
# paired_bootstrap fixture
# ---------------------------------------------------------------------------

# (source, background, triplet, scores for network/AP, scores for classical/AP)
BOOT_TRIPLETS = [
    (
        "S1",
        "quiet",
        0,
        {"none": (0.10, 0.0), "planet": (0.90, 0.80), "twin": (0.60, 0.10)},
        {"none": (0.10, 0.0), "planet": (0.40, 0.80), "twin": (0.30, 0.10)},
    ),
    (
        "S1",
        "quiet",
        1,
        {"none": (0.90, 0.0), "planet": (0.70, 0.70), "twin": (0.80, 0.20)},
        {"none": (0.20, 0.0), "planet": (0.60, 0.70), "twin": (0.10, 0.20)},
    ),
    (
        "S1",
        "activity",
        0,
        {"none": (0.00, 0.0), "planet": (0.30, 0.60), "twin": (0.20, 0.10)},
        {"none": (0.90, 0.0), "planet": (0.80, 0.60), "twin": (0.85, 0.10)},
    ),
    (
        "S2",
        "quiet",
        0,
        {"none": (0.00, 0.0), "planet": (0.90, 0.90), "twin": (0.90, 0.90)},
        {"none": (0.00, 0.0), "planet": (0.70, 0.90), "twin": (0.50, 0.10)},
    ),
    (
        "S2",
        "quiet",
        1,
        {"none": (0.60, 0.0), "planet": (0.20, 0.90), "twin": (0.30, 0.10)},
        {"none": (0.00, 0.0), "planet": (0.20, 0.90), "twin": (0.60, 0.10)},
    ),
    (
        "S3",
        "activity",
        0,
        {"none": (0.10, 0.0), "planet": (0.80, 0.70), "twin": (0.40, 0.10)},
        {"none": (0.10, 0.0), "planet": (0.90, 0.70), "twin": (0.60, 0.10)},
    ),
    (
        "S3",
        "activity",
        1,
        {"none": (0.30, 0.0), "planet": (0.90, 0.70), "twin": (0.90, 0.10)},
        {"none": (0.70, 0.0), "planet": (0.90, 0.70), "twin": (0.70, 0.10)},
    ),
]


def bootstrap_rows():
    rows = []
    # Calibration for all model/subset cells touched by the tests: cut=0.48, dark_cut=0.18.
    for model in ("network", "classical"):
        for subset in ("AP", "AV"):
            for i in range(49):
                rows.append(
                    _row(
                        "cal",
                        "CAL",
                        BG_CYCLE[i % 3],
                        i,
                        "none",
                        i / 100.0,
                        0.0,
                        model=model,
                        subset=subset,
                    )
                )
            for i in range(19):
                rows.append(
                    _row(
                        "cal",
                        "CAL",
                        BG_CYCLE[i % 3],
                        1000 + i,
                        "twin",
                        0.0,
                        i / 100.0,
                        model=model,
                        subset=subset,
                    )
                )
                rows.append(
                    _row(
                        "cal",
                        "CAL",
                        BG_CYCLE[i % 3],
                        2000 + i,
                        "planet",
                        0.0,
                        0.5,
                        model=model,
                        subset=subset,
                    )
                )
    for source, background, triplet, scores_a, scores_b in BOOT_TRIPLETS:
        for system in SYSTEMS:
            rows.append(
                _row(
                    "test",
                    source,
                    background,
                    triplet,
                    system,
                    *scores_a[system],
                    model="network",
                    subset="AP",
                )
            )
            rows.append(
                _row(
                    "test",
                    source,
                    background,
                    triplet,
                    system,
                    *scores_b[system],
                    model="classical",
                    subset="AP",
                )
            )
            # identical copy of classical/AP rows as classical/AV
            rows.append(
                _row(
                    "test",
                    source,
                    background,
                    triplet,
                    system,
                    *scores_b[system],
                    model="classical",
                    subset="AV",
                )
            )
    return rows


def _summary_cell_value(summary, model, subset, path):
    for cell in summary["cells"]:
        if cell["model"] == model and cell["subset"] == subset:
            value = cell["test"]["all"]
            for key in path:
                value = value[key]
            return value
    raise AssertionError(f"cell {model}/{subset} not in summary")


METRIC_SUMMARY_PATHS = {
    "detect_tpr": ("detection", "tpr"),
    "detect_tpr_planet": ("detection", "planet", "tpr"),
    "detect_tpr_twin": ("detection", "twin", "tpr"),
    "detect_fpr": ("detection", "fpr"),
    "typing_auc_all": ("typing", "all", "auc"),
    "typing_auc_detected": ("typing", "detected", "auc"),
    "called_planet_planet": ("end_to_end", "planet", "rate"),
    "called_planet_twin": ("end_to_end", "twin", "rate"),
    "called_planet_none": ("end_to_end", "none", "rate"),
}


class PairedBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.rows = bootstrap_rows()
        self.result = fm.paired_bootstrap(
            self.rows, "network", "AP", "classical", "AP", metric="detect_tpr", n=500, seed=0
        )

    def test_schema_and_frozen_cuts(self):
        expected_keys = {
            "metric",
            "model_a",
            "subset_a",
            "model_b",
            "subset_b",
            "estimate_a",
            "estimate_b",
            "difference",
            "ci",
            "n",
            "seed",
            "valid_replicates",
            "n_sources",
            "n_triplets",
            "cut_a",
            "cut_a_infinite",
            "cut_b",
            "cut_b_infinite",
            "dark_cut_a",
            "dark_cut_a_infinite",
            "dark_cut_b",
            "dark_cut_b_infinite",
        }
        self.assertEqual(set(self.result), expected_keys)
        _json_safe(self, self.result)
        self.assertEqual(self.result["metric"], "detect_tpr")
        self.assertEqual((self.result["model_a"], self.result["subset_a"]), ("network", "AP"))
        self.assertEqual((self.result["model_b"], self.result["subset_b"]), ("classical", "AP"))
        self.assertEqual(self.result["cut_a"], 0.48)
        self.assertEqual(self.result["cut_b"], 0.48)
        self.assertEqual(self.result["dark_cut_a"], 0.18)
        self.assertEqual(self.result["dark_cut_b"], 0.18)
        self.assertFalse(self.result["cut_a_infinite"])
        self.assertEqual(self.result["n"], 500)
        self.assertEqual(self.result["seed"], 0)
        self.assertEqual(self.result["n_sources"], 3)
        self.assertEqual(self.result["n_triplets"], 7)
        self.assertEqual(self.result["valid_replicates"], 500)

    def test_hand_computed_difference(self):
        # Cell a detections (of 2 companions per triplet): 2,2,0,2,0,1,2 -> 9/14
        # Cell b detections:                                        0,1,2,2,1,2,2 -> 10/14
        self.assertAlmostEqual(self.result["estimate_a"], 9 / 14)
        self.assertAlmostEqual(self.result["estimate_b"], 10 / 14)
        self.assertAlmostEqual(self.result["difference"], -1 / 14)
        low, high = self.result["ci"]
        self.assertIsInstance(low, float)
        self.assertIsInstance(high, float)
        self.assertLessEqual(low, high)

        fpr = fm.paired_bootstrap(
            self.rows, "network", "AP", "classical", "AP", metric="detect_fpr", n=50, seed=0
        )
        # a none detections: 0,1,0,0,1,0,0 -> 2/7; b: 0,0,1,0,0,0,1 -> 2/7
        self.assertAlmostEqual(fpr["estimate_a"], 2 / 7)
        self.assertAlmostEqual(fpr["estimate_b"], 2 / 7)
        self.assertAlmostEqual(fpr["difference"], 0.0)

    def test_estimates_match_summarize_for_every_metric(self):
        summary = fm.summarize(self.rows)
        for metric, path in METRIC_SUMMARY_PATHS.items():
            with self.subTest(metric=metric):
                result = fm.paired_bootstrap(
                    self.rows, "network", "AP", "classical", "AP", metric=metric, n=40, seed=7
                )
                _json_safe(self, result)
                expected_a = _summary_cell_value(summary, "network", "AP", path)
                expected_b = _summary_cell_value(summary, "classical", "AP", path)
                if expected_a is None:
                    self.assertIsNone(result["estimate_a"])
                else:
                    self.assertAlmostEqual(result["estimate_a"], expected_a)
                if expected_b is None:
                    self.assertIsNone(result["estimate_b"])
                else:
                    self.assertAlmostEqual(result["estimate_b"], expected_b)
                if expected_a is None or expected_b is None:
                    self.assertIsNone(result["difference"])
                else:
                    self.assertAlmostEqual(result["difference"], expected_a - expected_b)
                # all nine metrics are defined on this fixture
                self.assertIsNotNone(result["difference"])
                self.assertEqual(result["valid_replicates"], 40)

    def test_determinism_and_seed(self):
        again = fm.paired_bootstrap(
            self.rows, "network", "AP", "classical", "AP", metric="detect_tpr", n=500, seed=0
        )
        self.assertEqual(again, self.result)
        other = fm.paired_bootstrap(
            self.rows, "network", "AP", "classical", "AP", metric="detect_tpr", n=500, seed=1
        )
        self.assertEqual(other["difference"], self.result["difference"])
        self.assertNotEqual(other["ci"], self.result["ci"])
        one = fm.paired_bootstrap(
            self.rows, "network", "AP", "classical", "AP", metric="detect_tpr", n=1, seed=0
        )
        self.assertEqual(one["valid_replicates"], 1)
        self.assertEqual(len(one["ci"]), 2)
        self.assertEqual(one["ci"][0], one["ci"][1])

    def test_order_invariance(self):
        reference = json.dumps(self.result, allow_nan=False, sort_keys=True)
        shuffled = copy.deepcopy(self.rows)
        random.Random(99).shuffle(shuffled)
        self.assertEqual(
            json.dumps(
                fm.paired_bootstrap(
                    shuffled, "network", "AP", "classical", "AP", metric="detect_tpr", n=500, seed=0
                ),
                allow_nan=False,
                sort_keys=True,
            ),
            reference,
        )
        reversed_rows = list(reversed(self.rows))
        self.assertEqual(
            json.dumps(
                fm.paired_bootstrap(
                    reversed_rows,
                    "network",
                    "AP",
                    "classical",
                    "AP",
                    metric="detect_tpr",
                    n=500,
                    seed=0,
                ),
                allow_nan=False,
                sort_keys=True,
            ),
            reference,
        )

    def test_identical_cells_have_zero_difference(self):
        same = fm.paired_bootstrap(
            self.rows, "network", "AP", "network", "AP", metric="detect_tpr", n=200, seed=3
        )
        self.assertEqual(same["difference"], 0.0)
        self.assertEqual(same["ci"], [0.0, 0.0])
        # classical/AP and classical/AV carry the same test rows: paired differences are 0
        twin = fm.paired_bootstrap(
            self.rows, "classical", "AP", "classical", "AV", metric="detect_tpr", n=200, seed=3
        )
        self.assertEqual(twin["difference"], 0.0)
        self.assertEqual(twin["ci"], [0.0, 0.0])
        self.assertEqual(twin["n_sources"], 3)
        self.assertEqual(twin["n_triplets"], 7)

    def test_infinite_cut_flags_and_zero_tpr(self):
        rows = copy.deepcopy(self.rows)
        # keep only 5 none and 3 twin calibration rows for classical/AP -> +inf cuts
        kept = []
        none_seen = twin_seen = 0
        for row in rows:
            if row["split"] == "cal" and row["model"] == "classical" and row["subset"] == "AP":
                if row["system"] == "none":
                    none_seen += 1
                    if none_seen > 5:
                        continue
                if row["system"] == "twin":
                    twin_seen += 1
                    if twin_seen > 3:
                        continue
            kept.append(row)
        result = fm.paired_bootstrap(
            kept, "network", "AP", "classical", "AP", metric="detect_tpr", n=100, seed=0
        )
        _json_safe(self, result)
        self.assertEqual(result["cut_a"], 0.48)
        self.assertFalse(result["cut_a_infinite"])
        self.assertIsNone(result["cut_b"])
        self.assertTrue(result["cut_b_infinite"])
        self.assertIsNone(result["dark_cut_b"])
        self.assertTrue(result["dark_cut_b_infinite"])
        self.assertIsNone(result["cut_b"])
        self.assertAlmostEqual(result["estimate_a"], 9 / 14)
        self.assertEqual(result["estimate_b"], 0.0)
        self.assertAlmostEqual(result["difference"], 9 / 14)
        low, high = result["ci"]
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)

    def test_undefined_metric_gives_none_interval_and_is_json_safe(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if row["split"] == "test":
                row["detect"] = -1.0  # nothing is detected in either cell
        result = fm.paired_bootstrap(
            rows, "network", "AP", "classical", "AP", metric="typing_auc_detected", n=50, seed=0
        )
        _json_safe(self, result)
        self.assertIsNone(result["estimate_a"])
        self.assertIsNone(result["estimate_b"])
        self.assertIsNone(result["difference"])
        self.assertEqual(result["ci"], [None, None])
        self.assertEqual(result["valid_replicates"], 0)

        detection = fm.paired_bootstrap(
            rows, "network", "AP", "classical", "AP", metric="detect_tpr", n=50, seed=0
        )
        _json_safe(self, detection)
        self.assertEqual(detection["estimate_a"], 0.0)
        self.assertEqual(detection["estimate_b"], 0.0)
        self.assertEqual(detection["difference"], 0.0)
        self.assertEqual(detection["ci"], [0.0, 0.0])
        self.assertEqual(detection["valid_replicates"], 50)

    def test_invalid_arguments(self):
        base = dict(model_a="network", subset_a="AP", model_b="classical", subset_b="AP")
        for key, bad in (
            ("model_a", "other"),
            ("model_b", None),
            ("subset_a", "A P"),
            ("subset_b", "av"),
        ):
            kwargs = dict(base, **{key: bad})
            with self.subTest(key=key, bad=bad):
                with self.assertRaises(ValueError):
                    fm.paired_bootstrap(self.rows, **kwargs)
        for metric in ("auc", "", None, 3):
            with self.subTest(metric=metric):
                with self.assertRaises(ValueError):
                    fm.paired_bootstrap(self.rows, metric=metric, **base)
        for n in (0, -1, 1.5, True, "10", None):
            with self.subTest(n=n):
                with self.assertRaises(ValueError):
                    fm.paired_bootstrap(self.rows, n=n, **base)
        for seed in (-1, 1.5, True, "0", None):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    fm.paired_bootstrap(self.rows, seed=seed, **base)
        # unknown cell
        with self.assertRaisesRegex(ValueError, "no test rows"):
            fm.paired_bootstrap(self.rows, "network", "A", "classical", "AP")
        # malformed rows still validated
        with self.assertRaises(ValueError):
            fm.paired_bootstrap([{"split": "test"}], **base)

    def test_unpaired_or_incomplete_test_rows_are_rejected(self):
        rows = copy.deepcopy(self.rows)
        # drop one classical/AP test row -> key sets differ
        for index, row in enumerate(rows):
            if (
                row["split"] == "test"
                and row["model"] == "classical"
                and row["subset"] == "AP"
                and row["source"] == "S2"
                and row["triplet"] == 1
                and row["system"] == "twin"
            ):
                del rows[index]
                break
        with self.assertRaisesRegex(ValueError, "same test rows"):
            fm.paired_bootstrap(rows, "network", "AP", "classical", "AP")

        # drop the same 'twin' row from both cells -> triplet lacks a system
        rows = copy.deepcopy(self.rows)
        rows = [
            row
            for row in rows
            if not (
                row["split"] == "test"
                and row["source"] == "S2"
                and row["triplet"] == 1
                and row["system"] == "twin"
                and row["subset"] == "AP"
            )
        ]
        with self.assertRaisesRegex(ValueError, "missing system"):
            fm.paired_bootstrap(rows, "network", "AP", "classical", "AP")

        # missing calibration rows
        rows = copy.deepcopy(self.rows)
        rows = [
            row
            for row in rows
            if not (
                row["split"] == "cal"
                and row["model"] == "classical"
                and row["subset"] == "AP"
                and row["system"] == "none"
            )
        ]
        with self.assertRaisesRegex(ValueError, "calibration 'none'"):
            fm.paired_bootstrap(rows, "network", "AP", "classical", "AP")


# ---------------------------------------------------------------------------
# LogisticBaseline tests
# ---------------------------------------------------------------------------


def overlap_dataset():
    X = np.array(
        [
            [-2.0, 0.5],
            [-1.2, -0.3],
            [-0.5, 1.0],
            [-0.2, -1.0],
            [0.1, 0.4],
            [0.4, -0.6],
            [1.0, 0.9],
            [1.8, -0.2],
            [-1.5, 0.2],
            [0.8, 0.1],
        ]
    )
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 1])
    return X, y


class LogisticBaselineTests(unittest.TestCase):
    def test_optimum_satisfies_penalised_gradient_conditions(self):
        X, y = overlap_dataset()
        l2 = 1e-2
        model = fm.LogisticBaseline().fit(X, y, l2=l2)
        self.assertTrue(model.converged_)
        p = model.score(X)
        n = X.shape[0]
        yf = y.astype(float)
        std = X.std(axis=0)
        grad_beta = X.T @ (p - yf) / n + l2 * model.coef_ * std**2
        grad_intercept = float(np.mean(p - yf))
        self.assertLess(float(np.max(np.abs(grad_beta))), 1e-7)
        self.assertLess(abs(grad_intercept), 1e-7)

        # penalised objective beats the intercept-only model
        def objective(beta, intercept):
            z = X @ beta + intercept
            return float(
                np.mean(np.logaddexp(0.0, z) - yf * z) + 0.5 * l2 * float(np.sum((beta * std) ** 2))
            )

        null_rate = yf.mean()
        null_obj = float(
            -(null_rate * math.log(null_rate) + (1 - null_rate) * math.log(1 - null_rate))
        )
        self.assertLess(objective(model.coef_, model.intercept_), null_obj - 0.05)

    def test_separable_data_is_finite_and_converges(self):
        X = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 0, 1, 1, 1])
        for l2 in (1e-2, 1e-3, 1e-4):
            with self.subTest(l2=l2):
                model = fm.LogisticBaseline().fit(X, y, l2=l2)
                self.assertTrue(model.converged_)
                self.assertLessEqual(model.n_iter_, model.MAX_ITER)
                self.assertTrue(np.all(np.isfinite(model.coef_)))
                self.assertTrue(math.isfinite(model.intercept_))
                self.assertGreater(model.coef_[0], 0.0)
                p = model.score(X)
                self.assertTrue(np.all(np.isfinite(p)))
                self.assertTrue(np.all((p >= 0.0) & (p <= 1.0)))
                self.assertTrue(np.all(np.diff(p) > 0.0))
                self.assertLess(p[0], 0.05)
                self.assertGreater(p[-1], 0.95)

    def test_separable_extreme_scores_do_not_overflow(self):
        X = np.array([[-1.0, 0.0], [-1.0, 0.5], [1.0, 0.0], [1.0, 0.5]])
        y = np.array([0, 0, 1, 1])
        model = fm.LogisticBaseline().fit(X, y)
        self.assertTrue(model.converged_)
        extreme = np.array([[1e6, 1e6], [-1e6, -1e6], [0.0, 0.0]])
        p = model.score(extreme)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all((p >= 0.0) & (p <= 1.0)))
        self.assertEqual(p[0], 1.0)
        self.assertEqual(p[1], 0.0)
        self.assertAlmostEqual(p[2], 0.5, places=2)

    def test_constant_feature_gets_zero_coefficient(self):
        X = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        y = np.array([0, 0, 1, 1])
        model = fm.LogisticBaseline().fit(X, y)
        self.assertTrue(model.converged_)
        self.assertEqual(model.coef_[1], 0.0)
        self.assertAlmostEqual(model.score(X)[0], model.score(np.array([[0.0, 99.0]]))[0])

    def test_standardisation_makes_fit_invariant_to_affine_rescaling(self):
        X, y = overlap_dataset()
        model = fm.LogisticBaseline().fit(X, y)
        transform = np.array([50.0, 0.02])
        shift = np.array([3.0, -7.0])
        X2 = X * transform + shift
        model2 = fm.LogisticBaseline().fit(X2, y)
        probe = np.linspace(-2.0, 2.0, 12).reshape(6, 2)
        np.testing.assert_allclose(
            model.score(probe), model2.score(probe * transform + shift), atol=1e-9
        )
        # coef_ maps to the original feature scale
        np.testing.assert_allclose(model.coef_, model2.coef_ * transform, rtol=1e-7)

    def test_row_order_invariance_and_determinism(self):
        X, y = overlap_dataset()
        model = fm.LogisticBaseline().fit(X, y)
        again = fm.LogisticBaseline().fit(X.copy(), y.copy())
        np.testing.assert_array_equal(model.coef_, again.coef_)
        self.assertEqual(model.intercept_, again.intercept_)
        rng = np.random.default_rng(5)
        order = rng.permutation(len(y))
        shuffled = fm.LogisticBaseline().fit(X[order], y[order])
        np.testing.assert_allclose(model.score(X), shuffled.score(X), atol=1e-9)
        np.testing.assert_allclose(model.coef_, shuffled.coef_, atol=1e-7)

    def test_score_output_and_list_inputs(self):
        X, y = overlap_dataset()
        model = fm.LogisticBaseline().fit(X.tolist(), y.tolist())
        p = model.score(X.tolist())
        self.assertIsInstance(p, np.ndarray)
        self.assertEqual(p.shape, (X.shape[0],))
        self.assertEqual(p.dtype.kind, "f")
        self.assertTrue(np.all((p > 0.0) & (p < 1.0)))
        single = model.score([[0.0, 0.0]])
        self.assertEqual(single.shape, (1,))

    def test_rejects_nan_and_inf_instead_of_imputing(self):
        X, y = overlap_dataset()
        bad_fit = [
            X.copy(),
            X.copy(),
            X.copy(),
            X.copy(),
        ]
        bad_fit[0][3, 1] = np.nan
        bad_fit[1][0, 0] = np.inf
        bad_fit[2][5, 0] = -np.inf
        bad_fit[3][9, 1] = np.nan
        for matrix in bad_fit:
            with self.subTest(matrix=matrix):
                with self.assertRaisesRegex(ValueError, "finite|NaN"):
                    fm.LogisticBaseline().fit(matrix, y)
        model = fm.LogisticBaseline().fit(X, y)
        for bad in ([[np.nan, 0.0]], [[0.0, np.inf]], [[-np.inf, 1.0]]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "finite|NaN"):
                    model.score(bad)
        y_bad = y.astype(float).copy()
        y_bad[2] = np.nan
        with self.assertRaises(ValueError):
            fm.LogisticBaseline().fit(X, y_bad)

    def test_invalid_inputs(self):
        X, y = overlap_dataset()
        model = fm.LogisticBaseline()
        with self.assertRaisesRegex(ValueError, "fitted"):
            model.score(X)

        for bad_X in (
            None,
            "x",
            [1.0, 2.0],
            np.ones((0, 2)),
            np.ones((2, 0)),
            np.ones((2, 2), dtype=bool),
            [["1", "2"], ["3", "4"]],
            [[1.0, 2.0], [3.0]],
        ):
            with self.subTest(bad_X=bad_X):
                with self.assertRaises(ValueError):
                    fm.LogisticBaseline().fit(bad_X, [0, 1])

        for bad_y in (
            None,
            "01",
            [],
            [0.0, 0.5, 1.0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 2],
            [0] * 9,
            [float("nan")] * 10,
            [[0, 1]] * 5,
        ):
            with self.subTest(bad_y=bad_y):
                with self.assertRaises(ValueError):
                    fm.LogisticBaseline().fit(X, bad_y)

        for bad_l2 in (0, 0.0, -1, -0.01, float("nan"), float("inf"), True, "0.01", None, [0.01]):
            with self.subTest(bad_l2=bad_l2):
                with self.assertRaises(ValueError):
                    fm.LogisticBaseline().fit(X, y, l2=bad_l2)

        fitted = fm.LogisticBaseline().fit(X, y)
        with self.assertRaisesRegex(ValueError, "expected 2"):
            fitted.score(np.ones((3, 3)))
        with self.assertRaises(ValueError):
            fitted.score([1.0, 2.0])
        with self.assertRaises(ValueError):
            fitted.score(np.ones((0, 2)))


if __name__ == "__main__":
    unittest.main()
