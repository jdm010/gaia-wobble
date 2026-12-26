"""Unit tests for the NumPy-only orbit-detection MLP in model.py."""

import copy
import json
import unittest
import warnings

import numpy as np

from gaia_wobble import model as mlp


def make_nonlinear_dataset(seed=11, n_samples=700):
    """Synthetic 4-feature data with a curved (non-linear) decision boundary."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, 4))
    # Companions live outside a disc in the first two summary features.
    y = (np.hypot(X[:, 0], X[:, 1]) > 1.35).astype(np.float64)
    return X, y


class TestTrainContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = make_nonlinear_dataset()
        cls.n_train = 500
        cls.model = mlp.train(cls.X[: cls.n_train], cls.y[: cls.n_train], seed=42)
        cls.X_train = cls.X[: cls.n_train]
        cls.y_train = cls.y[: cls.n_train]

    def test_returns_dict_of_lists(self):
        self.assertIsInstance(self.model, dict)
        self.assertEqual(
            set(self.model),
            {"mean", "scale", "clip", "W1", "b1", "W2", "b2"},
        )
        for key, value in self.model.items():
            self.assertIsInstance(value, list, key)

        self.assertEqual(np.asarray(self.model["mean"]).shape, (4,))
        self.assertEqual(np.asarray(self.model["scale"]).shape, (4,))
        self.assertEqual(np.asarray(self.model["clip"]).shape, (1,))
        W1 = np.asarray(self.model["W1"])
        self.assertEqual(W1.ndim, 2)
        self.assertEqual(W1.shape[0], 4)
        n_hidden = W1.shape[1]
        self.assertGreaterEqual(n_hidden, 1)
        self.assertEqual(np.asarray(self.model["b1"]).shape, (n_hidden,))
        self.assertEqual(np.asarray(self.model["W2"]).shape, (n_hidden,))
        self.assertEqual(np.asarray(self.model["b2"]).shape, (1,))
        self.assertTrue(
            all(isinstance(row, list) for row in self.model["W1"]),
            "nested weight matrix must also be plain lists",
        )

    def test_all_parameters_are_finite(self):
        for key, value in self.model.items():
            self.assertTrue(np.all(np.isfinite(np.asarray(value, dtype=float))), key)

    def test_standardizes_features(self):
        expected_mean = self.X_train.mean(axis=0)
        std = self.X_train.std(axis=0)
        expected_scale = np.where(std > 1e-8, std, 1.0)
        np.testing.assert_allclose(self.model["mean"], expected_mean, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(self.model["scale"], expected_scale, rtol=1e-12, atol=1e-12)
        self.assertGreater(float(self.model["clip"][0]), 0.0)

    def test_json_round_trip_preserves_predictions(self):
        encoded = json.dumps(self.model, allow_nan=False)
        restored = json.loads(encoded)
        expected = mlp.predict(self.model, self.X[500:])
        actual = mlp.predict(restored, self.X[500:])
        np.testing.assert_array_equal(actual, expected)

    def test_does_not_mutate_training_inputs(self):
        X = self.X_train.copy()
        y = self.y_train.copy()
        X_before = X.copy()
        y_before = y.copy()
        mlp.train(X, y)
        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(y, y_before)

    def test_same_seed_is_deterministic(self):
        again = mlp.train(self.X_train, self.y_train, seed=42)
        self.assertEqual(again, self.model)
        np.testing.assert_array_equal(
            mlp.predict(again, self.X[500:]),
            mlp.predict(self.model, self.X[500:]),
        )

    def test_seed_changes_initialization_but_stays_stable(self):
        other = mlp.train(self.X_train, self.y_train, seed=7)
        self.assertNotEqual(other["W1"], self.model["W1"])
        for candidate in (self.model, other):
            proba = mlp.predict(candidate, self.X[500:])
            self.assertTrue(np.all(np.isfinite(proba)))
            self.assertTrue(np.all((proba >= 0.0) & (proba <= 1.0)))
            self.assertGreater(np.mean((proba >= 0.5) == self.y[500:]), 0.90)


class TestPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = make_nonlinear_dataset()
        cls.model = mlp.train(cls.X[:500], cls.y[:500])
        cls.X_test = cls.X[500:]

    def test_returns_probability_vector(self):
        proba = mlp.predict(self.model, self.X_test)
        self.assertIsInstance(proba, np.ndarray)
        self.assertEqual(proba.shape, (len(self.X_test),))
        self.assertEqual(proba.dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(proba)))
        self.assertTrue(np.all((proba >= 0.0) & (proba <= 1.0)))

    def test_learns_nonlinear_boundary_on_heldout_data(self):
        proba = mlp.predict(self.model, self.X_test)
        accuracy = np.mean((proba >= 0.5) == self.y[500:])
        self.assertGreater(accuracy, 0.92)

        p = np.clip(proba, 1e-12, 1.0 - 1e-12)
        y = self.y[500:]
        log_loss = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        self.assertLess(log_loss, 0.25)

    def test_accepts_list_input(self):
        as_array = mlp.predict(self.model, self.X_test)
        as_list = mlp.predict(self.model, self.X_test.tolist())
        self.assertIsInstance(as_list, np.ndarray)
        np.testing.assert_array_equal(as_list, as_array)

    def test_empty_batch_returns_empty_probability_vector(self):
        empty = np.empty((0, 4), dtype=np.float64)
        proba = mlp.predict(self.model, empty)
        self.assertIsInstance(proba, np.ndarray)
        self.assertEqual(proba.shape, (0,))
        self.assertEqual(proba.dtype, np.float64)

    def test_does_not_mutate_model_or_features(self):
        model_before = copy.deepcopy(self.model)
        X = self.X_test.copy()
        X_before = X.copy()
        mlp.predict(self.model, X)
        self.assertEqual(self.model, model_before)
        np.testing.assert_array_equal(X, X_before)

    def test_extreme_features_are_clipped_without_overflow(self):
        model = copy.deepcopy(self.model)
        model["clip"] = [0.5]  # Make the clipping path easy to reach.
        extreme = np.array(
            [
                [1e12, -1e12, 7e8, -5e9],
                [-1e12, 1e12, -7e8, 5e9],
            ],
            dtype=np.float64,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            proba = mlp.predict(model, extreme)
        self.assertEqual(proba.shape, (2,))
        self.assertTrue(np.all(np.isfinite(proba)))
        self.assertTrue(np.all((proba >= 0.0) & (proba <= 1.0)))

    def test_large_feature_offsets_and_scales_are_standardized(self):
        rng = np.random.default_rng(23)
        base = rng.normal(size=(650, 4))
        base[:, 3] = 2.5  # Constant column: scale must fall back to 1.
        labels = ((base[:, 0] * base[:, 1]) > 0.0).astype(np.float64)

        shifts = np.array([1e6, -5e4, 0.01, 3e3])
        factors = np.array([1e-3, 1e3, 1e-2, 1e2])
        scaled = base * factors + shifts
        scaled[:, 3] = 4.2  # Still constant, but at a different value.

        raw_model = mlp.train(base[:450], labels[:450], seed=5)
        scaled_model = mlp.train(scaled[:450], labels[:450], seed=5)

        self.assertEqual(scaled_model["scale"][3], 1.0)
        raw_proba = mlp.predict(raw_model, base[450:])
        scaled_proba = mlp.predict(scaled_model, scaled[450:])
        # Shifting the tiny first column by 1e6 costs a few digits of float64
        # precision, so allow a small absolute tolerance here.
        np.testing.assert_allclose(scaled_proba, raw_proba, rtol=1e-4, atol=1e-4)
        self.assertGreater(np.mean((scaled_proba >= 0.5) == labels[450:]), 0.90)


class TestEdgeCases(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(99)

    def test_constant_feature_and_tiny_training_set(self):
        X = self.rng.normal(size=(40, 4))
        X[:, 2] = -7.0
        y = (X[:, 0] > 0.0).astype(np.float64)
        fitted = mlp.train(X, y)
        self.assertEqual(fitted["scale"][2], 1.0)
        proba = mlp.predict(fitted, X)
        self.assertTrue(np.all(np.isfinite(proba)))

        one_x = np.array([[1.0, 2.0, 3.0, 4.0]])
        one_model = mlp.train(one_x, np.array([1]))
        np.testing.assert_array_equal(one_model["scale"], np.ones(4))
        one_proba = mlp.predict(one_model, one_x)
        self.assertEqual(one_proba.shape, (1,))
        self.assertTrue(0.0 <= one_proba[0] <= 1.0)

    def test_single_class_training_data(self):
        X = self.rng.normal(size=(80, 4))

        zeros = mlp.train(X, np.zeros(80))
        p0 = mlp.predict(zeros, X)
        self.assertTrue(np.all(np.isfinite(p0)))
        self.assertLess(float(p0.mean()), 0.2)

        ones = mlp.train(X, np.ones(80))
        p1 = mlp.predict(ones, X)
        self.assertTrue(np.all(np.isfinite(p1)))
        self.assertGreater(float(p1.mean()), 0.8)

    def test_boolean_labels_are_accepted(self):
        X = self.rng.normal(size=(60, 4))
        y_bool = X[:, 0] > 0.0
        fitted = mlp.train(X, y_bool)
        proba = mlp.predict(fitted, X)
        self.assertEqual(proba.shape, (60,))
        self.assertGreater(np.mean((proba >= 0.5) == y_bool), 0.85)

    def test_no_dead_hidden_units_or_overflow_on_separable_data(self):
        X = np.vstack(
            [
                self.rng.normal(loc=-4.0, scale=0.5, size=(80, 4)),
                self.rng.normal(loc=4.0, scale=0.5, size=(80, 4)),
            ]
        )
        y = np.repeat([0.0, 1.0], 80)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fitted = mlp.train(X, y)
            proba = mlp.predict(fitted, X)
        self.assertTrue(np.all(np.isfinite(proba)))
        self.assertGreater(np.mean((proba >= 0.5) == y), 0.98)
        self.assertGreater(float(proba[:80].mean()), 0.0)
        self.assertLess(float(proba[:80].mean()), proba[80:].min())


class TestValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = make_nonlinear_dataset(n_samples=120)
        cls.model = mlp.train(cls.X[:80], cls.y[:80])

    def test_train_rejects_bad_feature_shapes(self):
        y = np.zeros(5)
        bad_inputs = [
            np.zeros(4),  # 1-D
            np.zeros((5, 3)),  # too few columns
            np.zeros((5, 5)),  # too many columns
            np.zeros((0, 4)),  # no samples
            np.zeros((1, 5, 4)),  # 3-D
        ]
        for X in bad_inputs:
            with self.subTest(shape=np.shape(X)):
                with self.assertRaises(ValueError):
                    mlp.train(X, y)

    def test_train_rejects_bad_labels(self):
        X = np.zeros((4, 4))
        bad_labels = [
            np.array([0.0, 1.0, 0.0]),  # length mismatch
            np.array([0.0, 1.0, 0.5, 0.0]),  # not binary
            np.array([0.0, 1.0, -1.0, 0.0]),  # not 0/1
            np.array([[0.0], [1.0], [0.0], [1.0]]),  # 2-D
            np.array([0.0, 1.0, np.nan, 0.0]),  # non-finite
        ]
        for y in bad_labels:
            with self.subTest(y=y.tolist()):
                with self.assertRaises(ValueError):
                    mlp.train(X, y)

    def test_train_rejects_nonfinite_features(self):
        X = np.ones((4, 4))
        y = np.array([0.0, 0.0, 1.0, 1.0])
        for value in (np.nan, np.inf, -np.inf):
            X_bad = X.copy()
            X_bad[2, 1] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    mlp.train(X_bad, y)

    def test_train_rejects_invalid_seed(self):
        for seed in (-1, 1.5, True, "42", None):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    mlp.train(self.X[:80], self.y[:80], seed=seed)

    def test_predict_rejects_bad_feature_shapes(self):
        bad_inputs = [
            np.zeros(4),
            np.zeros((3, 3)),
            np.zeros((3, 5)),
            np.zeros((1, 3, 4)),
        ]
        for X in bad_inputs:
            with self.subTest(shape=np.shape(X)):
                with self.assertRaises(ValueError):
                    mlp.predict(self.model, X)

    def test_predict_rejects_nonfinite_features(self):
        for value in (np.nan, np.inf, -np.inf):
            X_bad = self.X[:5].copy()
            X_bad[1, 0] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    mlp.predict(self.model, X_bad)

    def test_predict_rejects_malformed_models(self):
        self.X[:5]  # Keep the fixture explicit.
        bad_models = []

        bad_models.append("not a dict")
        bad_models.append({})
        partial = copy.deepcopy(self.model)
        del partial["W2"]
        bad_models.append(partial)

        wrong_w1 = copy.deepcopy(self.model)
        wrong_w1["W1"] = [[0.0, 0.0]] * 4
        wrong_w1["b1"] = [0.0, 0.0]
        wrong_w1["W2"] = [0.0]
        bad_models.append(wrong_w1)

        nonfinite = copy.deepcopy(self.model)
        nonfinite["W1"][0][0] = float("nan")
        bad_models.append(nonfinite)

        bad_scale = copy.deepcopy(self.model)
        bad_scale["scale"][0] = 0.0
        bad_models.append(bad_scale)

        bad_clip = copy.deepcopy(self.model)
        bad_clip["clip"] = [0.0]
        bad_models.append(bad_clip)

        for bad in bad_models:
            with self.subTest(kind=type(bad).__name__):
                with self.assertRaises(ValueError):
                    mlp.predict(bad, self.X[:5])

    def test_non_numeric_inputs_are_rejected(self):
        X_bad = [["a", "b", "c", "d"]]
        with self.assertRaises(ValueError):
            mlp.train(X_bad, np.array([0.0]))
        with self.assertRaises(ValueError):
            mlp.predict(self.model, X_bad)


if __name__ == "__main__":
    unittest.main()
