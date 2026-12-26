"""Unit tests for physics.py."""

import unittest

import numpy as np

from gaia_wobble import physics


class TestSolveKepler(unittest.TestCase):
    def test_residual_small_and_high_e(self):
        M = np.linspace(-10.0, 10.0, 501)
        for e in (0.0, 0.1, 0.5, 0.9, 0.99):
            E = physics.solve_kepler(M, e)
            self.assertEqual(E.shape, M.shape)
            np.testing.assert_allclose(E - e * np.sin(E), M, atol=1e-10)

    def test_scalar_input(self):
        E = physics.solve_kepler(1.0, 0.3)
        self.assertAlmostEqual(float(E - 0.3 * np.sin(E)), 1.0, places=12)


class TestOrbit(unittest.TestCase):
    def test_circular(self):
        t = np.linspace(0.0, 100.0, 17)
        X, Y = physics.orbit(t, 100.0, e=0.0, phase=0.5)
        M = 2 * np.pi * t / 100.0 + 0.5
        np.testing.assert_allclose(X, np.cos(M), atol=1e-12)
        np.testing.assert_allclose(Y, np.sin(M), atol=1e-12)

    def test_periodic_and_phase(self):
        period, e, phase = 365.25, 0.4, 1.1
        X0, Y0 = physics.orbit(np.array([0.0]), period, e=e, phase=phase)
        Xp, Yp = physics.orbit(np.array([period, 2 * period]), period, e=e, phase=phase)
        np.testing.assert_allclose(Xp, X0[0], atol=1e-11)
        np.testing.assert_allclose(Yp, Y0[0], atol=1e-11)
        # At t=0, mean anomaly = phase.
        E = physics.solve_kepler(phase, e)
        np.testing.assert_allclose(X0, np.cos(E) - e, atol=1e-12)
        np.testing.assert_allclose(Y0, np.sqrt(1 - e * e) * np.sin(E), atol=1e-12)

    def test_ellipse_focus(self):
        t = np.linspace(0.0, 300.0, 101)
        e = 0.6
        X, Y = physics.orbit(t, 300.0, e=e)
        # (X + e)^2 + Y^2/(1-e^2) = 1
        np.testing.assert_allclose((X + e) ** 2 + Y**2 / (1 - e * e), 1.0, atol=1e-10)


class TestDesign(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = 12
        self.t = rng.uniform(0, 1000, self.n)
        self.theta = rng.uniform(0, 2 * np.pi, self.n)
        self.pf = rng.normal(0, 1, self.n)

    def test_five_columns(self):
        A = physics.design(self.t, self.theta, self.pf)
        self.assertEqual(A.shape, (self.n, 5))
        s, c = np.sin(self.theta), np.cos(self.theta)
        tau = self.t / 365.25
        np.testing.assert_allclose(A[:, 0], s)
        np.testing.assert_allclose(A[:, 1], c)
        np.testing.assert_allclose(A[:, 2], tau * s)
        np.testing.assert_allclose(A[:, 3], tau * c)
        np.testing.assert_allclose(A[:, 4], self.pf)

    def test_nine_columns(self):
        period, e, phase = 400.0, 0.3, 0.7
        A = physics.design(self.t, self.theta, self.pf, period=period, e=e, phase=phase)
        self.assertEqual(A.shape, (self.n, 9))
        X, Y = physics.orbit(self.t, period, e=e, phase=phase)
        s, c = np.sin(self.theta), np.cos(self.theta)
        np.testing.assert_allclose(A[:, 5], X * s)
        np.testing.assert_allclose(A[:, 6], X * c)
        np.testing.assert_allclose(A[:, 7], Y * s)
        np.testing.assert_allclose(A[:, 8], Y * c)
        np.testing.assert_allclose(A[:, :5], physics.design(self.t, self.theta, self.pf))

    def test_scalar_pf_broadcast(self):
        A = physics.design(self.t, self.theta, 0.25)
        np.testing.assert_allclose(A[:, 4], 0.25)


class TestFit(unittest.TestCase):
    def test_recovers_coefficients(self):
        rng = np.random.default_rng(1)
        A = rng.normal(size=(50, 9))
        true = rng.normal(size=9)
        sigma = rng.uniform(0.1, 1.0, 50)
        y = A @ true + rng.normal(0, sigma)
        coeff, chi2 = physics.fit(A, y, sigma)
        self.assertEqual(coeff.shape, (9,))
        self.assertIsInstance(chi2, float)
        expected = float(np.sum(((y - A @ coeff) / sigma) ** 2))
        self.assertAlmostEqual(chi2, expected, places=10)

    def test_exact_fit_zero_chi2(self):
        t = np.linspace(0, 200, 9)
        theta = np.linspace(0, 3, 9)
        pf = np.full(9, 0.5)
        A = physics.design(t, theta, pf, period=365.25, e=0.2)
        true = np.arange(1.0, 10.0)
        sigma = np.ones(9)
        y = A @ true
        coeff, chi2 = physics.fit(A, y, sigma)
        np.testing.assert_allclose(coeff, true, atol=1e-9)
        self.assertLess(chi2, 1e-16)

    def test_weighting(self):
        A = np.array([[1.0], [1.0]])
        y = np.array([1.0, 3.0])
        sigma = np.array([1.0, 1.0])
        c, _ = physics.fit(A, y, sigma)
        self.assertAlmostEqual(c[0], 2.0)
        # Heavier weight on the second point pulls estimate toward 3.
        sigma = np.array([10.0, 0.1])
        c, _ = physics.fit(A, y, sigma)
        self.assertGreater(c[0], 2.9)


if __name__ == "__main__":
    unittest.main()
