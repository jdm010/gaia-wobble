import unittest

from gaia_wobble.rvs_fraction import interval


class IntervalTest(unittest.TestCase):
    def test_perfect_recovery_gives_the_jeffreys_interval(self):
        best, low, high = interval(3, [1.0] * 100)
        self.assertAlmostEqual(best, 0.03)
        self.assertAlmostEqual(low, 0.0086, places=3)
        self.assertAlmostEqual(high, 0.0777, places=3)

    def test_missed_twins_raise_the_estimate(self):
        self.assertAlmostEqual(interval(3, [0.5] * 100)[0], 0.06)
        self.assertGreater(interval(0, [0.5] * 100)[2], interval(0, [1.0] * 100)[2])


if __name__ == "__main__":
    unittest.main()
