import unittest

import numpy as np
import torch

from gaia_wobble import rvs_net as rn


class NetTest(unittest.TestCase):
    def test_flip_reverses_both_axes(self):
        image = np.arange(6, dtype=np.float32).reshape(1, 1, 2, 3)
        signal = np.array([[[1, 2]]], np.float32)
        a, b = rn.tensors(image, signal, flip=True)
        self.assertEqual(a[0, 0].tolist(), [[5, 4, 3], [2, 1, 0]])
        self.assertEqual(b[0, 0].tolist(), [2, 1])

    def test_score_does_not_depend_on_the_order_of_orbit_draws(self):
        torch.manual_seed(0)
        net = rn.Net().eval()
        image = torch.randn(2, 5, rn.N_BINS, len(rn.COLUMNS))
        signal = torch.rand(2, 5, rn.N_BINS)
        order = [3, 0, 4, 1, 2]
        with torch.no_grad():
            gap = net(image, signal) - net(image[:, order], signal[:, order])
        self.assertLess(float(gap.abs().max()), 1e-5)

    def test_blend_uses_the_informative_score(self):
        rng = np.random.default_rng(1)
        truth = rng.random(400) < 0.5
        old = np.where(truth, 30, 1) * rng.uniform(0.5, 1.5, 400)
        net = rng.normal(size=400)
        value = rn.features(net, old) @ rn.fit_blend(net, old, truth)
        self.assertGreater(value[truth].min(), value[~truth].max())


if __name__ == "__main__":
    unittest.main()
