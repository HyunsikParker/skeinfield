"""Geometry checks. The stub reads a planted intensity, not a letter."""

import unittest

import numpy as np

from skeinfield.charts import reconstruct, ribbons


def folded_pair():
    y, x = np.indices((112, 112))
    a = np.rint(49 + 4 * np.sin(x / 16.0) + 3 * np.sin(y / 19.0)).astype(int)
    b = a + 9
    s = np.zeros((112, 112, 112), dtype="f")
    for leaf in (a, b):
        s[leaf, y, x] = 1.0
        s[leaf - 1, y, x] = 0.76
        s[leaf + 1, y, x] = 0.76
    raw = np.full(s.shape, 12, dtype="u1")
    patch = (y - 57) ** 2 + (x - 55) ** 2 < 20**2
    raw[a[patch], y[patch], x[patch]] = 240
    mask = (y - 57) ** 2 + (x - 55) ** 2 < 15**2
    return raw, s, (a[mask], y[mask], x[mask]), (b[mask], y[mask], x[mask])


class ChartTests(unittest.TestCase):
    def test_nearby_contacts_cannot_share_a_ray(self):
        # The vertical gap (5) is smaller than the 6.4 voxel edge limit.
        # Every neighboring column therefore offers a plausible but wrong join.
        iv, iu = np.indices((10, 12))
        v = np.tile(iv.ravel(), 2)
        u = np.tile(iu.ravel(), 2)
        h = np.repeat([0.0, 5.0], 120)
        groups = ribbons(v, u, h, np.ones_like(h), (10, 12))
        self.assertEqual(sorted(map(len, groups)), [120, 120])
        for g in groups:
            self.assertEqual(len(set(zip(v[g], u[g]))), 120)
            self.assertEqual(np.ptp(h[g]), 0)

    def test_two_curved_sheets(self):
        def probe(x, batch):
            # Read only the central three local samples of each normal.
            return x[:, 7:10].max(axis=1) / 255.0

        raw, s, target, other = folded_pair()
        ink, info = reconstruct(raw, s, probe)
        self.assertEqual(info["charts"], 2)
        self.assertGreater(float(ink[target].mean()), 0.6)
        self.assertLess(float(ink[other].max()), 0.1)
        self.assertTrue((ink[s == 0] == 0).all())

    def test_no_ridge(self):
        cube = np.zeros((32,) * 3, dtype="u1")
        result, _ = reconstruct(cube, cube.astype("f"), lambda *a: self.fail("no sheets"))
        self.assertFalse(result.any())

    def test_midpoint_tie(self):
        from skeinfield.charts import Chart, deposit

        shape = (11, 11)
        c = Chart(8, np.eye(3, dtype="f"), -5, -5, np.zeros(shape, "f"), np.ones(shape, "f"))
        d = Chart(8, c.frame, -5, -5, c.depth + 4, c.support)
        scores = {id(c): c.support, id(d): c.depth}
        weights = {id(c): c.support, id(d): d.support}
        for order in ([c, d], [d, c]):
            z = deposit(np.ones((17, 17, 17), "f"), c.frame, order, scores, weights)
            self.assertEqual(z[8, 8, 8], 1.0)
            self.assertEqual(z[10, 8, 8], 0.0)
            self.assertEqual(z[12, 8, 8], 0.0)
            self.assertTrue(np.isfinite(z).all())
