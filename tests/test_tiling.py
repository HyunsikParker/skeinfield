"""Small volume tests, including a fully independent overlap-add reference."""

import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from skeinfield.tiling import SIDE, STEP, active, count, stream


def constant_from_corner(x):
    return np.full_like(x, x[0, 0, 0])


def dense_reference(x):
    """Full-sized accumulator used only by this test on a two-by-two-by-two grid."""
    result = np.zeros(x.shape, dtype=np.float64)
    denominator = np.zeros_like(result)
    t = (np.arange(48) + 0.5) * np.pi / 96
    fades = [np.r_[np.ones(STEP), np.cos(t) ** 2], np.r_[np.sin(t) ** 2, np.ones(STEP)]]
    for key in product((0, 1), repeat=3):
        starts = tuple(i * STEP for i in key)
        region = tuple(slice(o, o + SIDE) for o in starts)
        shape = x[region].shape
        a, b, c = [fades[i][:s] for i, s in zip(key, shape)]
        weight = a[:, None, None] * b[None, :, None] * c[None, None, :]
        denominator[region] += weight
        result[region] += weight * x[starts]
    assert np.max(np.abs(denominator - 1)) < 1e-8
    return np.rint(result / denominator).astype("u1")


class TilingTests(unittest.TestCase):
    def test_exclusive_boundaries(self):
        for n in (1, 47, 144, 191, 192, 193, 241, 288, 335, 336, 337, 1410):
            self.assertGreaterEqual((count(n) - 1) * STEP + SIDE, n)
            if count(n) > 1:
                self.assertLess((count(n) - 2) * STEP + SIDE, n)
            for i in range(n):
                want = [k for k in range(count(n)) if k * STEP <= i < k * STEP + SIDE]
                self.assertEqual(list(active(n, i, i + 1)), want)

    def test_irregular_ends_and_uniform(self):
        src = np.arange(667 * 5, dtype="u1").reshape(667, 5, 1)
        dst = np.empty_like(src)
        stats = stream(src, dst, lambda x: x)
        np.testing.assert_array_equal(src, dst)
        self.assertEqual(stats["crops"], 5)
        calls = []
        stats = stream(np.full_like(src, 13), dst, lambda x: calls.append(x))
        self.assertEqual(calls, [])
        self.assertEqual(stats["uniform"], 5)
        self.assertFalse(dst.any())

    def test_corner_blend_spill_and_subrange(self):
        src = np.random.default_rng(73).integers(0, 256, (195, 194, 193), dtype="u1")
        out = np.zeros_like(src)
        expected = dense_reference(src)
        totals = stream(src, out, constant_from_corner)
        self.assertEqual(totals["cells"], 8)
        self.assertEqual(totals["spills"], 0)
        self.assertLessEqual(np.max(np.abs(expected.astype("i2") - out)), 1)
        sub = np.full_like(src, 17)
        with tempfile.TemporaryDirectory() as temp:
            stats = stream(src, sub, constant_from_corner, 159, 189, memory_mib=0, scratch=temp)
            self.assertGreater(stats["spills"], 0)
            self.assertEqual(list(Path(temp).iterdir()), [])
        np.testing.assert_array_equal(sub[159:189], out[159:189])
        self.assertTrue((sub[:159] == 17).all() and (sub[189:] == 17).all())

    def test_input_checks(self):
        x = np.zeros((10, 15, 8), dtype="u1")
        x[0] = 1
        for a, b in [(-1, 1), (0, 0), (1, 11), (10, 10)]:
            with self.assertRaises(ValueError):
                stream(x, x.copy(), lambda block: block, a, b)
        with self.assertRaises(ValueError):
            stream(x, x.copy(), lambda block: block[0])
        with self.assertRaises(ValueError):
            stream(x.astype("f"), x, lambda block: block)
        with self.assertRaises(ValueError):
            stream(x, x[:, 2:], lambda block: block)
