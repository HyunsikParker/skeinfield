import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import zarr

from skeinfield.io import checked_region, open_scan, run
from skeinfield.weights import M7, V4


class VolumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.src = self.dir / "scan.npy"
        self.dst = self.dir / "ink.zarr"
        self.status = self.dir / "ink.zarr.progress.json"
        self.vol = np.random.default_rng(304).integers(1, 255, (363, 11, 9), dtype="u1")
        np.save(self.src, self.vol)

    def tearDown(self):
        self.temp.cleanup()

    def test_restart_discards_uncommitted_work(self):
        def interrupt():
            count = 0

            def predict(x):
                nonlocal count
                count += 1
                if count == 3:
                    raise RuntimeError("simulate interruption")
                return x

            return predict

        options = dict(voxel_um=9.0, region=(71, 351), memory_mib=0)
        with self.assertRaisesRegex(RuntimeError, "simulate interruption"):
            run(self.src, self.dst, factory=interrupt, **options)
        boundary = json.loads(self.status.read_text())["next_z"]
        self.assertEqual(boundary, 288)
        with self.assertRaises(ValueError):
            run(
                self.src,
                self.dst,
                factory=interrupt,
                resume=True,
                voxel_um=9.0,
                region=(72, 351),
            )
        with self.assertRaises(FileExistsError):
            run(self.src, self.dst, factory=interrupt, **options)
        disk = zarr.open_group(str(self.dst), mode="r+")
        disk["0"][boundary:351] = 255
        stats = run(self.src, self.dst, factory=lambda: lambda x: x, resume=True, **options)
        self.assertEqual(stats["crops"], 2)
        want = self.vol.copy()
        want[:71] = 0
        want[351:] = 0
        np.testing.assert_array_equal(open_scan(self.dst)[:], want)
        self.assertTrue(json.loads(self.status.read_text())["complete"])
        stats = run(
            self.src,
            self.dst,
            factory=lambda: self.fail("already complete"),
            resume=True,
            **options,
        )
        self.assertEqual(stats["crops"], 0)

    def test_v2_and_v3(self):
        for fmt in (2, 3):
            path = self.dir / f"scan{fmt}.zarr"
            g = zarr.open_group(str(path), mode="w", zarr_format=fmt)
            g.create_array("0", data=self.vol, chunks=(90, 11, 9))
            np.testing.assert_array_equal(open_scan(path)[:], self.vol)
            np.testing.assert_array_equal(open_scan(path / "0")[:], self.vol)
            g.attrs["multiscales"] = [dict(axes=["x", "y", "z"])]
            with self.assertRaises(ValueError):
                open_scan(path)

    def test_refuse_wrong_formats_and_pitches(self):
        for pitch in (0, -1, 13.1, 50, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                checked_region(self.vol.shape, pitch)
        self.assertEqual(checked_region(self.vol.shape, 9.362, (144, 192)), (144, 192, 2))
        for wrong in (self.vol.astype("u2"), self.vol[..., 0], self.vol[:0]):
            np.save(self.src, wrong)
            with self.assertRaises(ValueError):
                open_scan(self.src)

    def test_refuse_unverified_weights_without_clobbering(self):
        for model in (M7, V4):
            f = self.dir / model.filename
            with self.assertRaises(FileNotFoundError):
                model.verify(f)
            f.write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                model.fetch(self.dir)
            self.assertEqual(f.read_bytes(), b"truncated")
