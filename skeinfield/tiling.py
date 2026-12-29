"""Single-pass overlap-add over ZYX crops, bounded by one plane of compact halos."""

from __future__ import annotations

import itertools
import tempfile
import zlib
from pathlib import Path

import numpy as np

SIDE = 192
STEP = 144
HALO = SIDE - STEP
RAMP = np.sin((np.arange(HALO, dtype="f") + 0.5) * np.pi / (2 * HALO)) ** 2


def count(n):
    """The last crop needs at least one voxel not covered by its predecessor."""
    return max(1, 1 + (n - SIDE + STEP - 1) // STEP)


def active(n, lo, hi):
    """Crop indices with nonempty intersection with [lo, hi)."""
    if not 0 <= lo < hi <= n:
        raise ValueError(f"invalid range [{lo}, {hi}) for a dimension of length {n}")
    return range(max(0, (lo - SIDE) // STEP + 1), min(count(n), (hi - 1) // STEP + 1))


def extract(source, index):
    start = tuple(i * STEP for i in index)
    block = np.asarray(source[tuple(slice(s, s + SIDE) for s in start)])
    if any(n < SIDE for n in block.shape):
        # Do not take context from the other side of this crop's origin.
        block = np.pad(block, [(0, SIDE - n) for n in block.shape], mode="reflect")
    return np.ascontiguousarray(block)


def _breaks(tile, n, lo, hi):
    """One main interval and, where applicable, its trailing overlap."""
    for cell in (tile, tile + 1):
        start = max(lo, cell * STEP)
        stop = min(hi, (cell + 1) * STEP)
        last = min(tile * STEP + SIDE, stop)
        if start < last:
            yield (
                cell,
                slice(start, stop),
                slice(start - tile * STEP, last - tile * STEP),
                tile == min(cell, count(n) - 1),
            )


def _weight(tile, n):
    w = np.ones(SIDE, dtype="f")
    if tile:
        w[:HALO] = RAMP
    if tile + 1 < count(n):
        w[STEP:] = 1.0 - RAMP
    return w


class _HaloStore:
    """Keep compressed uint8 overlap fragments. Spill beyond the memory budget."""

    def __init__(self, path, capacity):
        self.path = Path(path)
        self.capacity = capacity
        self.used = 0
        self.index = 0
        self.waiting = {}
        self.spills = 0

    def save(self, key, view, weights):
        if not np.any(view):
            return
        data = zlib.compress(view.tobytes(), level=1)
        if self.used + len(data) <= self.capacity:
            self.used += len(data)
            handle = data
        else:
            handle = self.path / str(self.index)
            self.index += 1
            self.spills += 1
            handle.write_bytes(data)
        self.waiting.setdefault(key, []).append((handle, view.shape, weights))

    def finish(self, key, shape, last, axes):
        fragments = self.waiting.pop(key, [])
        if not fragments and shape == last.shape and all(np.all(a == 1) for a in axes):
            return last
        total = np.zeros(shape, dtype=np.float32)
        for handle, sizes, weights in fragments:
            if isinstance(handle, bytes):
                self.used -= len(handle)
                b = handle
            else:
                b = handle.read_bytes()
                handle.unlink()
            x = np.frombuffer(zlib.decompress(b), dtype=np.uint8).reshape(sizes)
            self.add(total, x, weights)
        self.add(total, last, axes)
        return np.rint(total).clip(0, 255).astype("u1")

    @staticmethod
    def add(out, x, weights):
        # Every fragment starts at the leading edge of the destination cell.
        a, b, c = weights
        value = x * a[:, None, None]
        value *= b[None, :, None]
        value *= c[None, None, :]
        out[: len(a), : len(b), : len(c)] += value


def stream(
    source, sink, predict, start=0, stop=None, *, scratch=None, memory_mib=256, progress=None
):
    """Write [start, stop) in original coordinates. No second prediction pass.

    The consumer of a completed cell is the last crop that can overlap it.
    A restart can discard buffered tails and regenerate them from the original
    lattice; the lattice never moves to fit a requested interval.
    """
    if len(source.shape) != 3 or min(source.shape) <= 0 or source.dtype != np.uint8:
        raise ValueError("expected a nonempty 3D uint8 scan in z,y,x order")
    if tuple(sink.shape) != tuple(source.shape) or sink.dtype != np.uint8:
        raise ValueError("sink must have the same uint8 shape as the scan")
    if memory_mib < 0:
        raise ValueError("memory budget must be nonnegative")
    nz, ny, nx = source.shape
    stop = nz if stop is None else stop
    ranges = ((start, stop), (0, ny), (0, nx))
    az, ay, ax = (active(n, *r) for n, r in zip(source.shape, ranges))
    stats = {"crops": 0, "uniform": 0, "cells": 0}
    with tempfile.TemporaryDirectory(dir=scratch, prefix="skeinfield-") as tmp:
        store = _HaloStore(tmp, int(memory_mib * 1024**2))
        for iz in az:
            for iy, ix in itertools.product(ay, ax):
                index = (iz, iy, ix)
                raw = extract(source, index)
                stats["crops"] += 1
                if raw.max() == raw.min():
                    stats["uniform"] += 1
                    prediction = np.zeros_like(raw)
                else:
                    prediction = predict(raw)
                if prediction.dtype != np.uint8 or prediction.shape != (SIDE,) * 3:
                    raise ValueError(
                        "predict() must return one uint8 field the size of the crop"
                    )
                spans = [_breaks(i, n, *r) for i, n, r in zip(index, source.shape, ranges)]
                fade = [_weight(i, n) for i, n in zip(index, source.shape)]
                for part in itertools.product(*spans):
                    key, dest, src, closed = zip(*part)
                    data = prediction[src]
                    weights = tuple(w[s].copy() for w, s in zip(fade, src))
                    if all(closed):
                        shape = tuple(s.stop - s.start for s in dest)
                        sink[dest] = store.finish(key, shape, data, weights)
                        stats["cells"] += 1
                    else:
                        store.save(key, data, weights)
            committed = stop if iz == az[-1] else min(stop, (iz + 1) * STEP)
            if progress is not None and committed > start:
                progress(committed, dict(stats))
        if store.waiting or store.used:
            raise RuntimeError("unconsumed overlap fragments")
        stats["spills"] = store.spills
    return stats
