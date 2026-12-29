"""Local, restartable inference. Write a v2 Zarr group in scanner coordinates."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import zarr

from . import __version__
from .tiling import SIDE, STEP, active, count, stream
from .weights import M7, V4


def open_scan(path: Path):
    """Open native resolution only. No interpolation, rescaling or axis inference."""
    if path.is_file() and path.suffix.lower() == ".npy":
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.is_dir():
        root = zarr.open(str(path), mode="r")
        if isinstance(root, zarr.Group):
            metadata = root.attrs.get("multiscales") or []
            axes = metadata[0].get("axes") if metadata else None
            if axes and [a["name"] if isinstance(a, dict) else a for a in axes] != list("zyx"):
                raise ValueError("only ZYX volume axes are supported")
            if "0" not in root:
                raise ValueError("pass the scan array or a group containing level 0")
            arr = root["0"]
        else:
            arr = root
    else:
        raise ValueError("expected a local .npy file or Zarr directory")
    if (
        not hasattr(arr, "shape")
        or len(arr.shape) != 3
        or min(arr.shape) <= 0
        or arr.dtype != np.uint8
    ):
        raise ValueError("expected a nonempty ZYX uint8 scan")
    return arr


def checked_region(shape, voxel_um, region=None):
    if not math.isfinite(voxel_um) or not 0 < voxel_um * SIDE <= 2500:
        raise ValueError(f"voxel pitch must be positive and a {SIDE}³ crop must fit in 2.5 mm")
    lo, hi = region if region is not None else (0, shape[0])
    crops = len(active(shape[0], lo, hi)) * count(shape[1]) * count(shape[2])
    return lo, hi, crops


def _identity(src, shape, voxel_um, lo, hi):
    """Local guard against selecting a different path or layout by accident."""
    stamp = src.stat()
    path_id = hashlib.sha256(os.fsencode(src.resolve())).hexdigest()
    return dict(
        version=__version__,
        path_id=path_id,
        source_mtime_ns=stamp.st_mtime_ns,
        source_size=stamp.st_size,
        shape=list(shape),
        voxel_um=voxel_um,
        z=[lo, hi],
        step=STEP,
        side=SIDE,
        checkpoints=[M7.digest, V4.digest],
    )


def _save(path: Path, data: dict):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        temp = Path(file.name)
        json.dump(data, file, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _initialize(dst, identity):
    dst.mkdir(parents=True, exist_ok=False)
    root = zarr.open_group(str(dst), mode="a", zarr_format=2)
    axes = [dict(name=a, type="space", unit="micrometer") for a in "zyx"]
    transform = [dict(type="scale", scale=[identity["voxel_um"]] * 3)]
    metadata = dict(
        version="0.4",
        name="ink",
        axes=axes,
        datasets=[dict(path="0", coordinateTransformations=transform)],
    )
    root.attrs.update(dict(multiscales=[metadata], skeinfield=identity))
    return root.create_array(
        "0", shape=tuple(identity["shape"]), chunks=(STEP,) * 3, dtype="uint8", fill_value=0
    )


def run(
    src: Path,
    dst: Path,
    *,
    voxel_um: float,
    region=None,
    resume=False,
    factory,
    scratch=None,
    memory_mib=256,
    report=None,
):
    """The sidecar advances only after an entire slab has been written.

    Restart at the last complete boundary. Any later cells are overwritten
    from source, including overlapping contributions from the preceding slab.
    """
    src, dst = src.resolve(), dst.resolve()
    if dst == src or src in dst.parents or dst in src.parents:
        raise ValueError("keep input and output separate")
    if scratch is not None and scratch.resolve().is_relative_to(src):
        raise ValueError("put scratch space outside the scan")
    if memory_mib < 0:
        raise ValueError("memory budget must be nonnegative")
    source = open_scan(src)
    lo, hi, _ = checked_region(source.shape, voxel_um, region)
    identity = _identity(src, source.shape, voxel_um, lo, hi)
    log = dst.with_name(dst.name + ".progress.json")
    if resume:
        old = json.loads(log.read_text())
        root = zarr.open_group(str(dst), mode="r+")
        sink = root["0"]
        start = old["next_z"]
        if (
            root.attrs.get("skeinfield") != identity
            or old["run"] != identity
            or sink.shape != source.shape
            or sink.dtype != np.uint8
            or sink.chunks != (STEP,) * 3
            or not lo <= start <= hi
            or (start not in (lo, hi) and start % STEP)
        ):
            raise ValueError("cannot resume: changed source, output, interval or settings")
        if start == hi:
            return dict(complete=True, next_z=hi, crops=0)
    else:
        if dst.exists() or log.exists() or log.is_symlink():
            raise FileExistsError("choose a new output path, or pass --resume")
        start = lo

    predict = factory()

    def commit(next_z, stats):
        _save(log, dict(run=identity, next_z=next_z, complete=next_z == hi))
        if report is not None:
            report(next_z, stats)

    if not resume:
        sink = _initialize(dst, identity)
        _save(log, dict(run=identity, next_z=lo, complete=False))
    stats = stream(
        source,
        sink,
        predict,
        start,
        hi,
        scratch=scratch,
        memory_mib=memory_mib,
        progress=commit,
    )
    return dict(complete=True, next_z=hi, **stats)
