"""Command line for the two checkpoints and the single inference recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .weights import M7, V4


def _interval(text):
    try:
        first, last = map(int, text.split(":"))
        return first, last
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected START:STOP (stop exclusive)") from exc


def main():
    p = argparse.ArgumentParser(prog="skeinfield")
    tasks = p.add_subparsers(dest="command", required=True)
    fetch = tasks.add_parser("fetch", help="download and verify the two published weights")
    check = tasks.add_parser("check", help="verify the local weights without network access")
    plan = tasks.add_parser(
        "plan", help="check input and count candidate crops without loading weights"
    )
    infer = tasks.add_parser("run", help="write an aligned ink score volume")
    for sub in (fetch, check, infer):
        sub.add_argument("--weights", type=Path, default=Path("weights"))
    for sub in (plan, infer):
        sub.add_argument(
            "scan", type=Path, help="local uint8 ZYX .npy, Zarr array or group with level 0"
        )
        sub.add_argument(
            "--voxel-um",
            required=True,
            type=float,
            help="isotropic scanner pitch in micrometers",
        )
        sub.add_argument(
            "--z",
            metavar="START:STOP",
            type=_interval,
            help="output interval, zero-based, stop exclusive",
        )
    infer.add_argument("output", type=Path, help="new Zarr directory")
    infer.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    infer.add_argument("--resume", action="store_true")
    infer.add_argument(
        "--scratch", type=Path, help="temporary directory for compressed overlaps"
    )
    infer.add_argument(
        "--memory-mib", type=int, default=256, help="RAM budget for compressed overlaps"
    )
    args = p.parse_args()

    def emit(**items):
        print(json.dumps(items), flush=True)

    try:
        if args.command in ("fetch", "check"):
            for model in (M7, V4):
                if args.command == "fetch":
                    model.fetch(args.weights)
                else:
                    model.verify(args.weights / model.filename)
                emit(checkpoint=model.filename, sha256=model.digest)
            return
        from .io import checked_region, open_scan, run

        if args.command == "plan":
            from .tiling import SIDE, STEP

            scan = open_scan(args.scan)
            lo, hi, crops = checked_region(scan.shape, args.voxel_um, args.z)
            emit(
                shape_zyx=scan.shape,
                z=[lo, hi],
                side=SIDE,
                step=STEP,
                width_um=SIDE * args.voxel_um,
                candidate_crops=crops,
            )
            return
        from .predict import Predictor

        def model():
            pred = Predictor(args.weights, args.device)
            emit(device=pred.device)
            return pred

        stats = run(
            args.scan,
            args.output,
            voxel_um=args.voxel_um,
            region=args.z,
            resume=args.resume,
            factory=model,
            scratch=args.scratch,
            memory_mib=args.memory_mib,
            report=lambda z, s: emit(next_z=z, **s),
        )
        emit(**stats)
    except (ValueError, OSError, ArithmeticError, KeyError, RuntimeError) as exc:
        p.error(str(exc))
