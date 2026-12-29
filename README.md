# Skeinfield

A dark stroke can show through on a blank sheet when two turns of a papyrus roll lie a few voxels apart. Skeinfield gives each contested voxel to the closer sheet, even when the other one has a higher ink score. Where the two predictions overlap, the score fades to zero at the midpoint.

The program reads a raw CT scan and returns an ink score at each voxel in the original coordinates. To inspect a sheet, start with the maximum across **seven samples** along its recto normal, from −3 to +3 voxels. [Local tests](VALIDATION.md) include a controlled check of spill onto a blank sheet.

## Run it

Use Python 3.11 or later. Install a PyTorch build for your hardware in a fresh environment. Run these commands from the repository root. [Tested versions](tested-versions.txt) list the direct dependencies for the reference run.

```sh
python -m pip install .
python -m skeinfield fetch --weights weights
python -m skeinfield check --weights weights
```

The fetch command downloads [two public checkpoints](THIRD_PARTY.md) from Hugging Face, about 959 MB in total. The loader checks both SHA-256 digests before opening the models. Inference runs offline.

Use the original, roughly 9 µm isotropic reconstruction of each scroll. Supply a local Zarr group with level `0`, a Zarr array, or a memory-mappable `.npy` file. Use unsigned 8-bit samples in **z, y, x** order. Keep the original scan intensities.

```sh
python -m skeinfield plan scan.zarr --voxel-um 9.362 --z 0:288
python -m skeinfield run scan.zarr ink.zarr --voxel-um 9.362 --z 0:288
```

Replace `9.362` with the pitch in your scan metadata. The program uses it only to set the output scale and check the 2.5 mm crop limit. Replace `0:288` with the desired half-open interval, or omit `--z` to process the whole volume. The origin stays fixed. A crop can extend beyond the requested output interval.

`ink.zarr/0` is a Zarr v2 array with the same shape as the source. Higher values indicate stronger evidence of ink. Divide by 255 for a score from zero to one. A zero outside the requested range means the program skipped that slice.

### Long scans

- `plan` counts candidate cubes. The program skips both networks on uniform cubes. The default device order is CUDA, Apple MPS, then CPU. Use `--device` to select one.
- Allow space for the output and one layer of compressed overlap fragments. By default, 256 MiB of these fragments stay in memory. Use `--memory-mib` to change that budget and `--scratch /path/to/dir` to put overflow on a local disk. Model memory is separate.
- Each completed slab advances `ink.zarr.progress.json`. For an interrupted run, repeat the same command with `--resume`. Leave the source, weights, device, output and sidecar unchanged and use a single writer. The restart check covers the source path and top-level file metadata. It cannot detect edits inside every chunk.

## Method

1. Take a 192³ cube. M7 predicts paper from that cube. The dominant gradient direction defines a bundle of parallel rays. Along each ray, find distinct paper peaks and refine their depths.
2. Join nearby peaks on neighboring rays, shortest reliable edges first. Reject a join if both components already have a contact on the same ray. That keeps two close turns from becoming a single chart. Smooth each chart and estimate its local normals.
3. Compare the brightness on the two sides of each chart. The area-weighted vote sets one depth direction for the cube. Sample 17 planes along the normals. Reader V4 scores reflected 224 × 224 views, with a tapered average where views overlap.
4. Place the scores back into the cube. For two competing sheets at distances `a ≤ b` along a ray, keep the nearer one and multiply its score by `1 − (2a / (a + b))⁴`. A tie gives zero. Paper confidence, chart coverage and distance to the sheet also attenuate the result.
5. Move 144 voxels along each axis. Blend only the finished scores in the 48-voxel overlaps with complementary squared-sine weights. Edges reflect inside the current crop. Each prediction uses only the voxels in its cube. It needs no mesh or scroll center.

**Training data and coordinates for this submission: none.** The method uses the same two frozen networks and settings for every volume. See [provenance and licenses](THIRD_PARTY.md) for the upstream checkpoints and training data. The four scrolls used during development are outside the 13 designated for evaluation.

OpenAI Codex developed the method and code, ran the tests and wrote the documentation under the entrant’s direction.
