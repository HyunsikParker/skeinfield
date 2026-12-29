# What the scores measure

## A blank sheet beside a painted one

Give the renderer two curved sheets with a known shape. Paint one at full strength and leave the other blank. How much signal reaches the blank sheet?

```sh
python -m unittest discover -s tests -v
python -m tests.placement
```

The second command checks 16 combinations: gaps of 5, 6, 7 and 8 voxels, two slopes and both paint orders. For each sheet it takes the maximum over five samples along the depth axis and averages the interior. Scores range from 0 to 1.

| Placement rule | Painted sheet | Blank sheet |
| --- | ---: | ---: |
| Stronger score wins | 0.96253 | 0.04863 |
| Nearer sheet owns the voxel | 0.96253 | 0.00215 |

Both rules get the same paper positions and ink. The test isolates the last step. In a CT scan, a missed fold or a bad join can still put ink on the wrong sheet.

## Two more wraps in a native scan

With the predictor frozen, a script selected six 128 × 128 windows on each of two more wraps of PHerc0139. The selection used the public supervision mask and label counts. Each window needed at least 4,096 supervised sites, including at least 256 of each class. The 192³ cubes were disjoint from one another and from the five development cubes. All 17 cubes came from one scan.

The predictor wrote all 12 fields before the evaluator sampled them on the reference sheets. The table reports average precision (AP) against the public marks. The shift control rolls the projected scores sideways by 32 pixels within each window. It keeps any window-wide difference in brightness.

| Wrap | Marked / supervised | Center AP | ±2 AP | ±3 AP | Shifted ±3 AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| w041 | 51,785 / 96,245 | 0.791 | 0.915 | 0.919 | 0.781 |
| w044 | 49,417 / 97,605 | 0.785 | 0.860 | 0.872 | 0.564 |
| Pooled | 101,202 / 193,850 | 0.787 | 0.890 | 0.897 | 0.679 |

In each column the evaluator takes the center value or the maximum of trilinear samples at one-voxel intervals along the reference normal. Mean within-window ROC AUC for ±3 was 0.914. These windows are rich in marked strokes by design. They do not estimate the fraction of a scroll that can be read.

## Where it struggles

The control on PHerc1667 still scores 0.774 after a 32-pixel shift. Differences between windows may explain part of the high AP. Each of these scans contributed six windows.

| Scan | Marked / evaluated | ±3 AP | Shifted ±3 AP |
| --- | ---: | ---: | ---: |
| PHerc0814, native, transferred reference | 37,741 / 91,155 | 0.649 | 0.508 |
| PHerc1667, level 2 of the finer scan (9.596 µm) | 29,669 / 90,364 | 0.865 | 0.774 |

On PHerc0841, six widely spaced windows contained no marked ink, so AP was undefined. Of 98,304 sites, 548 scored above 0.5. A separate check used 12 other native windows chosen to contain both classes. With 40,450 of 196,608 sites marked, AP reached just 0.327 and mean within-window ROC AUC was 0.580.

A second scan of those twelve locations helped the earlier version, which kept the highest score at a contact. Its AP rose from 0.327 to 0.419. Moving the reference slab toward a stronger paper response in the first scan did not help. A neighboring sheet can register just as strongly.

The [public labels](https://scrollprize.org/data_datasets) include predictions refined from human marks. Some source objects also appear in the upstream training data. These checks measure local agreement with the labels, not whether a line of text is legible.

## Running the code

The 12 PHerc0139 predictions took a median of 11.85 seconds per cube on an Apple M4 using MPS, with both networks already loaded. Disk I/O and evaluation are separate. For a full scan, start with `plan` and time a short range on the target machine.

A separate end-to-end check wrote slices 23 through 171 (`23:172`) of a 192³ Zarr test volume. All 5,492,736 output samples in that interval matched the reference implementation byte for byte. The other slices read as zero. The restart test interrupts a synthetic run, overwrites a partly written region and checks that resuming restores every expected value.
