# Models, data and licenses

## What the loader uses

All network parameters come from two checkpoints named in the [3D Ink Detection Prize rules](https://scrollprize.org/prizes). Skeinfield uses both as released. Each download link points to a fixed revision. [weights.py](skeinfield/weights.py) records the byte counts, URLs and digests.

**Paper.** [M7, fold 0, checkpoint_best.pth](https://huggingface.co/scrollprize/surface_m7_nnunet/resolve/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/fold_0/checkpoint_best.pth) · [model card](https://huggingface.co/scrollprize/surface_m7_nnunet) · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).

Tony Li, Ozan M., Yiheng Wang and Paul G. developed the [winning surface detection system](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su). Skeinfield uses only its residual-encoder [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) component. The model card identifies Dataset100_VesuviusSurface and 786 training volumes. See the [surface competition data](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/data) and the [Vesuvius datasets](https://scrollprize.org/data_datasets).

SHA-256: `17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e`

**Ink.** [Reader V4, reader-v4.pth](https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth) · [model card](https://huggingface.co/domenicor046/reader-v4) · [MIT](https://github.com/DomRusso2/reader-v4).

Domenico Russo trained [Reader V4](https://github.com/DomRusso2/reader-v4) on the [Reader V3](https://github.com/DomRusso2/reader-v3) corpus with a three-pixel centerline target. The [public manifest](https://huggingface.co/datasets/domenicor046/reader-v2-labels) lists 70 segments, their scan objects and the source paths for surface volumes and labels. The V4 release describes its training with [ScribblePU](https://github.com/DomRusso2/scribble-pu).

SHA-256: `d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb`

## Development and evaluation

The development checks used raw cubes and public reference data from PHerc0139, PHerc0814, PHerc0841 and PHerc1667. The [open data catalog](https://scrollprize.org/data) describes the CT, meshes, registration and annotations and their licenses, including [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [ink_9um documentation](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um) maps the aligned label identifiers to the public volumes. These materials stay with the providers. None is necessary to run the synthetic checks.

An [independent report by USAXSI](https://github.com/mattmre/usaxsi-scrollprize/blob/main/daily-log/2026-12-25_half-a-sheet-away.md) motivated a comparison with narrower depth sampling. Skeinfield kept one-voxel spacing and changed how it assigns scores to sheets.

### Scan credits

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

EduceLab-Scrolls: Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). The CT samples for these tests came from the Vesuvius Challenge open data repository.

## Code attribution

The reader's network layout and input normalization follow the Vesuvius Challenge team's [koine_machines implementation](https://github.com/ScrollPrize/villa/tree/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/ink-detection). The following notice applies to that material. The [project license](LICENSE) covers Skeinfield's own code.

```text
MIT License

Copyright (c) 2024 Vesuvius Challenge

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
