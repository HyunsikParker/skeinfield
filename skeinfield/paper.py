"""Inference-only reader for the public m7 surface checkpoint, fold 0.

Architecture: Isensee et al., nnU-Net v2, residual encoder L.
Weights: T. Li, OzanM., Y. Wang and PaulG., released by ScrollPrize.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .weights import M7


class Paper:
    def __init__(self, path: Path, device="cpu"):
        M7.verify(path)
        # The optimizer logging record includes NumPy scalars. No checkpoint code.
        types = [
            np.dtype,
            np._core.multiarray.scalar,
            np.dtypes.Float64DType,
            np.dtypes.Float32DType,
            np.dtypes.Int64DType,
        ]
        with torch.serialization.safe_globals(types):
            ck = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        assert ck["init_args"]["configuration"] == "3d_fullres"
        stats = ck["init_args"]["plans"]["foreground_intensity_properties_per_channel"]["0"]
        self.stats = [stats[k] for k in ("percentile_00_5", "percentile_99_5", "mean", "std")]
        self.device = torch.device(device)
        self.dtype = torch.float32
        self.p = {
            k: v.to(self.device, dtype=self.dtype)
            for k, v in ck["network_weights"].items()
            if ".all_modules." not in k and not k.startswith("decoder.encoder")
        }
        assert len(self.p) == 264

    def _conv(self, x, key, stride=1, activate=True):
        w = self.p[key + ".conv.weight"]
        x = F.conv3d(x, w, self.p.get(key + ".conv.bias"), stride, w.shape[-1] // 2)
        x = F.instance_norm(
            x, weight=self.p[key + ".norm.weight"], bias=self.p[key + ".norm.bias"]
        )
        return F.leaky_relu_(x, 0.01) if activate else x

    def _encode(self, x):
        x = self._conv(x, "encoder.stem.convs.0")
        skip = []
        for stage, count in enumerate((1, 3, 4, 6, 6, 6)):
            for j in range(count):
                prefix = f"encoder.stages.{stage}.blocks.{j}."
                down = bool(stage and j == 0)
                r = F.avg_pool3d(x, 2) if down else x
                if down and stage < 5:
                    r = self._conv(r, prefix + "skip.1", activate=False)
                x = self._conv(x, prefix + "conv1", 2 if down else 1)
                x = self._conv(x, prefix + "conv2", activate=False)
                x = F.leaky_relu_(x.add_(r), 0.01)
            skip.append(x)
        return skip

    def _decode(self, skip):
        x = skip.pop()
        for j in range(5):
            k = f"decoder.transpconvs.{j}."
            x = F.conv_transpose3d(x, self.p[k + "weight"], self.p[k + "bias"], stride=2)
            x = torch.cat((x, skip.pop()), 1)
            x = self._conv(x, f"decoder.stages.{j}.convs.0")
        k = "decoder.seg_layers.4."
        return F.conv3d(x, self.p[k + "weight"], self.p[k + "bias"])

    @torch.inference_mode()
    def __call__(self, raw):
        lo, hi, mu, sd = self.stats
        x = ((np.clip(raw.astype("f"), lo, hi) - mu) / sd).copy(order="C")
        logits = self._decode(
            self._encode(torch.from_numpy(x)[None, None].to(self.device, self.dtype))
        )
        prob = (logits[0, 1].float() - logits[0, 0].float()).sigmoid()
        out = prob.cpu().numpy()
        if not np.isfinite(out).all():
            raise ArithmeticError("invalid surface probabilities")
        return out
