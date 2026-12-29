"""Frozen 17-plane reader for ScrollPrize's public hybrid checkpoint.

Inference only. Architecture and normalization: ScrollPrize/villa, merge-ink-pipelines
(47a9c37), MIT. See THIRD_PARTY.md. No network access or dynamic model code.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .weights import V4


def scale_patches(images):
    """Robust per-stack contrast, not pooled across the batch."""
    x = np.array(images, dtype=np.float32, order="C", copy=True)
    assert x.ndim == 4 and x.shape[1] == 17
    flat = x.reshape(len(x), -1)
    s = flat.std(axis=1, keepdims=True)
    lo, hi = np.percentile(flat, (1, 99), axis=1, keepdims=True)
    np.clip(flat, lo, hi, out=flat)
    flat -= np.median(flat, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(flat), axis=1, keepdims=True)
    flat /= np.where(mad >= 1e-6, mad, np.where(s >= 1e-6, s, 1.0))
    return x


class Reader:
    def __init__(self, path: Path, device="cpu"):
        V4.verify(path)
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        options = payload["config"]
        assert options["model_type"] == "vesuvius_unet_3d_stem_2d"
        assert list(options["patch_size"]) == [17, 384, 384]
        assert options["image_normalization"]["mode"] == "robust_mad"
        self.device = torch.device(device)
        self.params = {
            k: t.to(device) for k, t in payload["model"].items() if ".all_modules." not in k
        }
        assert len(self.params) == 264

    def _mix(self, x):
        p = self.params
        for idx in (0, 3):
            prefix = "depth_fusion.features."
            x = F.conv3d(x, p[f"{prefix}{idx}.weight"], padding=1)
            x = F.instance_norm(
                x, weight=p[f"{prefix}{idx + 1}.weight"], bias=p[f"{prefix}{idx + 1}.bias"]
            )
            x = F.leaky_relu(x, 0.01)
        a = "depth_fusion.attention_logits."
        v = F.conv3d(x, p[a + "weight"], p[a + "bias"])
        w = v.float().softmax(dim=2).to(x.dtype)
        return torch.cat(((x * w).sum(2), x.amax(2)), dim=1)

    def _conv(self, x, block, stride=1, activation=True):
        p = self.params
        kernel = p[block + ".conv.weight"]
        x = F.conv2d(
            x, kernel, p.get(block + ".conv.bias"), stride=stride, padding=kernel.shape[-1] // 2
        )
        x = F.instance_norm(x, weight=p[block + ".norm.weight"], bias=p[block + ".norm.bias"])
        return F.leaky_relu(x, 0.01) if activation else x

    def forward(self, images):
        p = self.params
        enc = "network.shared_encoder."
        dec = "network.shared_decoder."
        x = self._conv(self._mix(images[:, None]), enc + "stem.convs.0")
        features = []
        for stage, length in enumerate((1, 3, 4, 6, 6, 6)):
            for j in range(length):
                layer = f"{enc}stages.{stage}.blocks.{j}."
                down = stage > 0 and j == 0
                residual = F.avg_pool2d(x, 2) if down else x
                if down and stage < 5:
                    residual = self._conv(residual, layer + "skip.1", activation=False)
                x = self._conv(x, layer + "conv1", 2 if down else 1)
                x = self._conv(x, layer + "conv2", activation=False)
                x = F.leaky_relu(x + residual, 0.01)
            features.append(x)
        for i, skip in enumerate(features[-2::-1]):
            layer = f"{dec}transpconvs.{i}."
            x = F.conv_transpose2d(x, p[layer + "weight"], p[layer + "bias"], stride=2)
            x = self._conv(torch.cat((x, skip), 1), f"{dec}stages.{i}.convs.0")
        h = "network.task_heads.ink."
        return F.conv2d(x, p[h + "weight"], p[h + "bias"])[:, 0].float().sigmoid()

    @torch.inference_mode()
    def __call__(self, patches, batch=4):
        rows = []
        for j in range(0, len(patches), batch):
            x = torch.from_numpy(scale_patches(patches[j : j + batch])).to(self.device)
            rows.append(self.forward(x).cpu().numpy())
        return np.concatenate(rows)
