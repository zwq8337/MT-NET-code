# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Texture-Enhanced Calibration (TEC) detection head for YOLO26.

纹理增强校准检测头（Texture-Enhanced Calibration，TEC）。
The public detection-head class remains Detect_TEC.
The supplied YAML configurations use TEC-Haar (use_gradient=False)
with the default per-level regression-feature BoxScale enabled.

Detect_TEC does **not** replace the YOLO26 ``Detect`` head. It keeps the whole
inherited predictor -- the P3/P4/P5 classification branches, the regression
branches, the DFL module, ``bias_init``, ``fuse``, decoding, NMS and both the
one-to-many and one-to-one (end2end) prediction paths -- and adds a lightweight *calibration gate* to each classification branch,
after the second feature block and immediately before the class-logit layer.
The original classification blocks remain registered under their original
state-dict names; checkpoint tensors still load only when their shapes match.

Design rationale
----------------
Experiments on the tire-defect dataset showed that fully replacing the head
(TireDetect / TireDetectV2) *lowers* mAP50 below the plain YOLO26 baseline:
the original Detect already predicts well, and rewriting the classification and
regression branches destroys the feature expression it relies on.

The TEC head keeps the original classification and regression predictors and
adds a parallel, strictly-gated cue branch. The original predictor weights are
still trainable; they are not frozen:

1. **Dual-domain defect cues.** Two complementary, cheap descriptors are
   extracted from the classification feature:
     * a *texture cue* from a depthwise 2x2 Haar decomposition (low-frequency
       structure vs. aggregated high-frequency detail), upsampled back to the
       feature resolution with nearest interpolation -- no transposed
       convolution, no DCN, no BatchNorm;
     * an optional *edge cue* from a fixed Laplacian (curvature) plus fixed
       Sobel gradients (first order), fused by a depthwise 3x3 with **no bias**.
       Its projection is learnable and becomes effective as the residual gate opens.
   Both descriptors are computed with grouped convolutions, so they are almost
   parameter-free and cost only a few percent of the head FLOPs.

2. **Zero-start calibration.** The gate is
   ``z + beta * (sigmoid(spatial_logit) * z) * (1 + tanh(channel_logit))`` with a
   zero-initialized final channel/spatial convolutions. At initialization the
   gate computes ``sigmoid(0) * (1 + tanh(0)) = 1`` and, since ``beta = 0``,
   the module is an **exact identity**. At step
   0 the network is therefore bit-for-bit the baseline detector and no
   pretrained behaviour is disturbed; the calibration is introduced only as far
   as optimization finds it useful.

3. **Classification cue plus optional regression-feature scale.** The Haar / edge
   cue gate acts only on ``cv3``. The optional ``BoxScale`` is a single learned
   scalar per level inserted before the final box-prediction convolution; it is
   exactly 1.0 at initialization. No extra convolution is added to regression.

Why not DyHead / LQE / LSPCD
----------------------------
* DyHead stacks attention on the *pyramid* and replaces the head (and needs
  DCN/MMCV); LQE adds a localization-quality branch on top of the full head;
  LSPCD replaces the head with a shared partially-convolutional design. All
  three **substitute** the predictor, which is exactly the failure mode observed
  here.
* Global attention averaging (DyHead) dilutes a 2-3 px ``Fine Crack``; LQE's
  quality estimate targets localization confidence, whereas the tire errors are
  classification errors; LSPCD's channel sharing reduces the task-specific
  capacity that small defects need.
* TEC instead *conditions* the original classifier on explicitly extracted
  physical cues (frequency content + edge/curvature), keeps the predictor
  intact, and is by construction baseline-equivalent at step 0.

Usage
-----
YAML::

    - [[24, 18, 21], 1, Detect_TEC, [nc, 32, True]]   # True = enable gradient cue
    - [[24, 18, 21], 1, Detect_TEC, [nc, 32, False]]  # False = TEC-Haar ablation

``parse_model`` appends ``reg_max``, ``end2end`` and the input channel list, so
the constructor receives ``(nc, cal_c, use_gradient, reg_max, end2end, ch)``.
"""

from collections import OrderedDict
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.head import Detect

__all__ = ("Detect_TEC",)


def _dw_kernel_size(c: int) -> int:
    """Pick an odd large-kernel size that is guaranteed to divide ``c``."""
    for k in (5, 3):
        if c % k == 0:
            return k
    return 1


class _HaarFrequencyCue(nn.Module):
    """Depthwise 2x2 Haar transform -> (low-frequency, aggregated high-frequency) pair."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels

        weights = torch.ones(4, 1, 2, 2)
        weights[1, 0, 0, 1] = -1  # LH
        weights[1, 0, 1, 1] = -1
        weights[2, 0, 1, 0] = -1  # HL
        weights[2, 0, 1, 1] = -1
        weights[3, 0, 1, 0] = -1  # HH
        weights[3, 0, 0, 1] = -1
        self.register_buffer("weights", weights.repeat(channels, 1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad_h = x.shape[-2] % 2
        pad_w = x.shape[-1] % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        out = F.conv2d(x, self.weights.to(x.dtype), bias=None, stride=2, groups=self.channels) / 4.0
        b, _, h, w = out.shape
        out = out.view(b, self.channels, 4, h, w)
        low = out[:, :, 0]
        high = out[:, :, 1:].abs().sum(dim=2)
        return low, high


class _GradientCue(nn.Module):
    """Fixed Laplacian + Sobel directional edge prior, depthwise-fused.

    The kernel is a fixed physical prior (no learnable parameters); only the
    fusion is learned. ``bias=False`` keeps ``proj(0) == 0``. The projection is
    Kaiming-initialized and can adapt once the zero-start residual gate opens.
    """

    def __init__(self, channels: int):
        super().__init__()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = sobel_x.t().contiguous()

        weight = torch.stack([lap, sobel_x, sobel_y]).unsqueeze(1).repeat(channels, 1, 1, 1)
        self.register_buffer("weight", weight, persistent=False)
        self.channels = channels
        self.proj = nn.Conv2d(channels * 3, channels, 3, padding=1, groups=channels, bias=False)
        nn.init.kaiming_uniform_(self.proj.weight, a=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grad = F.conv2d(x, self.weight.to(x.dtype), bias=None, padding=1, groups=self.channels)
        return self.proj(grad)


class _CueExtractor(nn.Module):
    """Fuse Haar texture cues and, optionally, gradient edge cues into one descriptor.

    Fully grouped / pointwise: any positive channel count is supported, so the
    module never fails on an odd pyramid width.
    """

    def __init__(self, channels: int, hidden: int, use_gradient: bool = True):
        super().__init__()
        self.texture = _HaarFrequencyCue(channels)
        self.use_gradient = bool(use_gradient)
        self.edge = _GradientCue(channels) if self.use_gradient else None

        self.low_proj = nn.Conv2d(channels, hidden, 1, bias=False)
        self.high_proj = nn.Conv2d(channels, hidden, 1, bias=False)
        self.edge_proj = nn.Conv2d(channels, hidden, 1, bias=False) if self.use_gradient else None

        self.mix = nn.Sequential(
            nn.Conv2d(hidden, hidden, 1, groups=hidden, bias=False),
            nn.Conv2d(hidden, hidden, _dw_kernel_size(hidden), padding=_dw_kernel_size(hidden) // 2, groups=hidden),
            nn.Conv2d(hidden, hidden, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low, high = self.texture(x)
        z = self.low_proj(low) + self.high_proj(high)
        z = F.interpolate(z, size=x.shape[-2:], mode="nearest")
        if self.use_gradient:
            z = z + self.edge_proj(self.edge(x))
        return self.mix(z)


class DefectCueCalibrationGate(nn.Module):
    """Texture/edge calibration gate applied to the classification feature.

    ``forward`` returns ``z + beta * (spatial * z) * (1 + channel)`` and is an
    exact identity at initialization (``beta = 0``, output convolution zeroed).
    """

    def __init__(self, channels: int, cal_c: int = 32, use_gradient: bool = True):
        super().__init__()
        hidden = max(16, min(int(cal_c), channels))
        reduce_c = max(16, min(hidden, channels // 4))

        self.cue = _CueExtractor(channels, hidden, use_gradient=use_gradient)

        # Channel calibration (which channels carry defect evidence).
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(hidden, reduce_c, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduce_c, channels, 1, bias=True),
        )
        nn.init.zeros_(self.channel_mlp[-1].weight)
        nn.init.zeros_(self.channel_mlp[-1].bias)

        # Spatial calibration (where defect evidence is).
        self.spatial = nn.Sequential(
            nn.Conv2d(hidden, reduce_c, 3, padding=1, groups=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduce_c, 1, 1, bias=True),
        )
        nn.init.zeros_(self.spatial[-1].weight)
        nn.init.zeros_(self.spatial[-1].bias)

        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        cue = self.cue(z)

        gap = cue.mean(dim=(2, 3), keepdim=True)  # [B, hidden, 1, 1]
        channel = torch.tanh(self.channel_mlp(gap))  # in (-1, 1), 0 at init
        spatial = torch.sigmoid(self.spatial(cue))  # in (0, 1), 0.5 at init

        return z + self.beta * (spatial * z) * (1.0 + channel)


class _BoxScale(nn.Module):
    """Per-level box temperature; exactly 1.0 at initialization."""

    def __init__(self):
        super().__init__()
        self.g = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (2.0 * torch.sigmoid(self.g))


def _insert_layer(branch: nn.Sequential, layer: nn.Module) -> nn.Sequential:
    """Insert ``layer`` before the final prediction Conv2d, keeping parameter names."""
    layers = list(branch.named_children())
    return nn.Sequential(OrderedDict([*layers[:-1], ("enhance", layer), layers[-1]]))


class Detect_TEC(Detect):
    """YOLO26 Detect with Texture-Enhanced Calibration (TEC).

    The original cv3 blocks are kept intact and retain their original state-dict
    names. The gate is applied after cv3 block 1 and before the final class-logit
    convolution. ``use_gradient=False`` creates the TEC-Haar ablation.
    """

    def __init__(
        self,
        nc: int = 80,
        cal_c: int = 32,
        use_gradient: bool = True,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple = (),
        box_scale: bool = True,
    ):
        super().__init__(nc, reg_max, end2end, ch)

        self.cal_c = int(cal_c)
        self.use_gradient = bool(use_gradient)
        self.box_scale = bool(box_scale)

        # Keep cv3 untouched: this preserves pretrained parameter names.
        # Each gate is registered separately from the original classifier.
        self.tec_gates = nn.ModuleList(
            DefectCueCalibrationGate(self.cv3[i][-1].in_channels, self.cal_c, self.use_gradient)
            for i in range(self.nl)
        )

        # Optional learned per-level regression-feature scale. In the supplied
        # YAML this remains enabled, matching the previous TEC experiment.
        if self.box_scale:
            for i in range(self.nl):
                self.cv2[i] = _insert_layer(self.cv2[i], _BoxScale())

        if end2end:
            # Keep the one-to-one classifier copied by Detect unchanged.
            # Give the one-to-one path its own gates and matching box-scale path.
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_tec_gates = copy.deepcopy(self.tec_gates)
        else:
            self.one2one_tec_gates = None

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: nn.Module | None = None,
        cls_head: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run the original branches with TEC after the second cv3 block, before logits."""
        if box_head is None or cls_head is None:  # fused inference compatibility
            return {}

        # Detect.forward calls this once with cv3 (one-to-many) and, when
        # end2end=True, once with one2one_cv3.
        if cls_head is getattr(self, "one2one_cv3", None) and self.one2one_tec_gates is not None:
            gates = self.one2one_tec_gates
        else:
            gates = self.tec_gates

        bs = x[0].shape[0]
        boxes = torch.cat(
            [box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)],
            dim=-1,
        )

        score_levels = []
        for i in range(self.nl):
            branch = cls_head[i]
            if len(branch) != 3:
                raise RuntimeError(
                    f"Detect_TEC expects a 3-part cv3 branch, but level {i} has {len(branch)} parts."
                )

            # Keep the two original feature blocks and their parameter names.
            feat = branch[0](x[i])
            feat = branch[1](feat)
            feat = gates[i](feat)
            logits = branch[2](feat)
            score_levels.append(logits.view(bs, self.nc, -1))

        scores = torch.cat(score_levels, dim=-1)
        return {"boxes": boxes, "scores": scores, "feats": x}
