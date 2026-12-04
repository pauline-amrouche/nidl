##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
"""3DINO pretraining [1]_ with nidl.

- :func:`dino3d_augmentations`: 2 global + 8 local crops of a volume
  (``3dino_augmentations`` is not a valid Python identifier).
- :func:`run_3dino`: trains :class:`nidl.estimators.ssl.DINOv2` with the
  hyper-parameters of ``3dino.yaml`` on a ``LightningDataModule``.

Usage::

    transform = dino3d_augmentations(**cfg.augmentations["3dino"])
    # dataset[i] returns transform(volume), a (1, H, W, D) float tensor
    run_3dino(datamodule)  # pretraining
    run_3dino(datamodule, "3dino_highres", init_ckpt=".../step112500.ckpt")

Differences with the paper / official code (AICONSlab/3DINO):

- Volumes are assumed isotropic and quasi-raw brain MRI: the official
  dataset-side steps for anisotropic data (slice-axis swap, time-point
  selection, minimum number of slices, caching) are dropped, and the crop is
  isotropic (see :func:`dino3d_augmentations`).
- DDP + bf16 instead of FSDP + fp16; nidl warms the teacher temperature up
  per epoch (official: per iteration) and freezes the last layer by dropping
  its gradient (official: lr 0).
- Position embeddings are resized to the exact grid (official: scale factor
  with a +0.1 offset); MONAI parameters are those of its defaults.
- Epochs: see ``3dino.yaml``. Runs are not bit-wise reproducible.

References
----------
.. [1] Xu, T., et al., "A generalizable 3D framework and model for
       self-supervised learning in medical imaging." npj Digital Medicine,
       2025. https://doi.org/10.1038/s41746-025-02035-w
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import pytorch_lightning as pl
import torch
import torch.nn.functional as func
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import LightningDataModule
from pytorch_lightning.loggers import CSVLogger
from torchvision.transforms import Compose, Lambda, RandomChoice

from nidl.transforms import MultiViewsTransform, VolumeTransform
from nidl.transforms.volume.augmentation import (
    RandomFlip,
    RandomGaussianNoise,
    RandomResizedCrop,
    RandomRotation,
)

# Constants defined by the user -------------------------------------------
SEED = 42
LOG_DIR = "./logs/3dino"
LOGGER = CSVLogger(save_dir=LOG_DIR, name="3dino")
CONFIG = Path(__file__).with_name("3dino.yaml")


# Torch transforms -------------------------------------------------------
# Not in nidl: all of them run in torch, on the device of their input.


class TorchVolumeTransform(VolumeTransform):
    """Volume transform computed with torch, on the device of its input.

    Input and output are torch tensors of shape (C, H, W, D) or (H, W, D).
    Numpy arrays are rejected, so that nothing silently runs on the CPU.
    """

    def parse_data(self, data):
        data = super().parse_data(data)
        if not isinstance(data, torch.Tensor):
            raise TypeError(
                f"{self.name} needs a torch.Tensor, got {type(data)}"
            )
        return data


def zero_nans(data: torch.Tensor) -> torch.Tensor:
    """Replace the NaN voxels by 0."""
    return data.masked_fill(torch.isnan(data), 0.0)


class RobustRescalingGPU(TorchVolumeTransform):
    """Clip a volume to two percentiles and rescale it to a target range.

    Same idea as :class:`nidl.transforms.volume.preprocessing.RobustRescaling`
    (percentiles computed on the whole volume), computed with torch instead of
    numpy on the CPU. Equivalent to MONAI's ScaleIntensityRangePercentiles.

    TODO: Change back to nidl's RobustRescaling when a GPU version is added.

    Parameters
    ----------
    percentiles : (float, float), default=(0.5, 99.5)
        Lower and upper percentiles (in [0, 100]) used as clipping bounds.

    out_min_max : (float, float), default=(0, 1)
        Range of the output.
    """

    def __init__(
        self, percentiles=(0.5, 99.5), out_min_max=(0.0, 1.0), **kwargs
    ):
        super().__init__(**kwargs)
        self.percentiles = self._parse_range(
            percentiles, check_min=0, check_max=100
        )
        self.out_min_max = self._parse_range(out_min_max)

    def apply_transform(self, data: torch.Tensor) -> torch.Tensor:
        quantiles = torch.tensor(
            [p / 100 for p in self.percentiles],
            dtype=torch.float32,
            device=data.device,
        )
        low, high = torch.quantile(data.flatten().float(), quantiles)
        out_min, out_max = self.out_min_max
        if high == low:  # constant volume: nothing to rescale
            return data - low + out_min
        data = (data.clamp(low, high) - low) / (high - low)
        return data * (out_max - out_min) + out_min


class CropForegroundGPU(TorchVolumeTransform):
    """Crop a volume to the bounding box of its foreground, plus a margin.

    The foreground is the set of voxels greater than `threshold` in any
    channel. The box is clipped to the volume. Equivalent to MONAI's
    CropForeground(select_fn=lambda x: x > threshold, margin=margin,
    allow_smaller=True), computed with torch. A volume without any
    foreground is returned unchanged.

    TODO: Move to nidl.

    Parameters
    ----------
    margin : int, default=4
        Margin (in voxels) added on each side of the bounding box.

    threshold : float, default=0.0
        Voxels strictly above this value are foreground.
    """

    def __init__(self, margin: int = 4, threshold: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.margin = margin
        self.threshold = threshold

    def apply_transform(self, data: torch.Tensor) -> torch.Tensor:
        foreground = data > self.threshold
        if foreground.ndim == 4:  # any channel
            foreground = foreground.any(dim=0)
        if not foreground.any():
            return data

        crop = [slice(None)] * (data.ndim - 3)
        for axis, size in enumerate(foreground.shape):
            other_axes = tuple(a for a in range(3) if a != axis)
            positions = foreground.any(dim=other_axes).nonzero().flatten()
            start = max(int(positions[0]) - self.margin, 0)
            stop = min(int(positions[-1]) + 1 + self.margin, size)
            crop.append(slice(start, stop))
        return data[tuple(crop)]


class RandomGammaContrastGPU(TorchVolumeTransform):
    """Random gamma correction of the contrast: x -> x ** gamma.

    The volume is first normalized to [0, 1] using its own min and max, and
    scaled back afterwards, as in MONAI's RandAdjustContrast. nidl's
    RandomContrastAdjust is a linear gain and bias, not a gamma correction.

    TODO: Move to nidl.

    Parameters
    ----------
    gamma : (float, float), default=(0.6, 1.5)
        Range of the exponent, sampled uniformly. gamma < 1 brightens the dark
        voxels, gamma > 1 darkens them.

    kwargs: dict
        Keyword arguments given to Transform (e.g. `p`, the probability of
        applying the transform).
    """

    def __init__(self, gamma=(0.6, 1.5), **kwargs):
        super().__init__(**kwargs)
        self.gamma = self._parse_range(gamma, check_min=0)

    def apply_transform(self, data: torch.Tensor) -> torch.Tensor:
        gamma = random.uniform(*self.gamma)
        low = data.min()
        value_range = data.max() - low
        return (
            (data - low) / (value_range + 1e-7)
        ) ** gamma * value_range + low


def _gaussian_filter(
    data: torch.Tensor, sigma: Sequence[float]
) -> torch.Tensor:
    """Separable Gaussian filter of the 3 last dimensions, with zero padding.

    The kernel integrates the Gaussian over each voxel (erf) and is truncated
    at 4 sigma, as the official 3DINO (MONAI) smoothing.
    """
    channels = data.numel() // math.prod(data.shape[-3:])
    out = data.reshape(1, channels, *data.shape[-3:]).float()
    for axis, std in enumerate(sigma):
        tail = int(max(std * 4.0, 0.5) + 0.5)
        x = torch.arange(-tail, tail + 1, device=out.device, dtype=out.dtype)
        t = math.sqrt(0.5) / std
        kernel = 0.5 * ((t * (x + 0.5)).erf() - (t * (x - 0.5)).erf())
        shape, padding = [1, 1, 1, 1, 1], [0, 0, 0]
        shape[axis + 2], padding[axis] = -1, tail
        out = func.conv3d(
            out,
            kernel.clamp(min=0).reshape(shape).repeat(channels, 1, 1, 1, 1),
            padding=padding,
            groups=channels,
        )
    return out.reshape(data.shape)


class RandomGaussianSmoothGPU(TorchVolumeTransform):
    """Random Gaussian smoothing, one standard deviation per axis.

    Same as nidl's RandomGaussianBlur with ``sigma=(a, b) * 3``, but computed
    with torch (no scipy round trip through the CPU) and with the kernel and
    zero padding of the official 3DINO smoothing.

    Parameters
    ----------
    sigma : (float, float), default=(0.25, 1.5)
        Range of the standard deviation (in voxels) of each axis, sampled
        uniformly.

    kwargs: dict
        Keyword arguments given to Transform (e.g. `p`).
    """

    def __init__(self, sigma=(0.25, 1.5), **kwargs):
        super().__init__(**kwargs)
        self.sigma = self._parse_range(sigma, check_min=0)

    def apply_transform(self, data: torch.Tensor) -> torch.Tensor:
        sigma = [random.uniform(*self.sigma) for _ in range(3)]
        return _gaussian_filter(data, sigma)


class RandomGaussianSharpenGPU(TorchVolumeTransform):
    """Random unsharp masking: ``b + alpha * (b - blur(b))``, ``b`` being the
    blurred volume.

    Not in nidl. As in the official 3DINO sharpening, the first standard
    deviation is sampled in `sigma` and the second in
    ``(sigma2_min, first)``, per axis.

    Parameters
    ----------
    sigma : (float, float), default=(0.5, 1.0)
        Range of the first standard deviation of each axis.

    alpha : (float, float), default=(10.0, 30.0)
        Range of the sharpening strength.

    sigma2_min : float, default=0.5
        Lower bound of the second standard deviation of each axis.

    kwargs: dict
        Keyword arguments given to Transform (e.g. `p`).
    """

    def __init__(
        self, sigma=(0.5, 1.0), alpha=(10.0, 30.0), sigma2_min=0.5, **kwargs
    ):
        super().__init__(**kwargs)
        self.sigma = self._parse_range(sigma, check_min=0)
        self.alpha = self._parse_range(alpha, check_min=0)
        self.sigma2_min = sigma2_min

    def apply_transform(self, data: torch.Tensor) -> torch.Tensor:
        sigma1 = [random.uniform(*self.sigma) for _ in range(3)]
        sigma2 = [random.uniform(self.sigma2_min, s) for s in sigma1]
        alpha = random.uniform(*self.alpha)
        blurred = _gaussian_filter(data, sigma1)
        return blurred + alpha * (blurred - _gaussian_filter(blurred, sigma2))


class RandomHistogramShiftGPU(TorchVolumeTransform):
    """Random monotone remapping of the intensities (histogram shift).

    Not in nidl. The intensity range of the volume is mapped by a piecewise
    linear function through `num_control_points` equally spaced points, each
    one moved randomly between its two neighbours.

    Parameters
    ----------
    num_control_points : int, default=10
        Number of control points (at least 3).

    kwargs: dict
        Keyword arguments given to Transform (e.g. `p`).
    """

    def __init__(self, num_control_points: int = 10, **kwargs):
        super().__init__(**kwargs)
        if num_control_points < 3:
            raise ValueError(
                f"`num_control_points` must be >= 3, got {num_control_points}"
            )
        self.num_control_points = num_control_points

    def apply_transform(self, data: torch.Tensor) -> torch.Tensor:
        low, high = data.min(), data.max()
        if low == high:
            return data
        n = self.num_control_points
        points = [i / (n - 1) for i in range(n)]
        shifted = list(points)
        for i in range(1, n - 1):
            shifted[i] = random.uniform(shifted[i - 1], shifted[i + 1])
        xp, fp = (
            torch.tensor(p, dtype=data.dtype, device=data.device)
            * (high - low)
            + low
            for p in (points, shifted)
        )
        slope = (fp[1:] - fp[:-1]) / (xp[1:] - xp[:-1])
        x = data.reshape(-1)
        index = (torch.searchsorted(xp, x) - 1).clamp(0, n - 2)
        out = fp[index] + slope[index] * (x - xp[index])
        return out.reshape(data.shape)


class RandomGibbsNoiseGPU(TorchVolumeTransform):
    """Random Gibbs ringing: low-pass filter of the k-space.

    Not in nidl. Frequencies farther than ``(1 - alpha) * max(shape) *
    sqrt(2) / 2`` voxels from the center of the k-space are removed;
    ``alpha=0`` keeps everything.

    Parameters
    ----------
    alpha : (float, float), default=(0.0, 1.0)
        Range of the strength of the low-pass filter, sampled uniformly.

    kwargs: dict
        Keyword arguments given to Transform (e.g. `p`).
    """

    def __init__(self, alpha=(0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.alpha = self._parse_range(alpha, check_min=0, check_max=1)

    def apply_transform(self, data: torch.Tensor) -> torch.Tensor:
        alpha = random.uniform(*self.alpha)
        shape = data.shape[-3:]
        radius = (1 - alpha) * max(shape) * math.sqrt(2) / 2
        offsets = [
            torch.arange(s, device=data.device, dtype=torch.float64)
            - (s - 1) / 2
            for s in shape
        ]
        grid = torch.meshgrid(*offsets, indexing="ij")
        keep = sum(g**2 for g in grid).sqrt() <= radius
        dims = (-3, -2, -1)
        kspace = torch.fft.fftshift(
            torch.fft.fftn(data.float(), dim=dims), dim=dims
        )
        kspace = torch.fft.ifftshift(kspace * keep, dim=dims)
        return torch.fft.ifftn(kspace, dim=dims).real


# Augmentations ----------------------------------------------------------
def dino3d_augmentations(
    n_local_crops: int = 8,
    global_crop_size: int = 96,
    local_crop_size: int = 48,
    global_scale: tuple[float, float] = (0.24, 1.0),
    local_scale: tuple[float, float] = (0.032, 0.24),
    ratio: tuple[float, float] = (0.9, 1 / 0.9),
    percentiles: tuple[float, float] = (0.05, 99.95),
    flip_prob: float = 0.3,
    rotate_prob: float = 0.3,
    intensity_prob: float = 0.8,
    gamma: tuple[float, float] = (0.5, 2.0),
    noise_std: float = 0.002,
    num_control_points: int = 10,
    blur_probs: tuple[float, float, float] = (1.0, 0.1, 0.5),
    smooth_sigma: tuple[float, float] = (0.25, 1.5),
    sharpen_sigma: tuple[float, float] = (0.5, 1.0),
    sharpen_alpha: tuple[float, float] = (10.0, 30.0),
    gibbs_prob: float = 0.2,
    gibbs_alpha: tuple[float, float] = (0.0, 1.0),
) -> Compose:
    """3DINO augmentations: 2 global and `n_local_crops` local crops.

    The volume is normalized (NaN set to 0, percentiles mapped to -1 and 1
    with clipping, foreground cropped), then each view is: random resized
    crop, flips, 90-degree rotations, one of {gamma, noise, histogram shift},
    one of {smooth, sharpen} (local crops: smooth only) and, for global crop
    2, Gibbs noise. Defaults are the values of ``3dino.yaml``.

    Parameters
    ----------
    global_scale, local_scale : (float, float)
        Range of the volume fraction of the crops. The official crop is
        anisotropic (in-plane area and cross-slice length sampled separately,
        for anisotropic data); our quasi-raw data are isotropic, so we use
        nidl's isotropic RandomResizedCrop with the product of both scales.

    blur_probs : (float, float, float)
        Probability of the smoothing / sharpening of global crop 1, global
        crop 2 and local crops.

    Returns
    -------
    transform: Compose
        ``(1, H, W, D)`` float tensor -> list of ``2 + n_local_crops`` views.
    """

    def view(size, scale, blur_prob, gibbs=False, sharpen=True):
        blur = [RandomGaussianSmoothGPU(smooth_sigma, p=blur_prob)]
        if sharpen:
            blur.append(
                RandomGaussianSharpenGPU(
                    sharpen_sigma, sharpen_alpha, p=blur_prob
                )
            )
        steps = [
            RandomResizedCrop(size, tuple(scale), tuple(ratio)),
            RandomFlip((0, 1, 2), flip_probability=flip_prob),
            RandomRotation(
                ((0, 1), (1, 2), (0, 2)), rotation_probability=rotate_prob
            ),
            RandomChoice(
                [
                    RandomGammaContrastGPU(tuple(gamma), p=intensity_prob),
                    RandomGaussianNoise(
                        std=(0.0, noise_std), p=intensity_prob
                    ),
                    RandomHistogramShiftGPU(
                        num_control_points, p=intensity_prob
                    ),
                ]
            ),
            RandomChoice(blur),
        ]
        if gibbs:
            steps.append(RandomGibbsNoiseGPU(gibbs_alpha, p=gibbs_prob))
        return Compose(steps)

    views = [
        view(global_crop_size, global_scale, blur_probs[0]),
        view(global_crop_size, global_scale, blur_probs[1], gibbs=True),
        *[
            view(local_crop_size, local_scale, blur_probs[2], sharpen=False)
            for _ in range(n_local_crops)
        ],
    ]
    return Compose(
        [
            Lambda(zero_nans),
            RobustRescalingGPU(tuple(percentiles), out_min_max=(-1.0, 1.0)),
            CropForegroundGPU(margin=0, threshold=-1.0),
            MultiViewsTransform(views),
        ]
    )


# Training ---------------------------------------------------------------
def _match_official_init(model: pl.LightningModule) -> None:
    """Official 3DINO / DINOv2 init, unlike nidl's: the teacher has no
    stochastic depth and ``cls_token`` is N(0, 1e-6) (nidl: trunc. normal)."""
    for module in model.teacher.modules():
        if hasattr(module, "drop_prob"):  # timm DropPath
            module.drop_prob = 0.0
    with torch.no_grad():
        model.student.cls_token.normal_(std=1e-6)
        model.teacher.cls_token.copy_(model.student.cls_token)


def _resize_pos_embed(
    pos_embed: torch.Tensor, num_prefix_tokens: int, grid: Sequence[int]
) -> torch.Tensor:
    """Trilinear resize of the patch position embeddings of a cubic grid, as
    :class:`nidl.backbones.volume.VisionTransformer3D` does at forward."""
    prefix, pos = (
        pos_embed[:, :num_prefix_tokens],
        pos_embed[:, num_prefix_tokens:],
    )
    size = round(pos.shape[1] ** (1 / 3))
    pos = pos.reshape(1, size, size, size, -1).permute(0, 4, 1, 2, 3)
    pos = func.interpolate(
        pos, size=tuple(grid), mode="trilinear", align_corners=False
    )
    return torch.cat([prefix, pos.flatten(2).transpose(1, 2)], dim=1)


def _init_from_pretraining(model: pl.LightningModule, ckpt: str) -> None:
    """Official high-resolution init: the teacher (backbone and both heads) of
    a pretraining checkpoint initializes the student and the teacher; the
    position embeddings are resized to the new crop size. Optimizer and
    schedules start from scratch."""
    # Lightning checkpoints pickle the hyper-parameters (logger...):
    # `weights_only=True` is impossible, load your own checkpoints only.
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = state["state_dict"]
    for source in ("teacher", "teacher_head", "teacher_ibot_head"):
        weights = {
            key.removeprefix(f"{source}."): value
            for key, value in state.items()
            if key.startswith(f"{source}.")
        }
        for name in (source, source.replace("teacher", "student")):
            module, loaded = getattr(model, name), dict(weights)
            if "pos_embed" in loaded:
                loaded["pos_embed"] = _resize_pos_embed(
                    loaded["pos_embed"],
                    module.num_prefix_tokens,
                    module.grid_size,
                )
            module.load_state_dict(loaded)


def run_3dino(
    datamodule: LightningDataModule,
    stage: str = "3dino",
    cfg: Optional[DictConfig] = None,
    init_ckpt: Optional[str] = None,
    ckpt_path: Optional[str] = None,
):
    """Train 3DINO on `datamodule`.

    Parameters
    ----------
    datamodule: LightningDataModule
        Its train dataloader yields the views of
        :func:`dino3d_augmentations`, with ``data[stage].batch_size_per_gpu``
        volumes per GPU.

    stage: {"3dino", "3dino_highres"}, default="3dino"
        Pretraining (125000 iterations) or high-resolution adaptation (12500
        iterations).

    cfg: DictConfig or None, default=None
        Content of ``3dino.yaml`` (default: the file next to this script).

    init_ckpt: str or None, default=None
        Pretraining checkpoint (iteration 112500) initializing the
        high-resolution stage.

    ckpt_path: str or None, default=None
        Checkpoint to resume the training from.

    Returns
    -------
    dino3d: nidl.estimators.ssl.DINOv2
        The fitted estimator; the 3DINO-ViT is ``dino3d.encoder``.
    """
    cfg = OmegaConf.load(CONFIG) if cfg is None else cfg
    pl.seed_everything(SEED)  # nidl seeds in `fit`, after the init
    # 3dino = instantiate(model.3dino, ...), "3dino" being no Python name
    dino3d = instantiate(
        cfg.model[stage],
        random_state=SEED,
        logger=LOGGER,
        default_root_dir=LOG_DIR,
    )
    _match_official_init(dino3d)
    if init_ckpt is not None:
        _init_from_pretraining(dino3d, init_ckpt)
    return dino3d.fit(datamodule=datamodule, ckpt_path=ckpt_path)
