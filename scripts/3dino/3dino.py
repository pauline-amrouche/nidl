##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
"""3DINO pretraining [1]_ with nidl.

Contents
--------
- :func:`dino3d_augmentations`: the 3DINO multi-crop augmentation pipeline
  (2 global + 8 local crops of a volume). The name asked for is
  ``3dino_augmentations``, which is not a valid Python identifier.
- :func:`run_3dino`: trains :class:`nidl.estimators.ssl.DINOv2` with the
  hyper-parameters of ``3dino.yaml`` on a ``LightningDataModule``.

Usage::

    from omegaconf import OmegaConf

    cfg = OmegaConf.load("3dino.yaml")
    transform = dino3d_augmentations(**cfg.augmentations["3dino"])
    # `dataset[i]` must return `transform(volume)`: a list of 10 tensors,
    # 2 global (1, 96, 96, 96) then 8 local (1, 48, 48, 48) crops.
    # Your DataModule must use the batch size per GPU of `cfg.data["3dino"]`
    # and a map-style dataset.
    run_3dino(my_datamodule)                    # pretraining
    run_3dino(my_datamodule, stage="3dino_highres",  # high-res adaptation
              init_ckpt="logs/3dino/.../epoch090-step112500.ckpt")

Volumes are ``(C, H, W, D)`` (or ``(H, W, D)``): ``H, W`` are the in-slice
dimensions and ``D`` the cross-slice one (DICOM slices).

Reproducibility notes
---------------------
Everything in Table "Additional 3DINO-ViT pretraining parameters" (Supp.
Table 26), in Supp. Table 27 and in the Methods is set in ``3dino.yaml``.
What is NOT exactly the paper is listed here; ``3dino.yaml`` marks each value
as [paper], [DINOv2] (assumed), [derived] or [engineering].

A. Not given in the paper: DINOv2 defaults are assumed (3DINO is built on
   DINOv2).
   - 8 local crops; 65536 prototypes; head hidden/bottleneck dims
     2048/256; student temperature 0.1; iBOT and KoLeo weights 1.0 and 0.1;
     fraction of masked global crops 0.5; LayerScale 1e-5; LayerNorm eps
     1e-6; uniform stochastic depth; layer-wise lr decay on the patch
     embedding x0.2; AdamW lr warmup starting at 0; weight-norm gain of the
     last head layer trainable.
   - The KoLeo term is absent from the pseudo-code of Supp. Fig. 14, which
     is also simplified (it pairs each teacher view with the same student
     view). We keep the DINOv2 loss: teacher global crop vs. all *other*
     student crops, plus KoLeo.
   - ``base learning rate`` is taken as the DINOv2 ``base_lr``, scaled by
     ``sqrt(global_batch / 1024)``: 0.0014142 (pretraining), 0.0005
     (high-res). If the paper means the final lr, set 0.002 / 0.001.
   - Intensity augmentations: the paper lists contrast adjustment, additive
     noise, Gibbs noise and histogram shift, but neither their probabilities
     nor magnitudes (not in the text this file was written from).
     We use MONAI default magnitudes and DINOv2-like probabilities
     (contrast 0.8 as the colour jitter; 0.2 for the others; blur 1.0 / 0.1 /
     0.5 for global crop 1 / global crop 2 / local crops). Blur is kept
     since it is not colour related (an assumption), solarization and
     grayscale are dropped (the paper says colour augmentations cannot be
     used). Flip probability 0.5 on each of the 3 axes (assumption).
   - Crop interpolation (trilinear, no anti-aliasing), the aspect-ratio range
     of the in-slice crop (3/4, 4/3, torchvision default), the percentile
     normalization without clipping and the use of the whole volume (not a
     brain/body mask) are not specified.
   - Precision (bf16 mixed here, DINOv2 uses fp16 with FSDP) and the
     checkpointing frequency are not specified.

B. nidl differs from DINOv2 / 3DINO; not changeable from this script,
   except what is patched in :func:`run_3dino`.
   - nidl schedules in epochs, the paper in iterations. A DINOv2 epoch is
     1250 iterations (125 for the high-res stage), so all values of the
     paper are exact multiples (``3dino.yaml``) and :func:`run_3dino` makes
     the training loader yield that many batches per epoch (an infinite
     shuffled stream, as the DINOv2 ``InfiniteSampler``). But the teacher
     temperature warmup is a per-epoch staircase in nidl (30 steps from 0.04
     to 0.07) and a per-iteration ramp in DINOv2, and the minimum lr is
     1e-6 for every layer-wise lr group (DINOv2: 1e-6 x the group multiplier).
   - nidl freezes the last layer by dropping its gradient during the first
     epoch (as DINO); DINOv2 sets its lr to 0 (AdamW moments differ slightly).
   - PATCHED: nidl builds the teacher as a copy of the student, so the
     teacher would use stochastic depth (0.3); DINOv2 / 3DINO teacher has none.
     :func:`run_3dino` sets the teacher drop-path rates to 0.
   - ``cls_token`` is initialized with trunc-normal(0.02) (DINOv2: 1e-6);
     position embeddings are interpolated trilinearly
     (``align_corners=False``).
   - DDP instead of FSDP; a restart from a checkpoint restarts the sample
     stream from its beginning.

C. Out of reach of this file.
   - The 98,815 volumes (and the 53,758 for the high-res stage) include a
     private dataset (Sunnybrook acute stroke) and random subsets
     (FastMRI knee, RSNA-ICH, NLST, 4D-Lung) whose seeds are not given.
     Build your own ``LightningDataModule`` with >24 (>48 for high-res)
     slices per volume.
   - Runs are not bit-wise reproducible (multi-GPU, bf16, MONAI/worker
     randomness).

References
----------
.. [1] Xu, T., et al., "A generalizable 3D framework and model for
       self-supervised learning in medical imaging." npj Digital Medicine,
       2025. https://doi.org/10.1038/s41746-025-02035-w
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Optional

import monai.transforms as mt
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn.functional as func
from hydra.utils import instantiate
from monai.data import MetaTensor
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import LightningDataModule
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Sampler

# Constants defined by the user -------------------------------------------
SEED = 42
LOG_DIR = "./logs/3dino"
LOGGER = CSVLogger(save_dir=LOG_DIR, name="3dino")
CONFIG = Path(__file__).with_name("3dino.yaml")


# Augmentations -------------------------------------------------------------
class RandomResizedCrop3D:
    """3DINO ``RandomResizedCrop`` for volumes.

    The two in-slice dimensions are cropped as in the standard 2D
    ``RandomResizedCrop`` (random area fraction and aspect ratio); the
    cross-slice crop size is sampled independently, so the crop can be
    stretched or squashed along the slices. The crop is then resized to
    ``(size, size, size)`` (trilinear).

    Parameters
    ----------
    size: int
        Output size (isotropic).
    scale_inplane: tuple of float
        Range of the fraction of the in-slice area (H x W) of the crop.
    scale_crossslice: tuple of float
        Range of the fraction of the number of slices (D) of the crop.
    ratio_inplane: tuple of float, default=(3/4, 4/3)
        Range of the in-slice aspect ratio (W / H) of the crop.
    """

    def __init__(
        self,
        size: int,
        scale_inplane: Sequence[float],
        scale_crossslice: Sequence[float],
        ratio_inplane: Sequence[float] = (3 / 4, 4 / 3),
    ):
        self.size = int(size)
        self.scale_inplane = tuple(scale_inplane)
        self.scale_crossslice = tuple(scale_crossslice)
        self.ratio_inplane = tuple(ratio_inplane)

    @staticmethod
    def _uniform(low: float, high: float) -> float:
        return low + (high - low) * torch.rand(()).item()

    @staticmethod
    def _randint(low: int, high: int) -> int:
        """Uniform integer in [low, high)."""
        return int(torch.randint(low, high, ()).item())

    def get_box(
        self, h: int, w: int, d: int
    ) -> tuple[int, int, int, int, int, int]:
        """Sample the crop ``(i, j, k, crop_h, crop_w, crop_d)``."""
        # In-slice: torchvision RandomResizedCrop.get_params
        log_ratio = tuple(math.log(r) for r in self.ratio_inplane)
        for _ in range(10):
            area = h * w * self._uniform(*self.scale_inplane)
            ratio = math.exp(self._uniform(*log_ratio))
            crop_w = round(math.sqrt(area * ratio))
            crop_h = round(math.sqrt(area / ratio))
            if 0 < crop_h <= h and 0 < crop_w <= w:
                i = self._randint(0, h - crop_h + 1)
                j = self._randint(0, w - crop_w + 1)
                break
        else:  # fallback: central crop, ratio within the range
            in_ratio = w / h
            if in_ratio < min(self.ratio_inplane):
                crop_w = w
                crop_h = round(crop_w / min(self.ratio_inplane))
            elif in_ratio > max(self.ratio_inplane):
                crop_h = h
                crop_w = round(crop_h * max(self.ratio_inplane))
            else:
                crop_h, crop_w = h, w
            i, j = (h - crop_h) // 2, (w - crop_w) // 2
        # Cross-slice: independent fraction of the slices
        crop_d = min(
            d, max(1, round(d * self._uniform(*self.scale_crossslice)))
        )
        k = self._randint(0, d - crop_d + 1)
        return i, j, k, crop_h, crop_w, crop_d

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Crop and resize a ``(C, H, W, D)`` volume."""
        i, j, k, h, w, d = self.get_box(*x.shape[1:])
        crop = x[:, i : i + h, j : j + w, k : k + d]
        return func.interpolate(
            crop[None],
            size=(self.size,) * 3,
            mode="trilinear",
            align_corners=False,
        )[0]


class Dino3DView:
    """One 3DINO view of a (normalized) volume: crop, flips, intensity
    augmentations, blur. See :func:`dino3d_augmentations`."""

    def __init__(
        self,
        crop: RandomResizedCrop3D,
        flip_prob: float,
        contrast_prob: float,
        contrast_gamma: Sequence[float],
        histogram_shift_prob: float,
        histogram_shift_control_points: int,
        gibbs_prob: float,
        gibbs_alpha: Sequence[float],
        noise_prob: float,
        noise_std: float,
        blur_prob: float,
        blur_sigma: Sequence[float],
    ):
        self.crop = crop
        sigma = tuple(blur_sigma)
        self.augment = mt.Compose(
            [
                *[
                    mt.RandFlip(prob=flip_prob, spatial_axis=axis)
                    for axis in range(3)
                ],
                # intensity: the counterpart of DINOv2 colour jitter
                mt.RandAdjustContrast(
                    prob=contrast_prob, gamma=tuple(contrast_gamma)
                ),
                mt.RandHistogramShift(
                    num_control_points=histogram_shift_control_points,
                    prob=histogram_shift_prob,
                ),
                mt.RandGibbsNoise(prob=gibbs_prob, alpha=tuple(gibbs_alpha)),
                mt.RandGaussianNoise(prob=noise_prob, std=noise_std),
                mt.RandGaussianSmooth(
                    sigma_x=sigma, sigma_y=sigma, sigma_z=sigma, prob=blur_prob
                ),
            ]
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        view = self.crop(x)
        # MONAI transforms own their RNG: reseed from the (per worker, per
        # epoch) torch RNG, else all workers would draw the same augmentations
        self.augment.set_random_state(int(torch.randint(2**31 - 1, ())))
        view = self.augment(view)
        if isinstance(view, MetaTensor):
            view = view.as_tensor()
        return view


class Dino3DAugmentation:
    """Normalization + the global and local views of a volume.

    Returns the list ``[global_1, global_2, local_1, ..., local_n]``, the
    input format of :class:`nidl.estimators.ssl.DINOv2`.
    """

    def __init__(
        self,
        views: Sequence[Dino3DView],
        percentiles: Sequence[float],
        min_slices: Optional[int],
    ):
        self.views = list(views)
        self.min_slices = min_slices
        self.normalize = mt.ScaleIntensityRangePercentiles(
            lower=percentiles[0],
            upper=percentiles[1],
            b_min=-1.0,
            b_max=1.0,
            clip=False,
        )

    def __call__(self, volume: Any) -> list[torch.Tensor]:
        x = torch.as_tensor(volume, dtype=torch.float32)
        if x.ndim == 3:
            x = x[None]
        if x.ndim != 4:
            raise ValueError(f"Expected a (C, H, W, D) volume, got {x.shape}.")
        if self.min_slices and x.shape[-1] < self.min_slices:
            raise ValueError(
                f"Volume with {x.shape[-1]} slices (< {self.min_slices}): "
                "filter the dataset, 3DINO needs at least that many."
            )
        x = self.normalize(x)  # once per volume, before the 10 crops
        if isinstance(x, MetaTensor):
            x = x.as_tensor()
        return [view(x) for view in self.views]


def dino3d_augmentations(
    n_local_crops: int = 8,
    global_crop_size: int = 96,
    local_crop_size: int = 48,
    global_scale_inplane: Sequence[float] = (0.48, 1.0),
    global_scale_crossslice: Sequence[float] = (0.5, 1.0),
    local_scale_inplane: Sequence[float] = (0.16, 0.48),
    local_scale_crossslice: Sequence[float] = (0.2, 0.5),
    ratio_inplane: Sequence[float] = (3 / 4, 4 / 3),
    min_slices: Optional[int] = 24,
    percentiles: Sequence[float] = (0.05, 99.95),
    flip_prob: float = 0.5,
    contrast_prob: float = 0.8,
    contrast_gamma: Sequence[float] = (0.5, 4.5),
    histogram_shift_prob: float = 0.2,
    histogram_shift_control_points: int = 10,
    gibbs_prob: float = 0.2,
    gibbs_alpha: Sequence[float] = (0.0, 1.0),
    noise_prob: float = 0.2,
    noise_std: float = 0.1,
    blur_probs: Sequence[float] = (1.0, 0.1, 0.5),
    blur_sigma: Sequence[float] = (0.25, 1.5),
) -> Dino3DAugmentation:
    """3DINO augmentations: 2 global and ``n_local_crops`` local crops.

    Pipeline, per volume: (1) linear mapping of the 0.05th / 99.95th
    percentiles of the intensities to -1 / 1; (2) per crop, anisotropic
    random resized crop (:class:`RandomResizedCrop3D`), random flips, random
    contrast adjustment, histogram shift, Gibbs noise, additive Gaussian noise
    and Gaussian blur (MONAI). As in DINOv2, the blur probability differs
    between global crop 1, global crop 2 and the local crops.

    The defaults are the values of ``3dino.yaml`` (pretraining stage). The
    types of intensity augmentations are those of the paper but not their
    probabilities / magnitudes (see the notes at the top of this file).

    Parameters
    ----------
    min_slices: int or None
        Volumes with less slices (last dimension) raise a ValueError.
    blur_probs: tuple of 3 floats
        Blur probability of global crop 1, global crop 2 and local crops.

    Returns
    -------
    transform: callable
        ``(C, H, W, D)`` or ``(H, W, D)`` volume -> list of
        ``2 + n_local_crops`` tensors ``(C, S, S, S)``.
    """
    intensity = {
        "flip_prob": flip_prob,
        "contrast_prob": contrast_prob,
        "contrast_gamma": contrast_gamma,
        "histogram_shift_prob": histogram_shift_prob,
        "histogram_shift_control_points": histogram_shift_control_points,
        "gibbs_prob": gibbs_prob,
        "gibbs_alpha": gibbs_alpha,
        "noise_prob": noise_prob,
        "noise_std": noise_std,
        "blur_sigma": blur_sigma,
    }
    global_crop = RandomResizedCrop3D(
        global_crop_size,
        global_scale_inplane,
        global_scale_crossslice,
        ratio_inplane,
    )
    local_crop = RandomResizedCrop3D(
        local_crop_size,
        local_scale_inplane,
        local_scale_crossslice,
        ratio_inplane,
    )
    views = [
        Dino3DView(global_crop, blur_prob=blur_probs[0], **intensity),
        Dino3DView(global_crop, blur_prob=blur_probs[1], **intensity),
        *[
            Dino3DView(local_crop, blur_prob=blur_probs[2], **intensity)
            for _ in range(n_local_crops)
        ],
    ]
    return Dino3DAugmentation(views, percentiles, min_slices)


# Epochs of fixed length ----------------------------------------------------
class EpochSampler(Sampler):
    """DINOv2 ``InfiniteSampler`` cut into epochs of ``num_samples``.

    A stream of shuffled passes over the dataset, shared by all processes
    (same seed) and sharded by rank. Each ``iter`` continues the stream.
    This way an epoch is ``iterations_per_epoch`` iterations whatever the
    dataset size, as the epochs of the DINOv2 recipe.
    """

    def __init__(
        self,
        dataset_size: int,
        num_samples: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
    ):
        super().__init__()
        self.num_samples = num_samples
        self._shard = itertools.islice(
            self._stream(dataset_size, seed), rank, None, world_size
        )

    @staticmethod
    def _stream(size: int, seed: int) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(seed)
        while True:
            yield from torch.randperm(size, generator=generator).tolist()

    def __iter__(self) -> Iterator[int]:
        return itertools.islice(self._shard, self.num_samples)

    def __len__(self) -> int:
        return self.num_samples


def fixed_length_epochs(
    loader: DataLoader,
    iterations_per_epoch: int,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 0,
) -> DataLoader:
    """Same loader (dataset, batch size, workers...) with epochs of
    ``iterations_per_epoch`` batches from an :class:`EpochSampler`."""
    if loader.batch_size is None or isinstance(
        loader.dataset, torch.utils.data.IterableDataset
    ):
        raise TypeError(
            "3DINO needs a map-style dataset with a `batch_size` in the "
            "train DataLoader."
        )
    batch_size = loader.batch_size
    return DataLoader(
        loader.dataset,
        batch_size=batch_size,
        sampler=EpochSampler(
            len(loader.dataset),
            iterations_per_epoch * batch_size,
            rank,
            world_size,
            seed,
        ),
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=loader.pin_memory,
        drop_last=True,
        timeout=loader.timeout,
        worker_init_fn=loader.worker_init_fn,
        multiprocessing_context=loader.multiprocessing_context,
        generator=loader.generator,
        prefetch_factor=loader.prefetch_factor,
        persistent_workers=loader.persistent_workers,
        pin_memory_device=loader.pin_memory_device,
    )


def _use_fixed_length_epochs(
    datamodule: LightningDataModule, data_cfg: DictConfig, seed: int
) -> None:
    """Patch ``datamodule.train_dataloader`` with
    :func:`fixed_length_epochs`."""
    train_dataloader = datamodule.train_dataloader

    def patched() -> DataLoader:
        loader = train_dataloader()
        if loader.batch_size != data_cfg.batch_size_per_gpu:
            warnings.warn(
                f"Batch size per GPU is {loader.batch_size}, 3DINO uses "
                f"{data_cfg.batch_size_per_gpu}.",
                stacklevel=2,
            )
        distributed = dist.is_available() and dist.is_initialized()
        return fixed_length_epochs(
            loader,
            data_cfg.iterations_per_epoch,
            rank=dist.get_rank() if distributed else 0,
            world_size=dist.get_world_size() if distributed else 1,
            seed=seed,
        )

    datamodule.train_dataloader = patched


def _disable_teacher_stochastic_depth(model: pl.LightningModule) -> None:
    """DINOv2: only the student uses stochastic depth (nidl's teacher is a
    copy of the student)."""
    for module in model.teacher.modules():
        if hasattr(module, "drop_prob"):  # timm DropPath
            module.drop_prob = 0.0


# Training ------------------------------------------------------------------
def run_3dino(
    datamodule: LightningDataModule,
    stage: str = "3dino",
    cfg: Optional[DictConfig] = None,
    init_ckpt: Optional[str] = None,
    ckpt_path: Optional[str] = None,
):
    """Train 3DINO on ``datamodule``.

    Parameters
    ----------
    datamodule: LightningDataModule
        Its ``train_dataloader`` must return a map-style dataset of 3DINO
        crops (see :func:`dino3d_augmentations`) batched by
        ``batch_size_per_gpu``. The loader is replaced by one with epochs
        of fixed length (``iterations_per_epoch``). There is no validation.
    stage: {"3dino", "3dino_highres"}, default="3dino"
        Pretraining (125000 iterations) or high-resolution adaptation (12500
        iterations; use ``dino3d_augmentations(**cfg.augmentations[stage])``
        and 64 volumes per GPU).
    cfg: DictConfig or None
        Content of ``3dino.yaml`` (default: the file next to this script).
    init_ckpt: str or None
        Checkpoint whose weights initialize the model: the epoch-90 checkpoint
        (iteration 112500) of the pretraining for ``"3dino_highres"``.
    ckpt_path: str or None
        Checkpoint to resume the training from.

    Returns
    -------
    dino3d: nidl.estimators.ssl.DINOv2
        The fitted estimator; the 3DINO-ViT is ``dino3d.encoder`` (teacher).
    """
    cfg = OmegaConf.load(CONFIG) if cfg is None else cfg
    pl.seed_everything(SEED)  # before the weights initialization
    # 3dino = instantiate(model.3dino, ...), "3dino" being no Python name
    dino3d = instantiate(
        cfg.model[stage],
        random_state=SEED,
        logger=LOGGER,
        default_root_dir=LOG_DIR,
    )
    if init_ckpt is not None:
        # Lightning checkpoints pickle the hyper-parameters (logger...):
        # `weights_only=True` is impossible, load your own checkpoints only.
        state = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        dino3d.load_state_dict(state["state_dict"])
    _disable_teacher_stochastic_depth(dino3d)
    _use_fixed_length_epochs(datamodule, cfg.data[stage], SEED)
    return dino3d.fit(datamodule=datamodule, ckpt_path=ckpt_path)
