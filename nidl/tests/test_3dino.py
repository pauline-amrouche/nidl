##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import importlib.util
import inspect
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    import hydra  # noqa: F401
    import omegaconf

    SCRIPT = Path(__file__).parents[2] / "scripts" / "3dino" / "3dino.py"
    _spec = importlib.util.spec_from_file_location("script_3dino", SCRIPT)
    dino3d = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(dino3d)
    CFG = omegaconf.OmegaConf.load(dino3d.CONFIG)
except ImportError:  # pragma: no cover
    dino3d = None


def _is_close(value, expected):
    return abs(value - expected) <= 1e-12 * abs(expected)


class _Volumes(Dataset):
    def __init__(self, transform):
        self.transform = transform

    def __len__(self):
        return 10

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        return self.transform(torch.randn(1, 40, 40, 30, generator=generator))


@unittest.skipIf(dino3d is None, "needs hydra-core and omegaconf")
class Test3DINO(unittest.TestCase):
    def test_paper_values(self):
        for stage, lr, epoch_len, batch in (
            ("3dino", 0.002 * (512 / 1024) ** 0.5, 1250, 128),
            ("3dino_highres", 0.001 * (256 / 1024) ** 0.5, 125, 64),
        ):
            model = CFG.model[stage]
            self.assertTrue(_is_close(model.learning_rate, lr))
            self.assertEqual(CFG.data[stage].batch_size_per_gpu, batch)
            # iterations of Supp. Tables 26 and 27
            self.assertEqual(model.max_epochs * epoch_len, 100 * epoch_len)
            self.assertEqual(
                model.lr_scheduler_kwargs.warmup_epochs * epoch_len,
                10 * epoch_len,
            )
            self.assertEqual(model.freeze_last_layer * epoch_len, epoch_len)
            self.assertEqual(
                model.warmup_teacher_temp_epochs * epoch_len, 30 * epoch_len
            )
        pre, high = CFG.model["3dino"], CFG.model["3dino_highres"]
        self.assertEqual(pre.max_epochs * 1250, 125000)
        encoder = pre.encoder
        self.assertEqual(
            (encoder.depth, encoder.embed_dim, encoder.num_heads),
            (24, 1024, 16),
        )
        self.assertEqual(
            (encoder.patch_size, encoder.drop_path_rate), (16, 0.3)
        )
        self.assertEqual(pre.centering, "sinkhorn_knopp")
        self.assertEqual(list(pre.mask_ratio), [0.2, 0.75])
        self.assertEqual((pre.base_lambda, pre.final_lambda), (0.992, 1.0))
        self.assertEqual(
            (pre.warmup_teacher_temp, pre.teacher_temperature), (0.04, 0.07)
        )
        self.assertEqual(
            (pre.weight_decay, pre.final_weight_decay), (0.04, 0.4)
        )
        self.assertEqual(pre.clip_grad, 3.0)
        self.assertEqual(pre.layerwise_lr_decay, 0.9)
        self.assertEqual(pre.lr_scheduler_kwargs.min_lr, 1e-6)
        # the high-res ViT only differs by the size of its position embeddings
        self.assertEqual((encoder.img_size, high.encoder.img_size), (96, 112))
        high_encoder = dict(high.encoder, img_size=96)
        self.assertEqual(high_encoder, dict(encoder))
        self.assertEqual(
            (
                pre.callbacks[0].every_n_train_steps,
                high.callbacks[0].every_n_train_steps,
            ),
            (12500, 3125),
        )

    def test_yaml_matches_function_defaults(self):
        params = inspect.signature(dino3d.dino3d_augmentations).parameters
        for key, value in CFG.augmentations["3dino"].items():
            default = params[key].default
            if not isinstance(value, (int, float)):
                value, default = tuple(value), tuple(default)
            self.assertEqual(value, default, key)
        sizes = {
            stage: (aug.global_crop_size, aug.local_crop_size)
            for stage, aug in CFG.augmentations.items()
        }
        self.assertEqual(
            sizes, {"3dino": (96, 48), "3dino_highres": (112, 64)}
        )

    def test_transforms(self):
        volume = torch.rand(1, 12, 10, 8) * 4 - 1
        transforms = (
            dino3d.RandomGaussianSmoothGPU(),
            dino3d.RandomGaussianSharpenGPU(),
            dino3d.RandomHistogramShiftGPU(),
            dino3d.RandomGibbsNoiseGPU((0.3, 0.9)),
        )
        for transform in transforms:
            transform.p = 0.0
            self.assertTrue(torch.equal(transform(volume), volume))
            transform.p = None
            out = transform(volume)
            self.assertEqual(
                (out.shape, out.dtype), (volume.shape, volume.dtype)
            )
            self.assertFalse(torch.allclose(out, volume))
            self.assertEqual(transform(volume[0]).shape, volume[0].shape)
            with self.assertRaises(TypeError):  # torch only
                transform(volume.numpy())

    def test_histogram_shift(self):
        transform = dino3d.RandomHistogramShiftGPU(num_control_points=5)
        volume = torch.linspace(-1.0, 3.0, 1000).reshape(1, 10, 10, 10)
        out = transform(volume)
        self.assertTrue(
            torch.all(out[0].flatten()[1:] >= out[0].flatten()[:-1])
        )
        self.assertAlmostEqual(float(out.min()), -1.0, places=5)
        self.assertAlmostEqual(float(out.max()), 3.0, places=5)
        constant = torch.full((1, 4, 4, 4), 2.0)
        self.assertTrue(torch.equal(transform(constant), constant))

    def test_gaussian_filters(self):
        constant = torch.ones(1, 16, 16, 16)
        out = dino3d.RandomGaussianSmoothGPU((1.0, 1.0))(constant)
        # kernels sum to 1 (up to the 4-sigma truncation): constants are kept
        # away from the zero padding
        self.assertTrue(
            torch.allclose(
                out[0, 6:10, 6:10, 6:10], torch.ones(4, 4, 4), atol=1e-3
            )
        )
        self.assertLess(float(out[0, 0, 0, 0]), 0.5)
        sharp = dino3d.RandomGaussianSharpenGPU((0.5, 0.5), (10.0, 10.0))
        self.assertTrue(
            torch.allclose(
                sharp(constant)[0, 6:10, 6:10, 6:10],
                torch.ones(4, 4, 4),
                atol=1e-3,
            )
        )

    def test_gibbs_noise(self):
        volume = torch.rand(1, 5, 5, 5)
        self.assertTrue(
            torch.allclose(
                dino3d.RandomGibbsNoiseGPU((0.0, 0.0))(volume),
                volume,
                atol=1e-6,
            )
        )
        # alpha=1 only keeps the zero frequency: the mean
        out = dino3d.RandomGibbsNoiseGPU((1.0, 1.0))(volume)
        self.assertTrue(
            torch.allclose(out, volume.mean().expand_as(volume), atol=1e-6)
        )

    def test_augmentations(self):
        for stage in CFG.augmentations:
            aug = dino3d.dino3d_augmentations(**CFG.augmentations[stage])
            sizes = (
                CFG.augmentations[stage].global_crop_size,
                CFG.augmentations[stage].local_crop_size,
            )
            volume = torch.rand(1, 120, 100, 90) * 1000
            volume[0, :5] = float("nan")
            random.seed(0)
            torch.manual_seed(0)
            np.random.seed(0)
            views = aug(volume)
            self.assertEqual(len(views), 10)
            for view, size in zip(views, [sizes[0]] * 2 + [sizes[1]] * 8):
                self.assertEqual(tuple(view.shape), (1, size, size, size))
                self.assertEqual(view.dtype, torch.float32)
                self.assertTrue(torch.isfinite(view).all())
            self.assertFalse(torch.equal(views[0], views[1]))

    def test_normalization(self):
        aug = dino3d.dino3d_augmentations(
            n_local_crops=0, blur_probs=(0, 0, 0)
        )
        normalize = aug.transforms[1]
        volume = torch.rand(1, 20, 20, 20) * 100
        out = normalize(volume)
        self.assertAlmostEqual(float(out.min()), -1.0, places=5)
        self.assertAlmostEqual(float(out.max()), 1.0, places=5)

    def test_run_3dino(self):
        """Tiny CPU run of both stages, the second one initialized from the
        first one."""
        import pytorch_lightning as pl
        from pytorch_lightning.loggers import CSVLogger

        class DataModule(pl.LightningDataModule):
            def __init__(self, transform):
                super().__init__()
                self.transform = transform

            def train_dataloader(self):
                return DataLoader(
                    _Volumes(self.transform),
                    batch_size=4,
                    shuffle=True,
                    drop_last=True,
                )

        tiny = {
            "proj_input_dim": 32,
            "proj_hidden_dim": 32,
            "proj_bottleneck_dim": 8,
            "proj_output_dim": 64,
            "num_local_crops": 2,
            "max_epochs": 2,
            "accelerator": "cpu",
            "devices": 1,
            "strategy": "auto",
            "precision": "32-true",
            "warmup_teacher_temp_epochs": 1,
            "lr_scheduler_kwargs": {"warmup_epochs": 1},
            "callbacks": [
                {
                    "_target_": "pytorch_lightning.callbacks.ModelCheckpoint",
                    "save_last": True,
                }
            ],
            "enable_progress_bar": False,
            "enable_model_summary": False,
        }
        encoder = {
            "embed_dim": 32,
            "depth": 2,
            "num_heads": 2,
            "mlp_ratio": 2.0,
        }
        cfg = omegaconf.OmegaConf.merge(
            CFG,
            {
                "model": {
                    "3dino": {**tiny, "encoder": {**encoder, "img_size": 32}},
                    "3dino_highres": {
                        **tiny,
                        "encoder": {**encoder, "img_size": 48},
                    },
                }
            },
        )
        fresh = dino3d.instantiate(cfg.model["3dino"], random_state=0)
        dino3d._match_official_init(fresh)
        # DINOv2 init: cls_token N(0, 1e-6), the same in the teacher
        self.assertLess(float(fresh.student.cls_token.abs().max()), 1e-4)
        self.assertTrue(
            torch.equal(fresh.teacher.cls_token, fresh.student.cls_token)
        )
        augmentations = {
            "n_local_crops": 2,
            "global_crop_size": 32,
            "local_crop_size": 16,
        }
        with tempfile.TemporaryDirectory() as root:
            dino3d.LOG_DIR = root
            dino3d.LOGGER = CSVLogger(root, name="3dino")
            datamodule = DataModule(
                dino3d.dino3d_augmentations(**augmentations)
            )
            model = dino3d.run_3dino(datamodule, cfg=cfg)
            trainer = model.trainer
            self.assertEqual(trainer.global_step, 4)
            self.assertAlmostEqual(model.momentum_updater.cur_lambda, 1.0)
            for name in ("loss", "dino", "ibot", "koleo"):
                value = trainer.callback_metrics[f"{name}/train"]
                self.assertTrue(torch.isfinite(value), name)

            # DINOv2 init: no stochastic depth in the teacher
            def drop(vit):
                return {
                    m.drop_prob
                    for m in vit.modules()
                    if hasattr(m, "drop_prob")
                }

            self.assertEqual(drop(model.teacher), {0.0})
            self.assertEqual(drop(model.student), {0.3})
            ckpt = next(Path(root).rglob("last.ckpt"))

            # high-res adaptation: teacher weights, position embeddings 2^3 -> 3^3
            augmentations.update(global_crop_size=48, local_crop_size=32)
            dino3d.LOGGER = CSVLogger(root, name="3dino_highres")
            highres = dino3d.run_3dino(
                DataModule(dino3d.dino3d_augmentations(**augmentations)),
                stage="3dino_highres",
                cfg=cfg,
                init_ckpt=str(ckpt),
            )
            self.assertEqual(highres.trainer.global_step, 4)
            self.assertEqual(highres.learning_rate, 0.0005)

            fresh = dino3d.instantiate(
                cfg.model["3dino_highres"], random_state=dino3d.SEED
            )
            dino3d._init_from_pretraining(fresh, str(ckpt))
            state = torch.load(ckpt, weights_only=False)["state_dict"]
            for module in (fresh.student, fresh.teacher):
                self.assertEqual(module.pos_embed.shape, (1, 1 + 27, 32))
                self.assertTrue(
                    torch.equal(
                        module.blocks[0].attn.qkv.weight,
                        state["teacher.blocks.0.attn.qkv.weight"],
                    )
                )
            self.assertTrue(
                torch.equal(
                    fresh.student_ibot_head.layers[0].weight,
                    state["teacher_ibot_head.layers.0.weight"],
                )
            )


if __name__ == "__main__":
    unittest.main()
