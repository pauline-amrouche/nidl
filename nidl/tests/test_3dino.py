##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import importlib.util
import inspect
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

try:
    import hydra  # noqa: F401
    import monai  # noqa: F401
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
        volume = torch.randn(1, 40, 40, 30, generator=generator)
        return self.transform(volume)


@unittest.skipIf(dino3d is None, "needs monai, hydra-core and omegaconf")
class Test3DINO(unittest.TestCase):
    def test_paper_values(self):
        for stage, lr, epoch_len, crops, batch in (
            ("3dino", 0.002 * (512 / 1024) ** 0.5, 1250, (96, 48), 128),
            ("3dino_highres", 0.001 * (256 / 1024) ** 0.5, 125, (112, 64), 64),
        ):
            model = CFG.model[stage]
            data = CFG.data[stage]
            self.assertTrue(_is_close(model.learning_rate, lr))
            self.assertEqual(data.iterations_per_epoch, epoch_len)
            self.assertEqual(data.batch_size_per_gpu, batch)
            # iterations of Supp. Tables 26 and 27
            self.assertEqual(model.max_epochs * epoch_len, 10 * epoch_len * 10)
            self.assertEqual(
                model.lr_scheduler_kwargs.warmup_epochs * epoch_len,
                epoch_len * 10,
            )
            self.assertEqual(model.freeze_last_layer * epoch_len, epoch_len)
            self.assertEqual(
                model.warmup_teacher_temp_epochs * epoch_len, epoch_len * 30
            )
            aug = CFG.augmentations[stage]
            self.assertEqual((aug.global_crop_size, aug.local_crop_size), crops)
        pre = CFG.model["3dino"]
        self.assertEqual(pre.max_epochs * 1250, 125000)
        self.assertEqual(pre.encoder.depth, 24)
        self.assertEqual(pre.encoder.embed_dim, 1024)
        self.assertEqual(pre.encoder.num_heads, 16)
        self.assertEqual(pre.encoder.patch_size, 16)
        self.assertEqual(pre.encoder.drop_path_rate, 0.3)
        self.assertEqual(pre.centering, "sinkhorn_knopp")
        self.assertEqual(list(pre.mask_ratio), [0.2, 0.75])
        self.assertEqual((pre.base_lambda, pre.final_lambda), (0.992, 1.0))
        self.assertEqual(
            (pre.warmup_teacher_temp, pre.teacher_temperature), (0.04, 0.07)
        )
        self.assertEqual((pre.weight_decay, pre.final_weight_decay), (0.04, 0.4))
        self.assertEqual(pre.clip_grad, 3.0)
        self.assertEqual(pre.layerwise_lr_decay, 0.9)
        self.assertEqual(pre.lr_scheduler_kwargs.min_lr, 1e-6)

    def test_yaml_matches_function_defaults(self):
        params = inspect.signature(dino3d.dino3d_augmentations).parameters
        for key, value in CFG.augmentations["3dino"].items():
            default = params[key].default
            if not isinstance(value, (int, float)):
                value, default = tuple(value), tuple(default)
            self.assertEqual(value, default, key)

    def test_augmentations(self):
        for stage in CFG.augmentations:
            aug = dino3d.dino3d_augmentations(**CFG.augmentations[stage])
            sizes = (
                CFG.augmentations[stage].global_crop_size,
                CFG.augmentations[stage].local_crop_size,
            )
            volume = torch.randn(1, 120, 100, 60) * 100
            torch.manual_seed(0)
            views = aug(volume)
            self.assertEqual(len(views), 10)
            for view, size in zip(views, [sizes[0]] * 2 + [sizes[1]] * 8):
                self.assertEqual(tuple(view.shape), (1, size, size, size))
                self.assertIs(type(view), torch.Tensor)
                self.assertTrue(torch.isfinite(view).all())
            self.assertFalse(torch.equal(views[0], views[1]))
            torch.manual_seed(0)  # reproducible
            again = aug(volume)
            self.assertTrue(all(map(torch.equal, views, again)))
            with self.assertRaises(ValueError):  # too few slices
                aug(torch.randn(1, 64, 64, 10))

    def test_crop_ranges(self):
        crop = dino3d.RandomResizedCrop3D(96, (0.48, 1.0), (0.5, 1.0))
        torch.manual_seed(0)
        h, w, d = 200, 160, 60
        for _ in range(500):
            i, j, k, ch, cw, cd = crop.get_box(h, w, d)
            self.assertTrue(i + ch <= h and j + cw <= w and k + cd <= d)
            self.assertTrue(0.47 <= ch * cw / (h * w) <= 1.0)
            self.assertTrue(0.5 - 1 / d <= cd / d <= 1.0)

    def test_epoch_sampler(self):
        """Ranks shard one stream of shuffled passes, which goes on from an
        epoch to the next."""
        ranks = [dino3d.EpochSampler(10, 5, r, 4, seed=3) for r in range(4)]
        epochs = [[list(sampler) for sampler in ranks] for _ in range(2)]
        got = [
            index
            for step in zip(*[a + b for a, b in zip(*epochs)])
            for index in step
        ]
        generator = torch.Generator().manual_seed(3)
        stream = []
        for _ in range(6):
            stream += torch.randperm(10, generator=generator).tolist()
        self.assertEqual(got, stream[: len(got)])

    def test_run_3dino(self):
        """Tiny CPU run: fixed-length epochs, schedules, teacher without
        stochastic depth, and the high-res stage from a checkpoint."""
        import pytorch_lightning as pl
        from pytorch_lightning.loggers import CSVLogger

        class DataModule(pl.LightningDataModule):
            def __init__(self, transform):
                super().__init__()
                self.transform = transform

            def train_dataloader(self):
                return DataLoader(
                    _Volumes(self.transform), batch_size=4, shuffle=True
                )

        tiny = {
            "encoder": {
                "img_size": 32,
                "embed_dim": 32,
                "depth": 2,
                "num_heads": 2,
                "mlp_ratio": 2.0,
            },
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
        data = {"iterations_per_epoch": 3, "batch_size_per_gpu": 4}
        cfg = omegaconf.OmegaConf.merge(
            CFG,
            {
                "model": {"3dino": tiny, "3dino_highres": tiny},
                "data": {"3dino": data, "3dino_highres": data},
            },
        )
        augmentations = {
            "n_local_crops": 2,
            "global_crop_size": 32,
            "local_crop_size": 16,
            "min_slices": 24,
        }
        transform = dino3d.dino3d_augmentations(**augmentations)
        with tempfile.TemporaryDirectory() as root:
            dino3d.LOG_DIR = root
            dino3d.LOGGER = CSVLogger(root, name="3dino")
            datamodule = DataModule(transform)
            model = dino3d.run_3dino(datamodule, cfg=cfg)
            trainer = model.trainer
            self.assertEqual(len(datamodule.train_dataloader()), 3)
            self.assertEqual(trainer.estimated_stepping_batches, 6)
            self.assertEqual(trainer.global_step, 6)
            self.assertAlmostEqual(model.momentum_updater.cur_lambda, 1.0)
            for name in ("loss", "dino", "ibot", "koleo"):
                value = trainer.callback_metrics[f"{name}/train"]
                self.assertTrue(torch.isfinite(value), name)
            drop = {
                module.drop_prob
                for module in model.teacher.modules()
                if hasattr(module, "drop_prob")
            }
            self.assertEqual(drop, {0.0})
            ckpt = next(Path(root).rglob("last.ckpt"))
            # high-res adaptation from the weights of the pretraining
            augmentations.update(global_crop_size=48, local_crop_size=32)
            dino3d.LOGGER = CSVLogger(root, name="3dino_highres")
            highres = dino3d.run_3dino(
                DataModule(dino3d.dino3d_augmentations(**augmentations)),
                stage="3dino_highres",
                cfg=cfg,
                init_ckpt=str(ckpt),
            )
            self.assertEqual(highres.trainer.global_step, 6)
            self.assertEqual(highres.learning_rate, 0.0005)


if __name__ == "__main__":
    unittest.main()
