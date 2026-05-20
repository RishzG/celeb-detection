"""Training entry point for CelebA classifiers."""
from __future__ import annotations

import json
from pathlib import Path

import hydra
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from src.data.celeba import CelebADataModule
from src.models.classifier import CelebALitModule


torch.set_float32_matmul_precision('high')
torch.multiprocessing.set_sharing_strategy('file_system')

# Enable CUDA optimizations
torch.backends.cudnn.benchmark = True  # Auto-tune for input sizes
torch.backends.cuda.matmul.allow_tf32 = True  # Use TensorFloat-32 on Ampere+
torch.backends.cudnn.allow_tf32 = True


@hydra.main(config_path="../configs", config_name="train/base", version_base="1.3")
def main(cfg: DictConfig) -> None:
    if "train" in cfg:
        cfg = cfg.train
    pl.seed_everything(cfg.seed, workers=True)
    data_cfg = cfg.data
    model_cfg = cfg.model

    class_map_path = Path(data_cfg.class_map_path)
    if not class_map_path.exists():
        raise FileNotFoundError(f"Class map file not found: {class_map_path}. Run scripts/prepare_celeba.py first.")
    class_map = json.loads(class_map_path.read_text())
    num_classes = len(class_map)

    augmentations = OmegaConf.to_container(data_cfg.augmentations, resolve=True)
    balanced_sampling = OmegaConf.to_container(getattr(data_cfg, "balanced_sampling", {}), resolve=True)

    datamodule = CelebADataModule(
        root_dir=data_cfg.root_dir,
        split_dir=data_cfg.split_dir,
        image_size=data_cfg.image_size,
        batch_size=data_cfg.batch_size,
        num_workers=data_cfg.num_workers,
        pin_memory=data_cfg.pin_memory,
        augmentations=augmentations,
        shuffle=data_cfg.shuffle,
        use_bbox=getattr(data_cfg, "use_bbox", True),
        bbox_margin=getattr(data_cfg, "bbox_margin", 0.2),
        balanced_sampling=balanced_sampling,
    )

    arcface_cfg = OmegaConf.to_container(getattr(model_cfg, "arcface", {}), resolve=True)

    lit_module = CelebALitModule(
        backbone_name=model_cfg.name,
        num_classes=num_classes,
        lr=cfg.optimizer.lr,
        weight_decay=cfg.optimizer.weight_decay,
        max_epochs=cfg.trainer.max_epochs,
        embedding_dim=getattr(model_cfg, "embedding_dim", None),
        dropout=getattr(model_cfg, "classifier_dropout", 0.0),
        pretrained=getattr(model_cfg, "pretrained", True),
        freeze_backbone_epochs=getattr(model_cfg, "freeze_backbone_epochs", 0),
        arcface_margin=arcface_cfg.get("margin", 0.5),
        arcface_scale=arcface_cfg.get("scale", 30.0),
        arcface_easy_margin=arcface_cfg.get("easy_margin", False),
        backbone_lr_multiplier=getattr(model_cfg, "backbone_lr_multiplier", 1.0),
        scheduler_name=cfg.lr_scheduler.name,
        warmup_epochs=cfg.lr_scheduler.warmup_epochs,
    )

    checkpoint_dir = Path(cfg.checkpoint.dirpath)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logger = TensorBoardLogger(save_dir="logs", name="celeba")
    callbacks = [
        ModelCheckpoint(
            monitor=cfg.checkpoint.monitor,
            mode=cfg.checkpoint.mode,
            dirpath=cfg.checkpoint.dirpath,
            filename=cfg.checkpoint.filename,
            save_top_k=cfg.checkpoint.save_top_k,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    trainer = pl.Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        max_epochs=cfg.trainer.max_epochs,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        val_check_interval=cfg.trainer.val_check_interval,
        callbacks=callbacks,
        logger=logger,
        deterministic=True,
    )

    trainer.fit(lit_module, datamodule=datamodule)
    trainer.test(lit_module, datamodule=datamodule)


if __name__ == "__main__":
    main()
