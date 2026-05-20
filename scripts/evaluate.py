"""Evaluate a trained CelebA classifier checkpoint."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import lightning.pytorch as pl
import typer
from omegaconf import OmegaConf

from src.data.celeba import CelebADataModule
from src.models.classifier import CelebALitModule

app = typer.Typer(add_completion=False)


@app.command()
def main(
    checkpoint: Path = typer.Argument(..., help="Path to the Lightning checkpoint (.ckpt)."),
    config: Path = typer.Option(Path("configs/train/base.yaml"), help="Training config to reuse data parameters."),
    device: Optional[str] = typer.Option(None, help="Override accelerator (e.g., cpu, gpu)."),
) -> None:
    if not checkpoint.exists():
        typer.secho(f"Checkpoint not found: {checkpoint}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    cfg = OmegaConf.load(config)
    data_cfg = cfg.data

    datamodule = CelebADataModule(
        root_dir=data_cfg.root_dir,
        split_dir=data_cfg.split_dir,
        image_size=data_cfg.image_size,
        batch_size=data_cfg.batch_size,
        num_workers=data_cfg.num_workers,
        pin_memory=data_cfg.pin_memory,
        augmentations=None,
        shuffle=False,
    )

    model = CelebALitModule.load_from_checkpoint(checkpoint)

    accelerator = device if device is not None else cfg.trainer.accelerator
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        logger=False,
    )
    results = trainer.test(model, datamodule=datamodule)
    typer.echo(results)


if __name__ == "__main__":
    app()
