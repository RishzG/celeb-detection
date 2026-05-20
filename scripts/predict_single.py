"""Predict celebrity identity for a single image."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import typer
from omegaconf import OmegaConf
from PIL import Image

from src.data.transforms import build_transform
from src.models.classifier import CelebALitModule

app = typer.Typer(add_completion=False)


def load_class_map(path: Path) -> dict[int, int]:
    raw = json.loads(path.read_text())
    return {int(k): int(v) for k, v in raw.items()}


@app.command()
def main(
    image: Path = typer.Argument(..., help="Path to the input image."),
    checkpoint: Path = typer.Option(..., help="Checkpoint produced by train.py."),
    config: Path = typer.Option(Path("configs/train/base.yaml"), help="Config with data/image size."),
    device: Optional[str] = typer.Option(None, help="Device to use (cpu, cuda)."),
    topk: int = typer.Option(5, help="Number of top predictions to show."),
) -> None:
    if not image.exists():
        typer.secho(f"Image not found: {image}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    if not checkpoint.exists():
        typer.secho(f"Checkpoint not found: {checkpoint}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    cfg = OmegaConf.load(config)
    data_cfg = cfg.data
    class_map_path = Path(data_cfg.class_map_path)
    if not class_map_path.exists():
        typer.secho("Run scripts/prepare_celeba.py to generate class_mapping.json before predicting.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    class_map = load_class_map(class_map_path)
    index_to_identity = {v: k for k, v in class_map.items()}

    model = CelebALitModule.load_from_checkpoint(checkpoint)
    model.eval()

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(target_device)

    aug_cfg = OmegaConf.to_container(getattr(data_cfg, "augmentations", None), resolve=True)
    transform = build_transform(image_size=data_cfg.image_size, augmentations=aug_cfg, train=False)

    with Image.open(image) as img:
        img = img.convert("RGB")
        tensor = transform(img).unsqueeze(0).to(target_device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)

    topk = min(topk, probs.shape[1])
    values, indices = torch.topk(probs, k=topk, dim=1)

    typer.secho(f"Prediction for {image}", fg=typer.colors.GREEN)
    for rank in range(topk):
        prob = float(values[0, rank]) * 100
        class_index = int(indices[0, rank])
        identity = index_to_identity.get(class_index, "unknown")
        typer.echo(f"Top {rank + 1}: class_index={class_index}, celeb_id={identity}, confidence={prob:.2f}%")


if __name__ == "__main__":
    app()
