"""Prepare CelebA metadata for training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd
import typer

SPLIT_MAP = {0: "train", 1: "val", 2: "test"}

app = typer.Typer(add_completion=False)


def read_table(path: Path, columns: List[str]) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        if set(columns).issubset(df.columns):
            return df[columns].copy()
    except Exception:
        pass

    df = pd.read_csv(path, header=None, names=columns)
    if df.iloc[0].tolist() == columns:
        df = df.iloc[1:].reset_index(drop=True)
    return df


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw/celeba"), help="Path with raw CelebA files."),
    processed_dir: Path = typer.Option(Path("data/processed/celeba"), help="Output directory for processed metadata."),
) -> None:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    split_dir = processed_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    identity_path = raw_dir / "identity_CelebA.csv"
    partition_path = raw_dir / "list_eval_partition.csv"
    bbox_path = raw_dir / "list_bbox_celeba.csv"

    missing = [p.name for p in [identity_path, partition_path, bbox_path] if not p.exists()]
    if missing:
        typer.secho(f"Missing metadata files: {missing}. Run download_celeba.py first.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    identity_df = read_table(identity_path, ["image_id", "identity"])
    partition_df = read_table(partition_path, ["image_id", "split_id"])
    bbox_df = read_table(bbox_path, ["image_id", "x_1", "y_1", "width", "height"])

    df = identity_df.merge(partition_df, on="image_id", how="inner")
    df = df.merge(bbox_df, on="image_id", how="left")
    df["identity"] = df["identity"].astype(int)
    df["split_id"] = df["split_id"].astype(int)
    df["split"] = df["split_id"].map(SPLIT_MAP)
    if df["split"].isnull().any():
        typer.secho("Encountered unknown split ids in metadata.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    df["image_path"] = df["image_id"].apply(lambda x: f"img_align_celeba/{x}")
    bbox_cols = ["x_1", "y_1", "width", "height"]
    for col in bbox_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)
        else:
            df[col] = pd.NA
    unique_ids = sorted(df["identity"].unique())
    class_map = {int(identity): idx for idx, identity in enumerate(unique_ids)}
    df["class_index"] = df["identity"].map(class_map)

    records_per_split = {}
    export_columns = ["image_path", "class_index", "identity", "x_1", "y_1", "width", "height"]
    for split_name in ["train", "val", "test"]:
        split_df = df[df["split"] == split_name].copy()
        if split_df.empty:
            typer.secho(f"Split {split_name} is empty.", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        split_df = split_df[export_columns]
        split_df.to_csv(split_dir / f"{split_name}.csv", index=False)
        records_per_split[split_name] = int(len(split_df))
        typer.echo(f"Saved {len(split_df)} records to {split_name}.csv")

    metadata = {
        "num_classes": len(class_map),
        "records": records_per_split,
        "raw_dir": str(raw_dir),
        "bbox_columns": bbox_cols,
    }

    (processed_dir / "class_mapping.json").write_text(json.dumps(class_map), encoding="utf-8")
    (processed_dir / "stats.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    typer.secho("CelebA metadata preparation complete.", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
