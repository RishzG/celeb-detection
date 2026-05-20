"""CelebA dataset and datamodule."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

try:
    from lightning import LightningDataModule
except ImportError:  # pragma: no cover
    from pytorch_lightning import LightningDataModule  # type: ignore

from .samplers import BalancedBatchSampler
from .transforms import build_transform

BBox = Optional[Tuple[float, float, float, float]]


class CelebADataset(Dataset):
    """PyTorch dataset that reads split CSV files produced by prepare_celeba.py."""

    def __init__(
        self,
        root_dir: Path,
        split_csv: Path,
        transform,
        use_bbox: bool = True,
        bbox_margin: float = 0.2,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split_csv = Path(split_csv)
        if not self.split_csv.exists():
            raise FileNotFoundError(f"Split file not found: {self.split_csv}")
        df = pd.read_csv(self.split_csv)
        required = {"image_path", "class_index", "identity"}
        if not required.issubset(df.columns):
            missing = required.difference(df.columns)
            raise ValueError(f"Split file missing columns: {missing}")
        self.image_paths = df["image_path"].tolist()
        self.class_indices = df["class_index"].astype(int).tolist()
        self.identities = df["identity"].astype(int).tolist()
        self.labels = self.class_indices
        self.transform = transform
        self.use_bbox = use_bbox
        self.bbox_margin = float(bbox_margin)

        if use_bbox and set(["x_1", "y_1", "width", "height"]).issubset(df.columns):
            self.bboxes: list[BBox] = list(
                zip(
                    df["x_1"].astype(float).tolist(),
                    df["y_1"].astype(float).tolist(),
                    df["width"].astype(float).tolist(),
                    df["height"].astype(float).tolist(),
                )
            )
        else:
            self.bboxes = [None] * len(self.image_paths)

    def __len__(self) -> int:
        return len(self.image_paths)

    @staticmethod
    def _crop_with_bbox(img: Image.Image, bbox: BBox, margin: float) -> Image.Image:
        if bbox is None:
            return img
        x1, y1, w, h = bbox
        width, height = img.size
        if w <= 0 or h <= 0:
            return img
        expand_w = w * margin
        expand_h = h * margin
        left = max(int(round(x1 - expand_w)), 0)
        top = max(int(round(y1 - expand_h)), 0)
        right = int(round(x1 + w + expand_w))
        bottom = int(round(y1 + h + expand_h))
        right = min(right, width)
        bottom = min(bottom, height)
        if right <= left or bottom <= top:
            return img
        return img.crop((left, top, right, bottom))

    def __getitem__(self, index: int):
        image_rel = self.image_paths[index]
        image_path = str(self.root_dir / image_rel)
        bbox = self.bboxes[index] if self.bboxes else None
        
        # Use OpenCV for faster image loading (2-3x faster than PIL)
        img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            # Fallback to PIL if cv2 fails
            with Image.open(image_path) as img:
                img = img.convert("RGB")
        else:
            # Convert BGR to RGB and create PIL Image for transforms
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img_rgb)
        
        if self.use_bbox:
            img = self._crop_with_bbox(img, bbox, self.bbox_margin)
        
        if self.transform is not None:
            image_tensor = self.transform(img)
        else:
            image_tensor = to_tensor(img)
        
        class_index = self.class_indices[index]
        identity = self.identities[index]
        return image_tensor, class_index, identity


class CelebADataModule(LightningDataModule):
    """Lightning DataModule that wraps CelebA classification splits."""

    def __init__(
        self,
        root_dir: str | Path,
        split_dir: str | Path,
        image_size: int = 224,
        batch_size: int = 64,
        num_workers: int = 8,
        pin_memory: bool = True,
        augmentations: Optional[Dict] = None,
        shuffle: bool = True,
        use_bbox: bool = True,
        bbox_margin: float = 0.2,
        balanced_sampling: Optional[Dict] = None,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.split_dir = Path(split_dir)
        self.image_size = int(image_size)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.augmentations = augmentations or {}
        self.shuffle = bool(shuffle)
        self.use_bbox = bool(use_bbox)
        self.bbox_margin = float(bbox_margin)

        balanced_cfg = balanced_sampling or {}
        self.use_balanced_sampler = bool(balanced_cfg.get("enabled", False))
        if self.use_balanced_sampler:
            self.classes_per_batch = int(balanced_cfg.get("classes_per_batch", 1))
            self.samples_per_class = int(balanced_cfg.get("samples_per_class", 1))
            self.batch_size = self.classes_per_batch * self.samples_per_class
        else:
            self.classes_per_batch = 0
            self.samples_per_class = 0

        self.train_dataset: Optional[CelebADataset] = None
        self.val_dataset: Optional[CelebADataset] = None
        self.test_dataset: Optional[CelebADataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        train_transform = build_transform(self.image_size, self.augmentations, train=True)
        eval_transform = build_transform(self.image_size, self.augmentations, train=False)

        self.train_dataset = CelebADataset(
            root_dir=self.root_dir,
            split_csv=self.split_dir / "train.csv",
            transform=train_transform,
            use_bbox=self.use_bbox,
            bbox_margin=self.bbox_margin,
        )
        self.val_dataset = CelebADataset(
            root_dir=self.root_dir,
            split_csv=self.split_dir / "val.csv",
            transform=eval_transform,
            use_bbox=self.use_bbox,
            bbox_margin=self.bbox_margin,
        )
        self.test_dataset = CelebADataset(
            root_dir=self.root_dir,
            split_csv=self.split_dir / "test.csv",
            transform=eval_transform,
            use_bbox=self.use_bbox,
            bbox_margin=self.bbox_margin,
        )

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("DataModule.setup must be called before requesting dataloaders")
        if self.use_balanced_sampler:
            sampler = BalancedBatchSampler(
                labels=self.train_dataset.labels,
                classes_per_batch=self.classes_per_batch,
                samples_per_class=self.samples_per_class,
                drop_last=True,
            )
            return DataLoader(
                self.train_dataset,
                batch_sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                persistent_workers=self.num_workers > 0,
            )
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("DataModule.setup must be called before requesting dataloaders")
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("DataModule.setup must be called before requesting dataloaders")
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
        )


__all__ = ["CelebADataset", "CelebADataModule"]
