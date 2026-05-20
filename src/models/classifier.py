"""Classifier models for CelebA with ArcFace head."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchmetrics.classification import Accuracy

from .backbones import build_backbone


class CelebAFeatureExtractor(nn.Module):
    """Backbone + optional projection head producing embeddings."""

    def __init__(
        self,
        backbone_name: str,
        embedding_dim: int | None = None,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        backbone, features = build_backbone(backbone_name, pretrained=pretrained)
        self.backbone = backbone
        self.feature_dim = features
        self.dropout = nn.Dropout(p=dropout) if dropout and dropout > 0 else nn.Identity()

        if embedding_dim is not None and embedding_dim > 0 and embedding_dim != features:
            self.project = nn.Linear(features, embedding_dim, bias=False)
            self.output_dim = embedding_dim
        else:
            self.project = None
            self.output_dim = features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        if isinstance(feats, tuple):
            feats = feats[0]
        feats = self.dropout(feats)
        if self.project is not None:
            feats = self.project(feats)
        return feats


class ArcMarginProduct(nn.Module):
    """ArcFace head that adds angular margin to cosine similarities."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        s: float = 30.0,
        m: float = 0.5,
        easy_margin: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.easy_margin = easy_margin
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        sine = torch.sqrt(torch.clamp(1.0 - cosine.pow(2), min=1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        return output

    def inference(self, embeddings: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        return cosine * self.s


class CelebALitModule(LightningModule):
    """Lightning module orchestrating training and evaluation for CelebA classifiers."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int,
        lr: float,
        weight_decay: float,
        max_epochs: int,
        embedding_dim: int | None = None,
        dropout: float = 0.2,
        pretrained: bool = True,
        freeze_backbone_epochs: int = 0,
        arcface_margin: float = 0.5,
        arcface_scale: float = 30.0,
        arcface_easy_margin: bool = False,
        backbone_lr_multiplier: float = 1.0,
        scheduler_name: str = "cosine",
        warmup_epochs: int = 0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["feature_extractor", "head", "criterion"])

        self.feature_extractor = CelebAFeatureExtractor(
            backbone_name=backbone_name,
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            dropout=dropout,
        )
        embedding_out_dim = self.feature_extractor.output_dim
        self.head = ArcMarginProduct(
            in_features=embedding_out_dim,
            out_features=num_classes,
            s=arcface_scale,
            m=arcface_margin,
            easy_margin=arcface_easy_margin,
        )

        self.criterion = nn.CrossEntropyLoss()
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes, top_k=1)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes, top_k=1)
        self.val_top5 = Accuracy(task="multiclass", num_classes=num_classes, top_k=5)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes, top_k=1)

        self.freeze_backbone_epochs = freeze_backbone_epochs
        if freeze_backbone_epochs > 0:
            self._freeze_backbone()

        self.backbone_lr_multiplier = float(backbone_lr_multiplier)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = self.feature_extractor(x)
        return self.head.inference(embeddings)

    def compile_model(self) -> None:
        """Apply torch.compile for faster inference (PyTorch 2.0+)."""
        if hasattr(torch, 'compile'):
            self.feature_extractor = torch.compile(self.feature_extractor, mode='reduce-overhead')

    def _freeze_backbone(self) -> None:
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

    def _unfreeze_backbone(self) -> None:
        for param in self.feature_extractor.parameters():
            param.requires_grad = True

    def on_train_epoch_start(self) -> None:
        if self.freeze_backbone_epochs > 0 and self.current_epoch >= self.freeze_backbone_epochs:
            self._unfreeze_backbone()
            self.freeze_backbone_epochs = 0

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        x, y, _ = batch
        embeddings = self.feature_extractor(x)
        logits = self.head(embeddings, y)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        self.train_acc(preds, y)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        x, y, _ = batch
        embeddings = self.feature_extractor(x)
        logits = self.head(embeddings, y)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        self.val_acc(preds, y)
        self.val_top5(logits, y)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/accuracy", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/top5", self.val_top5, on_step=False, on_epoch=True, prog_bar=False)

    def test_step(self, batch, batch_idx: int) -> None:
        x, y, _ = batch
        embeddings = self.feature_extractor(x)
        logits = self.head(embeddings, y)
        preds = torch.argmax(logits, dim=1)
        self.test_acc(preds, y)
        self.log("test/accuracy", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self) -> Optimizer | Tuple[list[Optimizer], list[dict]]:
        lr = self.hparams.lr
        backbone_lr = lr * self.backbone_lr_multiplier
        params = [
            {"params": self.feature_extractor.parameters(), "lr": backbone_lr},
            {"params": self.head.parameters(), "lr": lr},
        ]
        optimizer = AdamW(params, lr=lr, weight_decay=self.hparams.weight_decay)
        scheduler_name = self.hparams.scheduler_name.lower()
        if scheduler_name == "cosine":
            warmup_epochs = int(self.hparams.warmup_epochs)
            max_epochs = int(self.hparams.max_epochs)
            cosine_epochs = max(max_epochs - warmup_epochs, 1)
            cosine = CosineAnnealingLR(optimizer, T_max=cosine_epochs)
            if warmup_epochs > 0:
                warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
                scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
            else:
                scheduler = cosine
            return [optimizer], [{"scheduler": scheduler, "interval": "epoch", "frequency": 1}]
        return optimizer


__all__ = ["CelebAFeatureExtractor", "CelebALitModule", "ArcMarginProduct"]
