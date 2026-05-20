"""Custom samplers for CelebA training."""
from __future__ import annotations

import math
import random
from typing import Dict, Iterable, Iterator, List, Sequence

from torch.utils.data import Sampler


class BalancedBatchSampler(Sampler[List[int]]):
    """PK sampler that draws several identities with multiple samples each batch."""

    def __init__(
        self,
        labels: Sequence[int],
        classes_per_batch: int,
        samples_per_class: int,
        drop_last: bool = True,
        seed: int | None = None,
    ) -> None:
        if classes_per_batch <= 0 or samples_per_class <= 0:
            raise ValueError("classes_per_batch and samples_per_class must be positive")

        self.labels = list(labels)
        if not self.labels:
            raise ValueError("BalancedBatchSampler requires at least one label")

        self.rng = random.Random(seed)
        self.samples_per_class = int(samples_per_class)
        self.class_to_indices: Dict[int, List[int]] = {}
        for idx, label in enumerate(self.labels):
            self.class_to_indices.setdefault(int(label), []).append(idx)

        self.available_classes: List[int] = [cls for cls, idxs in self.class_to_indices.items() if idxs]
        if not self.available_classes:
            raise ValueError("No classes with samples available for balanced sampling")

        self.classes_per_batch = min(int(classes_per_batch), len(self.available_classes))
        self.batch_size = self.classes_per_batch * self.samples_per_class
        self.drop_last = drop_last
        total = len(self.labels)
        if drop_last:
            self.num_batches = total // self.batch_size
        else:
            self.num_batches = math.ceil(total / self.batch_size)
        if self.num_batches == 0:
            self.num_batches = 1

        # Pools keep shuffled indices per class so we can draw without immediate replacement.
        self._pools: Dict[int, List[int]] = {cls: [] for cls in self.available_classes}

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self.num_batches):
            if self.classes_per_batch == len(self.available_classes):
                selected = self.available_classes[:]
                self.rng.shuffle(selected)
            else:
                selected = self.rng.sample(self.available_classes, self.classes_per_batch)

            batch: List[int] = []
            for cls in selected:
                pool = self._pools[cls]
                needed = self.samples_per_class
                while len(pool) < needed:
                    indices = self.class_to_indices[cls][:]
                    self.rng.shuffle(indices)
                    pool.extend(indices)
                batch.extend(pool[:needed])
                self._pools[cls] = pool[needed:]
            # If drop_last is False, we might yield a partial batch. To keep dataloader happy, pad? Instead drop.
            if not self.drop_last and len(batch) < self.batch_size:
                # no padding; yield what we have
                yield batch
            else:
                yield batch[: self.batch_size]

    def set_epoch(self, epoch: int) -> None:
        """Optionally reseed RNG for deterministic DistributedSampler-like behaviour."""
        self.rng.seed(epoch)


__all__ = ["BalancedBatchSampler"]
