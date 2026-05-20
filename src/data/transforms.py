"""Image transform builders."""
from __future__ import annotations

from typing import Any, Dict

from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _get_dict(config: Any) -> Dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, dict):
        return config
    raise TypeError(f"Expected dict-like config, received {type(config)!r}")


def build_transform(image_size: int, augmentations: Dict[str, Any] | None, train: bool) -> transforms.Compose:
    steps: list[Any] = []
    aug = augmentations or {}

    if train:
        if "random_resized_crop" in aug:
            params = _get_dict(aug["random_resized_crop"])
            scale = tuple(params.get("scale", (0.8, 1.0)))
            ratio = tuple(params.get("ratio", (0.9, 1.1)))
            steps.append(transforms.RandomResizedCrop(image_size, scale=scale, ratio=ratio))
        else:
            steps.append(transforms.Resize(image_size + 32))
            steps.append(transforms.RandomCrop(image_size))

        flip_prob = float(aug.get("random_horizontal_flip", 0))
        if flip_prob > 0:
            steps.append(transforms.RandomHorizontalFlip(p=flip_prob))

        if "color_jitter" in aug:
            params = _get_dict(aug["color_jitter"])
            steps.append(
                transforms.ColorJitter(
                    brightness=params.get("brightness", 0.0),
                    contrast=params.get("contrast", 0.0),
                    saturation=params.get("saturation", 0.0),
                    hue=params.get("hue", 0.0),
                )
            )

        if "gaussian_blur" in aug:
            params = _get_dict(aug["gaussian_blur"])
            kernel_size = params.get("kernel_size", 3)
            sigma = params.get("sigma", (0.1, 2.0))
            steps.append(transforms.GaussianBlur(kernel_size=kernel_size, sigma=sigma))

        gray_prob = float(aug.get("random_grayscale", 0))
        if gray_prob > 0:
            steps.append(transforms.RandomGrayscale(p=gray_prob))
    else:
        resize_size = int(aug.get("eval_resize", image_size + 32)) if isinstance(aug, dict) else image_size + 32
        steps.extend([
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
        ])

    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    if train and "random_erasing" in aug:
        params = _get_dict(aug["random_erasing"])
        steps.append(
            transforms.RandomErasing(
                p=params.get("p", 0.25),
                scale=tuple(params.get("scale", (0.02, 0.1))),
                ratio=tuple(params.get("ratio", (0.3, 3.3))),
                value=params.get("value", "random"),
            )
        )

    return transforms.Compose(steps)


__all__ = ["build_transform", "IMAGENET_MEAN", "IMAGENET_STD"]
