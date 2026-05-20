#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate two concatenated multi-celebrity collage images (>=10 faces each)
from your Milestone 2 data.

Input:  data/raw/celeba/img_align_celeba/ (or preprocessed_images/)
Output: outputs/milestone_multiceleb/
"""

import os
import re
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from PIL import Image, ImageDraw, ImageFont

# ---------------- Configuration ----------------
# Use Path for cross-platform compatibility
BASE_DIR = Path(__file__).parent.resolve()
SOURCE_DIR = BASE_DIR / 'data' / 'raw' / 'celeba' / 'img_align_celeba'
OUT_DIR = BASE_DIR / 'outputs' / 'milestone_multiceleb'

GRID_ROWS, GRID_COLS = 4, 3   # 12 tiles (>=10)
TILE_SIZE = 224
GUTTER = 8
BORDER = 12
ADD_LABELS = True
FONT_PATH = None
RANDOM_SEED_1 = 46
RANDOM_SEED_2 = 101
# ------------------------------------------------


def ensure_dir(d: Path) -> None:
    """Create directory if it doesn't exist."""
    d.mkdir(parents=True, exist_ok=True)


def list_images(root: Path) -> List[Path]:
    """Recursively find all image files in a directory."""
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    paths = []
    for p in root.rglob('*'):
        if p.suffix.lower() in exts:
            paths.append(p)
    return paths


def infer_celeb_id(path: Path) -> str:
    """Extract celebrity ID from filename or parent directory."""
    name = path.stem
    digits = re.findall(r'\d+', name)
    if digits:
        # Sort by length descending, then lexicographically
        digits.sort(key=lambda x: (-len(x), x))
        return digits[0]
    parent = path.parent.name
    if re.fullmatch(r'\d+', parent):
        return parent
    return name


def build_id_index(paths: List[Path]) -> Dict[str, List[Path]]:
    """Group image paths by celebrity ID."""
    buckets = defaultdict(list)
    for p in paths:
        buckets[infer_celeb_id(p)].append(p)
    return buckets


def pick_unique_ids(buckets: Dict[str, List[Path]], k: int, rng: random.Random) -> List[str]:
    """Select k unique celebrity IDs, prioritizing those with more images."""
    ids = list(buckets.keys())
    if len(ids) < k:
        k = len(ids)
    rng.shuffle(ids)
    ids.sort(key=lambda cid: len(buckets[cid]), reverse=True)
    return ids[:k]


def choose_one_per_id(buckets: Dict[str, List[Path]], ids: List[str], rng: random.Random) -> List[Path]:
    """Randomly select one image per celebrity ID."""
    return [rng.choice(buckets[cid]) for cid in ids]


def load_font(size: int) -> ImageFont.ImageFont:
    """Load a font for labels, falling back to default if needed."""
    try:
        if FONT_PATH and Path(FONT_PATH).is_file():
            return ImageFont.truetype(str(FONT_PATH), size=size)
    except Exception:
        pass
    return ImageFont.load_default()


def make_collage(imgs: List[Path], ids: List[str], out_path: Path) -> None:
    """Create a grid collage from the given images."""
    W = GRID_COLS * TILE_SIZE + (GRID_COLS - 1) * GUTTER + 2 * BORDER
    H = GRID_ROWS * TILE_SIZE + (GRID_ROWS - 1) * GUTTER + 2 * BORDER
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = load_font(16)
    
    idx = 0
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if idx >= len(imgs):
                break
            x = BORDER + c * (TILE_SIZE + GUTTER)
            y = BORDER + r * (TILE_SIZE + GUTTER)
            
            try:
                im = Image.open(imgs[idx]).convert('RGB')
            except Exception:
                im = Image.new('RGB', (TILE_SIZE, TILE_SIZE), (220, 220, 220))
            
            im = im.resize((TILE_SIZE, TILE_SIZE), Image.BILINEAR)
            canvas.paste(im, (x, y))
            
            if ADD_LABELS and idx < len(ids):
                label = str(ids[idx])
                bbox = draw.textbbox((0, 0), label, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                pad = 4
                bx0, by0 = x, y + TILE_SIZE - th - 2 * pad
                bx1, by1 = x + tw + 2 * pad, y + TILE_SIZE
                draw.rectangle([bx0, by0, bx1, by1], fill=(0, 0, 0))
                draw.text((x + pad, y + TILE_SIZE - th - pad), label, fill=(255, 255, 255), font=font)
            
            idx += 1
    
    ensure_dir(out_path.parent)
    canvas.save(str(out_path), quality=95)
    print(f"Saved: {out_path}")


def main():
    """Main entry point for collage generation."""
    cap = GRID_ROWS * GRID_COLS
    assert cap >= 10, "Grid must allow >=10 faces"
    
    print(f"Scanning: {SOURCE_DIR}")
    
    if not SOURCE_DIR.exists():
        raise SystemExit(f"Source directory not found: {SOURCE_DIR}\n"
                         f"Please ensure CelebA data is downloaded to data/raw/celeba/")
    
    imgs = list_images(SOURCE_DIR)
    if not imgs:
        raise SystemExit("No images found.")
    
    buckets = build_id_index(imgs)
    print(f"Found {len(imgs)} images across {len(buckets)} IDs.")
    
    for i, seed in enumerate([RANDOM_SEED_1, RANDOM_SEED_2], 1):
        rng = random.Random(seed)
        need = cap
        ids = pick_unique_ids(buckets, need, rng)
        
        # Duplicate IDs if we don't have enough unique ones
        while len(ids) < need:
            ids.append(rng.choice(ids))
        
        picks = choose_one_per_id(buckets, ids, rng)
        name = 'collage_train_like.jpg' if i == 1 else 'collage_val_like.jpg'
        make_collage(picks, ids, OUT_DIR / name)
    
    print(f"Done. Output -> {OUT_DIR}")


if __name__ == "__main__":
    main()
