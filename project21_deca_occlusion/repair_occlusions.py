#!/usr/bin/env python3
"""Repair synthetic black occlusions with OpenCV inpainting."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def occlusion_mask(image: np.ndarray, threshold: int) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (gray <= threshold).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def repair_image(image: np.ndarray, threshold: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
    mask = occlusion_mask(image, threshold)
    repaired = cv2.inpaint(image, mask, radius, cv2.INPAINT_TELEA)
    return repaired, mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default="project21_deca_occlusion/inputs", type=Path)
    parser.add_argument("--output-root", default="project21_deca_occlusion/inputs_repaired", type=Path)
    parser.add_argument("--mask-root", default="project21_deca_occlusion/masks_repaired", type=Path)
    parser.add_argument("--threshold", default=12, type=int)
    parser.add_argument("--radius", default=7.0, type=float)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["eyes", "mouth", "lower_face", "random_blocks"],
    )
    args = parser.parse_args()

    total = 0
    for condition in args.conditions:
        condition_dir = args.input_root / condition
        for image_path in iter_images(condition_dir):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not read image {image_path}")

            repaired, mask = repair_image(image, args.threshold, args.radius)
            output_path = args.output_root / f"{condition}_repaired" / image_path.name
            mask_path = args.mask_root / f"{condition}_mask" / image_path.name
            output_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)

            if not cv2.imwrite(str(output_path), repaired):
                raise RuntimeError(f"Failed to write {output_path}")
            if not cv2.imwrite(str(mask_path), mask):
                raise RuntimeError(f"Failed to write {mask_path}")
            total += 1

    print(f"Wrote {total} repaired images under {args.output_root}")


if __name__ == "__main__":
    main()
