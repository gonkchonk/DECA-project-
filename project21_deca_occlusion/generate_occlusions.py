#!/usr/bin/env python3
"""Generate controlled occlusion variants for DECA face reconstruction tests."""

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


def rect_from_fraction(width: int, height: int, box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(round(x1 * width)),
        int(round(y1 * height)),
        int(round(x2 * width)),
        int(round(y2 * height)),
    )


def apply_box(image: np.ndarray, box: tuple[float, float, float, float], color: tuple[int, int, int]) -> np.ndarray:
    output = image.copy()
    height, width = output.shape[:2]
    x1, y1, x2, y2 = rect_from_fraction(width, height, box)
    cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness=-1)
    return output


def apply_random_boxes(
    image: np.ndarray,
    rng: np.random.Generator,
    count: int,
    side_fraction: float,
    color: tuple[int, int, int],
) -> np.ndarray:
    output = image.copy()
    height, width = output.shape[:2]
    side = max(8, int(round(min(width, height) * side_fraction)))
    for _ in range(count):
        x1 = int(rng.integers(0, max(1, width - side)))
        y1 = int(rng.integers(0, max(1, height - side)))
        cv2.rectangle(output, (x1, y1), (x1 + side, y1 + side), color, thickness=-1)
    return output


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to write {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="TestSamples/examples", type=Path)
    parser.add_argument("--output-dir", default="project21_deca_occlusion/inputs", type=Path)
    parser.add_argument("--seed", default=21, type=int)
    parser.add_argument("--random-box-count", default=3, type=int)
    parser.add_argument("--random-box-side", default=0.18, type=float)
    args = parser.parse_args()

    images = iter_images(args.input_dir)
    if not images:
        raise FileNotFoundError(f"No images found in {args.input_dir}")

    conditions: dict[str, tuple[float, float, float, float]] = {
        "eyes": (0.18, 0.28, 0.82, 0.43),
        "mouth": (0.28, 0.62, 0.72, 0.78),
        "lower_face": (0.16, 0.50, 0.84, 0.92),
    }
    color = (0, 0, 0)

    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image {image_path}")

        write_image(args.output_dir / "baseline" / image_path.name, image)

        for condition, box in conditions.items():
            occluded = apply_box(image, box, color)
            write_image(args.output_dir / condition / image_path.name, occluded)

        rng = np.random.default_rng(args.seed + sum(image_path.name.encode("utf-8")))
        random_occluded = apply_random_boxes(
            image,
            rng=rng,
            count=args.random_box_count,
            side_fraction=args.random_box_side,
            color=color,
        )
        write_image(args.output_dir / "random_blocks" / image_path.name, random_occluded)

    print(f"Wrote {len(images)} images for 5 conditions under {args.output_dir}")


if __name__ == "__main__":
    main()
