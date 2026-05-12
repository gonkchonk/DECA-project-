#!/usr/bin/env python3
"""Create a contact sheet comparing original, occluded, and repaired inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def label_image(image: np.ndarray, label: str) -> np.ndarray:
    output = image.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 28), (255, 255, 255), thickness=-1)
    cv2.putText(output, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return output


def load_tile(path: Path, tile_size: int, label: str) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.resize(image, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    return label_image(image, label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default="project21_deca_occlusion/inputs", type=Path)
    parser.add_argument("--repaired-root", default="project21_deca_occlusion/inputs_repaired", type=Path)
    parser.add_argument("--output", default="project21_deca_occlusion/figures/repair_contact_sheet.jpg", type=Path)
    parser.add_argument("--image-name", default="IMG_0392_inputs.jpg")
    parser.add_argument("--tile-size", default=224, type=int)
    args = parser.parse_args()

    rows = []
    for condition in ["eyes", "mouth", "lower_face", "random_blocks"]:
        row = [
            load_tile(args.input_root / "baseline" / args.image_name, args.tile_size, "baseline"),
            load_tile(args.input_root / condition / args.image_name, args.tile_size, condition),
            load_tile(args.repaired_root / f"{condition}_repaired" / args.image_name, args.tile_size, f"{condition}_repaired"),
        ]
        rows.append(np.concatenate(row, axis=1))

    sheet = np.concatenate(rows, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise RuntimeError(f"Failed to write {args.output}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
