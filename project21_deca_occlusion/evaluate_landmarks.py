#!/usr/bin/env python3
"""Evaluate DECA output stability using saved 2D and 3D landmarks."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np


def load_landmarks(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    landmarks = np.loadtxt(path)
    if landmarks.ndim != 2 or landmarks.shape[0] == 0:
        raise ValueError(f"Unexpected landmark shape in {path}: {landmarks.shape}")
    return landmarks


def image_name_from_landmark(path: Path, suffix: str) -> str:
    name = path.name
    if not name.endswith(suffix):
        raise ValueError(f"Unexpected landmark filename: {path}")
    return name[: -len(suffix)]


def collect_landmarks(run_dir: Path, suffix: str) -> dict[str, Path]:
    return {
        image_name_from_landmark(path, suffix): path
        for path in sorted(run_dir.glob(f"*/*{suffix}"))
    }


def mean_l2(reference: np.ndarray, candidate: np.ndarray) -> float:
    if reference.shape != candidate.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} vs {candidate.shape}")
    dims = min(reference.shape[1], candidate.shape[1])
    return float(np.linalg.norm(reference[:, :dims] - candidate[:, :dims], axis=1).mean())


def summarize(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return (math.nan, math.nan, math.nan)
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0)), float(arr.max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", default="project21_deca_occlusion/results/baseline", type=Path)
    parser.add_argument("--results-root", default="project21_deca_occlusion/results", type=Path)
    parser.add_argument("--output-csv", default="project21_deca_occlusion/metrics/landmark_stability.csv", type=Path)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["eyes", "mouth", "lower_face", "random_blocks"],
        help="Result subdirectories to compare against the baseline run.",
    )
    args = parser.parse_args()

    baseline_2d = collect_landmarks(args.baseline_dir, "_kpt2d.txt")
    baseline_3d = collect_landmarks(args.baseline_dir, "_kpt3d.txt")
    if not baseline_2d or not baseline_3d:
        raise FileNotFoundError(
            f"No baseline landmark files found under {args.baseline_dir}. "
            "Run demo_reconstruct.py with --saveKpt True first."
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | float | int]] = []

    for condition in args.conditions:
        condition_dir = args.results_root / condition
        condition_2d = collect_landmarks(condition_dir, "_kpt2d.txt")
        condition_3d = collect_landmarks(condition_dir, "_kpt3d.txt")
        common = sorted(set(baseline_2d) & set(baseline_3d) & set(condition_2d) & set(condition_3d))

        shifts_2d: list[float] = []
        shifts_3d: list[float] = []
        for image_name in common:
            shifts_2d.append(mean_l2(load_landmarks(baseline_2d[image_name]), load_landmarks(condition_2d[image_name])))
            shifts_3d.append(mean_l2(load_landmarks(baseline_3d[image_name]), load_landmarks(condition_3d[image_name])))

        mean_2d, std_2d, max_2d = summarize(shifts_2d)
        mean_3d, std_3d, max_3d = summarize(shifts_3d)
        rows.append(
            {
                "condition": condition,
                "num_images": len(common),
                "mean_2d_shift_px": mean_2d,
                "std_2d_shift_px": std_2d,
                "max_2d_shift_px": max_2d,
                "mean_3d_shift": mean_3d,
                "std_3d_shift": std_3d,
                "max_3d_shift": max_3d,
            }
        )

    with args.output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote metrics to {args.output_csv}")
    for row in rows:
        print(
            f"{row['condition']}: n={row['num_images']}, "
            f"mean 2D={row['mean_2d_shift_px']:.3f}, mean 3D={row['mean_3d_shift']:.6f}"
        )


if __name__ == "__main__":
    main()
