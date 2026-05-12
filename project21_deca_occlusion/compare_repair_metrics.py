#!/usr/bin/env python3
"""Compare occluded DECA metrics against inpaint-repaired DECA metrics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_metrics(path: Path) -> dict[str, dict[str, float]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return {row["condition"]: {key: float(value) for key, value in row.items() if key != "condition"} for row in reader}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--occluded-csv", default="project21_deca_occlusion/metrics/landmark_stability.csv", type=Path)
    parser.add_argument("--repaired-csv", default="project21_deca_occlusion/metrics/repaired_landmark_stability.csv", type=Path)
    parser.add_argument("--output-csv", default="project21_deca_occlusion/metrics/repair_improvement.csv", type=Path)
    args = parser.parse_args()

    occluded = read_metrics(args.occluded_csv)
    repaired = read_metrics(args.repaired_csv)
    rows = []

    for condition in ["eyes", "mouth", "lower_face", "random_blocks"]:
        repaired_condition = f"{condition}_repaired"
        occ = occluded[condition]
        rep = repaired[repaired_condition]
        delta_2d = occ["mean_2d_shift_px"] - rep["mean_2d_shift_px"]
        delta_3d = occ["mean_3d_shift"] - rep["mean_3d_shift"]
        rows.append(
            {
                "condition": condition,
                "occluded_mean_2d_shift": occ["mean_2d_shift_px"],
                "repaired_mean_2d_shift": rep["mean_2d_shift_px"],
                "improvement_2d": delta_2d,
                "improvement_2d_percent": 100.0 * delta_2d / occ["mean_2d_shift_px"],
                "occluded_mean_3d_shift": occ["mean_3d_shift"],
                "repaired_mean_3d_shift": rep["mean_3d_shift"],
                "improvement_3d": delta_3d,
                "improvement_3d_percent": 100.0 * delta_3d / occ["mean_3d_shift"],
            }
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote repair comparison to {args.output_csv}")
    for row in rows:
        print(
            f"{row['condition']}: 2D {row['improvement_2d_percent']:.1f}%, "
            f"3D {row['improvement_3d_percent']:.1f}%"
        )


if __name__ == "__main__":
    main()
