#!/usr/bin/env bash
set -euo pipefail

export TORCHDYNAMO_DISABLE=1

python project21_deca_occlusion/repair_occlusions.py

for condition in eyes_repaired mouth_repaired lower_face_repaired random_blocks_repaired; do
  python demos/demo_reconstruct.py \
    -i "project21_deca_occlusion/inputs_repaired/${condition}" \
    -s "project21_deca_occlusion/results_repaired/${condition}" \
    --device cpu \
    --mac_cpu_safe True \
    --saveKpt True \
    --saveDepth False \
    --saveObj True \
    --saveImages False \
    --saveVis False \
    --render_orig False
done

python project21_deca_occlusion/evaluate_landmarks.py \
  --baseline-dir project21_deca_occlusion/results/baseline \
  --results-root project21_deca_occlusion/results_repaired \
  --output-csv project21_deca_occlusion/metrics/repaired_landmark_stability.csv \
  --conditions eyes_repaired mouth_repaired lower_face_repaired random_blocks_repaired

python project21_deca_occlusion/compare_repair_metrics.py
