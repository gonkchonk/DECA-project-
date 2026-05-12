#!/usr/bin/env bash
set -euo pipefail

export TORCHDYNAMO_DISABLE=1

python project21_deca_occlusion/generate_occlusions.py

for condition in baseline eyes mouth lower_face random_blocks; do
  python demos/demo_reconstruct.py \
    -i "project21_deca_occlusion/inputs/${condition}" \
    -s "project21_deca_occlusion/results/${condition}" \
    --device cpu \
    --mac_cpu_safe True \
    --saveKpt True \
    --saveDepth False \
    --saveObj True \
    --saveImages False \
    --saveVis False \
    --render_orig False
done

python project21_deca_occlusion/evaluate_landmarks.py
