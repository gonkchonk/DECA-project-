# Project 21: DECA Occlusion Robustness

This folder contains a local, MacBook-friendly project pipeline for topic #21,
Face Reconstruction with DECA.

## Project Question

How robust is DECA face reconstruction when different facial regions are
synthetically occluded?

## What Counts as the Required Work

- Baseline reproduction: run DECA reconstruction on the original images.
- Extension: generate controlled occlusion variants of the same images.
- Evaluation: compare baseline and occluded runs using saved 2D/3D landmark
  displacement, plus visual examples.

## 1. Generate Inputs

```bash
python project21_deca_occlusion/generate_occlusions.py \
  --input-dir TestSamples/examples \
  --output-dir project21_deca_occlusion/inputs
```

This creates:

- `baseline`
- `eyes`
- `mouth`
- `lower_face`
- `random_blocks`

## 2. Run DECA

Run each condition on CPU:

```bash
python demos/demo_reconstruct.py \
  -i project21_deca_occlusion/inputs/baseline \
  -s project21_deca_occlusion/results/baseline \
  --device cpu \
  --mac_cpu_safe True \
  --saveKpt True \
  --saveDepth False \
  --saveObj True \
  --saveImages False \
  --saveVis False \
  --render_orig False

python demos/demo_reconstruct.py \
  -i project21_deca_occlusion/inputs/eyes \
  -s project21_deca_occlusion/results/eyes \
  --device cpu \
  --mac_cpu_safe True \
  --saveKpt True \
  --saveDepth False \
  --saveObj True \
  --saveImages False \
  --saveVis False \
  --render_orig False

python demos/demo_reconstruct.py \
  -i project21_deca_occlusion/inputs/mouth \
  -s project21_deca_occlusion/results/mouth \
  --device cpu \
  --mac_cpu_safe True \
  --saveKpt True \
  --saveDepth False \
  --saveObj True \
  --saveImages False \
  --saveVis False \
  --render_orig False

python demos/demo_reconstruct.py \
  -i project21_deca_occlusion/inputs/lower_face \
  -s project21_deca_occlusion/results/lower_face \
  --device cpu \
  --mac_cpu_safe True \
  --saveKpt True \
  --saveDepth False \
  --saveObj True \
  --saveImages False \
  --saveVis False \
  --render_orig False

python demos/demo_reconstruct.py \
  -i project21_deca_occlusion/inputs/random_blocks \
  -s project21_deca_occlusion/results/random_blocks \
  --device cpu \
  --mac_cpu_safe True \
  --saveKpt True \
  --saveDepth False \
  --saveObj True \
  --saveImages False \
  --saveVis False \
  --render_orig False
```

## 3. Compute Metrics

```bash
python project21_deca_occlusion/evaluate_landmarks.py
```

The output table is written to:

```text
project21_deca_occlusion/metrics/landmark_stability.csv
```

## 4. Optional Repair Improvement

To test whether simple preprocessing improves occlusion robustness, run:

```bash
./project21_deca_occlusion/run_repair_experiment.sh
```

This detects synthetic black occlusions, repairs them with OpenCV inpainting,
runs DECA again, and writes:

```text
project21_deca_occlusion/metrics/repaired_landmark_stability.csv
project21_deca_occlusion/metrics/repair_improvement.csv
```

## 5. Report Mapping

- Introduction: single-image 3D face reconstruction and why occlusion
  robustness matters.
- Related Works: DECA, FLAME, 3DMM reconstruction, face alignment under
  occlusion.
- Data: DECA sample images and synthetic occlusion variants.
- Methods: baseline DECA inference, occlusion generation, and optional
  inpainting-based occlusion repair.
- Innovation: controlled occlusion stress test for DECA plus a lightweight
  preprocessing improvement.
- Experiments and Results: visual grids plus the landmark stability and repair
  improvement CSV files.
- Limitations: small sample size, synthetic occlusions, CPU inference, no model
  retraining.
- Conclusion: identify which occlusion condition causes the largest
  reconstruction shift.
