# Project Specification — Automated Industrial Defect Detection Using AI Models
**Course:** ELE 261 – Image Processing · **Team:** 5 members · **Target submission:** 11 December 2026
**Owner of this document:** Member 1 (Research, Final Dataset Selection & Unified Evaluation)
**Version:** 1.0 — 28 November 2026 (fixed before any training starts; changes only by team agreement)

---

## 1. Fixed Project Decisions

| Item | Fixed value |
|---|---|
| Dataset | MVTec AD (license: CC BY-NC-SA 4.0) |
| Category | `metal_nut` |
| Dataset size | Train: 220 defect-free images · Test pool: 115 images (22 good + 93 defective; defect types: bent, color, flip, scratch) · Native size 700×700 |
| Baseline model | Convolutional Autoencoder (reconstruction error) |
| Advanced model | PatchCore, implemented with the Anomalib library (feature memory bank) |
| Unified image size | 256 × 256 for **both** models and **both** preprocessing experiments |
| Random seed | 42 everywhere (splits, training, sampling) |
| Framework | PyTorch (+ Anomalib for PatchCore); versions pinned in `requirements.txt` |

## 2. Preprocessing Experiments (implemented by Member 2)

Two preprocessing variants are compared for **each** model (4 experiments total):

| Experiment ID | Model | Preprocessing |
|---|---|---|
| EXP1 | Autoencoder | Baseline |
| EXP2 | Autoencoder | Enhanced |
| EXP3 | PatchCore | Baseline |
| EXP4 | PatchCore | Enhanced |

- **Baseline Preprocessing:** Resize to 256×256 → tensor scaling → normalization (single fixed pipeline, identical for all experiments).
- **Enhanced Preprocessing:** Baseline pipeline **plus** image enhancement applied before resizing: CLAHE contrast enhancement and Gaussian denoising (exact parameters fixed and documented by Member 2 in `preprocessing_config` inside `dataset_description.md`).

## 3. Data Split Protocol (no test-set leakage)

1. **Train set:** the 220 defect-free training images only. No defective image is ever used in training.
2. **Test pool split:** the 115 test images are split into **Validation** and **Final Test** with a **stratified split by defect type** (each defect type and the `good` class are divided ≈ 50/50), seed = 42.
3. The exact assignment of every image is recorded in `dataset_manifest.csv` (image name → split) and never changes afterwards.
4. **Validation** is used only for: threshold selection and preliminary sanity checks.
5. **Final Test** is used **exactly once**, on 6 December, by Member 1, for the final unified evaluation. It must never be used to tune thresholds, hyperparameters, or preprocessing settings.

## 4. Unified Results File Format (9 fields — mandatory)

Every model run must produce a predictions file (CSV) with exactly these columns, in this order:

| # | Field | Meaning |
|---|---|---|
| 1 | `image_name` | Test image file name |
| 2 | `ground_truth_label` | Ground-truth label: `Normal` / `Defective` |
| 3 | `predicted_score` | Image-level anomaly score (continuous) |
| 4 | `predicted_label` | Final decision: `Normal` / `Defective` |
| 5 | `ground_truth_mask` | Path to the ground-truth mask (empty for good images) |
| 6 | `anomaly_map_path` | Path to the numeric pixel-level anomaly map (`.npy`) |
| 7 | `model_name` | `Autoencoder` / `PatchCore` |
| 8 | `preprocessing_type` | `Baseline` / `Enhanced` |
| 9 | `split_name` | `Validation` / `Final Test` |

**File naming:** `{model}_{preprocessing}_{split}_predictions.csv`
(e.g., `PatchCore_Enhanced_FinalTest_predictions.csv`).

**Anomaly maps:** stored as numeric arrays (`.npy`, float), **not** as coloured heatmap pictures. Before any pixel-level metric is computed, maps and ground-truth masks are resized to a common size (256×256). Original maps are kept unchanged.

## 5. Unified Evaluation Protocol (implemented by Member 1 in `evaluation.py`, delivered 3 December)

**Metrics — computed identically for both models:**
- **Image-level detection:** Image AUROC, Precision, Recall, F1-Score.
- **Pixel-level localization:** Pixel AUROC, IoU, Dice Score (AUPRO optional if time permits).
- **Computational performance:** mean inference time per image, with hardware and measurement settings documented.

**Threshold selection (unified rule):**
1. Thresholds are selected **on Validation only**, by maximizing the image-level F1-Score; the same rule applies to both models and both preprocessing variants.
2. If IoU/Dice need a binarization threshold for the anomaly maps, it is selected on Validation only, with the same rule for all experiments.
3. AUROC is always computed from the continuous anomaly scores (no threshold needed).
4. Final thresholds for every experiment are documented in the final results files.

**Fair-comparison factors (fixed across models):** same dataset and category, same splits, same image size, same ground-truth labels and masks, same metrics and computation rules, same hardware for inference-time measurement. The only intended variables are **model type** and **preprocessing type**.

## 6. Mandatory Deliverables per Model (Members 3 & 4 — due 5 December)

For **each** of the two preprocessing experiments:
1. `predictions.csv` in the unified 9-field format (§4).
2. Image-level anomaly scores.
3. Pixel-level numeric anomaly maps.
4. Ground-truth labels and masks linked to the predictions.
5. Preliminary evaluation results (using the shared `evaluation.py`).
6. Visual examples (heatmaps/overlays for presentation only — in addition to, never instead of, the numeric maps).
7. Runnable code + `requirements.txt` + `README`; for PatchCore also documentation of the backbone, feature layers, and memory-bank settings; for the Autoencoder the trained weights (`best_model.pth`) and training-loss plot.

A model is **not** considered finished when training ends — it must pass the sanity check and the preliminary unified evaluation.

## 7. Repository Structure

```
ip-defect-detection/
├── README.md
├── references.bib
├── project_specification.md
├── proposal.pdf
├── data/
│   ├── dataset_description.md
│   ├── dataset_manifest.csv
│   └── preprocessing.py / data_loader.py
├── models/
│   ├── autoencoder/        (Member 3)
│   └── patchcore/          (Member 4)
├── evaluation/
│   ├── evaluation.py       (shared script, Member 1)
│   └── unified_evaluation_protocol.md
├── results/
│   ├── predictions/        (9-field CSVs, §4 naming)
│   ├── anomaly_maps/
│   ├── metrics_summary.csv
│   ├── comparison_table.csv
│   └── error_analysis/
└── paper/                  (Member 5)
```

## 8. Timeline (internal deadlines)

| Date | Member 1 | Member 2 | Member 3 | Member 4 | Member 5 |
|---|---|---|---|---|---|
| 29 Nov | Final dataset decision delivered | Feasibility report on the candidate dataset | — | — | — |
| 30 Nov | Literature review, proposal draft, 9-field format fixed | Dataset preparation, split, data loader | — | — | — |
| 1 Dec | **proposal.pdf + this specification delivered** | Prepared dataset (Baseline & Enhanced) delivered | — | — | — |
| 2 Dec | Unified evaluation protocol prepared | Support if needed | Environment setup, Autoencoder starts | Environment setup, PatchCore starts | — |
| 3 Dec | **evaluation.py delivered to M3 & M4** | — | Training (Baseline & Enhanced) | Fitting + backbone/layers documentation | — |
| 4 Dec | Output-format compliance check | — | Outputs extraction, preliminary test | Outputs extraction, preliminary test | — |
| 5 Dec | Receives and verifies both models' outputs | — | Sanity check + preliminary evaluation delivered | Sanity check + preliminary evaluation delivered | IEEE template + references prepared |
| 6 Dec | **Final unified evaluation on Final Test + error analysis** | — | Support if needed | Support if needed | Receives final results |
| 7–9 Dec | Review support | Review of data section | Review of model section | Review of model section | Final paper + presentation |
| 10 Dec | Final QA | Final QA | Final QA | Final QA | Final QA |
| 11 Dec | **Submission** | | | | |

## 9. Rules of Scientific Integrity

1. No expected or literature numbers may be written in the paper as if they were our results; literature values are cited as literature values.
2. Final Test is never used for tuning of any kind (§3.5).
3. All experiments must be reproducible: fixed seed (42), documented settings, pinned library versions.
4. Files are uploaded to the shared repository at the end of each working day.
