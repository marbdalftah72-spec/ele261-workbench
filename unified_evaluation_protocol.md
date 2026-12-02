# Unified Evaluation Protocol — ELE 261 Project
**Owner:** Member 1 · **Companion script:** `evaluation.py` · **Version:** 1.0 — 28 November 2026
**Binding for:** Member 3 (Autoencoder) and Member 4 (PatchCore), for both preprocessing experiments.

## 1. Inputs
- One predictions CSV per experiment, in the mandatory 9-field format defined in `project_specification.md` §4, named `{model}_{preprocessing}_{split}_predictions.csv`.
- Numeric anomaly maps (`.npy`) and ground-truth masks, at paths relative to the data root, exactly as referenced in the CSV.
- Files with mixed model/preprocessing/split, missing columns, or missing map/mask files are rejected by the script.

## 2. Threshold selection (Validation only)
1. Run `evaluation.py select-thresholds` on the experiment's **Validation** predictions.
2. The image-level threshold is the anomaly-score value that maximizes the **image-level F1-score** on Validation (decision rule: score ≥ threshold → Defective).
3. The anomaly-map binarization threshold is chosen on Validation by maximizing the **global (micro) Dice** over the defective validation images.
4. The script **refuses** to select thresholds on any split other than Validation.
5. The chosen thresholds, with the Validation F1 and Dice at those thresholds, are saved to a JSON file per experiment and documented in the final report. Thresholds are then **frozen**.

## 3. Final evaluation (Final Test, once)
1. Run `evaluation.py evaluate` on the **Final Test** predictions with the frozen threshold file of the same experiment (the script verifies that model and preprocessing match).
2. Final Test is evaluated **exactly once**, on 6 December, by Member 1. It is never used to adjust thresholds, hyperparameters, or preprocessing.

## 4. Metric definitions (identical for all experiments)
| Metric | Definition |
|---|---|
| Image AUROC | ROC AUC of ground-truth labels vs. continuous image-level anomaly scores (threshold-free) |
| Precision / Recall / F1 | At the frozen image threshold selected in §2 |
| Pixel AUROC | ROC AUC over all pixels of the split: ground-truth masks vs. continuous anomaly maps (threshold-free) |
| IoU | Global (micro): total intersection ÷ total union over all pixels of the split, maps binarized at the frozen map threshold |
| Dice | Global (micro): 2 × total intersection ÷ (total predicted + total ground-truth pixels), same binarization |
| Inference time | Mean per-image inference time, measured and reported by each model member with the hardware documented (not computed by this script) |

If an anomaly map and its mask differ in size, the map is resized to the mask size (bilinear) for metric computation only; original files are never modified.

## 5. Outputs
- Per experiment: one `metrics_*.csv` row (model, preprocessing, split, n images, thresholds used, all metrics of §4 except inference time).
- Member 1 merges the four experiments into `metrics_summary.csv` and `comparison_table.csv` for the final paper, and performs the error analysis (false positives / false negatives with images and maps, hardest defect types, and cases where the two models disagree).

## 6. Worked verification
The script was verified before delivery on synthetic data with hand-computed answers: threshold selection returned the exact F1-optimal threshold (0.45, F1 = 1.0), and the evaluation reproduced hand-computed Image AUROC (1.0), IoU (7/9 = 0.778) and micro Dice (14/16 = 0.875) exactly. The Final-Test threshold-selection guard was also tested and refuses as specified in §2.4.
