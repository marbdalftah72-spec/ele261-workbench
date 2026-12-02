# Dataset Description — ELE 261 Industrial Defect Detection (Member 2)

Enlarged multi-benchmark dataset for the ELE 261 project. The dataset
combines six public anomaly-detection sources into one fixed, documented
build: **27,049 images in 42 categories**.

Split totals (fixed, seed 42): **Train 19,138 / Validation 4,078 /
Final Test 3,833**. Train contains defect-free images only. The
MVTec LOCO anomalous masks are merged: **993 merged masks from 1,246
files**.

## 1. Sources

| Source | Images | Categories | Notes |
|---|---|---|---|
| VisA | 10,821 | 12 | Multi-object anomaly detection; normal and anomalous images with pixel masks |
| KolektorSDD2 | 3,337 | 1 | Surface-defect images; defective images identified by mask content |
| MVTec AD | 5,354 | 15 | The project's reference benchmark; counted totals reproduce the published figures exactly; 1,258 masks |
| BTAD | 2,540 | 3 | Industrial inspection images; headline figure 2,830 counts images + masks |
| MPDD | 1,346 | 6 | Metal-parts defect images; 282 masks |
| MVTec LOCO | 3,651 | 5 | Logical anomalies; 993 anomalous merged masks from 1,246 files |
| **Total** | **27,049** | **42** | |

## 2. Structure and manifest

The build is described by `dataset_manifest.csv` (one row per image). Each
row records the image's source and category, the path to the image file
(`source_filepath`), the path to its ground-truth mask (`mask_file`, empty
for normal images), the label (`label`: 0 = normal, 1 = anomaly) and the
fixed split (`split`: Train / Validation / Final Test). The manifest is
the single source of truth for which image belongs to which split — it is
built once and never changes afterwards. All masks are binarized
(non-zero = defective pixel) when loaded.

## 3. Split protocol

- **Train (19,138 images):** defect-free images only, drawn from all six
  sources. No defective image is ever used in training.
- **Validation (4,078 images):** 1,914 normal + 2,164 anomalous. Used only
  for threshold selection and preliminary sanity checks.
- **Final Test (3,833 images):** 1,618 normal + 2,215 anomalous. Used
  exactly once, on 6 December, by Member 1, for the final unified
evaluation. It is never used to tune thresholds, hyperparameters, or
  preprocessing settings.
- Splits are stratified by source and category with random seed 42.
  KolektorSDD2 was rebuilt as 2,385 Train / 298 + 178 Validation /
  298 + 178 Final Test. For MVTec LOCO, 305 official validation-good
  images go to Validation.
- Total anomalous images: 4,379, all with pixel-level ground truth.

## 4. Preprocessing

Two fixed variants (see `preprocessing.py`, `PREPROCESSING_CONFIG`):

- **Baseline:** resize to 256 × 256 (bilinear) → tensor scaling →
  ImageNet normalization (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).
- **Enhanced:** CLAHE contrast enhancement (clipLimit 2.0,
  tileGridSize 8×8, on the L channel of LAB) + Gaussian denoising
  (kernel 5×5, sigmaX 0) applied to the native-resolution image **before**
  resizing, then the Baseline steps.

Ground-truth masks are resized to 256 × 256 with nearest-neighbour
interpolation and binarized. See `preprocessing.py` for the exact fixed
parameters in `preprocessing_config`.

## 5. Augmentation policy

Augmentation (`augment_train_np` in `preprocessing.py`: horizontal flip
p = 0.5, vertical flip p = 0.5, rotation uniform in [−15, +15] degrees,
brightness jitter uniform in [0.8, 1.2]) is applied to **Train-split
images only**, never to Validation or Final Test. The data loader
(`data_loader.py`) enforces this: requesting augmentation for any split
other than Train raises an error.

## 6. Extending this build

To add a new source: add its images and masks under the data root, append
rows to `dataset_manifest.csv` with the same columns, and rebuild the
splits with the same protocol (seed 42, stratified by source/category,
defect-free Train only). Do not modify the existing rows or the frozen
splits. Deferred extensions: MVTec AD 2 (≈ 30.4 GB, would bring the suite
to 50 categories) and Real-IAD (≈ 151K images) as a Tier-3 path.

## 7. Reproducibility notes

- Random seed 42 everywhere (splits, training, sampling).
- Unified image size 256 × 256 for both models and both preprocessing
  variants.
- The manifest, the preprocessing parameters and the split assignment are
  frozen before training starts; changes only by team agreement.
- Verified counts: 27,049 images / 42 categories; Train 19,138 /
  Validation 4,078 / Final Test 3,833; LOCO merged masks 993 from
  1,246 files. Full per-source exploration is in `exploration.md`.
