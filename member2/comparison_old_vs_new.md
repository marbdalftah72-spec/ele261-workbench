# Comparison: Old vs New Dataset (Member 2)

Comparison between the original dataset package (single category) and
the enlarged multi-benchmark build. Both builds follow the **same
protocol**: fixed splits with seed 42, defect-free Train only,
256 × 256 unified image size, and the same Baseline / Enhanced
preprocessing variants.

## Headline comparison

| Measure | Old build | New build | Factor |
|---|---|---|---|
| Total images | 335 | 27,049 | **80.7×** |
| Categories | 1 | 42 | 42× |
| Train images | 220 | 19,138 | **87.0×** |
| Anomalous images | 93 | 4,379 | **47.1×** |
| Validation images | 59 | 4,078 | 69.1× |
| Final Test images | 56 | 3,833 | 68.4× |

## Old build

- Single category: MVTec AD `metal_nut`.
- 335 images total: 220 defect-free train images + a 115-image test pool
  (22 good + 93 defective; defect types bent, color, flip, scratch).
- Test pool split: Validation 59 / Final Test 56.

## New build

- Six sources, 42 categories, 27,049 images:
  VisA 10,821 / 12 · KolektorSDD2 3,337 / 1 · MVTec AD 5,354 / 15 ·
  BTAD 2,540 / 3 · MPDD 1,346 / 6 · MVTec LOCO 3,651 / 5.
- Splits: Train 19,138 / Validation 4,078 (1,914 normal + 2,164
  anomalous) / Final Test 3,833 (1,618 normal + 2,215 anomalous).
- 4,379 anomalous images, all with pixel-level ground truth.

## What stayed the same

- The same split protocol (seed 42, stratified, defect-free Train).
- The same preprocessing (Baseline / Enhanced, CLAHE + Gaussian).
- The same unified evaluation protocol and 9-field results format.
- The `metal_nut` category remains the project's fixed evaluation
  category for the final comparison of the two models.

## Deferred extensions

- **MVTec AD 2** is deferred (≈ 30.4 GB); adding it would bring the
  suite to **50 categories**.
- **Real-IAD** (≈ 151K images) is the Tier-3 path for a further scale-up,
  if the team decides the extra volume is worth the download and
  processing cost.
