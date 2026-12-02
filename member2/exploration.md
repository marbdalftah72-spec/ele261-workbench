# Dataset Exploration — ELE 261 Enlarged Build (Member 2)

Exploration and verification of the six sources combined into the
enlarged dataset. All counts below were verified by direct inspection of
the downloaded data (image and mask files actually present on disk).

## Combined totals

- **27,049 images in 42 categories.**
- **Train 19,138** (defect-free only) / **Validation 4,078** (1,914 normal
  + 2,164 anomalous) / **Final Test 3,833** (1,618 normal + 2,215
  anomalous).
- **4,379 anomalous images in total, all with pixel-level ground truth.**

## 1. VisA — 10,821 images, 12 categories

The largest source in the build. Twelve object categories with normal
and anomalous images and pixel-level masks. All categories verified
present with their train/test splits intact.

## 2. KolektorSDD2 — 3,337 images, 1 category

Surface-defect images. Defective images were identified by mask
content: **356 defective** images (images whose mask is non-empty). The
original split was rebuilt for the unified protocol as **2,385 Train /
298 + 178 Validation / 298 + 178 Final Test** (2,385 + 476 + 476 = 3,337).

## 3. MVTec AD — 5,354 images, 15 categories

The project's reference benchmark. The counted totals reproduce the
published figures exactly, and **1,258 masks** were counted. The
`metal_nut` category of this source is the project's fixed evaluation
category (220 defect-free train images; 115 test images: 22 good +
93 defective).

## 4. BTAD — 2,540 images, 3 categories

Industrial inspection images in three categories. The headline figure
**2,830 counts images + masks** (2,540 images plus their mask files).

## 5. MPDD — 1,346 images, 6 categories

Metal-parts defect images in six categories, with **282 masks**.

## 6. MVTec LOCO — 3,651 images, 5 categories

Logical-anomaly dataset in five categories. Anomalous masks are stored
per defect instance, so they were merged into one mask per image:
**993 anomalous merged masks from 1,246 files**. The **305 official
validation-good** images go to the Validation split.

## Summary table

| Source | Images | Categories |
|---|---|---|
| VisA | 10,821 | 12 |
| KolektorSDD2 | 3,337 | 1 |
| MVTec AD | 5,354 | 15 |
| BTAD | 2,540 | 3 |
| MPDD | 1,346 | 6 |
| MVTec LOCO | 3,651 | 5 |
| **Total** | **27,049** | **42** |

The full per-image assignment (source, category, file path, mask path,
label, split) is recorded in `dataset_manifest.csv`. See
`dataset_description.md` for the split protocol and preprocessing.
