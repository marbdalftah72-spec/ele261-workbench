# Drive Eligible Cluster — Packaging Manifest (modulo 13)

Provenance: Drive audit of 2026-12-23 examined 558 candidate units; 72 upload candidates collapse to about 38 independent eligible projects, 486 units were excluded with documented reasons, and 79 units were duplicates or older versions. No candidate was ready to upload as-is: each needs a README, a secret scan, a clean-clone run test, and removal of bulky data or weights.

## This cluster (indices 6, 19, 32, 45, 58, 71 of the 72 candidates)

| Index | Unit | Destination |
|---|---|---|
| 6 | ELE261_Source_Code_and_Documentation.zip | Merge into this repository (docs/ and src/) after unpacking and scanning |
| 19 | dataset_downloader.py | Inside its parent ML/CV project as tools/, never a standalone repo |
| 32 | NLP_Project_submission.zip | One new NLP repository after content verification |
| 45 | 14-qr-menu | Small web-tools repository, apps/qr-menu/ |
| 58 | 36-installment-calculator | Small web-tools repository, apps/installment-calculator/ |
| 71 | pc-159-booking-system.zip | Small web-tools repository, apps/booking-system/ (canonical booking model; clinic/salon/pitch/training/derma/repair are configuration variants, not separate repos) |

## ELE261 evaluation note

Casting defect dataset: 7,348 images. Custom CNN: 76.36%. MobileNetV2: 715/715 correct on that test split. Results are reported for the exact split used and are not a claim about other data.

## Packaging rules

- Additive only: existing content is never deleted.
- Datasets and weights are not committed; data/README.md explains how to obtain data.
- Every repository gets a descriptive About, topics, a README whose first screen states what it does and how to run it, and a tagged release once the quick start passes from a clean clone.
