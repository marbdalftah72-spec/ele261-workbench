# Casting / Industrial Defect Inspection — Model Card & Reproducibility Checklist

This document adds a transparent results-and-reproducibility layer to the
ELE 261 defect-detection workbench. It does not replace the existing
protocol: train on defect-free images only where the protocol requires it,
tune thresholds on the Validation split only, and open the Final Test split
once for reporting.

## Two related but distinct experiments — do not conflate them

| Track | Task | Data described in this repository / verified project record | Reported result |
|---|---|---|---|
| ELE 261 workbench (this repo) | Anomaly detection / unified evaluation | MVTec AD `metal_nut`, fixed split, Convolutional Autoencoder + PatchCore deliverables | See `unified_evaluation_protocol.md` and `evaluation.py` for the shared scoring rules |
| Casting classifier experiment | Binary image classification (defective vs. non-defective) | 7,348 casting images | Custom CNN: 76.36% accuracy; MobileNetV2 transfer learning: 715/715 correct on that test split |

> Interpretation note: 715/715 is a result on that specific test split, not a
> claim of perfect performance on unseen factories, lighting, cameras, or
> casting geometries. Report it with the split size every time.

## What a reviewer should be able to verify in under five minutes

1. **Problem and verdicts** — what counts as defective, and what action follows
   a PASS / REVIEW / FAIL decision in an inspection setting.
2. **Data provenance** — source, class counts, image size, split sizes, and
   whether near-duplicates can cross splits.
3. **Leakage controls** — augmentation on Train only; threshold and
   hyperparameters selected on Validation only; Test opened once.
4. **Baselines before transfer learning** — the Custom CNN result (76.36%)
   is the honest baseline that makes the MobileNetV2 result meaningful.
5. **Metrics beyond accuracy** — confusion matrix, precision, recall, F1,
   and false-negative rate. In quality inspection a missed defect usually
   costs more than a false alarm, so recall / false negatives must be
   reported explicitly, not hidden inside accuracy.
6. **Failure cases** — at least a small gallery of false positives and false
   negatives with a one-line hypothesis for each (lighting, texture,
   borderline defect, label noise).
7. **Reproduction command** — exact environment, seed, and one command per
   experiment (template below).

## Reproduction template (fill from the actual run, never from memory)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pinned versions from the real run
python evaluation.py --help       # shared scoring entry point in this repo
# Record for every run: git commit, dataset version/hash, seed,
# image size, augmentation list, epochs, optimizer, learning rate,
# threshold-selection split, and hardware.
```

## Results table template for future runs

| Model | Split | n | Accuracy | Precision | Recall | F1 | False negatives | Threshold source |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Custom CNN | Test | — | 76.36% (casting experiment) | — | — | — | — | Validation |
| MobileNetV2 | Test | 715 | 715/715 (casting experiment) | — | — | — | 0 on that split | Validation |
| PatchCore | Final Test | — | — | — | — | — | — | Validation |
| Convolutional Autoencoder | Final Test | — | — | — | — | — | — | Validation |

Empty cells are intentional: fill them only from a saved run artifact
(predictions file + evaluation output), never by estimation.

## Limitations to state plainly

- A single dataset / geometry does not prove factory generalization.
- Accuracy alone is insufficient under class imbalance or asymmetric costs.
- Thresholds tuned for one camera/lighting setup need recalibration before
  deployment elsewhere.
- No deployment, latency, or production claim is made in this document.

## Related repositories by the same author

- `ele261-patchcore-casting` — PatchCore anomaly detection (MVTec AD metal_nut)
- `streamlit-casting-dashboard` — threshold, precision/recall, and calibration dashboard
- `industrial-visual-inspection-platform` — defect heatmaps and PASS/REVIEW/FAIL verdicts
- `computer-vision-inspection-suite` — preprocessing, segmentation, and batch quality scoring
