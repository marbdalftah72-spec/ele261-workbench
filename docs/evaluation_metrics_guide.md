# Evaluation metrics guide

`evaluation.py` at the repository root is the unified evaluation runner for
the ELE 261 industrial defect detection project. It reads prediction CSV
files in the mandatory nine-field format, selects thresholds on the
validation split only, freezes them, and evaluates the final test split
once.

`src/evaluation_metrics.py` adds the same core metrics as small,
dependency-free functions (Python standard library only), so they can be
unit-tested and reused in notebooks or scripts without NumPy or
scikit-learn:

| Function | Purpose |
| --- | --- |
| `confusion_counts` | tp / fp / fn / tn for binary labels |
| `precision_recall_f1` | precision, recall and F1 at a fixed threshold |
| `roc_auc` | ROC-AUC from continuous scores, ties handled by average ranks |
| `average_precision` | step-wise average precision |
| `dice_iou` | micro Dice and IoU over flat binary masks |
| `best_f1_threshold` | F1-optimal threshold for a validation split |

## Split discipline

1. Select the image-level threshold on validation predictions only, by
   maximising F1 (`best_f1_threshold`).
2. Select the anomaly-map binarisation threshold on validation only, by
   maximising Dice.
3. Freeze both thresholds.
4. Evaluate the final test split once with the frozen thresholds.
   AUROC is always computed from the continuous anomaly scores, never
   from binarised predictions.

## Running the tests

```bash
python -m unittest discover -s tests -v
```

The tests cover perfect and reversed ranking, tied scores, empty masks,
empty precision/recall denominators, and rejection of invalid labels and
single-class ROC-AUC input.
