"""Dependency-free evaluation metrics for industrial defect detection.

This module complements ``evaluation.py`` (the unified evaluation protocol
runner) with small, pure-Python helpers that can be unit-tested without
NumPy, scikit-learn, or any dataset on disk:

- confusion counts and precision / recall / F1 at a fixed threshold
- ROC-AUC from continuous scores (rank statistic, ties handled)
- average precision (step-wise, as in scikit-learn's default)
- Dice and IoU for binary masks given as flat iterables
- F1-optimal threshold selection on a validation split

Thresholds must be selected on validation data only and then frozen
before the final test split is evaluated once.  Nothing in this module
reads files, so the split discipline stays with the caller.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def _validate_pair(y_true: Sequence[int], scores: Sequence[float]) -> None:
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have the same length")
    if not y_true:
        raise ValueError("at least one sample is required")
    if any(label not in (0, 1) for label in y_true):
        raise ValueError("labels must be 0 or 1")


def confusion_counts(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> dict[str, int]:
    """Return tp/fp/fn/tn for binary labels."""
    _validate_pair(y_true, y_pred)
    if any(label not in (0, 1) for label in y_pred):
        raise ValueError("predictions must be 0 or 1")
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for truth, pred in zip(y_true, y_pred):
        if truth == 1 and pred == 1:
            counts["tp"] += 1
        elif truth == 0 and pred == 1:
            counts["fp"] += 1
        elif truth == 1 and pred == 0:
            counts["fn"] += 1
        else:
            counts["tn"] += 1
    return counts


def precision_recall_f1(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> dict[str, float]:
    """Precision, recall and F1; empty denominators yield 0.0."""
    counts = confusion_counts(y_true, y_pred)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """ROC-AUC via the Mann-Whitney rank statistic (average ranks for ties).

    Raises ValueError when only one class is present, mirroring the
    behaviour callers expect instead of silently returning a number.
    """
    _validate_pair(y_true, scores)
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC needs both classes present")

    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        average_rank = (i + j) / 2 + 1  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1

    rank_sum_pos = sum(rank for rank, label in zip(ranks, y_true) if label == 1)
    return (rank_sum_pos - positives * (positives + 1) / 2) / (
        positives * negatives
    )


def average_precision(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Step-wise average precision over thresholds sorted by score."""
    _validate_pair(y_true, scores)
    positives = sum(y_true)
    if positives == 0:
        raise ValueError("average precision needs at least one positive")

    pairs = sorted(zip(scores, y_true), key=lambda pair: pair[0], reverse=True)
    tp = fp = 0
    previous_recall = 0.0
    area = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            if pairs[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        area += precision * (recall - previous_recall)
        previous_recall = recall
        i = j
    return area


def dice_iou(
    y_true_mask: Iterable[int], y_pred_mask: Iterable[int]
) -> dict[str, float]:
    """Micro Dice and IoU over two flat binary masks.

    Two empty masks agree perfectly and return 1.0 for both scores.
    """
    truth = list(y_true_mask)
    pred = list(y_pred_mask)
    if len(truth) != len(pred):
        raise ValueError("masks must have the same number of pixels")
    if any(v not in (0, 1) for v in truth + pred):
        raise ValueError("mask values must be 0 or 1")
    intersection = sum(1 for a, b in zip(truth, pred) if a and b)
    truth_sum = sum(truth)
    pred_sum = sum(pred)
    union = truth_sum + pred_sum - intersection
    dice = (
        2 * intersection / (truth_sum + pred_sum)
        if truth_sum + pred_sum
        else 1.0
    )
    iou = intersection / union if union else 1.0
    return {"dice": dice, "iou": iou}


def best_f1_threshold(
    y_true: Sequence[int], scores: Sequence[float]
) -> tuple[float, float]:
    """Return (threshold, f1) maximising F1 with ``score >= threshold``.

    Intended for the validation split only; freeze the returned
    threshold before touching the final test split.
    """
    _validate_pair(y_true, scores)
    candidates = sorted(set(scores))
    candidates.insert(0, candidates[0] - 1e-12)
    best_threshold, best_f1 = candidates[0], -1.0
    for threshold in candidates:
        y_pred = [1 if score >= threshold else 0 for score in scores]
        f1 = precision_recall_f1(y_true, y_pred)["f1"]
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), f1
    return best_threshold, best_f1
