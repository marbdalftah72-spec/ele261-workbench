"""Unit tests for src/evaluation_metrics.py (standard library only).

Run from the repository root:
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "src")
)

from evaluation_metrics import (  # noqa: E402
    average_precision,
    best_f1_threshold,
    confusion_counts,
    dice_iou,
    precision_recall_f1,
    roc_auc,
)


class TestBinaryMetrics(unittest.TestCase):
    def test_confusion_and_scores(self):
        y_true = [1, 1, 0, 0, 1]
        y_pred = [1, 0, 1, 0, 1]
        self.assertEqual(
            confusion_counts(y_true, y_pred),
            {"tp": 2, "fp": 1, "fn": 1, "tn": 1},
        )
        scores = precision_recall_f1(y_true, y_pred)
        self.assertAlmostEqual(scores["precision"], 2 / 3)
        self.assertAlmostEqual(scores["recall"], 2 / 3)
        self.assertAlmostEqual(scores["f1"], 2 / 3)

    def test_empty_denominators_are_zero(self):
        scores = precision_recall_f1([0, 0], [0, 0])
        self.assertEqual(scores, {"precision": 0.0, "recall": 0.0, "f1": 0.0})

    def test_invalid_labels_rejected(self):
        with self.assertRaises(ValueError):
            confusion_counts([0, 2], [0, 1])


class TestRankingMetrics(unittest.TestCase):
    def test_roc_auc_perfect_and_reversed(self):
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_roc_auc_ties(self):
        self.assertAlmostEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)

    def test_roc_auc_single_class_rejected(self):
        with self.assertRaises(ValueError):
            roc_auc([1, 1], [0.3, 0.4])

    def test_average_precision(self):
        self.assertAlmostEqual(
            average_precision([1, 0, 1], [0.9, 0.8, 0.7]), (1.0 + 2 / 3) / 2
        )


class TestMaskMetrics(unittest.TestCase):
    def test_dice_iou(self):
        result = dice_iou([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertAlmostEqual(result["dice"], 0.5)
        self.assertAlmostEqual(result["iou"], 1 / 3)

    def test_empty_masks_agree(self):
        self.assertEqual(dice_iou([0, 0], [0, 0]), {"dice": 1.0, "iou": 1.0})


class TestThresholdSelection(unittest.TestCase):
    def test_best_f1_threshold(self):
        threshold, f1 = best_f1_threshold(
            [0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9]
        )
        self.assertAlmostEqual(threshold, 0.6)
        self.assertAlmostEqual(f1, 1.0)


if __name__ == "__main__":
    unittest.main()
