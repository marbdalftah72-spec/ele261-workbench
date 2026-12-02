#!/usr/bin/env python3
"""
evaluation.py — Shared unified evaluation script (Member 1)
ELE 261 Image Processing Project: Automated Industrial Defect Detection.

Implements the Unified Evaluation Protocol (see project_specification.md §5):

  * Input  : predictions CSV files in the mandatory 9-field format
             (image_name, ground_truth_label, predicted_score, predicted_label,
              ground_truth_mask, anomaly_map_path, model_name,
              preprocessing_type, split_name)
  * Thresholds are selected on the Validation split ONLY, by maximizing the
    image-level F1-score (same rule for every model / preprocessing variant).
    A separate anomaly-map binarization threshold is selected on Validation
    by maximizing the mean Dice score.
  * Final Test is evaluated ONCE with the frozen thresholds.
  * Metrics: Image AUROC, Precision, Recall, F1 (image level);
             Pixel AUROC, IoU, Dice (pixel level).
  * AUROC is always computed from the continuous anomaly scores.

Usage:
  # 1) Select thresholds on Validation predictions of ONE experiment:
  python evaluation.py select-thresholds \
      --pred PatchCore_Baseline_Validation_predictions.csv \
      --data-root . --out thresholds_patchcore_baseline.json

  # 2) Evaluate Final Test predictions with frozen thresholds:
  python evaluation.py evaluate \
      --pred PatchCore_Baseline_FinalTest_predictions.csv \
      --thresholds thresholds_patchcore_baseline.json \
      --data-root . --out metrics_patchcore_baseline.csv

Anomaly maps must be numeric .npy arrays. Ground-truth masks may be .npy
arrays or image files (png/jpg/...); they are binarized with (> 0).
If a map and its mask differ in size, the map is resized to the mask size
(bilinear) before pixel metrics — the original map file is never modified.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

REQUIRED_COLUMNS = [
    "image_name", "ground_truth_label", "predicted_score", "predicted_label",
    "ground_truth_mask", "anomaly_map_path", "model_name",
    "preprocessing_type", "split_name",
]


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def load_predictions(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        fail(f"{path}: file has no data rows")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        fail(f"{path}: missing required columns: {missing}")
    return rows


def experiment_key(rows, path):
    keys = {(r["model_name"], r["preprocessing_type"], r["split_name"]) for r in rows}
    if len(keys) != 1:
        fail(f"{path}: mixed model/preprocessing/split in one file: {keys}")
    return keys.pop()


def labels_and_scores(rows):
    y = np.array([1 if r["ground_truth_label"].strip().lower() == "defective" else 0
                  for r in rows], dtype=int)
    s = np.array([float(r["predicted_score"]) for r in rows], dtype=float)
    return y, s


def binary_metrics(y, yhat):
    tp = int(((y == 1) & (yhat == 1)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def best_f1_threshold(y, s):
    """Threshold (score >= t -> Defective) maximizing F1 on the given split."""
    candidates = np.unique(s)
    candidates = np.concatenate(([candidates.min() - 1e-12], candidates))
    best_t, best_f1 = float(candidates[0]), -1.0
    for t in candidates:
        _, _, f1 = binary_metrics(y, (s >= t).astype(int))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


def load_mask(path):
    if path.lower().endswith(".npy"):
        m = np.load(path)
    else:
        from PIL import Image
        m = np.array(Image.open(path).convert("L"))
    return (m > 0).astype(np.uint8)


def load_map(path, target_shape):
    m = np.load(path).astype(np.float64)
    if m.shape != target_shape:
        from PIL import Image
        img = Image.fromarray(m.astype(np.float32))
        img = img.resize((target_shape[1], target_shape[0]), Image.BILINEAR)
        m = np.array(img, dtype=np.float64)
    return m


def iter_maps_masks(rows, data_root):
    """Yield (anomaly_map, mask) for every row that has a mask (defective),
    and (anomaly_map, zero_mask) is NOT yielded for good images here;
    pixel AUROC uses all rows via iter_all_maps."""
    for r in rows:
        mask_rel = (r["ground_truth_mask"] or "").strip()
        map_rel = (r["anomaly_map_path"] or "").strip()
        if not map_rel:
            continue
        map_path = os.path.join(data_root, map_rel)
        if not os.path.exists(map_path):
            fail(f"anomaly map not found: {map_path}")
        if mask_rel:
            mask_path = os.path.join(data_root, mask_rel)
            if not os.path.exists(mask_path):
                fail(f"ground-truth mask not found: {mask_path}")
            mask = load_mask(mask_path)
        else:
            # good image: mask shape taken from the map itself
            mask = np.zeros(np.load(map_path).shape, dtype=np.uint8)
        yield load_map(map_path, mask.shape), mask


def global_dice(maps_masks, t):
    """Micro (dataset-level) Dice over all pixels — the single Dice
    definition used everywhere in this protocol."""
    inter = ps = ms = 0
    for m, mask in maps_masks:
        pred = (m >= t).astype(np.uint8)
        inter += int((pred & mask).sum())
        ps += int(pred.sum())
        ms += int(mask.sum())
    denom = ps + ms
    return 2 * inter / denom if denom else 1.0


def best_dice_threshold(maps_masks):
    all_vals = np.unique(np.concatenate([m.ravel() for m, _ in maps_masks])) \
        if maps_masks else np.array([0.0])
    # candidate thresholds: quantiles keep this fast on large maps
    qs = np.quantile(all_vals, np.linspace(0, 1, 101))
    candidates = np.unique(qs)
    best_t, best_d = float(candidates[0]), -1.0
    for t in candidates:
        d = global_dice(maps_masks, float(t))
        if d > best_d:
            best_d, best_t = d, float(t)
    return best_t, best_d


def cmd_select_thresholds(args):
    rows = load_predictions(args.pred)
    model, pre, split = experiment_key(rows, args.pred)
    if split.lower() != "validation":
        fail("thresholds may only be selected on the Validation split "
             f"(this file is '{split}')")
    y, s = labels_and_scores(rows)
    img_t, val_f1 = best_f1_threshold(y, s)
    maps_masks = list(iter_maps_masks(rows, args.data_root))
    defective_pairs = [(m, mk) for m, mk in maps_masks if mk.sum() > 0]
    map_t, val_dice = best_dice_threshold(defective_pairs) if defective_pairs else (None, None)
    out = {
        "model_name": model, "preprocessing_type": pre,
        "selected_on": "Validation",
        "image_threshold": img_t, "validation_f1_at_threshold": val_f1,
        "map_threshold": map_t, "validation_global_dice_at_threshold": val_dice,
        "n_validation_images": len(rows),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"Thresholds written to {args.out}")


def cmd_evaluate(args):
    from sklearn.metrics import roc_auc_score
    rows = load_predictions(args.pred)
    model, pre, split = experiment_key(rows, args.pred)
    with open(args.thresholds, encoding="utf-8") as f:
        th = json.load(f)
    if th["model_name"] != model or th["preprocessing_type"] != pre:
        fail("threshold file does not match this experiment "
             f"({th['model_name']}/{th['preprocessing_type']} vs {model}/{pre})")
    img_t = float(th["image_threshold"])
    map_t = th["map_threshold"]

    y, s = labels_and_scores(rows)
    yhat = (s >= img_t).astype(int)
    precision, recall, f1 = binary_metrics(y, yhat)
    image_auroc = float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None

    maps_masks = list(iter_maps_masks(rows, args.data_root))
    pixel_auroc = iou = dice = None
    if maps_masks:
        all_maps = np.concatenate([m.ravel() for m, _ in maps_masks])
        all_masks = np.concatenate([mk.ravel() for _, mk in maps_masks])
        if len(np.unique(all_masks)) == 2:
            pixel_auroc = float(roc_auc_score(all_masks, all_maps))
        if map_t is not None:
            inters = us = ps = ms = 0
            for m, mk in maps_masks:
                pred = (m >= float(map_t)).astype(np.uint8)
                inters += int((pred & mk).sum())
                us += int((pred | mk).sum())
                ps += int(pred.sum())
                ms += int(mk.sum())
            iou = inters / us if us else 1.0
            dice = 2 * inters / (ps + ms) if (ps + ms) else 1.0

    result = {
        "model_name": model, "preprocessing_type": pre, "split_name": split,
        "n_images": len(rows), "image_threshold": img_t, "map_threshold": map_t,
        "image_auroc": image_auroc, "precision": precision, "recall": recall,
        "f1_score": f1, "pixel_auroc": pixel_auroc, "iou": iou, "dice": dice,
    }
    fields = list(result.keys())
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(result)
    print(json.dumps(result, indent=2))
    print(f"Metrics written to {args.out}")


def main():
    p = argparse.ArgumentParser(description="Unified evaluation (ELE 261 project)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("select-thresholds")
    p1.add_argument("--pred", required=True)
    p1.add_argument("--data-root", default=".")
    p1.add_argument("--out", required=True)
    p1.set_defaults(fn=cmd_select_thresholds)

    p2 = sub.add_parser("evaluate")
    p2.add_argument("--pred", required=True)
    p2.add_argument("--thresholds", required=True)
    p2.add_argument("--data-root", default=".")
    p2.add_argument("--out", required=True)
    p2.set_defaults(fn=cmd_evaluate)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
