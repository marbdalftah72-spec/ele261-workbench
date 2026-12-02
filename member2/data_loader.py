"""Unified data loader for the enlarged ELE 261 dataset (Member 2).

Reads dataset_manifest.csv (built by build_manifest.py) and yields
(image, mask, label, category) items for either preprocessing variant:

  image    : torch float tensor (3, 256, 256), ImageNet-normalized
  mask     : torch float tensor (256, 256) in {0, 1}; all-zero for normal
             images (no mask file); VisA multi-class masks are binarized
  label    : 0 = normal, 1 = anomaly
  category : e.g. "visa/candle", "kolektorsdd2/kolektorsdd2"

Augmentation (preprocessing.augment_train_np) is applied only when the
loader is constructed with split="Train" AND augment=True — requesting it
for Validation / Final Test raises, by protocol design.
"""
import csv, os
import numpy as np
from PIL import Image

import preprocessing as P

IP_ROOT = os.path.expanduser("~/workspace/ip_project")
DEFAULT_MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_manifest.csv")


def load_manifest(path=DEFAULT_MANIFEST):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class UnifiedDataset:
    def __init__(self, split=None, variant="baseline", augment=False,
                 manifest=DEFAULT_MANIFEST, root=IP_ROOT, seed=42):
        if variant not in ("baseline", "enhanced"):
            raise ValueError(f"unknown variant: {variant!r}")
        if augment and split != "Train":
            raise ValueError("augmentation is TRAIN-split only (protocol)")
        self.rows = [r for r in load_manifest(manifest) if split is None or r["split"] == split]
        self.variant, self.augment, self.root = variant, augment, root
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["source_filepath"])).convert("RGB")
        arr = np.asarray(img)
        if self.augment:
            arr = P.augment_train_np(arr, self.rng)
        image = P.preprocess_pil(Image.fromarray(arr), self.variant)
        if r["mask_file"]:
            mask = P.preprocess_mask(Image.open(os.path.join(self.root, r["mask_file"])))
        else:
            import torch
            mask = torch.zeros(P.TARGET_SIZE, dtype=torch.float32)
        return image, mask, int(r["label"]), f"{r['source']}/{r['category']}"

    def iter_batches(self, batch_size=8, shuffle=False, seed=42):
        import torch
        idx = list(range(len(self)))
        if shuffle:
            random.Random(seed).shuffle(idx)
        for s in range(0, len(idx), batch_size):
            items = [self[i] for i in idx[s:s + batch_size]]
            yield (torch.stack([it[0] for it in items]),
                   torch.stack([it[1] for it in items]),
                   [it[2] for it in items], [it[3] for it in items])


import random  # noqa: E402  (used by iter_batches)

if __name__ == "__main__":
    from collections import Counter
    for split in ("Train", "Validation", "Final Test"):
        ds = UnifiedDataset(split=split)
        print(split, "items:", len(ds), Counter(r["label"] for r in ds.rows))
    for variant in ("baseline", "enhanced"):
        ds = UnifiedDataset(split="Validation", variant=variant)
        imgs, masks, labels, cats = next(ds.iter_batches(batch_size=8))
        print(variant, "batch images", tuple(imgs.shape), imgs.dtype,
              "| masks", tuple(masks.shape), "| labels", labels, "| cats", cats[:3], "...")
    ds = UnifiedDataset(split="Train", augment=True)
    img, mask, label, cat = ds[0]
    print("train+augment item:", tuple(img.shape), tuple(mask.shape), label, cat)
