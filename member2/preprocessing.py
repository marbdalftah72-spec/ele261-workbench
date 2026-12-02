"""Preprocessing for ELE 261 — enlarged multi-benchmark dataset (Member 2).

The two project experiments, exactly as fixed by the project specification
(identical parameters to the original metal_nut package, now applied to
every source in the enlarged dataset):

  Baseline : Resize(256x256) -> ToTensor -> Normalize(ImageNet)
  Enhanced : CLAHE + Gaussian denoise on the native-resolution image
             BEFORE resizing, then the Baseline steps.

Exact fixed parameters:
  - target size: 256 x 256 (bilinear resize)
  - CLAHE: clipLimit=2.0, tileGridSize=(8,8), applied on the L channel of LAB
  - Gaussian denoise: kernel (5,5), sigmaX=0  (OpenCV auto sigma = 1.1)
  - Normalization: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)

Implementation note: this module is dependency-light (NumPy + Pillow, torch
only for the returned tensors) so it runs in environments without OpenCV.
The CLAHE below is a pure-NumPy implementation of the same fixed
parameters (per-tile clipped histogram equalization on the L channel with
bilinear interpolation between tile mappings); the Gaussian uses the
separable 5-tap kernel with sigma=1.1, which is the kernel OpenCV builds
for ksize=(5,5), sigmaX=0. Both reproduce the specified pipeline; the
parameters — the part the protocol fixes — are identical.

Augmentation is a SEPARATE function (augment_train_np). It is applied to
TRAIN-split images only, never to Validation / Final Test, and never to
masks' semantics beyond the identical geometric transform (this project's
augmentation is used for image-level training; pixel-supervised runs must
apply the same geometric draw to the mask — see dataset_description.md).
"""
import numpy as np
from PIL import Image

TARGET_SIZE = (256, 256)
IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
GAUSSIAN_KERNEL = (5, 5)
GAUSSIAN_SIGMA = 1.1  # OpenCV's auto sigma for ksize=5, sigmaX=0

PREPROCESSING_CONFIG = {
    "target_size": [256, 256],
    "resize_interpolation": "bilinear",
    "normalization": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()},
    "baseline": ["resize_256", "to_tensor", "normalize_imagenet"],
    "enhanced_extra": {
        "order": "before_resize",
        "clahe": {"clipLimit": CLAHE_CLIP_LIMIT, "tileGridSize": list(CLAHE_TILE_GRID),
                  "channel": "L of LAB"},
        "gaussian_denoise": {"kernel": list(GAUSSIAN_KERNEL), "sigmaX": 0},
    },
}
AUGMENTATION_CONFIG = {
    "scope": "train_split_only",
    "horizontal_flip_p": 0.5,
    "vertical_flip_p": 0.5,
    "rotation_degrees_uniform": [-15.0, 15.0],
    "brightness_jitter_uniform": [0.8, 1.2],
}


# --------------------------------------------------------------------------
# Colour space: RGB <-> 8-bit LAB (OpenCV scaling: L in [0,255], a/b +128)
# --------------------------------------------------------------------------
def _rgb_to_lab8(rgb):
    rgb = rgb.astype(np.float32) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = np.stack([
        lin[..., 0] * 0.4124 + lin[..., 1] * 0.3576 + lin[..., 2] * 0.1805,
        lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722,
        lin[..., 0] * 0.0193 + lin[..., 1] * 0.1192 + lin[..., 2] * 0.9505,
    ], axis=-1) / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L * 255.0 / 100.0, a + 128.0, b + 128.0], axis=-1)


def _lab8_to_rgb(lab):
    L = lab[..., 0] * 100.0 / 255.0
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    fy = (L + 16.0) / 116.0
    fx, fz = fy + a / 500.0, fy - b / 200.0
    def inv(t):
        return np.where(t ** 3 > 0.008856, t ** 3, (t - 16.0 / 116.0) / 7.787)
    xyz = np.stack([inv(fx) * 0.95047, inv(fy), inv(fz) * 1.08883], axis=-1)
    lin = np.stack([
        xyz[..., 0] * 3.2406 - xyz[..., 1] * 1.5372 - xyz[..., 2] * 0.4986,
        -xyz[..., 0] * 0.9689 + xyz[..., 1] * 1.8758 + xyz[..., 2] * 0.0415,
        xyz[..., 0] * 0.0557 - xyz[..., 1] * 0.2040 + xyz[..., 2] * 1.0570,
    ], axis=-1)
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.clip(lin, 0, None), 1 / 2.4) - 0.055)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# CLAHE on a single channel (pure NumPy, fixed spec parameters)
# --------------------------------------------------------------------------
def _clahe_channel(ch, clip_limit=CLAHE_CLIP_LIMIT, grid=CLAHE_TILE_GRID):
    h, w = ch.shape
    gy, gx = grid
    th, tw = (h + gy - 1) // gy, (w + gx - 1) // gx
    hp, wp = th * gy, tw * gx
    padded = np.pad(ch, ((0, hp - h), (0, wp - w)), mode="edge")
    tiles = padded.reshape(gy, th, gx, tw).transpose(0, 2, 1, 3).reshape(gy, gx, -1)
    luts = np.empty((gy, gx, 256), dtype=np.float32)
    n = tiles.shape[-1]
    clip = max(1.0, clip_limit * n / 256.0)
    for i in range(gy):
        for j in range(gx):
            hist = np.bincount(tiles[i, j], minlength=256).astype(np.float32)
            excess = np.maximum(hist - clip, 0).sum()
            hist = np.minimum(hist, clip) + excess / 256.0
            luts[i, j] = np.cumsum(hist) / n * 255.0
    ys = (np.arange(hp) + 0.5) / th - 0.5
    xs = (np.arange(wp) + 0.5) / tw - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, gy - 1); y1 = np.clip(y0 + 1, 0, gy - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, gx - 1); x1 = np.clip(x0 + 1, 0, gx - 1)
    wy = np.clip(ys - np.floor(ys), 0, 1)[:, None]; wx = np.clip(xs - np.floor(xs), 0, 1)[None, :]
    v = padded.astype(int)
    out = (luts[y0[:, None], x0[None, :], v] * (1 - wy) * (1 - wx) +
           luts[y0[:, None], x1[None, :], v] * (1 - wy) * wx +
           luts[y1[:, None], x0[None, :], v] * wy * (1 - wx) +
           luts[y1[:, None], x1[None, :], v] * wy * wx)
    return out[:h, :w]


def _gaussian_blur5(img, sigma=GAUSSIAN_SIGMA):
    ax = np.arange(5, dtype=np.float32) - 2
    k = np.exp(-(ax ** 2) / (2 * sigma ** 2)); k /= k.sum()
    out = img.astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim; pad[axis] = (2, 2)
        p = np.pad(out, pad, mode="reflect")
        if out.ndim == 3:
            acc = sum(k[i] * np.take(p, range(i, i + out.shape[axis]), axis=axis) for i in range(5))
        else:
            acc = sum(k[i] * np.take(p, range(i, i + out.shape[axis]), axis=axis) for i in range(5))
        out = acc
    return out


# --------------------------------------------------------------------------
# Public pipeline
# --------------------------------------------------------------------------
def enhance_np(rgb):
    """Enhanced stage on a native-resolution RGB uint8 array -> uint8 RGB."""
    lab = _rgb_to_lab8(rgb)
    lab[..., 0] = _clahe_channel(np.clip(lab[..., 0] + 0.5, 0, 255).astype(np.uint8))
    out = _lab8_to_rgb(lab).astype(np.float32)
    out = _gaussian_blur5(out)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def preprocess_np(img, preprocessing="baseline"):
    """RGB uint8 array (any size) -> float32 CHW (3,256,256), ImageNet-normalized."""
    if preprocessing == "enhanced":
        img = enhance_np(img)
    elif preprocessing != "baseline":
        raise ValueError(f"unknown preprocessing: {preprocessing!r} (baseline|enhanced)")
    pil = Image.fromarray(img).resize(TARGET_SIZE, Image.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1).astype(np.float32)


def preprocess_pil(img, preprocessing="baseline"):
    """PIL RGB image -> torch float tensor (3,256,256), normalized (project API)."""
    import torch
    return torch.from_numpy(preprocess_np(np.asarray(img.convert("RGB")), preprocessing))


def preprocess_mask(mask_img):
    """Ground-truth mask -> (256,256) float tensor in {0,1} (nearest resize)."""
    import torch
    m = mask_img.convert("L").resize(TARGET_SIZE, Image.NEAREST)
    return (torch.from_numpy(np.asarray(m, dtype=np.float32)) > 0).float()


def augment_train_np(img, rng=None):
    """TRAIN-ONLY augmentation on an RGB uint8 array -> uint8 array.

    Random horizontal flip (p=0.5), vertical flip (p=0.5), rotation uniform
    in [-15, +15] degrees, brightness jitter uniform in [0.8, 1.2].
    `rng` is a numpy RandomState/Generator for reproducibility (seed 42 in
    the project runs). NEVER call this on Validation / Final Test data.
    """
    rng = rng if rng is not None else np.random.default_rng(42)
    out = img
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.5:
        out = out[::-1]
    angle = float(rng.uniform(-15.0, 15.0))
    out = np.asarray(Image.fromarray(np.ascontiguousarray(out)).rotate(
        angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0)))
    factor = float(rng.uniform(0.8, 1.2))
    return np.clip(out.astype(np.float32) * factor + 0.5, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else None
    img = Image.open(p).convert("RGB") if p else Image.new("RGB", (700, 700), (128, 128, 128))
    for variant in ("baseline", "enhanced"):
        t = preprocess_pil(img, variant)
        print(variant, tuple(t.shape), t.dtype, f"min {t.min():.2f} max {t.max():.2f}")
    aug = augment_train_np(np.asarray(img), np.random.default_rng(42))
    print("augment", aug.shape, aug.dtype)
