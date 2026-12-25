"""Compress any cardstock stack to an exact Express, Standard, or Deluxe layer budget using Vision saliency-weighted quantization without truncating foreground layers."""
import cv2
import numpy as np

from .geom_ops import kmeans_deterministic
from .vision_cli import run_vision_saliency_and_ocr


def compute_saliency_and_ocr(img_rgb):
    """Run Apple Vision once and return (spatial_weights_1_to_4, raw_ocr_items)."""
    attn, ocr_items = run_vision_saliency_and_ocr(img_rgb)
    if attn is None or float(attn.std()) < 0.03:
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0) / 128.0
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((7, 7), np.uint8)).astype(np.float32) / 255.0
        attn = np.clip(0.6 * chroma + 0.4 * edges, 0.0, 1.0)
    return 1.0 + 3.0 * attn, ocr_items


def compute_saliency_weights(img_rgb, tmp_prefix=None):
    """Return spatial importance weights (1.0..4.0) from Apple Vision attention + chroma/edge fallback."""
    del tmp_prefix
    weights, _ = compute_saliency_and_ocr(img_rgb)
    return weights


def saliency_prequantize_rgb(img_rgb, K, weights, chroma_scale=1.0):
    """Run saliency-weighted true-CIELAB (L* in 0..100) k-means so vivid foreground accents survive small K budgets."""
    H, W = img_rgb.shape[:2]
    lab_u8 = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    # True CIELAB scaling: L* in [0, 100], a* and b* centered at 0 (fixes 6.5x OpenCV uint8 L-overweighting!)
    cs = float(chroma_scale)
    feat = np.column_stack([
        lab_u8[:, 0] * (100.0 / 255.0),
        (lab_u8[:, 1] - 128.0) * cs,
        (lab_u8[:, 2] - 128.0) * cs,
    ]).astype(np.float32)

    w_flat = weights.reshape(-1).astype(np.float64)
    w_flat = np.maximum(w_flat, 0.05)
    probs = w_flat / w_flat.sum()

    rng = np.random.default_rng(42)
    n_samp = min(12000, len(feat))
    idx = rng.choice(len(feat), size=n_samp, replace=False, p=probs)
    samples = feat[idx]

    n_unique = len(np.unique(np.round(samples, 1), axis=0))
    k_eff = max(1, min(int(K), len(samples), n_unique))
    if k_eff <= 1:
        return img_rgb.copy()

    centers_f = kmeans_deterministic(samples, k_eff, seed=42, max_iter=25, eps=0.5)

    d2 = ((feat[:, None, :] - centers_f[None, :, :]) ** 2).sum(axis=2)
    assign = np.argmin(d2, axis=1)
    centers_u8 = np.column_stack([
        np.clip(centers_f[:, 0] * (255.0 / 100.0), 0.0, 255.0),
        np.clip(centers_f[:, 1] / cs + 128.0, 0.0, 255.0),
        np.clip(centers_f[:, 2] / cs + 128.0, 0.0, 255.0),
    ])
    q_lab = centers_u8[assign].reshape(H, W, 3).astype(np.uint8)
    return cv2.cvtColor(q_lab, cv2.COLOR_LAB2RGB)


def _hex_to_lab(hx):
    hx = hx.lstrip("#")
    rgb = np.uint8([[[int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]]])
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


def compress_stack_to_budget(masks_b2f, colors_b2f, target_layers):
    """Greedily drop lowest-visual-impact interior layers until len == target_layers (never truncates front!)."""
    masks = list(masks_b2f)
    cols = list(colors_b2f)
    while len(masks) > target_layers and len(masks) > 2:
        n = len(masks)
        occ_above = np.zeros_like(masks[0], dtype=bool)
        vis_areas = [0] * n
        for k in range(n - 1, -1, -1):
            vis_areas[k] = int((masks[k] & (~occ_above)).sum())
            occ_above |= masks[k]

        labs = [_hex_to_lab(c) for c in cols]
        # Never drop L00 (base) or the frontmost layer (n - 1)
        best_k = 1
        best_cost = 1e18
        for k in range(1, n - 1):
            min_de = min(float(np.linalg.norm(labs[k] - labs[k - 1])), float(np.linalg.norm(labs[k] - labs[k + 1])))
            cost = vis_areas[k] * max(2.0, min_de)
            if cost < best_cost:
                best_cost = cost
                best_k = k
        masks.pop(best_k)
        cols.pop(best_k)
    return masks, cols


def _mean_de(img_a, img_b):
    if img_a.shape != img_b.shape:
        img_a = cv2.resize(img_a, (img_b.shape[1], img_b.shape[0]), interpolation=cv2.INTER_AREA)
    la = cv2.cvtColor(img_a, cv2.COLOR_RGB2LAB).astype(np.float32)
    lb = cv2.cvtColor(img_b, cv2.COLOR_RGB2LAB).astype(np.float32)
    return float(np.linalg.norm(la - lb, axis=2).mean())
