"""Fast deterministic monocular relative depth prior with thread-safe in-memory caching (zero Swift/ONNX runtime dependency)."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import threading
from typing import Optional

import cv2
import numpy as np

from .vision_cli import run_vision_saliency_and_ocr

_CACHE_LOCK = threading.Lock()
_MAX_CACHE_ENTRIES = 16
_DEPTH_MEM_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()


def _cache_get(key: str) -> Optional[np.ndarray]:
    with _CACHE_LOCK:
        if key in _DEPTH_MEM_CACHE:
            _DEPTH_MEM_CACHE.move_to_end(key)
            return _DEPTH_MEM_CACHE[key].copy()
    return None


def _cache_put(key: str, val: np.ndarray) -> None:
    with _CACHE_LOCK:
        _DEPTH_MEM_CACHE[key] = val.copy()
        _DEPTH_MEM_CACHE.move_to_end(key)
        while len(_DEPTH_MEM_CACHE) > _MAX_CACHE_ENTRIES:
            _DEPTH_MEM_CACHE.popitem(last=False)


def _fast_visual_depth_prior(
    img_rgb: np.ndarray,
    precomputed_attn: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Blend vertical perspective horizon prior, Apple Vision saliency (if present), and local LAB contrast."""
    H, W = img_rgb.shape[:2]
    y_grad = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None] * np.ones((1, W), dtype=np.float32)

    if precomputed_attn is not None:
        attn = precomputed_attn.astype(np.float32)
        if attn.shape != (H, W):
            attn = cv2.resize(attn, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        attn, _ = run_vision_saliency_and_ocr(img_rgb)
    if attn is not None and attn.shape == (H, W) and float(attn.max()) > 0.05:
        fg = cv2.GaussianBlur(attn.astype(np.float32), (0, 0), sigmaX=max(3.0, 0.015 * min(H, W)))
        fg = np.clip(fg / max(float(np.percentile(fg, 98)), 1e-4), 0.0, 1.0)
        return np.clip(0.55 * fg + 0.45 * y_grad, 0.0, 1.0).astype(np.float32)

    # Pure OpenCV cross-platform fallback: lower-horizon + warm/high-contrast subject prominence
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border_med = np.median(
        np.vstack([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]),
        axis=0,
    )
    dist = np.linalg.norm(lab - border_med[None, None, :], axis=2)
    dist_sm = cv2.GaussianBlur(dist, (0, 0), sigmaX=max(3.0, 0.015 * min(H, W)))
    d_norm = np.clip(dist_sm / max(float(np.percentile(dist_sm, 98)), 1e-4), 0.0, 1.0)
    return np.clip(0.45 * d_norm + 0.55 * y_grad, 0.0, 1.0).astype(np.float32)


def compute_depth_anything_v2(
    img_rgb: np.ndarray,
    precomputed_attn: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute normalized relative depth map D in [0, 1] (0=far, 1=near) cleanly in-process."""
    H, W = img_rgb.shape[:2]
    h_sig = hashlib.sha256(img_rgb.tobytes() + f"{H}x{W}".encode()).hexdigest()[:16]
    if precomputed_attn is None:
        a_sig = "none"
    else:
        a_arr = np.ascontiguousarray(precomputed_attn, dtype=np.float32)
        a_sig = hashlib.blake2b(a_arr.tobytes() + f"{a_arr.shape}".encode(), digest_size=8).hexdigest()
    key = f"da2_{h_sig}_{W}x{H}_{a_sig}"
    cached = _cache_get(key)
    if cached is not None and cached.shape == (H, W):
        return cached.astype(np.float32)

    out = _fast_visual_depth_prior(img_rgb, precomputed_attn=precomputed_attn)
    _cache_put(key, out)
    return out
