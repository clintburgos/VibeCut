"""Optional macOS Apple Vision saliency & OCR CLI wrapper with deterministic cross-platform fallback."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

VISION_SALIENCY_CLI = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "bin",
    "vision_saliency_cli",
)

_VISION_CACHE_LOCK = threading.Lock()
_VISION_MAX_CACHE = 64
_VISION_MEM_CACHE: "OrderedDict[Tuple[str, str], Tuple[Optional[np.ndarray], List[Dict[str, Any]]]]" = OrderedDict()
_VISION_SUBPROCESS_CALLS = 0


def get_vision_subprocess_calls() -> int:
    """Return process-local count of actual Vision CLI subprocess invocations (for perf/memoization verification)."""
    with _VISION_CACHE_LOCK:
        return int(_VISION_SUBPROCESS_CALLS)


def reset_vision_cache() -> None:
    """Clear in-memory Vision CLI cache and reset diagnostic call counter."""
    global _VISION_SUBPROCESS_CALLS
    with _VISION_CACHE_LOCK:
        _VISION_MEM_CACHE.clear()
        _VISION_SUBPROCESS_CALLS = 0


def run_vision_saliency_and_ocr(
    img_rgb: np.ndarray,
    bin_path: Optional[str] = None,
    timeout: int = 25,
) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]]]:
    """Return optional [0,1] attention map and raw Vision OCR detections with thread-safe LRU memoization."""
    global _VISION_SUBPROCESS_CALLS
    cli = bin_path or VISION_SALIENCY_CLI
    if sys.platform != "darwin" or not os.path.isfile(cli):
        return None, []
    img_u8 = np.ascontiguousarray(img_rgb, dtype=np.uint8)
    H, W = img_u8.shape[:2]
    C = img_u8.shape[2] if img_u8.ndim >= 3 else 1
    sig = hashlib.sha256(img_u8.tobytes() + f"{H}x{W}x{C}".encode("ascii")).hexdigest()
    cache_key = (sig, os.path.abspath(cli))
    with _VISION_CACHE_LOCK:
        cached = _VISION_MEM_CACHE.get(cache_key)
        if cached is not None:
            _VISION_MEM_CACHE.move_to_end(cache_key)
            c_attn, c_items = cached
            return (c_attn.copy() if c_attn is not None else None), [dict(r) for r in c_items]

    with tempfile.TemporaryDirectory(prefix="cs_vis_") as td:
        p_in = os.path.join(td, "in.png")
        p_att = os.path.join(td, "att.png")
        p_js = os.path.join(td, "out.json")
        Image.fromarray(img_u8).save(p_in)
        try:
            with _VISION_CACHE_LOCK:
                _VISION_SUBPROCESS_CALLS += 1
            subprocess.run(
                [cli, p_in, p_att, p_js],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
            attn = None
            if os.path.isfile(p_att):
                am = cv2.imread(p_att, cv2.IMREAD_GRAYSCALE)
                if am is not None:
                    attn = cv2.resize(am, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            raw_items: List[Dict[str, Any]] = []
            if os.path.isfile(p_js):
                with open(p_js, "r", encoding="utf-8") as f:
                    data = json.load(f)
                raw_items = list(data.get("text_items", data.get("ocr", [])))
            with _VISION_CACHE_LOCK:
                _VISION_MEM_CACHE[cache_key] = (
                    attn.copy() if attn is not None else None,
                    [dict(r) for r in raw_items],
                )
                _VISION_MEM_CACHE.move_to_end(cache_key)
                while len(_VISION_MEM_CACHE) > _VISION_MAX_CACHE:
                    _VISION_MEM_CACHE.popitem(last=False)
            return attn, raw_items
        except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError, ValueError):
            return None, []


def run_vision_ocr_cli(
    img_rgb_or_path: Any,
    bin_path: Optional[str] = None,
    min_conf: float = 0.50,
    min_alnum_len: int = 2,
) -> List[Dict[str, Any]]:
    """Invoke macOS Vision CLI and return confidence-filtered OCR detections."""
    if isinstance(img_rgb_or_path, str):
        if not os.path.isfile(img_rgb_or_path):
            return []
        img_rgb = np.array(Image.open(img_rgb_or_path).convert("RGB"))
    else:
        img_rgb = np.asarray(img_rgb_or_path, dtype=np.uint8)
    _, raw_items = run_vision_saliency_and_ocr(img_rgb, bin_path=bin_path)
    out: List[Dict[str, Any]] = []
    for row in raw_items:
        txt = str(row.get("text", "")).strip()
        conf = float(row.get("confidence", 0.0))
        box = row.get("bbox", [0, 0, 0, 0])
        alnum = re.sub(r"[^A-Za-z0-9]", "", txt)
        bh = abs(float(box[3]) - float(box[1])) if len(box) == 4 else 0.0
        if conf < float(min_conf):
            continue
        if len(alnum) < int(min_alnum_len) and bh <= 0.15:
            continue
        out.append({"text": txt, "confidence": round(conf, 3), "bbox": [float(v) for v in box]})
    return out
