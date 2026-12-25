"""Theory E: Contour-offset depth stacking + sub-layer seam sealing ConverterBackend."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from vendor.py.converters import V8PeelHardenedConverter
from vendor.py.geom_ops import _keep_largest_cc


def _seal_interior_seams(
    masks_b2f: List[np.ndarray],
    ppm: float,
    seam_mm: float = 0.65,
) -> List[np.ndarray]:
    """Dilate each interior layer slightly ONLY underneath overlapping front layers to close seam slits."""
    out = [m.copy() for m in masks_b2f]
    n = len(out)
    if n <= 2:
        return out
    r_px = max(2, int(round(seam_mm * ppm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
    outer_env = out[0].copy()
    for k_idx in range(1, n):
        upper = np.zeros_like(out[0], dtype=bool)
        for j in range(k_idx + 1, n):
            upper |= out[j]
        if not upper.any():
            continue
        dil = cv2.dilate(out[k_idx].astype(np.uint8), k) > 0
        # Enforce strict single-piece cardstock invariant (maxP=1) — never attach a detached island across a narrow gap!
        out[k_idx] = _keep_largest_cc(out[k_idx] | (dil & upper & outer_env))
    return out


class ContourOffsetDepthTheory(V8PeelHardenedConverter):
    """Locks exact outer silhouettes, seals inter-layer seam slits, and adds stepped contour offset depth."""

    id = "contour_offset_depth"
    label = "Contour Offset + Seam Seal (Theory E)"
    description = "Exact silhouette lock + sub-layer seam sealing + stepped midground contour depth."

    def decompose(
        self,
        img_rgb: Any,
        mode: str,
        w_mm: float,
        h_mm: float,
        target_interior_layers: int,
        pad_mm: float = 5.0,
        ppm: float = 5.0,
    ) -> Dict[str, Any]:
        res = super().decompose(img_rgb, mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)
        ppm_eff = float(res["ppm"])
        if mode == "led_lightbox":
            masks = [m.copy() for m in res["masks"]]
            k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            for k in range(1, len(masks)):
                masks[k] = _keep_largest_cc((cv2.morphologyEx(masks[k].astype(np.uint8), cv2.MORPH_CLOSE, k_sm) > 0) & masks[k - 1])
            res["masks"] = masks
            return res

        seam_mm = 0.80 if mode in ("diecut_cake_topper", "diecut_ornament") else 0.60
        res["masks"] = _seal_interior_seams(res["masks"], ppm_eff, seam_mm=seam_mm)
        if mode in ("shadowbox_framed", "photo_shadowbox") and len(res["masks"]) >= 4:
            step_px = max(2, int(round(1.4 * ppm_eff)))
            k_step = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * step_px + 1, 2 * step_px + 1))
            idx = len(res["masks"]) - 1
            cand_step = res["masks"][idx - 1] | (
                (cv2.dilate(res["masks"][idx].astype(np.uint8), k_step) > 0) & res["masks"][0]
            )
            # Enforce strict single-piece cardstock invariant (maxP=1) — never split masks[idx-1] into 2 components!
            if cv2.connectedComponents(cand_step.astype(np.uint8), connectivity=8)[0] <= 2:
                res["masks"][idx - 1] = cand_step
            else:
                res["masks"][idx - 1] = _keep_largest_cc(cand_step)
        return res
