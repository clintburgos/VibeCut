"""Theory F: Foreground-protected bridged mandala/scalloped filigree backdrop ConverterBackend."""
from __future__ import annotations

from typing import Any, Dict, List

import cv2
import numpy as np

from vendor.py.converters import V8PeelHardenedConverter
from vendor.py.exact_frame_fit import fit_image_to_interior
from vendor.py.geom_ops import make_aperture_mask_v2
from vendor.py.layer_budget_optimizer import compute_saliency_weights


def _generate_mandala_arc_lattice(H: int, W: int, ppm: float) -> List[np.ndarray]:
    """Generate concentric symmetrical Art-Nouveau petal arches centered in the upper dome."""
    apertures: List[np.ndarray] = []
    cx = W * 0.5
    cy = H * 0.28
    for ring_mm, n_petals, rx_mm, ry_mm in ((24.0, 12, 3.2, 1.5), (36.0, 16, 3.4, 1.6), (48.0, 20, 3.2, 1.5)):
        r_px = ring_mm * ppm
        ax = max(3, int(round(rx_mm * ppm)))
        ay = max(2, int(round(ry_mm * ppm)))
        for i in range(n_petals):
            ang_deg = -165.0 + (150.0 * i / max(1, n_petals - 1))
            rad = np.deg2rad(ang_deg)
            px = int(round(cx + r_px * np.cos(rad)))
            py = int(round(cy + r_px * np.sin(rad)))
            if 0 <= px < W and 0 <= py < H:
                m = np.zeros((H, W), dtype=np.uint8)
                cv2.ellipse(m, (px, py), (ax, ay), ang_deg, 0, 360, 1, -1)
                apertures.append(m > 0)
    return apertures


class OrnateMandalaBackdropTheory(V8PeelHardenedConverter):
    """Separates salient foreground from negative space and weaves bridged mandala arches in background."""

    id = "ornate_mandala_backdrop"
    label = "Mandala Backdrop (Theory F)"
    description = "Hero-protected bridged Art-Nouveau mandala tracery in negative-space sky & backdrop."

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
        if mode not in ("shadowbox_framed", "photo_shadowbox"):
            return res

        masks: List[np.ndarray] = [m.copy() for m in res["masks"]]
        ppm_eff = float(res["ppm"])
        pad_px = int(res.get("pad_px", 0))
        H, W = masks[0].shape
        in_h, in_w = max(1, H - 2 * pad_px), max(1, W - 2 * pad_px)

        fitted = fit_image_to_interior(img_rgb, float(in_w) / ppm_eff, float(in_h) / ppm_eff, ppm=ppm_eff)
        if fitted.shape[:2] != (in_h, in_w):
            fitted = cv2.resize(fitted, (in_w, in_h), interpolation=cv2.INTER_AREA)

        protect_mask = np.zeros((H, W), dtype=bool)
        w_sal = compute_saliency_weights(fitted)
        w_rs = cv2.resize(w_sal, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        protect_mask[pad_px:pad_px + in_h, pad_px:pad_px + in_w] |= w_rs > 2.2

        gray = cv2.cvtColor(fitted, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        low_grad = np.zeros((H, W), dtype=bool)
        low_grad[pad_px:pad_px + in_h, pad_px:pad_px + in_w] = cv2.GaussianBlur(grad, (9, 9), 0) < 20.0

        pad_box = max(2, int(round(3.5 * ppm_eff)))
        for tb in res.get("text_boxes", []):
            if "bbox_px" in tb:
                x1, y1, x2, y2 = tb["bbox_px"]
                protect_mask[
                    max(0, y1 + pad_px - pad_box):min(H, y2 + pad_px + pad_box),
                    max(0, x1 + pad_px - pad_box):min(W, x2 + pad_px + pad_box),
                ] = True

        web_px = max(3, int(round(2.4 * ppm_eff)) | 1)
        k_web = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (web_px, web_px))
        margin_px = max(3, int(round(2.8 * ppm_eff)) | 1)
        k_margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin_px, margin_px))
        apertures = _generate_mandala_arc_lattice(H, W, ppm_eff)

        ap_raw = make_aperture_mask_v2(
            H, W, pad_px, ppm_eff, shape=None, expand_mm=0.0,
            text_boxes=res.get("text_boxes", []) or None, text_margin_mm=5.5,
        )
        r_ap = max(2, int(round(4.5 * ppm_eff)))
        k_ap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ap + 1, 2 * r_ap + 1))
        ap_visible = cv2.erode(ap_raw.astype(np.uint8), k_ap, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0

        for k in range(1, len(masks)):
            upper_occ = np.zeros((H, W), dtype=bool)
            for j in range(k + 1, len(masks)):
                upper_occ |= masks[j]
            exposed = masks[k] & (~upper_occ) & low_grad & (~protect_mask) & ap_visible
            if float(exposed.sum()) / (ppm_eff * ppm_eff) < 700.0:
                continue
            safe_zone = cv2.erode(exposed.astype(np.uint8), k_margin, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            if not safe_zone.any():
                continue
            cur = masks[k].copy()
            base_cc = cv2.connectedComponents(cur.astype(np.uint8), connectivity=8)[0]
            base_open_cc = cv2.connectedComponents(cv2.morphologyEx(cur.astype(np.uint8), cv2.MORPH_OPEN, k_web), connectivity=8)[0]
            placed = np.zeros((H, W), dtype=bool)
            carved_any = False
            for ap in apertures:
                if (ap & (~safe_zone)).any():
                    continue
                if placed.any() and ((cv2.dilate(placed.astype(np.uint8), k_web) > 0) & ap).any():
                    continue
                cand = cur & (~ap)
                if cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] > base_cc:
                    continue
                if cv2.connectedComponents(cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, k_web), connectivity=8)[0] > base_open_cc:
                    continue
                cur = cand
                placed |= ap
                carved_any = True
            if carved_any:
                masks[k] = cur
                break

        res["masks"] = masks
        return res
