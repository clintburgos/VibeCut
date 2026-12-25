"""Hidden-margin alignment pinholes and Cricut Design Space layer naming (Round 27)."""
import math

import cv2
import numpy as np


def add_registration_pinholes(masks_b2f, pad_px, ppm, hole_d_mm=1.8):
    """Punch two alignment pinholes centered inside pad_px with >=1.30mm outer & inner paper webs and cut diameter >=hole_d_mm."""
    if pad_px < int(round(4.0 * ppm)):
        return masks_b2f, []
    H, W = masks_b2f[0].shape
    # Reserve >=1.30mm solid paper web on BOTH outer sheet edge AND inner artwork boundary (prevents corner ring-pinch tears!)
    min_web_px = max(2, int(math.ceil(1.30 * float(ppm))))
    # Compensate Potrace+RDP octagon shrinkage (+0.20mm -> 2.20mm raster diam at 5ppm -> >=1.95mm SVG cut diam >= 1.85mm)
    r_desired = max(2, int(math.ceil(0.5 * (float(hole_d_mm) + 0.20) * float(ppm))))
    max_r_safe = max(2, (int(pad_px) - 2 * min_web_px - 1) // 2)
    r_px = min(r_desired, max_r_safe)
    off_min = r_px + min_web_px
    off_max = max(off_min, min(int(pad_px) - 1 - r_px - min_web_px, int(round(3.6 * float(ppm)))))
    off = (off_min + off_max) // 2
    centers = [(off, off), (W - 1 - off, H - 1 - off)]
    hole = np.zeros((H, W), dtype=np.uint8)
    for cx, cy in centers:
        cv2.circle(hole, (cx, cy), r_px, 1, -1)
    h_bool = hole.astype(bool)
    out = [m & ~h_bool for m in masks_b2f]
    return out, [(round(cx / float(ppm), 2), round(cy / float(ppm), 2)) for cx, cy in centers]


def format_cricut_layer_names(swatches, bondings):
    """Return Cricut Design Space readable layer IDs: L00_Base_Midnight_Black, L01_Foam_Soft_Eucalyptus, etc."""
    tag_map = {"BASE": "Base", "BASE_SHEET": "Base", "FOAM_TAPE": "Foam", "FLAT_GLUE": "FlatGlue"}
    names = []
    for i, (sw, b) in enumerate(zip(swatches, bondings)):
        b_lbl = tag_map.get(b, b.title())
        s_lbl = "".join(ch if ch.isalnum() else "_" for ch in sw["swatch_name"]).strip("_")
        names.append(f"L{i:02d}_{b_lbl}_{s_lbl}")
    return names
