"""Four orthogonal perceptual validation gates for layered physical cardstock shadow boxes.

Evaluates a realized cardstock stack against:
  1. Pairwise ordinal depth-order consistency (Maruani 'Illustrator's Depth' Order metric).
  2. Focal-hero solidity, non-hole, and contiguous silhouette integrity.
  3. Hard zero-prior Blind-Eye VLM audit (sees ONLY preview_25d.png + unlabeled focal crops).
  4. Heavily-weighted Master Paper-Craft Aesthetic Judge (5 gallery-craft axes on preview + contact sheet).
Also renders a side-by-side depth_map_viz.png diagnostic plate.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw

from contracts import SevereDefect, VALID_SUPPORT_MODES
from .aesthetic_judge import (
    MIN_AESTHETIC_SCORE,
    evaluate_aesthetic_quality,
    format_aesthetic_restage_guidance,
)
from .object_native_amodal import is_object_native_mode_enabled
from .semantic_adaptation_director import (
    CANDIDATE_TEXT_VISION_MODELS,
    _extract_json_object,
    _validate_api_key,
)

_BLIND_EYE_MODEL_CACHE: Dict[str, str] = {}

MIN_DEPTH_ORDER_CONSISTENCY = 0.74
MAX_STRICT_INVERSION_RATE = 0.18
MIN_HERO_SOLID_COVERAGE = 0.62
MAX_HERO_RECESSED_HOLE_FRAC = 0.18
MIN_HERO_LARGEST_CC_SHARE = 0.68
MAX_HERO_FRAGMENTS = 5
MIN_GATE1_HERO_AREA_FRAC = 0.0035  # 0.35% of interior canvas; filters pruned micro-accents (e.g. distant seabirds)
MIN_BLIND_EYE_SCORE = 8.0
BLIND_EYE_FALLBACK_MODELS: Tuple[str, ...] = ("gemini-4-carbon", "gemini-4-helium")
BLIND_EYE_RETRY_BACKOFF_S: float = 1.5

_SKY_PHENOM_RE = re.compile(
    r"(?<![a-z0-9])(moon|sun|aurora|beam|star|stars|sky|glow|cloud|clouds|sunset|twilight)(?![a-z0-9])",
    re.IGNORECASE,
)
_SOLID_OBJECT_HERO_RE = re.compile(
    r"(?<![a-z0-9])("
    r"balloon|bauble|ornament|nutcracker|cardinal|bird|candle|boat|sailboat|ship|owl|"
    r"castle|peacock|cabin|house|cottage|lighthouse|fox|cat|dog|wolf|deer|bear|whale|"
    r"turtle|koi|fish|hummingbird|butterfly|dragon|rocket|train|camper|van|tree|palm|"
    r"flower|rose|lotus|poinsettia|wreath|snowman|santa|reindeer|sleigh|bell|stocking|"
    r"gift|present|snowflake|bridge|tower|windmill|cake"
    r")s?(?![a-z0-9])",
    re.IGNORECASE,
)
_THIN_WIRE_LANTERN_RE = re.compile(
    r"(?<![a-z0-9])(wire|wires|string|strings|lantern|lanterns|garland|cord|cords|catenary)(?![a-z0-9])",
    re.IGNORECASE,
)
_DISTANT_BG_LANDFORM_RE = re.compile(
    r"(?<![a-z0-9])(headland|headlands|horizon|distant|far|mountain|mountains|peak|peaks|ridge|ridges|hills?|backdrop|coastline)(?![a-z0-9])",
    re.IGNORECASE,
)
_AMBIENT_SKY_ROLE_RE = re.compile(
    r"(?<![a-z0-9])(sky|twilight|night_sky|sunset_sky|atmosphere|outer_space|starry_sky)(?![a-z0-9])",
    re.IGNORECASE,
)
_LUMINOUS_APERTURE_ROLE_RE = re.compile(
    r"(?<![a-z0-9])(glow|glowing|window|windows|arch|archway|door|doorway|lantern|light|luminous|cream|ivory|parchment|butter|sun|backing)(?![a-z0-9])",
    re.IGNORECASE,
)
_AMBIENT_MICRO_ACCENT_RE = re.compile(
    r"(?<![a-z0-9])(seabirds?|seagulls?|gulls?|distant[_\s]+birds?|flock|specks?|sparks?|sparkles?|bubbles?|firefl(?:y|ies)|snowflakes?|twinkles?|droplets?|confetti)(?![a-z0-9])",
    re.IGNORECASE,
)
_OPEN_FRAME_HERO_RE = re.compile(
    r"(?<![a-z0-9])("
    r"arch_?surround|arch_?frame|window_?frame|door_?frame|archway|"
    r"wreath|ring|frame|portal|garland|rim|surround"
    r")s?(?![a-z0-9])",
    re.IGNORECASE,
)
_LITERAL_WIRE_OR_LANTERN_RE = re.compile(
    r"(?<![a-z0-9])(wire|wires|string|strings|lantern|lanterns|cord|cords|catenary)(?![a-z0-9])",
    re.IGNORECASE,
)


def _extract_open_frame_adapted_mask(
    hm: np.ndarray,
    glow_m: np.ndarray,
    ad_lab: Optional[np.ndarray],
    tz: int,
    fg_thresh: int,
    plane_meta: Dict[int, Dict[str, Any]],
    swatch_info: Optional[Dict[str, Any]] = None,
    collar_lab_med: Optional[np.ndarray] = None,
    collar_z_vals: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Isolate the adapted foreground rim mask inside `hm` for intentional open-center arch/wreath/ring heroes."""
    hm_px = int(hm.sum())
    if hm_px < 32 or ad_lab is None:
        return None
    ref_labs: Dict[int, np.ndarray] = {}
    for j, meta in (plane_meta or {}).items():
        if isinstance(meta, dict) and meta.get("lab") is not None:
            ref_labs[int(j)] = np.asarray(meta["lab"], dtype=np.float32)
    comp_labs = swatch_info.get("comp_labs") if isinstance(swatch_info, dict) else None
    if isinstance(comp_labs, dict):
        for j, lab_v in comp_labs.items():
            if int(j) not in ref_labs and lab_v is not None:
                ref_labs[int(j)] = np.asarray(lab_v, dtype=np.float32)

    eff_fg_thresh = int(fg_thresh)
    if (
        tz in ref_labs
        and (tz - 1) >= eff_fg_thresh
        and collar_z_vals is not None
        and collar_z_vals.size >= 16
        and float((collar_z_vals == (tz - 1)).mean()) >= 0.22
    ):
        eff_fg_thresh = int(tz)

    rim_cand: Optional[np.ndarray] = None
    if ref_labs and any(j >= eff_fg_thresh for j in ref_labs):
        p_ids = sorted(ref_labs.keys())
        p_stack = np.stack([ref_labs[j] for j in p_ids], axis=0)
        pts = ad_lab[hm]
        dists = np.linalg.norm(pts[:, None, :] - p_stack[None, :, :], axis=2)
        min_idx = np.argmin(dists, axis=1)
        min_de = dists[np.arange(len(pts)), min_idx]
        p_arr = np.asarray(p_ids, dtype=np.int32)
        nearest_z = p_arr[min_idx]
        has_fg_white = any(
            float(ref_labs[j][0]) >= 90.0 and (abs(float(ref_labs[j][1])) + abs(float(ref_labs[j][2]))) <= 10.0
            for j in p_ids
            if j >= eff_fg_thresh
        )
        is_white_void = (
            (pts[:, 0] >= 94.0)
            & ((np.abs(pts[:, 1]) + np.abs(pts[:, 2])) <= 8.0)
            & (not has_fg_white)
        )
        fg_pts = (nearest_z >= eff_fg_thresh) & (min_de <= 28.0) & (~is_white_void)
        rim_cand = np.zeros(hm.shape, dtype=bool)
        rim_cand[hm] = fg_pts
    elif collar_lab_med is not None:
        pts = ad_lab[hm]
        de_col = np.linalg.norm(pts - collar_lab_med[None, :], axis=1)
        is_white_void = (pts[:, 0] >= 94.0) & ((np.abs(pts[:, 1]) + np.abs(pts[:, 2])) <= 8.0)
        fg_pts = (de_col >= 16.0) & (~is_white_void)
        rim_cand = np.zeros(hm.shape, dtype=bool)
        rim_cand[hm] = fg_pts

    if rim_cand is None:
        return None
    rim_cand = rim_cand & (~glow_m)
    rim_px = int(rim_cand.sum())
    if rim_px >= max(32, int(round(0.08 * float(hm_px)))) and rim_px < int(round(0.90 * float(hm_px))):
        return rim_cand
    return None


def _hex_to_lab_vec(hex_str: str) -> Optional[np.ndarray]:
    """Convert '#RRGGBB' hex swatch string into float32 CIELAB 3-vector (OpenCV L* in [0,100])."""
    h = str(hex_str or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return None
    try:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return None
    arr = np.array([[[r, g, b]]], dtype=np.float32) / 255.0
    return cv2.cvtColor(arr, cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)


def _extract_plane_swatch_meta(adaptation_plan: Optional[Dict[str, Any]], n_int: int) -> Dict[int, Dict[str, Any]]:
    """Map interior z_idx -> {lab, L, role, anchor_mode} from AdaptationPlan z_planes."""
    if not isinstance(adaptation_plan, dict):
        return {}
    z_planes = list(adaptation_plan.get("z_planes") or [])
    if not z_planes and isinstance(adaptation_plan.get("raw_plan"), dict):
        z_planes = list(adaptation_plan["raw_plan"].get("z_planes") or [])
    out: Dict[int, Dict[str, Any]] = {}
    for pos, zp in enumerate(z_planes):
        if not isinstance(zp, dict):
            continue
        zi = int(zp.get("z_idx", pos))
        if not (0 <= zi < n_int):
            continue
        lab = _hex_to_lab_vec(str(zp.get("swatch_hex") or ""))
        if lab is None:
            continue
        out[zi] = {
            "lab": lab,
            "L": float(lab[0]),
            "role": str(zp.get("role") or ""),
            "anchor_mode": str(zp.get("anchor_mode") or "").strip().lower(),
        }
    return out


def _fit_cover_rgb_u8(rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Center cover-crop and resize RGB uint8 array to (target_h, target_w) matching interior realization."""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    arr = arr.astype(np.uint8)
    sh, sw = arr.shape[:2]
    if sw == target_w and sh == target_h:
        return arr
    target_ar = float(target_w) / max(float(target_h), 1.0)
    src_ar = float(sw) / max(float(sh), 1.0)
    if src_ar > target_ar + 1e-4:
        nw = max(1, int(round(sh * target_ar)))
        x0 = max(0, (sw - nw) // 2)
        cropped = arr[:, x0 : x0 + nw]
    elif src_ar < target_ar - 1e-4:
        nh = max(1, int(round(sw / target_ar)))
        y0 = max(0, (sh - nh) // 2)
        cropped = arr[y0 : y0 + nh, :]
    else:
        cropped = arr
    interp = cv2.INTER_AREA if (cropped.shape[1] >= target_w and cropped.shape[0] >= target_h) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (target_w, target_h), interpolation=interp)


def _warp_rgb_box_to_box(
    rgb: np.ndarray,
    src_box: Tuple[int, int, int, int],
    tgt_box: Tuple[int, int, int, int],
    out_hw: Tuple[int, int],
) -> np.ndarray:
    """Warp an RGB uint8 image via the exact axis-aligned src_box -> tgt_box affine transform onto out_hw."""
    sy0, sx0, sy1, sx1 = src_box
    ty0, tx0, ty1, tx1 = tgt_box
    oh, ow = int(out_hw[0]), int(out_hw[1])
    sw = max(1.0, float(sx1 - sx0))
    sh = max(1.0, float(sy1 - sy0))
    tw = max(1.0, float(tx1 - tx0))
    th = max(1.0, float(ty1 - ty0))
    scale_x = tw / sw
    scale_y = th / sh
    tx = float(tx0) - float(sx0) * scale_x
    ty = float(ty0) - float(sy0) * scale_y
    M = np.array([[scale_x, 0.0, tx], [0.0, scale_y, ty]], dtype=np.float32)
    return cv2.warpAffine(
        np.asarray(rgb[:, :, :3], dtype=np.uint8),
        M,
        (ow, oh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _encode_pil_jpeg_b64(im: Image.Image, max_side: int = 768) -> str:
    rgb = im.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, float(max_side) / float(max(w, h, 1)))
    if scale < 1.0:
        rgb = rgb.resize(
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            Image.Resampling.BILINEAR,
        )
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=86)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_interior_z_vis(
    masks: Sequence[np.ndarray],
    pad_px: int = 0,
    frame_tail: int = 0,
    pinned_tail: int = 0,
) -> Tuple[np.ndarray, int]:
    """Compute topmost visible interior Z-plane index map z_vis (H_in x W_in, int32) excluding outer frame bezels."""
    if not masks:
        return np.zeros((16, 16), dtype=np.int32), 0
    n_total = len(masks)
    tail = max(0, int(frame_tail)) + max(0, int(pinned_tail))
    n_int = max(1, n_total - tail) if tail < n_total else n_total

    h0, w0 = masks[0].shape[:2]
    p = max(0, int(pad_px))
    if p > 0 and (h0 - 2 * p) >= 16 and (w0 - 2 * p) >= 16:
        y0, y1, x0, x1 = p, h0 - p, p, w0 - p
    else:
        y0, y1, x0, x1 = 0, h0, 0, w0

    z_vis = np.full((y1 - y0, x1 - x0), -1, dtype=np.int32)
    for k in range(n_int):
        mk = masks[k] > 0
        if mk.shape != (h0, w0):
            mk = cv2.resize(mk.astype(np.uint8), (w0, h0), interpolation=cv2.INTER_NEAREST) > 0
        sub = mk[y0:y1, x0:x1]
        z_vis = np.where(sub, k, z_vis)
    return z_vis, n_int


def _extract_interior_layer_masks(
    masks: Sequence[np.ndarray],
    pad_px: int = 0,
    frame_tail: int = 0,
    pinned_tail: int = 0,
) -> List[np.ndarray]:
    """Extract interior-cropped boolean physical sheet masks aligned 1:1 with _extract_interior_z_vis."""
    if not masks:
        return []
    n_total = len(masks)
    tail = max(0, int(frame_tail)) + max(0, int(pinned_tail))
    n_int = max(1, n_total - tail) if tail < n_total else n_total
    h0, w0 = masks[0].shape[:2]
    p = max(0, int(pad_px))
    if p > 0 and (h0 - 2 * p) >= 16 and (w0 - 2 * p) >= 16:
        y0, y1, x0, x1 = p, h0 - p, p, w0 - p
    else:
        y0, y1, x0, x1 = 0, h0, 0, w0
    out: List[np.ndarray] = []
    for k in range(n_int):
        mk = masks[k] > 0
        if mk.shape != (h0, w0):
            mk = cv2.resize(mk.astype(np.uint8), (w0, h0), interpolation=cv2.INTER_NEAREST) > 0
        out.append(mk[y0:y1, x0:x1])
    return out


def _fallback_reference_depth(
    z_vis: np.ndarray,
    ref_rgb: Optional[np.ndarray],
) -> np.ndarray:
    """Build deterministic fallback scene depth map in [0, 1] when LayerPeeler reference_depth_map is absent."""
    h, w = z_vis.shape
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    if ref_rgb is None or not isinstance(ref_rgb, np.ndarray) or ref_rgb.ndim != 3:
        return y_grad
    rgb = cv2.resize(np.asarray(ref_rgb[:, :, :3], dtype=np.uint8), (w, h), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border_med = np.median(np.vstack([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]), axis=0)
    dist = np.linalg.norm(lab - border_med[None, None, :], axis=2)
    dist_sm = cv2.GaussianBlur(dist, (0, 0), sigmaX=max(2.5, 0.015 * min(h, w)))
    d_norm = np.clip(dist_sm / max(float(np.percentile(dist_sm, 98)), 1e-4), 0.0, 1.0)
    return np.clip(0.45 * d_norm + 0.55 * y_grad, 0.0, 1.0).astype(np.float32)


def _resize_bool_mask(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    m_b = np.asarray(mask) > 0
    if m_b.shape == (h, w):
        return m_b
    return cv2.resize(m_b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


def _resolve_craft_mode(
    mode: Optional[str],
    is_led: bool,
    adaptation_plan: Optional[Dict[str, Any]],
    masks: Sequence[np.ndarray],
    pad_px: int,
    frame_tail: int,
    pinned_tail: int,
) -> str:
    """Resolve canonical craft mode from explicit arg, AdaptationPlan metadata, or mask topology."""
    if is_led:
        return "led_lightbox"
    m_str = str(mode or "").strip().lower()
    if m_str:
        return m_str
    if isinstance(adaptation_plan, dict):
        pm = str(adaptation_plan.get("mode") or "").strip().lower()
        if not pm and isinstance(adaptation_plan.get("raw_plan"), dict):
            pm = str(adaptation_plan["raw_plan"].get("mode") or "").strip().lower()
        if pm:
            return pm
        fr = adaptation_plan.get("frame_recommendation")
        if isinstance(fr, dict) and str(fr.get("shape") or "").strip().lower() == "none":
            return "diecut_cake_topper" if int(pinned_tail) > 0 else "diecut_ornament"
    if masks and int(frame_tail) == 0 and int(pad_px) == 0:
        if int(pinned_tail) > 0:
            return "diecut_cake_topper"
        m0_b = np.asarray(masks[0]) > 0
        if m0_b.size > 0 and float(m0_b.mean()) < 0.96:
            return "diecut_ornament"
    return "shadowbox_framed"


def _led_reference_depth(
    z_vis: np.ndarray,
    n_int: int,
    ref_rgb: Optional[np.ndarray],
) -> np.ndarray:
    """Build backlit Beer-Lambert target depth map in [0, 1] (0=brightest backlit glow, 1=darkest foreground)."""
    h, w = z_vis.shape
    if ref_rgb is None or not isinstance(ref_rgb, np.ndarray) or ref_rgb.ndim != 3:
        return np.clip(z_vis.astype(np.float32) / max(float(n_int - 1), 1.0), 0.0, 1.0)
    rgb = cv2.resize(np.asarray(ref_rgb[:, :, :3], dtype=np.uint8), (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return np.clip(1.0 - gray, 0.0, 1.0).astype(np.float32)


def _compute_near_white_fg_mask(img_rgb: np.ndarray) -> Optional[np.ndarray]:
    """Return foreground mask excluding corner/border-connected near-white background, or None if full-bleed."""
    arr = np.asarray(img_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    rgb_f = np.asarray(arr[:, :, :3], dtype=np.float32) / 255.0
    h, w = rgb_f.shape[:2]
    lab = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2Lab)
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    near_w = (lab[:, :, 0] >= 92.0) & (chroma <= 10.0)
    if not near_w.any():
        return None
    n_cc, lbls = cv2.connectedComponents(near_w.astype(np.uint8), connectivity=4)
    if n_cc <= 1:
        return None
    corners = {int(lbls[0, 0]), int(lbls[0, w - 1]), int(lbls[h - 1, 0]), int(lbls[h - 1, w - 1])}
    corners.discard(0)
    if not corners:
        return None
    border = (
        set(np.unique(lbls[0, :]).tolist())
        | set(np.unique(lbls[-1, :]).tolist())
        | set(np.unique(lbls[:, 0]).tolist())
        | set(np.unique(lbls[:, -1]).tolist())
    )
    border.discard(0)
    bg = np.isin(lbls, list(border))
    bg_f = float(bg.mean())
    if 0.03 <= bg_f <= 0.97:
        return ~bg
    return None


def _mask_bbox(mask_bool: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask_bool)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def _warp_box_to_box(
    arr: np.ndarray,
    src_box: Tuple[int, int, int, int],
    tgt_box: Tuple[int, int, int, int],
    out_hw: Tuple[int, int],
    *,
    is_bool: bool = False,
) -> np.ndarray:
    """Apply an axis-aligned affine scale+translation mapping src_box -> tgt_box onto out_hw."""
    sy0, sx0, sy1, sx1 = src_box
    ty0, tx0, ty1, tx1 = tgt_box
    oh, ow = int(out_hw[0]), int(out_hw[1])
    sw = max(1.0, float(sx1 - sx0))
    sh = max(1.0, float(sy1 - sy0))
    tw = max(1.0, float(tx1 - tx0))
    th = max(1.0, float(ty1 - ty0))
    scale_x = tw / sw
    scale_y = th / sh
    tx = float(tx0) - float(sx0) * scale_x
    ty = float(ty0) - float(sy0) * scale_y
    M = np.array([[scale_x, 0.0, tx], [0.0, scale_y, ty]], dtype=np.float32)
    if is_bool:
        warped = cv2.warpAffine(
            (arr > 0).astype(np.uint8),
            M,
            (ow, oh),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return warped > 0
    return cv2.warpAffine(
        arr.astype(np.float32),
        M,
        (ow, oh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    ).astype(np.float32)


def _trim_ornament_top_eyelet(
    hero_region: np.ndarray,
    upper_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Trim a narrow top welded hanging-eyelet tab (hole + solid neck) from an ornament silhouette."""
    hb = _mask_bbox(hero_region)
    if hb is None:
        return hero_region
    ty0, tx0, ty1, tx1 = hb
    th = max(1, ty1 - ty0)
    tw = max(1, tx1 - tx0)
    h, w = hero_region.shape
    inv_u8 = (~hero_region).astype(np.uint8)
    n_cc, lbls, stats, centroids = cv2.connectedComponentsWithStats(inv_u8, connectivity=4)
    if n_cc <= 1:
        return hero_region
    border_labels = (
        set(np.unique(lbls[0, :]).tolist())
        | set(np.unique(lbls[-1, :]).tolist())
        | set(np.unique(lbls[:, 0]).tolist())
        | set(np.unique(lbls[:, -1]).tolist())
    )
    has_upper = (
        upper_mask is not None
        and upper_mask.shape == hero_region.shape
        and bool(np.any(upper_mask))
    )
    upper_y0 = int(np.where(upper_mask)[0].min()) if has_upper else -1
    best_cut_y: Optional[int] = None
    total_area = max(1, int(hero_region.sum()))
    for cid in range(1, n_cc):
        if cid in border_labels:
            continue
        hx = int(stats[cid, cv2.CC_STAT_LEFT])
        hy = int(stats[cid, cv2.CC_STAT_TOP])
        hw = int(stats[cid, cv2.CC_STAT_WIDTH])
        hh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cy = float(centroids[cid][1])
        if cy >= float(ty0) + 0.16 * float(th):
            continue
        if hh > 0.14 * float(th) or hw > 0.18 * float(tw):
            continue
        row_y = max(0, min(h - 1, int(round(cy))))
        row_span_w = int(hero_region[row_y, :].sum())
        if row_span_w > int(round(0.28 * float(tw))):
            continue
        cut_y = min(h - 1, hy + hh)
        # Advance past the narrow solid eyelet neck below the bore hole so L00-only welded eyelets
        # (where upper layers start cleanly at the ornament rim) never stretch aligned artwork upward.
        max_neck_y = min(h - 1, cut_y + max(4, int(round(0.08 * float(th)))))
        neck_w_lim = max(int(round(0.14 * float(tw))), int(round(1.35 * float(row_span_w))))
        if has_upper and cut_y < upper_y0 <= max_neck_y:
            neck_rows_ok = all(
                int(hero_region[y_r, :].sum()) <= max(int(round(0.28 * float(tw))), int(round(1.6 * float(row_span_w))))
                for y_r in range(cut_y, upper_y0)
            )
            if neck_rows_ok and int(hero_region[upper_y0:, :].sum()) >= int(0.85 * total_area):
                cut_y = upper_y0
        else:
            y_walk = cut_y
            while y_walk < max_neck_y:
                w_row = int(hero_region[y_walk, :].sum())
                if w_row <= neck_w_lim and int(hero_region[y_walk + 1:, :].sum()) >= int(0.85 * total_area):
                    y_walk += 1
                else:
                    break
            cut_y = y_walk
        if cut_y > ty0 and int(hero_region[cut_y:, :].sum()) >= int(0.85 * total_area):
            if best_cut_y is None or cut_y < best_cut_y:
                best_cut_y = cut_y
    if best_cut_y is None:
        return hero_region
    out = hero_region.copy()
    out[:best_cut_y, :] = False
    return out


def _align_diecut_peeler_to_canvas(
    z_vis: np.ndarray,
    masks: Sequence[np.ndarray],
    n_int: int,
    pinned_tail: int,
    ref_depth: np.ndarray,
    focal_heroes: Sequence[Dict[str, Any]],
    peeler_z_map: Optional[np.ndarray],
    adapted_rgb: Optional[np.ndarray],
    craft_mode: str,
    *,
    hero_shift_dx_px: int = 0,
    hero_shift_dy_px: int = 0,
    interior_ppm: Optional[float] = None,
    ppm: Optional[float] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray, Optional[np.ndarray]]:
    """Align peeler reference_depth_map, focal_heroes, and adapted_rgb to expanded die-cut canvas."""
    h, w = z_vis.shape
    m0 = _resize_bool_mask(masks[0], h, w)
    banner_u = np.zeros((h, w), dtype=bool)
    if int(pinned_tail) > 0 and len(masks) > n_int:
        for bm in masks[n_int:]:
            banner_u |= _resize_bool_mask(bm, h, w)

    # Active foreground excludes empty background outside masks[0] AND any welded bottom text banner
    art_fg = (m0 & (~banner_u)) if (banner_u.any() and (m0 & (~banner_u)).any()) else m0
    hero_region = art_fg.copy()
    if banner_u.any():
        ys_b = np.where(banner_u)[0]
        if len(ys_b) > 0 and float(ys_b.mean()) > 0.5 * float(h):
            cut_y = int(ys_b.min())
            upper_art = (z_vis >= 2) & art_fg
            if n_int >= 3 and upper_art.any():
                cut_y = max(cut_y, int(np.where(upper_art)[0].max()) + 1)
            if cut_y > 8 and hero_region[:cut_y, :].any():
                hero_region[cut_y:, :] = False
    if craft_mode == "diecut_ornament":
        upper_art_m = ((z_vis >= 1) & art_fg) if (n_int >= 2 and ((z_vis >= 1) & art_fg).any()) else None
        hero_region = _trim_ornament_top_eyelet(hero_region, upper_mask=upper_art_m)

    # Restrict Gate 1 active foreground to artwork above the banner skirt (and below top eyelet tab)
    active_fg = hero_region if hero_region.any() else art_fg

    ph, pw = int(ref_depth.shape[0]), int(ref_depth.shape[1])
    ad_peeler = (
        cv2.resize(np.asarray(adapted_rgb[:, :, :3], dtype=np.uint8), (pw, ph), interpolation=cv2.INTER_AREA)
        if (isinstance(adapted_rgb, np.ndarray) and adapted_rgb.ndim == 3 and adapted_rgb.shape[2] >= 3)
        else None
    )
    has_explicit_shift = bool(
        int(hero_shift_dx_px) != 0
        or int(hero_shift_dy_px) != 0
        or (
            interior_ppm is not None
            and ppm is not None
            and float(interior_ppm) > 0.0
            and float(ppm) > 0.0
            and abs(float(ppm) - float(interior_ppm)) > 1e-4
        )
    )
    needs_align = bool(
        (ph, pw) != (h, w)
        or banner_u.any()
        or craft_mode == "diecut_ornament"
        or has_explicit_shift
    )
    if not needs_align:
        return ref_depth, list(focal_heroes), active_fg, ad_peeler

    # Resolve subject silhouette mask in peeler (ph, pw) space (NEVER using z >= 2 bbox which collapses when top accents prune!)
    src_fg: Optional[np.ndarray] = None
    if isinstance(adapted_rgb, np.ndarray) and adapted_rgb.ndim == 3:
        ad_fg = _compute_near_white_fg_mask(adapted_rgb)
        if ad_fg is not None:
            src_fg = (
                cv2.resize(ad_fg.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST) > 0
                if ad_fg.shape != (ph, pw)
                else ad_fg
            )
    if src_fg is None and isinstance(peeler_z_map, np.ndarray) and peeler_z_map.ndim == 2:
        pzm = (
            cv2.resize(peeler_z_map.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST).astype(np.int32)
            if peeler_z_map.shape != (ph, pw)
            else peeler_z_map.astype(np.int32)
        )
        pzm_fg = pzm >= 1
        pzm_frac = float(pzm_fg.mean()) if pzm_fg.size > 0 else 0.0
        if 0.03 <= pzm_frac <= 0.97:
            src_fg = pzm_fg

    src_box: Optional[Tuple[int, int, int, int]] = None
    tgt_box: Optional[Tuple[int, int, int, int]] = None

    # Priority 1: Exact (hero_shift_dx_px, hero_shift_dy_px, ppm/interior_ppm) canvas transform when peeler matches interior pixel grid
    if has_explicit_shift and hero_region.any():
        dx_f = float(hero_shift_dx_px)
        dy_f = float(hero_shift_dy_px)
        scale_cands: List[float] = [1.0]
        if (
            interior_ppm is not None
            and ppm is not None
            and float(interior_ppm) > 0.0
            and float(ppm) > 0.0
        ):
            s_ratio = float(ppm) / float(interior_ppm)
            if abs(s_ratio - 1.0) > 1e-4 and 0.2 <= s_ratio <= 5.0:
                scale_cands.append(s_ratio)
        sb_p = _mask_bbox(src_fg) if (src_fg is not None and src_fg.any()) else None
        tb_p = _mask_bbox(hero_region)
        if sb_p is not None and tb_p is not None:
            s_width = float(tb_p[3] - tb_p[1]) / max(1.0, float(sb_p[3] - sb_p[1]))
            if 0.15 <= s_width <= 5.0 and all(abs(s_width - sc) > 1e-4 for sc in scale_cands):
                scale_cands.append(s_width)
        probe_fg = src_fg if (src_fg is not None and src_fg.any()) else np.ones((ph, pw), dtype=bool)
        probe_sum = max(1.0, float(probe_fg.sum()))
        best_iou = 0.0
        for s_cand in scale_cands:
            cand_tgt = (
                int(round(dy_f)),
                int(round(dx_f)),
                int(round(dy_f + float(ph) * s_cand)),
                int(round(dx_f + float(pw) * s_cand)),
            )
            if cand_tgt[2] <= cand_tgt[0] or cand_tgt[3] <= cand_tgt[1]:
                continue
            warped_fg = _warp_box_to_box(probe_fg, (0, 0, ph, pw), cand_tgt, (h, w), is_bool=True)
            w_sum = float(warped_fg.sum())
            expected_sum = probe_sum * s_cand * s_cand
            if w_sum < 0.85 * expected_sum:
                continue
            inter = float((warped_fg & hero_region).sum())
            precision = inter / max(1.0, w_sum)
            union = float((warped_fg | hero_region).sum())
            iou = inter / max(1.0, union)
            if precision >= 0.82 and iou >= 0.58 and iou > best_iou:
                best_iou = iou
                src_box = (0, 0, ph, pw)
                tgt_box = cand_tgt

    # Priority 2: Exact masks[0] silhouette (hero_region, minus bottom banner if pinned_tail > 0) matched to subject silhouette
    if src_box is None and src_fg is not None and src_fg.any():
        sb = _mask_bbox(src_fg)
        tb = _mask_bbox(hero_region)
        if sb is not None and tb is not None:
            if banner_u.any():
                sy0, sx0, sy1, sx1 = sb
                ty0, tx0, ty1, tx1 = tb
                s_x = float(tx1 - tx0) / max(1.0, float(sx1 - sx0))
                s_y = float(ty1 - ty0) / max(1.0, float(sy1 - sy0))
                if s_y < 0.97 * s_x:
                    est_ty1 = int(round(float(ty0) + float(sy1 - sy0) * s_x))
                    if est_ty1 <= h + 4:
                        tb = (ty0, tx0, est_ty1, tx1)
            src_box, tgt_box = sb, tb

    # Priority 3: Canvas-level placement or hero_region (masks[0] minus banner) bounding-box fit
    if src_box is None:
        tb = _mask_bbox(hero_region)
        if tb is None:
            return ref_depth, list(focal_heroes), active_fg, ad_peeler
        ty0, tx0, ty1, tx1 = tb
        if banner_u.any() and pw == w and ph < h and ty1 <= ph + 2:
            src_box = (0, 0, ph, pw)
            tgt_box = (0, 0, ph, pw)
        elif craft_mode == "diecut_ornament" and pw == w and ph < h and ty0 >= (h - ph) - 2:
            src_box = (0, 0, ph, pw)
            tgt_box = (h - ph, 0, h, pw)
        else:
            src_box = (0, 0, ph, pw)
            tgt_box = tb

    # Skip warp if mapping is already identity within 1 px
    if (ph, pw) == (h, w) and all(abs(a - b) <= 1 for a, b in zip(src_box, tgt_box)):
        return ref_depth, list(focal_heroes), active_fg, ad_peeler

    aligned_depth = _warp_box_to_box(ref_depth, src_box, tgt_box, (h, w), is_bool=False)
    aligned_ad_rgb = (
        _warp_rgb_box_to_box(ad_peeler, src_box, tgt_box, (h, w))
        if ad_peeler is not None
        else None
    )
    aligned_heroes: List[Dict[str, Any]] = []
    for hr in focal_heroes:
        if not isinstance(hr, dict):
            continue
        hc = dict(hr)
        if hr.get("mask") is not None:
            hm_raw = _resize_bool_mask(hr["mask"], ph, pw)
            hm_al = _warp_box_to_box(hm_raw, src_box, tgt_box, (h, w), is_bool=True)
            hc["mask"] = hm_al
            hb = _mask_bbox(hm_al)
            if hb is not None:
                hc["bbox_px"] = [hb[0], hb[1], hb[2], hb[3]]
        if hr.get("glow_mask") is not None:
            gm_raw = _resize_bool_mask(hr["glow_mask"], ph, pw)
            hc["glow_mask"] = _warp_box_to_box(gm_raw, src_box, tgt_box, (h, w), is_bool=True)
        aligned_heroes.append(hc)
    return aligned_depth, aligned_heroes, active_fg, aligned_ad_rgb


def _resolve_compiled_layer_swatches(
    z_vis: np.ndarray,
    n_int: int,
    adaptation_plan: Optional[Dict[str, Any]],
    aligned_adapted_rgb: Optional[np.ndarray],
    fg_mask: Optional[np.ndarray],
    layer_colors: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Map compiled interior sheet indices to CIELAB swatches and original z_planes indices."""
    h, w = z_vis.shape
    z_planes: List[Dict[str, Any]] = []
    if isinstance(adaptation_plan, dict):
        raw_zp = list(adaptation_plan.get("z_planes") or [])
        if not raw_zp and isinstance(adaptation_plan.get("raw_plan"), dict):
            raw_zp = list(adaptation_plan["raw_plan"].get("z_planes") or [])
        z_planes = [zp for zp in raw_zp if isinstance(zp, dict)]

    plan_z_ids: List[int] = []
    plan_hexes: List[str] = []
    plan_labs_list: List[np.ndarray] = []
    for pos, zp in enumerate(z_planes):
        hx = str(zp.get("swatch_hex") or "").strip().upper()
        lab = _hex_to_lab_vec(hx)
        if lab is None:
            continue
        plan_z_ids.append(int(zp.get("z_idx", pos)))
        plan_hexes.append(hx)
        plan_labs_list.append(lab)
    plan_labs = np.stack(plan_labs_list, axis=0) if plan_labs_list else np.zeros((0, 3), dtype=np.float32)

    ad_lab: Optional[np.ndarray] = None
    if isinstance(aligned_adapted_rgb, np.ndarray) and aligned_adapted_rgb.ndim == 3 and aligned_adapted_rgb.shape[2] >= 3:
        ad_u8 = (
            cv2.resize(np.asarray(aligned_adapted_rgb[:, :, :3], dtype=np.uint8), (w, h), interpolation=cv2.INTER_AREA)
            if aligned_adapted_rgb.shape[:2] != (h, w)
            else np.asarray(aligned_adapted_rgb[:, :, :3], dtype=np.uint8)
        )
        ad_lab = cv2.cvtColor(ad_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)

    active = (
        (np.asarray(fg_mask) > 0)
        if (fg_mask is not None and np.asarray(fg_mask).shape == (h, w))
        else (z_vis >= 0)
    )

    comp_to_plan: Dict[int, int] = {}
    comp_labs: Dict[int, np.ndarray] = {}
    used_plan: set[int] = set()

    if layer_colors is not None and len(layer_colors) >= n_int:
        for k in range(n_int):
            hx = str(layer_colors[k] or "").strip().upper()
            lab_k = _hex_to_lab_vec(hx)
            if lab_k is None:
                continue
            comp_labs[k] = lab_k
            matched_j: Optional[int] = None
            for j, phx in enumerate(plan_hexes):
                if j not in used_plan and phx == hx:
                    matched_j = j
                    break
            if matched_j is None and len(plan_labs) > 0:
                ds = np.linalg.norm(plan_labs - lab_k[None, :], axis=1)
                cands = [(float(ds[j]), j) for j in range(len(plan_labs)) if j not in used_plan and float(ds[j]) <= 14.0]
                if cands:
                    cands.sort()
                    matched_j = cands[0][1]
            if matched_j is not None:
                comp_to_plan[k] = matched_j
                used_plan.add(matched_j)
    elif ad_lab is not None and len(plan_labs) > 0:
        cand_pairs: List[Tuple[float, float, int, int]] = []
        for k in range(n_int):
            mk = (z_vis == k) & active
            if int(mk.sum()) < 16:
                continue
            med = np.median(ad_lab[mk], axis=0)
            ds = np.linalg.norm(plan_labs - med[None, :], axis=1)
            for j in range(len(plan_labs)):
                dj = float(ds[j])
                if dj > 26.0:
                    continue
                de_px = np.linalg.norm(ad_lab[mk] - plan_labs[j][None, :], axis=1)
                purity = float((de_px <= 24.0).mean())
                if purity >= 0.45:
                    cand_pairs.append((dj, -purity, k, j))
        cand_pairs.sort()
        for _dj, _neg_p, k, j in cand_pairs:
            if k not in comp_to_plan and j not in used_plan:
                comp_to_plan[k] = j
                comp_labs[k] = plan_labs[j]
                used_plan.add(j)

    ordered_plan_z = [plan_z_ids[comp_to_plan[k]] for k in range(n_int) if k in comp_to_plan]
    swatches_reordered = bool(
        len(ordered_plan_z) >= 2
        and any(ordered_plan_z[i] > ordered_plan_z[i + 1] for i in range(len(ordered_plan_z) - 1))
    )

    plan_to_comp_full: Dict[int, int] = {j: k for k, j in comp_to_plan.items()}
    unused_ks = [k for k in range(n_int) if k not in comp_to_plan]
    for j in range(len(plan_labs)):
        if j not in plan_to_comp_full:
            plan_to_comp_full[j] = unused_ks.pop(0) if unused_ks else min(j, max(0, n_int - 1))

    target_z_map: Optional[np.ndarray] = None
    plan_pos_map: Optional[np.ndarray] = None
    if ad_lab is not None and len(plan_labs) > 0:
        dists_p = np.linalg.norm(ad_lab[:, :, None, :] - plan_labs[None, None, :, :], axis=3)
        plan_pos_map = np.argmin(dists_p, axis=2).astype(np.int32)
        lut = np.array([plan_to_comp_full[j] for j in range(len(plan_labs))], dtype=np.int32)
        target_z_map = lut[plan_pos_map]
    elif ad_lab is not None and len(comp_labs) >= 2:
        ks_sorted = sorted(comp_labs.keys())
        c_arr = np.stack([comp_labs[k] for k in ks_sorted], axis=0)
        dists_c = np.linalg.norm(ad_lab[:, :, None, :] - c_arr[None, None, :, :], axis=3)
        k_lut = np.array(ks_sorted, dtype=np.int32)
        target_z_map = k_lut[np.argmin(dists_c, axis=2)]

    return {
        "comp_to_plan": comp_to_plan,
        "comp_labs": comp_labs,
        "plan_labs": plan_labs,
        "plan_z_ids": plan_z_ids,
        "plan_to_comp_full": plan_to_comp_full,
        "swatches_reordered": swatches_reordered,
        "target_z_map": target_z_map,
        "plan_pos_map": plan_pos_map,
        "ad_lab": ad_lab,
    }


def _has_object_native_amodal_markers(
    peeler: Dict[str, Any],
    plan: Dict[str, Any],
    layer_metadata: Optional[Sequence[Any]] = None,
) -> bool:
    """Return True when metadata or assemblies indicate an active object_native_amodal stack."""
    peeler_meta = peeler.get("peeler_meta") if isinstance(peeler.get("peeler_meta"), dict) else {}
    plan_peeler_meta = plan.get("peeler_meta") if isinstance(plan.get("peeler_meta"), dict) else {}
    plan_adapt_meta = plan.get("adaptation_metrics") if isinstance(plan.get("adaptation_metrics"), dict) else {}
    raw_plan = plan.get("raw_plan") if isinstance(plan.get("raw_plan"), dict) else {}
    sources = (peeler, peeler_meta, plan, plan_peeler_meta, plan_adapt_meta, raw_plan)
    if any(bool(src.get("object_native_amodal")) for src in sources):
        return True
    if any(isinstance(src.get("object_assemblies"), (list, tuple)) and len(src["object_assemblies"]) > 0 for src in sources):
        return True
    meta_seqs: List[Sequence[Any]] = []
    if isinstance(layer_metadata, (list, tuple)) and layer_metadata:
        meta_seqs.append(layer_metadata)
    for src in sources:
        lm = src.get("layer_metadata") if isinstance(src.get("layer_metadata"), (list, tuple)) else src.get("layer_meta")
        if isinstance(lm, (list, tuple)) and lm:
            meta_seqs.append(lm)
    for seq in meta_seqs:
        for item in seq:
            if isinstance(item, dict):
                ac = item.get("amodal_completed")
                sm = item.get("support_mode")
                aids = item.get("assembly_ids")
            else:
                ac = getattr(item, "amodal_completed", None)
                sm = getattr(item, "support_mode", None)
                aids = getattr(item, "assembly_ids", None)
            if bool(ac) or (isinstance(sm, str) and sm.strip().lower() in VALID_SUPPORT_MODES) or bool(aids):
                return True
    return False


def _detect_diecut_cumulative_aperture_stack(
    craft_mode: str,
    interior_layer_masks: Sequence[np.ndarray],
    peeler: Dict[str, Any],
    plan: Dict[str, Any],
    swatches_reordered: bool,
    *,
    layer_metadata: Optional[Sequence[Any]] = None,
) -> bool:
    """Detect whether a die-cut stack is a cumulative single-piece aperture stack via metadata or >=90% nested containment."""
    peeler_meta = peeler.get("peeler_meta") if isinstance(peeler.get("peeler_meta"), dict) else {}
    plan_peeler_meta = plan.get("peeler_meta") if isinstance(plan.get("peeler_meta"), dict) else {}
    plan_adapt_meta = plan.get("adaptation_metrics") if isinstance(plan.get("adaptation_metrics"), dict) else {}
    raw_plan = plan.get("raw_plan") if isinstance(plan.get("raw_plan"), dict) else {}
    if any(
        bool(src.get("diecut_cumulative_aperture_stack"))
        for src in (peeler, peeler_meta, plan, plan_peeler_meta, plan_adapt_meta, raw_plan)
    ):
        return True
    if _has_object_native_amodal_markers(peeler, plan, layer_metadata=layer_metadata):
        return False

    if craft_mode not in ("diecut_ornament", "diecut_cake_topper"):
        return False
    if len(interior_layer_masks) < 3 or not swatches_reordered:
        return False

    for i in range(1, len(interior_layer_masks)):
        m_prev = np.asarray(interior_layer_masks[i - 1]) > 0
        m_cur = np.asarray(interior_layer_masks[i]) > 0
        a_prev = int(m_prev.sum())
        a_cur = int(m_cur.sum())
        if a_prev <= 0 or a_cur <= 0 or a_cur > a_prev:
            return False
        if float((m_cur & m_prev).sum()) / float(a_cur) < 0.90:
            return False
    return True


def _evaluate_depth_order_consistency(
    z_vis: np.ndarray,
    n_int: int,
    ref_depth: np.ndarray,
    focal_heroes: Sequence[Dict[str, Any]],
    fg_mask: Optional[np.ndarray] = None,
    *,
    cumulative_aperture: bool = False,
    target_z_map: Optional[np.ndarray] = None,
    flat_art_support_ordered: bool = False,
    adapted_rgb_aligned: Optional[np.ndarray] = None,
    adaptation_plan: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """Gate 1: Pairwise ordinal depth-order consistency (Maruani Order metric) + hero depth dominance."""
    h, w = z_vis.shape
    d_ref = (
        cv2.resize(ref_depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        if ref_depth.shape != (h, w)
        else ref_depth.astype(np.float32)
    )
    active = (
        (np.asarray(fg_mask) > 0)
        if (fg_mask is not None and np.asarray(fg_mask).shape == (h, w))
        else np.ones((h, w), dtype=bool)
    )
    # Exclude uncovered pixels, inactive die-cut background, and (outside cumulative aperture mode) z=0 glowing cutouts
    valid = ((z_vis >= 0) if (cumulative_aperture or n_int < 3) else (z_vis >= 1)) & active
    if int(valid.sum()) < 64 and n_int >= 2:
        valid = (z_vis >= 0) & active
    # On cumulative stained-glass aperture stacks, exclude 1-px anti-aliasing / peel-hardening leadwork seam
    # transitions (while evaluating the full interior of every glass cell and leadwork web so collapsed or
    # swapped stacks still strictly fail!).
    sample_valid = valid
    if cumulative_aperture and target_z_map is not None and target_z_map.shape == (h, w):
        tz_u8 = np.clip(target_z_map.astype(np.int32) + 1, 0, 255).astype(np.uint8)
        k3 = np.ones((3, 3), dtype=np.uint8)
        tz_inner = (cv2.erode(tz_u8, k3) == cv2.dilate(tz_u8, k3)) & valid
        if int(tz_inner.sum()) >= max(64, int(round(0.25 * float(valid.sum())))):
            sample_valid = tz_inner
    ys, xs = np.nonzero(sample_valid)
    defects: List[str] = []

    if len(ys) < 64 or n_int < 2:
        return True, {
            "order_consistency": 1.0,
            "strict_inversion_rate": 0.0,
            "pairs_evaluated": 0,
            "inverted_heroes": 0,
            "hero_depth_checks": [],
        }, defects

    n_sep = 0
    order_score = 1.0
    inv_rate = 0.0
    art_vis_frac: Optional[float] = None
    visible_art_layers: Optional[int] = None
    art_support_ok = True

    if flat_art_support_ordered:
        # Flat-art support-ordered die-cuts (e.g. v8_peel_hardened with L00/L01 offset halos and no perspective depth map):
        # exclude L00/L01 offset halos and verify interior color layers remain visibly stacked above the halos.
        min_art_z = 2 if n_int >= 4 else 1
        active_px = max(1, int(active.sum()))
        art_vis = (z_vis >= min_art_z) & active
        art_vis_frac = float(art_vis.sum()) / float(active_px)
        visible_art_layers = len([int(v) for v in np.unique(z_vis[art_vis]) if int(v) >= min_art_z]) if art_vis.any() else 0
        min_vis_layers = 2 if n_int >= 4 else 1
        art_support_ok = bool(art_vis_frac >= 0.25 and visible_art_layers >= min_vis_layers)
        if not art_support_ok:
            order_score = round(art_vis_frac, 3)
            inv_rate = round(1.0 - art_vis_frac, 3)
            defects.append(
                f"Flat-art die-cut interior layers occluded by offset halos "
                f"(visible_art_frac={art_vis_frac:.2f} < 0.25 or visible_layers={visible_art_layers} < {min_vis_layers})."
            )
    else:
        rng = np.random.default_rng(42)
        n_samples = min(5000, len(ys))
        idx_a = rng.integers(0, len(ys), size=n_samples)
        idx_b = rng.integers(0, len(ys), size=n_samples)
        da = d_ref[ys[idx_a], xs[idx_a]]
        db = d_ref[ys[idx_b], xs[idx_b]]
        za = z_vis[ys[idx_a], xs[idx_a]]
        zb = z_vis[ys[idx_b], xs[idx_b]]

        diff_d = da - db
        sep = np.abs(diff_d) >= 0.16
        n_sep = int(sep.sum())
        if n_sep >= 32:
            diff_z = za[sep] - zb[sep]
            diff_d_s = diff_d[sep]
            concordant = int(((diff_z > 0) & (diff_d_s > 0)).sum() + ((diff_z < 0) & (diff_d_s < 0)).sum())
            tied = int((diff_z == 0).sum())
            inverted = int(((diff_z > 0) & (diff_d_s < 0)).sum() + ((diff_z < 0) & (diff_d_s > 0)).sum())
            order_score = float(concordant + 0.5 * tied) / float(n_sep)
            inv_rate = float(inverted) / float(n_sep)

    # Check per-hero foreground dominance over its immediate surrounding background collar
    hero_depth_checks: List[Dict[str, Any]] = []
    inverted_heroes = 0
    canvas_px = max(1.0, float(h * w))
    all_heroes_u = np.zeros((h, w), dtype=bool)
    for hr in focal_heroes:
        if isinstance(hr, dict) and hr.get("mask") is not None:
            hm_u = _resize_bool_mask(hr["mask"], h, w)
            if float(int(hm_u.sum())) / canvas_px >= MIN_GATE1_HERO_AREA_FRAC:
                all_heroes_u |= hm_u

    ad_lab_g1: Optional[np.ndarray] = None
    if isinstance(adapted_rgb_aligned, np.ndarray) and adapted_rgb_aligned.ndim == 3 and adapted_rgb_aligned.shape[2] >= 3:
        ad_u8_g1 = (
            cv2.resize(np.asarray(adapted_rgb_aligned[:, :, :3], dtype=np.uint8), (w, h), interpolation=cv2.INTER_AREA)
            if adapted_rgb_aligned.shape[:2] != (h, w)
            else np.asarray(adapted_rgb_aligned[:, :, :3], dtype=np.uint8)
        )
        ad_lab_g1 = cv2.cvtColor(ad_u8_g1.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    plane_meta_g1 = _extract_plane_swatch_meta(adaptation_plan, n_int)

    for hr in focal_heroes:
        if not isinstance(hr, dict) or hr.get("mask") is None:
            continue
        name = str(hr.get("name") or "focal_hero")
        hero_role_g1 = str(hr.get("role") or "")
        raw_tz_d = int(hr.get("target_z_idx", max(2, n_int - 2)))
        # Exempt sky/celestial phenomena (aurora, moon, sun, clouds), hanging lanterns/wires beneath eaves,
        # back-most sky/backing planes (raw_tz_d <= 1), and distant background landforms at z <= 2 that sit
        # naturally behind midground water/terrain — NEVER exempt genuine z=2 foreground heroes!
        is_solid_g1 = bool(_SOLID_OBJECT_HERO_RE.search(name))
        is_open_g1 = bool(_OPEN_FRAME_HERO_RE.search(name) or _OPEN_FRAME_HERO_RE.search(hero_role_g1))
        is_wire_lit_g1 = bool(_LITERAL_WIRE_OR_LANTERN_RE.search(name) or _LITERAL_WIRE_OR_LANTERN_RE.search(hero_role_g1))
        is_wire_g1 = bool(_THIN_WIRE_LANTERN_RE.search(name)) and ((not is_open_g1) or is_wire_lit_g1)
        if (
            ((not is_solid_g1) and (_SKY_PHENOM_RE.search(name) or is_wire_g1))
            or raw_tz_d <= 1
            or (raw_tz_d <= 2 and bool(_DISTANT_BG_LANDFORM_RE.search(name)))
        ):
            continue
        hm = _resize_bool_mask(hr["mask"], h, w)
        # Reserve fatal inverted_heroes strictly for substantial primary/secondary heroes (>= 0.35% of canvas),
        # ignoring microscopic pruned ambient accents (e.g. distant seabirds, specks, sparks, bubbles).
        hm_area_frac = float(int(hm.sum())) / canvas_px
        if (
            hm_area_frac < MIN_GATE1_HERO_AREA_FRAC
            or (hm_area_frac < 0.015 and bool(_AMBIENT_MICRO_ACCENT_RE.search(name)))
        ):
            continue
        glow_m = _resize_bool_mask(hr["glow_mask"], h, w) if hr.get("glow_mask") is not None else np.zeros((h, w), dtype=bool)
        if cumulative_aperture and target_z_map is not None and target_z_map.shape == (h, w):
            body = hm & (~glow_m) & (z_vis >= 0) & active
            if int(body.sum()) < 24:
                continue
            hero_med_z = float(np.median(z_vis[body]))
            exp_med_z = float(np.median(target_z_map[body]))
            delta_z = hero_med_z - exp_med_z
            hero_match = float((z_vis[body] == target_z_map[body]).mean())
            is_inv = bool(abs(delta_z) > 1.5 and hero_match < 0.55)
            if is_inv:
                inverted_heroes += 1
                defects.append(
                    f"Depth mismatch on cumulative hero '{name}': median cardstock Z={hero_med_z:.1f} "
                    f"vs expected compiled Z={exp_med_z:.1f} (match={hero_match:.0%})."
                )
            hero_depth_checks.append({
                "name": name,
                "hero_median_z": round(hero_med_z, 2),
                "bg_median_z": round(exp_med_z, 2),
                "expected_median_z": round(exp_med_z, 2),
                "delta_z": round(delta_z, 2),
                "compiled_z_match": round(hero_match, 3),
                "inverted": is_inv,
                "cumulative_aperture": True,
            })
            continue
        r_col = max(5, int(round(0.06 * min(h, w))))
        k_col = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_col + 1, 2 * r_col + 1))
        collar = (cv2.dilate(hm.astype(np.uint8), k_col) > 0) & (~all_heroes_u) & (z_vis >= 1) & active
        if int(collar.sum()) < 24:
            collar = (cv2.dilate(hm.astype(np.uint8), k_col) > 0) & (~hm) & (z_vis >= 1) & active
        if int(collar.sum()) < 16:
            continue
        body = hm & (~glow_m) & (z_vis >= 1) & active
        if is_open_g1 and ad_lab_g1 is not None:
            tz_g1 = max(1, min(n_int - 1, raw_tz_d))
            fg_th_g1 = max(2, tz_g1 - 1) if n_int >= 4 else max(1, tz_g1)
            col_lab_g1 = np.median(ad_lab_g1[collar], axis=0).astype(np.float32) if int(collar.sum()) >= 16 else None
            rim_g1 = _extract_open_frame_adapted_mask(
                hm, glow_m, ad_lab_g1, tz_g1, fg_th_g1, plane_meta_g1, None, col_lab_g1, z_vis[collar]
            )
            if rim_g1 is not None and int((rim_g1 & (z_vis >= 1) & active).sum()) >= 24:
                body = rim_g1 & (z_vis >= 1) & active
        if int(body.sum()) < 24:
            continue
        hero_med_z = float(np.median(z_vis[body]))
        bg_med_z = float(np.median(z_vis[collar]))
        delta_z = hero_med_z - bg_med_z
        is_inv = bool(delta_z < 0.0 or (hero_med_z <= 1.0 and n_int >= 4))
        if is_inv:
            inverted_heroes += 1
            defects.append(
                f"Depth inversion on hero '{name}': median cardstock Z={hero_med_z:.1f} "
                f"sits at/behind surrounding background Z={bg_med_z:.1f}."
            )
        hero_depth_checks.append({
            "name": name,
            "hero_median_z": round(hero_med_z, 2),
            "bg_median_z": round(bg_med_z, 2),
            "delta_z": round(delta_z, 2),
            "inverted": is_inv,
        })

    if not flat_art_support_ordered:
        if order_score < MIN_DEPTH_ORDER_CONSISTENCY:
            defects.append(
                f"Ordinal depth consistency {order_score:.2f} < {MIN_DEPTH_ORDER_CONSISTENCY:.2f} "
                f"(strict inversion rate {inv_rate:.2f})."
            )
        elif inv_rate > MAX_STRICT_INVERSION_RATE:
            defects.append(
                f"Strict depth inversion rate {inv_rate:.2f} > {MAX_STRICT_INVERSION_RATE:.2f} "
                f"(foreground layers swapped behind background)."
            )

    passed = bool(
        art_support_ok
        and order_score >= MIN_DEPTH_ORDER_CONSISTENCY
        and inv_rate <= MAX_STRICT_INVERSION_RATE
        and inverted_heroes == 0
    )
    g1_out: Dict[str, Any] = {
        "order_consistency": round(order_score, 3),
        "strict_inversion_rate": round(inv_rate, 3),
        "pairs_evaluated": n_sep,
        "inverted_heroes": inverted_heroes,
        "hero_depth_checks": hero_depth_checks,
    }
    if cumulative_aperture:
        g1_out["cumulative_aperture"] = True
    if flat_art_support_ordered:
        g1_out["flat_art_support_ordered"] = True
        g1_out["art_visible_frac"] = round(float(art_vis_frac or 0.0), 3)
        g1_out["visible_art_layers"] = int(visible_art_layers or 0)
    return passed, g1_out, defects


def _detect_intentional_contrast_apertures(
    hm: np.ndarray,
    glow_m: np.ndarray,
    z_vis: np.ndarray,
    tz: int,
    fg_thresh: int,
    bg_z: float,
    ad_lab: Optional[np.ndarray],
    plane_meta: Dict[int, Dict[str, Any]],
) -> np.ndarray:
    """Identify intentional lower-z luminous archways/windows and enclosed non-sky contrast motifs verified against adapted_rgb."""
    h, w = z_vis.shape
    out = np.zeros((h, w), dtype=bool)
    if ad_lab is None or not plane_meta or tz not in plane_meta:
        return out
    hm_px = int(hm.sum())
    if hm_px < 32:
        return out
    # Require genuine solid foreground structure around openings so vanished/0% heroes NEVER get exempted!
    raw_solid_frac = float((hm & (z_vis >= fg_thresh)).sum()) / float(hm_px)
    if raw_solid_frac < 0.40:
        return out

    hero_lab = plane_meta[tz]["lab"]
    k3 = np.ones((3, 3), dtype=np.uint8)
    solid_fg_all = z_vis >= fg_thresh
    verified_luminous = np.zeros((h, w), dtype=bool)
    verified_non_sky = np.zeros((h, w), dtype=bool)

    for j in range(0, fg_thresh):
        j_meta = plane_meta.get(j)
        if j_meta is None:
            continue
        j_lab = j_meta["lab"]
        j_role = j_meta["role"]
        j_anchor = j_meta["anchor_mode"]
        j_L = j_meta["L"]

        is_luminous_backing = bool(
            j <= 1
            and (
                (j == 0 and j_L >= 62.0)
                or (j_anchor == "backed_window" and j_L >= 62.0)
                or (j_L >= 68.0 and bool(_LUMINOUS_APERTURE_ROLE_RE.search(j_role)))
            )
        )
        is_ambient_sky = bool(
            (not is_luminous_backing)
            and j_anchor != "backed_window"
            and bool(_AMBIENT_SKY_ROLE_RE.search(j_role))
        )
        if is_ambient_sky:
            continue
        # Recognize both enclosed decorative contrast motifs and dark structural window backings (z >= 1, NOT sky).
        is_contrast_or_window = bool(
            (not is_ambient_sky)
            and (j >= 1 or is_luminous_backing)
            and float(np.linalg.norm(j_lab - hero_lab)) >= 14.0
        )
        if not (is_luminous_backing or is_contrast_or_window):
            continue

        cand_j = hm & (~glow_m) & (z_vis == j)
        if int(cand_j.sum()) < 8:
            continue
        n_cc, cc_j, st_j, _ = cv2.connectedComponentsWithStats(cand_j.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            if int(st_j[cid, cv2.CC_STAT_AREA]) < 8:
                continue
            comp = cc_j == cid
            # 1) Color verification against adapted_rgb: pixels MUST genuinely match swatch_j (<= 18 dE)
            #    and be clearly closer to swatch_j than to the hero's own foreground swatch!
            de_j = np.linalg.norm(ad_lab[comp] - j_lab[None, :], axis=1)
            de_hero = np.linalg.norm(ad_lab[comp] - hero_lab[None, :], axis=1)
            if float((de_j <= 18.0).mean()) < 0.65 or float(np.median(de_j)) > 18.0:
                continue
            if float(np.median(de_j)) + 6.0 >= float(np.median(de_hero)):
                continue
            verified_non_sky |= comp
            if is_luminous_backing:
                verified_luminous |= comp

    if not verified_non_sky.any():
        return out

    # 2) Topological framing on combined verified apertures (unites multi-layer nested dark window frames +
    #    glass panes such as Charcoal z=3 + Ocean Teal z=1 inside a camper cab, and z=0 rims adjoining glow_m).
    glow_in_hm = glow_m & hm
    combined_pool = verified_non_sky | glow_in_hm
    n_comb, cc_comb, _st_comb, _ = cv2.connectedComponentsWithStats(combined_pool.astype(np.uint8), connectivity=8)
    for cid in range(1, n_comb):
        c_comb = cc_comb == cid
        new_px = c_comb & verified_non_sky
        if int(new_px.sum()) < 8:
            continue
        perim = (cv2.dilate(c_comb.astype(np.uint8), k3) > 0) & (~c_comb)
        perim_n = int(perim.sum())
        if perim_n <= 0:
            continue
        framed_frac = float((perim & solid_fg_all).sum()) / float(perim_n)
        lum_px = int((c_comb & (verified_luminous | glow_in_hm)).sum())
        is_predom_luminous = bool(lum_px >= int(round(0.50 * float(c_comb.sum()))))
        if is_predom_luminous:
            # Arched doorways / backlit windows may meet the ground/bottom threshold on 1 side (3+ sides framed)
            if framed_frac < 0.58:
                continue
        else:
            # Non-luminous dark structural window backings & decorative contrast motifs (z >= 1)
            # must be tightly enclosed by solid foreground cardstock (never eroded outer edges into background!)
            if framed_frac < 0.72:
                continue
            bg_escape_frac = float((perim & (~hm) & (~solid_fg_all)).sum()) / float(perim_n)
            if bg_escape_frac > 0.15:
                continue
        out |= new_px

    # Never exempt more than 45% of the hero silhouette so solid cardstock mass always dominates
    if float((out | glow_m).sum()) > 0.45 * float(hm_px):
        return np.zeros((h, w), dtype=bool)
    return out


def _count_expected_and_visible_hero_colors(
    body: np.ndarray,
    z_vis: np.ndarray,
    hole_ceil: int,
    ad_lab: Optional[np.ndarray],
    collar_lab: Optional[np.ndarray],
    swatch_info: Dict[str, Any],
    plane_meta: Dict[int, Dict[str, Any]],
) -> Tuple[int, int, float]:
    """Count distinct non-background expected swatches in adapted_rgb vs visible compiled layers inside hero body."""
    body_px = int(body.sum())
    if ad_lab is None or body_px < 32:
        return 0, 0, 0.0

    pts_all = ad_lab[body]
    step = max(1, len(pts_all) // 2500)
    pts = pts_all[::step]

    # Collect non-background candidate planned swatches (exclude z <= hole_ceil and collar background matches)
    plan_labs_raw = swatch_info.get("plan_labs")
    plan_z_ids = swatch_info.get("plan_z_ids") or []
    cand_labs: List[np.ndarray] = []
    if isinstance(plan_labs_raw, np.ndarray) and plan_labs_raw.ndim == 2 and len(plan_labs_raw) > 0:
        for pos in range(len(plan_labs_raw)):
            zi = int(plan_z_ids[pos]) if pos < len(plan_z_ids) else pos
            lab_v = plan_labs_raw[pos]
            if zi <= hole_ceil:
                continue
            if collar_lab is not None and float(np.linalg.norm(lab_v - collar_lab)) < 16.0:
                continue
            cand_labs.append(lab_v)
    elif plane_meta:
        for zi, pm in sorted(plane_meta.items()):
            if int(zi) <= hole_ceil:
                continue
            lab_v = pm["lab"]
            if collar_lab is not None and float(np.linalg.norm(lab_v - collar_lab)) < 16.0:
                continue
            cand_labs.append(lab_v)

    expected_colors = 0
    if cand_labs:
        # Use full palette to avoid snapping background/collar pixels onto a distant hero swatch
        all_labs_list: List[np.ndarray] = []
        is_fg_swatch: List[bool] = []
        if isinstance(plan_labs_raw, np.ndarray) and plan_labs_raw.ndim == 2 and len(plan_labs_raw) > 0:
            for pos in range(len(plan_labs_raw)):
                zi = int(plan_z_ids[pos]) if pos < len(plan_z_ids) else pos
                lv = plan_labs_raw[pos]
                all_labs_list.append(lv)
                is_fg_swatch.append(
                    zi > hole_ceil and (collar_lab is None or float(np.linalg.norm(lv - collar_lab)) >= 16.0)
                )
        else:
            for zi, pm in sorted(plane_meta.items()):
                lv = pm["lab"]
                all_labs_list.append(lv)
                is_fg_swatch.append(
                    int(zi) > hole_ceil and (collar_lab is None or float(np.linalg.norm(lv - collar_lab)) >= 16.0)
                )
        pal_arr = np.stack(all_labs_list, axis=0)
        dists = np.linalg.norm(pts[:, None, :] - pal_arr[None, :, :], axis=-1)
        nearest = np.argmin(dists, axis=1)
        min_d = dists[np.arange(len(pts)), nearest]
        valid = min_d <= 26.0
        if int(valid.sum()) >= 24:
            counts = np.bincount(nearest[valid], minlength=len(all_labs_list))
            fg_clusters: List[Tuple[np.ndarray, int]] = []
            for k, cnt in enumerate(counts):
                if not is_fg_swatch[k] or int(cnt) <= 0:
                    continue
                lv = pal_arr[k]
                merged = False
                for ci, (clab, ccnt) in enumerate(fg_clusters):
                    if float(np.linalg.norm(lv - clab)) <= 18.0:
                        fg_clusters[ci] = (clab, ccnt + int(cnt))
                        merged = True
                        break
                if not merged:
                    fg_clusters.append((lv, int(cnt)))
            fg_total = float(sum(c for _, c in fg_clusters))
            if fg_total >= 24.0:
                expected_colors = sum(1 for _, c in fg_clusters if (float(c) / fg_total) >= 0.15)
    else:
        # Fallback greedy CIELAB clustering when plan_labs are unavailable
        q = np.round(pts / 10.0).astype(np.int32)
        keys = (q[:, 0] + 20) * 10000 + (q[:, 1] + 20) * 100 + (q[:, 2] + 20)
        uniq, cnts = np.unique(keys, return_counts=True)
        order = np.argsort(-cnts)
        clusters: List[Tuple[np.ndarray, int]] = []
        for u_i in order:
            center = np.median(pts[keys == uniq[u_i]], axis=0)
            if collar_lab is not None and float(np.linalg.norm(center - collar_lab)) < 18.0:
                continue
            merged = False
            for ci, (clab, ccnt) in enumerate(clusters):
                if float(np.linalg.norm(center - clab)) <= 22.0:
                    clusters[ci] = (clab, ccnt + int(cnts[u_i]))
                    merged = True
                    break
            if not merged:
                clusters.append((center, int(cnts[u_i])))
        total_c = float(sum(c for _, c in clusters))
        if total_c >= 24.0:
            expected_colors = sum(1 for _, c in clusters if (float(c) / total_c) >= 0.15)

    # Measure distinct visible foreground colors/layers in compiled z_vis inside body above local background
    fg_vis = body & (z_vis > hole_ceil)
    fg_vis_px = int(fg_vis.sum())
    if fg_vis_px < 24:
        return expected_colors, 0, 1.0

    comp_labs = swatch_info.get("comp_labs") or {}
    u_z, u_cnt = np.unique(z_vis[fg_vis], return_counts=True)
    vis_clusters: List[Tuple[Optional[np.ndarray], int]] = []
    for zv, cnt in zip(u_z.tolist(), u_cnt.tolist()):
        lab_z = comp_labs.get(int(zv))
        if lab_z is None and int(zv) in plane_meta:
            lab_z = plane_meta[int(zv)]["lab"]
        merged = False
        if lab_z is not None:
            for ci, (clab, ccnt) in enumerate(vis_clusters):
                if clab is not None and float(np.linalg.norm(lab_z - clab)) <= 12.0:
                    vis_clusters[ci] = (clab, ccnt + int(cnt))
                    merged = True
                    break
        if not merged:
            vis_clusters.append((lab_z, int(cnt)))
    shares = [float(cnt) / float(fg_vis_px) for _, cnt in vis_clusters]
    visible_colors = sum(1 for sh in shares if sh >= 0.05)
    max_color_share = max(shares, default=1.0)
    return expected_colors, visible_colors, max_color_share


def _evaluate_focal_hero_integrity(
    z_vis: np.ndarray,
    n_int: int,
    focal_heroes: Sequence[Dict[str, Any]],
    fg_mask: Optional[np.ndarray] = None,
    *,
    adapted_rgb_aligned: Optional[np.ndarray] = None,
    adaptation_plan: Optional[Dict[str, Any]] = None,
    layer_masks: Optional[Sequence[np.ndarray]] = None,
    cumulative_aperture: bool = False,
    compiled_swatch_info: Optional[Dict[str, Any]] = None,
    layer_metadata: Optional[Sequence[Any]] = None,
    object_assemblies: Optional[Sequence[Dict[str, Any]]] = None,
    style_profile: str = "classic",
    craft_mode: str = "shadowbox_framed",
) -> Tuple[bool, Dict[str, Any], List[str], np.ndarray]:
    """Gate 2: Verify every focal hero renders as a solid, contiguous foreground silhouette (not a sky hole or shards)."""
    h, w = z_vis.shape
    active = (
        (np.asarray(fg_mask) > 0)
        if (fg_mask is not None and np.asarray(fg_mask).shape == (h, w))
        else np.ones((h, w), dtype=bool)
    )
    defect_overlay = np.zeros((h, w), dtype=np.uint8)  # 1=solid hero ok, 2=recessed hole/missing, 3=glow/aperture ok
    defects: List[str] = []
    severe_defects: List[Dict[str, Any]] = []
    hero_reports: List[Dict[str, Any]] = []

    if not focal_heroes or n_int < 3:
        return True, {"heroes_checked": 0, "heroes": [], "all_solid": True, "severe_defects": []}, defects, defect_overlay

    ad_lab: Optional[np.ndarray] = None
    ad_fg_mask: Optional[np.ndarray] = None
    if isinstance(adapted_rgb_aligned, np.ndarray) and adapted_rgb_aligned.ndim == 3 and adapted_rgb_aligned.shape[2] >= 3:
        ad_u8 = (
            cv2.resize(np.asarray(adapted_rgb_aligned[:, :, :3], dtype=np.uint8), (w, h), interpolation=cv2.INTER_AREA)
            if adapted_rgb_aligned.shape[:2] != (h, w)
            else np.asarray(adapted_rgb_aligned[:, :, :3], dtype=np.uint8)
        )
        ad_lab = cv2.cvtColor(ad_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        if cumulative_aperture:
            ad_fg_mask = _compute_near_white_fg_mask(ad_u8)
    plane_meta = _extract_plane_swatch_meta(adaptation_plan, n_int)
    swatch_info = compiled_swatch_info if isinstance(compiled_swatch_info, dict) else {}
    same_assembly_lower_by_z: Dict[int, set[int]] = {}
    if is_object_native_mode_enabled(
        style_profile=style_profile,
        diecut_cumulative_aperture_stack=cumulative_aperture,
        mode=craft_mode,
    ):
        raw_oas = object_assemblies if object_assemblies is not None else (
            (adaptation_plan or {}).get("object_assemblies")
            or (((adaptation_plan or {}).get("raw_plan") or {}).get("object_assemblies") if isinstance((adaptation_plan or {}).get("raw_plan"), dict) else None)
            or ()
        )
        for asm in raw_oas or ():
            if not isinstance(asm, dict):
                continue
            p_zs = [int(pt["z_idx"]) for pt in (asm.get("parts") or ()) if isinstance(pt, dict) and pt.get("z_idx") is not None]
            for pz in p_zs:
                same_assembly_lower_by_z.setdefault(pz, set()).update(lz for lz in p_zs if 0 < lz < pz)
        if layer_metadata:
            by_aid: Dict[str, List[int]] = {}
            for lidx, lm in enumerate(layer_metadata):
                aids = lm.get("assembly_ids") if isinstance(lm, dict) else getattr(lm, "assembly_ids", None)
                if isinstance(aids, (list, tuple)):
                    for aid in aids:
                        if str(aid or "").strip():
                            by_aid.setdefault(str(aid).strip(), []).append(int(lidx))
            for idxs in by_aid.values():
                for pz in idxs:
                    same_assembly_lower_by_z.setdefault(pz, set()).update(lz for lz in idxs if 0 < lz < pz)
    best_plan_de: Optional[np.ndarray] = None
    if cumulative_aperture and ad_lab is not None:
        plabs = swatch_info.get("plan_labs")
        if isinstance(plabs, np.ndarray) and plabs.ndim == 2 and len(plabs) > 0:
            best_plan_de = np.min(np.linalg.norm(ad_lab[:, :, None, :] - plabs[None, None, :, :], axis=3), axis=2)

    all_ok = True
    for hr in focal_heroes:
        if not isinstance(hr, dict) or hr.get("mask") is None:
            continue
        name = str(hr.get("name") or "focal_hero")
        hero_role = str(hr.get("role") or "")
        raw_tz_d = int(hr.get("target_z_idx", max(2, n_int - 2)))
        is_open_frame = bool(_OPEN_FRAME_HERO_RE.search(name) or _OPEN_FRAME_HERO_RE.search(hero_role))
        is_wire_literal = bool(_LITERAL_WIRE_OR_LANTERN_RE.search(name) or _LITERAL_WIRE_OR_LANTERN_RE.search(hero_role))
        is_solid_obj = bool(_SOLID_OBJECT_HERO_RE.search(name))
        is_celestial_d = bool(_SKY_PHENOM_RE.search(name)) and (not is_solid_obj)
        is_wire_d = bool(_THIN_WIRE_LANTERN_RE.search(name)) and (not is_solid_obj) and ((not is_open_frame) or is_wire_literal)
        # Exempt ONLY explicit celestial/sky cutouts, thin wire/lantern strings, and z<=1 backings — NEVER solid heroes!
        if is_celestial_d or is_wire_d or raw_tz_d <= 1:
            continue
        hm = _resize_bool_mask(hr["mask"], h, w)
        if int(hm.sum()) < max(48, int(round(0.008 * float(h * w)))):
            # Skip tiny distant micro-accents (< 0.8% of aperture, e.g. sub-cuttable distant birds)
            continue
        norm_hr_lbl = re.sub(r"[_\-]+", " ", f"{name} {hero_role}")
        if (
            re.search(
                r"\b(archway|stone\s+arch|arch\s+surround|arch\s+frame|portal|facade|colonnade|colonade|outer\s+wall|stone\s+frame|masonry\s+arch)\b",
                norm_hr_lbl,
                re.IGNORECASE,
            )
            and not re.search(
                r"\b(rose\s+window|lantern|stained\s+glass|cabin|cottage|stag|deer|bauble|ornament|wreath|bell|candle|angel|snowman|santa)\b",
                norm_hr_lbl,
                re.IGNORECASE,
            )
        ):
            ys_ar, xs_ar = np.where(hm > 0)
            if ys_ar.size > 0:
                ar_span = float((int(ys_ar.max()) - int(ys_ar.min()) + 1) * (int(xs_ar.max()) - int(xs_ar.min()) + 1)) / float(max(1, h * w))
                if ar_span >= 0.50:
                    continue
        glow_m = _resize_bool_mask(hr["glow_mask"], h, w) if hr.get("glow_mask") is not None else np.zeros((h, w), dtype=bool)
        if cumulative_aperture:
            # Evaluate cumulative stained-glass die-cut hero against non-background visible foreground colors matching adapted_rgb:
            # lower cumulative color planes peeking cleanly through upper aperture windows ARE intentional stained-glass cells,
            # while collapsed 1-color silhouettes, wrong-color fills, or missing cut-away heroes still strictly fail!
            hero_fg = (hm & ad_fg_mask) if (ad_fg_mask is not None and int((hm & ad_fg_mask).sum()) >= 32) else hm
            if is_open_frame and ad_lab is not None:
                tz_cum = max(1, min(n_int - 1, raw_tz_d))
                fg_th_cum = max(2, tz_cum - 1) if n_int >= 4 else max(1, tz_cum)
                rim_cum = _extract_open_frame_adapted_mask(
                    hm, glow_m, ad_lab, tz_cum, fg_th_cum, plane_meta, swatch_info,
                )
                if rim_cum is not None and int(rim_cum.sum()) >= 32:
                    hero_fg = rim_cum
            if glow_m.any() and int((hero_fg & (~glow_m)).sum()) >= 32:
                hero_fg = hero_fg & (~glow_m)
            hero_px = int(hero_fg.sum())
            if hero_px < 32:
                continue

            comp_labs = swatch_info.get("comp_labs") or {}
            tz_map = swatch_info.get("target_z_map")
            plan_pos_map = swatch_info.get("plan_pos_map")
            if ad_lab is not None and comp_labs:
                de_vis = np.full((h, w), 999.0, dtype=np.float32)
                for k_idx, lab_k in comp_labs.items():
                    mk = hero_fg & (z_vis == int(k_idx))
                    if mk.any():
                        de_vis[mk] = np.linalg.norm(ad_lab[mk] - lab_k[None, :], axis=1)
                if best_plan_de is not None:
                    color_matched = hero_fg & (z_vis >= 0) & (de_vis <= 24.0) & (de_vis <= best_plan_de + 8.0)
                else:
                    color_matched = hero_fg & (z_vis >= 0) & (de_vis <= 24.0)
            elif isinstance(tz_map, np.ndarray) and tz_map.shape == (h, w):
                color_matched = hero_fg & (z_vis >= 0) & (z_vis == tz_map)
            else:
                color_matched = np.zeros((h, w), dtype=bool)

            solid_fg = hero_fg & color_matched
            solid_sum_raw = int(solid_fg.sum())
            solid_cov = float(solid_sum_raw) / float(hero_px)

            missing_px = hero_fg & (z_vis < 0)
            wrong_color_px = hero_fg & (z_vis >= 0) & (~color_matched)
            core_wrong = cv2.erode(wrong_color_px.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
            recessed = missing_px | core_wrong
            recessed_frac = float(recessed.sum()) / float(hero_px)

            # Strictly fail collapsed 1-color silhouettes when adapted artwork has >=2 distinct swatch colors in the hero or stack
            exp_src = (
                plan_pos_map
                if (isinstance(plan_pos_map, np.ndarray) and plan_pos_map.shape == (h, w))
                else (tz_map if (isinstance(tz_map, np.ndarray) and tz_map.shape == (h, w)) else None)
            )
            expected_colors = 0
            if exp_src is not None:
                vals_e, cnts_e = np.unique(exp_src[hero_fg], return_counts=True)
                expected_colors = sum(1 for v, c in zip(vals_e.tolist(), cnts_e.tolist()) if v >= 0 and float(c) / float(hero_px) >= 0.06)
            vals_z, cnts_z = np.unique(z_vis[hero_fg], return_counts=True)
            visible_hero_layers = sum(
                1 for v, c in zip(vals_z.tolist(), cnts_z.tolist())
                if v >= 0 and (not comp_labs or v in comp_labs) and float(c) / float(hero_px) >= 0.03
            )
            act_px = max(1, int(active.sum()))
            vals_s, cnts_s = np.unique(z_vis[active], return_counts=True)
            visible_stack_layers = sum(
                1 for v, c in zip(vals_s.tolist(), cnts_s.tolist())
                if v >= 0 and float(c) / float(act_px) >= 0.02
            )
            collapsed_single_color = bool(
                (expected_colors >= 2 and visible_hero_layers < 2)
                or (n_int >= 3 and visible_stack_layers < 2)
            )

            present_fg = hero_fg & (z_vis >= 0)
            n_cc, lbls = cv2.connectedComponents(present_fg.astype(np.uint8), connectivity=8)
            comp_areas: List[int] = []
            if n_cc > 1 and solid_sum_raw > 0:
                counts = np.bincount(lbls[solid_fg], minlength=n_cc)
                comp_areas = sorted([int(counts[c]) for c in range(1, len(counts)) if int(counts[c]) >= 16], reverse=True)
            frag_count = len(comp_areas)
            solid_sum = max(1, solid_sum_raw)
            top1_share = float(comp_areas[0]) / float(solid_sum) if comp_areas else 0.0
            contig_ok = bool(top1_share >= MIN_HERO_LARGEST_CC_SHARE and frag_count <= MAX_HERO_FRAGMENTS)

            hero_ok = bool(
                solid_cov >= MIN_HERO_SOLID_COVERAGE
                and recessed_frac <= MAX_HERO_RECESSED_HOLE_FRAC
                and contig_ok
                and (not collapsed_single_color)
            )
            raw_tz_c = int(hr.get("target_z_idx", max(2, n_int - 2)))
            clamped_tz_c = max(0, min(n_int - 1, raw_tz_c))
            if not hero_ok:
                all_ok = False
                reasons: List[str] = []
                if solid_cov < MIN_HERO_SOLID_COVERAGE:
                    reasons.append(f"solid_coverage={solid_cov:.0%}<{MIN_HERO_SOLID_COVERAGE:.0%}")
                if recessed_frac > MAX_HERO_RECESSED_HOLE_FRAC:
                    reasons.append(f"recessed_hole={recessed_frac:.0%}>{MAX_HERO_RECESSED_HOLE_FRAC:.0%}")
                if collapsed_single_color:
                    reasons.append(
                        f"collapsed_single_color(visible_layers={visible_hero_layers},expected_colors={expected_colors})"
                    )
                if not contig_ok:
                    reasons.append(f"fragmented(cc={frag_count}, top1={top1_share:.0%})")
                msg_c = f"Focal hero '{name}' failed cumulative stained-glass integrity ({', '.join(reasons)})."
                defects.append(msg_c)
                if solid_cov < MIN_HERO_SOLID_COVERAGE or recessed_frac > MAX_HERO_RECESSED_HOLE_FRAC or not contig_ok:
                    severe_defects.append(
                        SevereDefect(
                            code="SEVERE_HERO_MISSING_OR_OCCLUDED",
                            category="hero_object",
                            target=name,
                            layer_idx=clamped_tz_c,
                            measured=round(solid_cov, 3),
                            threshold=MIN_HERO_SOLID_COVERAGE,
                            message=msg_c,
                        ).to_dict()
                    )
                if collapsed_single_color:
                    severe_defects.append(
                        SevereDefect(
                            code="SEVERE_HERO_COLOR_COLLAPSE",
                            category="hero_object",
                            target=name,
                            layer_idx=clamped_tz_c,
                            measured=float(visible_hero_layers),
                            threshold=2.0,
                            message=(
                                f"Focal hero '{name}' collapsed to {visible_hero_layers} visible color(s) "
                                f"(expected {expected_colors} distinct swatches)."
                            ),
                        ).to_dict()
                    )

            defect_overlay[solid_fg] = 1
            defect_overlay[recessed] = 2
            if glow_m.any():
                defect_overlay[hm & glow_m] = 3

            hero_reports.append({
                "name": name,
                "target_z_idx": clamped_tz_c,
                "solid_foreground_coverage": round(solid_cov, 3),
                "recessed_hole_fraction": round(recessed_frac, 3),
                "intentional_aperture_fraction": 0.0,
                "fragment_count": frag_count,
                "largest_component_share": round(top1_share, 3),
                "visible_color_layers": visible_hero_layers,
                "collapsed_single_color": collapsed_single_color,
                "cumulative_aperture": True,
                "passed": hero_ok,
            })
            continue
        # Also allow compact enclosed z=0 window cutouts up to 28% of hero area when adapted_rgb is absent
        z0_in_hero = hm & (z_vis == 0)
        if not glow_m.any() and z0_in_hero.any() and float(z0_in_hero.sum()) <= 0.28 * float(hm.sum()):
            glow_m = z0_in_hero

        raw_tz = int(hr.get("target_z_idx", max(2, n_int - 2)))
        tz = max(1, min(n_int - 1, raw_tz))
        # Exempt ONLY explicit z=0 celestial/sky cutouts & thin luminous wire/lantern strings — NEVER vanished solid heroes!
        if raw_tz <= 1 or is_celestial_d or is_wire_d:
            defect_overlay[hm & (z_vis == 0)] = 3
            continue
        # Determine surrounding background Z median
        r_col = max(5, int(round(0.06 * min(h, w))))
        k_col = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_col + 1, 2 * r_col + 1))
        collar = (cv2.dilate(hm.astype(np.uint8), k_col) > 0) & (~hm) & (z_vis >= 1) & active
        bg_z = float(np.median(z_vis[collar])) if int(collar.sum()) >= 16 else 1.0
        collar_lab_med = (
            np.median(ad_lab[collar], axis=0).astype(np.float32)
            if (ad_lab is not None and int(collar.sum()) >= 16)
            else None
        )

        fg_thresh = max(2, tz - 1) if n_int >= 4 else max(1, tz)
        open_aperture_m = np.zeros((h, w), dtype=bool)
        adapted_rim: Optional[np.ndarray] = None
        eval_fg_thresh = fg_thresh
        if is_open_frame:
            adapted_rim = _extract_open_frame_adapted_mask(
                hm,
                glow_m,
                ad_lab,
                tz,
                fg_thresh,
                plane_meta,
                swatch_info,
                collar_lab_med,
                z_vis[collar] if int(collar.sum()) >= 16 else None,
            )
            if (
                adapted_rim is not None
                and tz in plane_meta
                and (tz - 1) >= fg_thresh
                and int(collar.sum()) >= 16
                and float((z_vis[collar] == (tz - 1)).mean()) >= 0.22
            ):
                eval_fg_thresh = tz
        if adapted_rim is not None:
            open_aperture_m = hm & (~adapted_rim) & (~glow_m)
            intentional_m = np.zeros((h, w), dtype=bool)
            excl_m = glow_m | open_aperture_m
            body = adapted_rim
        else:
            # Exclude color-verified intentional luminous archways/windows & enclosed non-sky contrast motifs (<= 18 dE in adapted_rgb)
            intentional_m = _detect_intentional_contrast_apertures(
                hm, glow_m, z_vis, tz, fg_thresh, bg_z, ad_lab, plane_meta
            )
            excl_m = glow_m | intentional_m
            body = hm & (~excl_m)
        body_px = int(body.sum())
        if body_px < 32:
            continue

        solid_fg = body & (z_vis >= eval_fg_thresh)
        asm_lower_zs = same_assembly_lower_by_z.get(tz)
        if asm_lower_zs:
            asm_lower_mask = body & np.isin(z_vis, sorted(asm_lower_zs))
            if ad_lab is not None and asm_lower_mask.any():
                comp_labs_g2 = swatch_info.get("comp_labs") or {}
                verified_asm_low = np.zeros((h, w), dtype=bool)
                for j_asm in asm_lower_zs:
                    if j_asm >= eval_fg_thresh:
                        continue
                    j_lab_v = comp_labs_g2.get(j_asm)
                    if j_lab_v is None and j_asm in plane_meta:
                        j_lab_v = plane_meta[j_asm]["lab"]
                    mj = asm_lower_mask & (z_vis == j_asm)
                    if mj.any() and j_lab_v is not None:
                        de_j_asm = np.linalg.norm(ad_lab[mj] - j_lab_v[None, :], axis=1)
                        verified_asm_low[mj] = de_j_asm <= 26.0
                asm_lower_mask = verified_asm_low
            if asm_lower_mask.any():
                solid_fg = solid_fg | asm_lower_mask
        solid_cov = float(solid_fg.sum()) / float(body_px)

        hole_ceil = min(int(math.floor(bg_z)), max(1, eval_fg_thresh - 1))
        recessed = body & (z_vis >= 0) & (z_vis <= hole_ceil) & (~solid_fg)
        recessed_frac = float(recessed.sum()) / float(body_px)

        # Framed & standard shadowbox multi-color collapse check (prevents multi-swatch hero collapsing onto 1 color!)
        expected_hero_colors, visible_hero_colors, max_hero_color_share = _count_expected_and_visible_hero_colors(
            body, z_vis, hole_ceil, ad_lab, collar_lab_med, swatch_info, plane_meta
        )
        collapsed_single_color = bool(
            expected_hero_colors >= 2
            and (visible_hero_colors < 2 or max_hero_color_share >= 0.92)
        )

        # Evaluate hero contiguity across valid closer foreground occluders (z_vis > tz) inside the hero bbox,
        # checking physical connectivity on L[tz] when layer_masks are provided so solid mid-layer heroes cleanly
        # overlapped by a closer foreground wall stay 1 piece while genuinely shredded heroes still fail!
        solid_sum_raw = int(solid_fg.sum())
        conn_domain = solid_fg
        if solid_sum_raw > 0:
            hb = _mask_bbox(hm)
            if hb is not None:
                by0, bx0, by1, bx1 = hb
                in_bbox = np.zeros((h, w), dtype=bool)
                in_bbox[by0:by1, bx0:bx1] = True
                phys_tz: Optional[np.ndarray] = None
                if layer_masks is not None and 0 <= tz < len(layer_masks):
                    cand_phys = _resize_bool_mask(layer_masks[tz], h, w)
                    if int((solid_fg & cand_phys).sum()) >= int(0.25 * solid_sum_raw):
                        phys_tz = cand_phys
                occ_fg = in_bbox & (z_vis > tz)
                if phys_tz is not None:
                    occ_fg = occ_fg & phys_tz
                if occ_fg.any():
                    k5 = np.ones((5, 5), dtype=np.uint8)
                    occ_seam = (cv2.dilate(occ_fg.astype(np.uint8), k5) > 0) & in_bbox & (z_vis >= fg_thresh)
                    if phys_tz is not None:
                        occ_seam = occ_seam & phys_tz
                    conn_domain = solid_fg | occ_fg | occ_seam

        n_cc, lbls = cv2.connectedComponents(conn_domain.astype(np.uint8), connectivity=8)
        comp_areas: List[int] = []
        if n_cc > 1 and solid_sum_raw > 0:
            counts = np.bincount(lbls[solid_fg], minlength=n_cc)
            comp_areas = sorted([int(counts[c]) for c in range(1, len(counts)) if int(counts[c]) >= 16], reverse=True)
        frag_count = len(comp_areas)
        solid_sum = max(1, solid_sum_raw)
        top1_share = float(comp_areas[0]) / float(solid_sum) if comp_areas else 0.0
        top2_share = float(sum(comp_areas[:2])) / float(solid_sum) if comp_areas else 0.0
        # If a higher foreground plane crosses the hero, allow top-2 split; otherwise require strong single-body continuity
        has_higher_cross = bool((body & (z_vis > tz)).sum() >= int(0.06 * body_px))
        contig_ok = (
            (top2_share >= 0.82 if has_higher_cross else top1_share >= MIN_HERO_LARGEST_CC_SHARE)
            and frag_count <= MAX_HERO_FRAGMENTS
        )

        # If adapted_rgb was omitted (ad_lab is None) on an open-frame/wreath/arch hero whose mask included
        # the hollow interior, accept ONLY an intact 1-piece rim spanning the full hero bounding box.
        open_rim_no_adapted_ok = False
        if is_open_frame and ad_lab is None and solid_cov >= 0.14 and frag_count == 1 and top1_share >= 0.88:
            hb_full = _mask_bbox(hm)
            hb_rim = _mask_bbox(solid_fg)
            if hb_full is not None and hb_rim is not None:
                fw = max(1, hb_full[3] - hb_full[1])
                fh = max(1, hb_full[2] - hb_full[0])
                rw = hb_rim[3] - hb_rim[1]
                rh = hb_rim[2] - hb_rim[0]
                if float(rw) >= 0.72 * float(fw) and float(rh) >= 0.72 * float(fh):
                    open_rim_no_adapted_ok = True

        hero_ok = bool(
            ((solid_cov >= MIN_HERO_SOLID_COVERAGE and recessed_frac <= MAX_HERO_RECESSED_HOLE_FRAC) or open_rim_no_adapted_ok)
            and contig_ok
            and (not collapsed_single_color)
        )
        if not hero_ok:
            all_ok = False
            reasons = []
            if solid_cov < MIN_HERO_SOLID_COVERAGE:
                reasons.append(f"solid_coverage={solid_cov:.0%}<{MIN_HERO_SOLID_COVERAGE:.0%}")
            if recessed_frac > MAX_HERO_RECESSED_HOLE_FRAC:
                reasons.append(f"recessed_hole={recessed_frac:.0%}>{MAX_HERO_RECESSED_HOLE_FRAC:.0%}")
            if collapsed_single_color:
                reasons.append(
                    f"collapsed_single_color(visible_colors={visible_hero_colors},expected_colors={expected_hero_colors},max_share={max_hero_color_share:.0%})"
                )
            if not contig_ok:
                reasons.append(f"fragmented(cc={frag_count}, top1={top1_share:.0%})")
            msg_h = f"Focal hero '{name}' failed solidity integrity ({', '.join(reasons)})."
            defects.append(msg_h)
            if solid_cov < MIN_HERO_SOLID_COVERAGE or recessed_frac > MAX_HERO_RECESSED_HOLE_FRAC or not contig_ok:
                severe_defects.append(
                    SevereDefect(
                        code="SEVERE_HERO_MISSING_OR_OCCLUDED",
                        category="hero_object",
                        target=name,
                        layer_idx=tz,
                        measured=round(solid_cov, 3),
                        threshold=MIN_HERO_SOLID_COVERAGE,
                        message=msg_h,
                    ).to_dict()
                )
            if collapsed_single_color:
                severe_defects.append(
                    SevereDefect(
                        code="SEVERE_HERO_COLOR_COLLAPSE",
                        category="hero_object",
                        target=name,
                        layer_idx=tz,
                        measured=round(max_hero_color_share, 3),
                        threshold=0.92,
                        message=(
                            f"Focal hero '{name}' had {expected_hero_colors} major colors in adapted artwork "
                            f"but collapsed onto {visible_hero_colors} visible color(s) (max_share={max_hero_color_share:.0%})."
                        ),
                    ).to_dict()
                )

        defect_overlay[solid_fg] = 1
        defect_overlay[recessed] = 2
        defect_overlay[excl_m] = 3

        hero_reports.append({
            "name": name,
            "target_z_idx": tz,
            "solid_foreground_coverage": round(solid_cov, 3),
            "recessed_hole_fraction": round(recessed_frac, 3),
            "intentional_aperture_fraction": round(float((intentional_m | open_aperture_m).sum()) / max(float(hm.sum()), 1.0), 3),
            "open_frame_rim": bool(is_open_frame),
            "fragment_count": frag_count,
            "largest_component_share": round(top1_share, 3),
            "expected_hero_colors": expected_hero_colors,
            "visible_color_layers": visible_hero_colors,
            "collapsed_single_color": collapsed_single_color,
            "passed": hero_ok,
        })

    g2_out: Dict[str, Any] = {
        "heroes_checked": len(hero_reports),
        "heroes": hero_reports,
        "all_solid": all_ok,
        "severe_defects": severe_defects,
    }
    if cumulative_aperture:
        g2_out["cumulative_aperture"] = True
    return all_ok, g2_out, defects, defect_overlay


def _build_blind_focal_crop_strip(
    preview_path: Path,
    focal_heroes: Sequence[Dict[str, Any]],
    interior_shape: Tuple[int, int],
    pad_px: int,
    full_shape: Tuple[int, int],
) -> Optional[Image.Image]:
    """Build an unlabeled zoomed crop strip from preview_25d.png around focal hero bounding boxes."""
    if not preview_path.is_file() or not focal_heroes:
        return None
    try:
        with Image.open(preview_path) as im:
            prv = im.convert("RGB")
    except Exception:
        return None

    pw, ph = prv.size
    ih, iw = interior_shape
    fh, fw = full_shape
    if ih <= 0 or iw <= 0 or fh <= 0 or fw <= 0:
        return None

    # Map interior coordinates to preview_25d coordinates (preview_25d adds small outer studio drop-shadow margin)
    crops: List[Tuple[str, Image.Image]] = []
    for idx, hr in enumerate(focal_heroes[:3], start=1):
        bbox = hr.get("bbox_px")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        by0, bx0, by1, bx1 = [int(v) for v in bbox]
        # Convert interior bbox into fractional full-canvas coords
        fx0 = max(0.0, float(bx0 + pad_px) / float(fw))
        fy0 = max(0.0, float(by0 + pad_px) / float(fh))
        fx1 = min(1.0, float(bx1 + pad_px) / float(fw))
        fy1 = min(1.0, float(by1 + pad_px) / float(fh))
        # Expand 22% around the hero for immediate figure-ground context
        mx = 0.22 * max(0.08, fx1 - fx0)
        my = 0.22 * max(0.08, fy1 - fy0)
        cx0 = max(0, int(round((fx0 - mx) * pw)))
        cy0 = max(0, int(round((fy0 - my) * ph)))
        cx1 = min(pw, int(round((fx1 + mx) * pw)))
        cy1 = min(ph, int(round((fy1 + my) * ph)))
        if (cx1 - cx0) < 24 or (cy1 - cy0) < 24:
            continue
        crop = prv.crop((cx0, cy0, cx1, cy1)).resize((260, 260), Image.Resampling.BILINEAR)
        crops.append((f"Crop {idx}", crop))

    if not crops:
        return None
    tile = 260
    pad = 12
    header = 24
    out = Image.new("RGB", (len(crops) * tile + (len(crops) + 1) * pad, tile + header + 2 * pad), (244, 240, 234))
    draw = ImageDraw.Draw(out)
    for i, (lbl, cim) in enumerate(crops):
        x0 = pad + i * (tile + pad)
        draw.text((x0 + 6, pad), lbl, fill=(35, 32, 28))
        out.paste(cim, (x0, pad + header))
    return out


def _call_gemini_json_blind(
    api_key: Optional[str],
    prompt_text: str,
    images_b64: Sequence[str],
    transport: Optional[Any] = None,
    timeout: float = 60.0,
    models_override: Optional[Sequence[str]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Run a fresh-context Gemini 4 JSON call (zero prior conversation history)."""
    clean_key = (api_key or "").strip()
    if not clean_key and transport is None:
        return None, None
    if clean_key and transport is None:
        _validate_api_key(clean_key)

    parts: List[Dict[str, Any]] = [{"text": prompt_text}]
    for b64 in images_b64:
        if b64:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.15,
        },
    }
    headers = {"x-goog-api-key": clean_key or "test-key", "Content-Type": "application/json"}
    cache_key = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16] if clean_key else "mock"
    memo = _BLIND_EYE_MODEL_CACHE.get(cache_key) if transport is None else None
    if models_override is not None:
        candidates = [str(m) for m in models_override if str(m).strip()]
    elif transport is not None:
        candidates = [CANDIDATE_TEXT_VISION_MODELS[0]]
    elif memo:
        candidates = [memo] + [m for m in CANDIDATE_TEXT_VISION_MODELS if m != memo]
    else:
        candidates = list(CANDIDATE_TEXT_VISION_MODELS)
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            for model_name in candidates:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                req_payload = payload
                if model_name.startswith("gemini-4-"):
                    req_payload = {
                        **payload,
                        "generationConfig": {
                            **payload["generationConfig"],
                            "thinkingConfig": {"thinkingBudget": 1024},
                        },
                    }
                try:
                    resp = client.post(url, json=req_payload, headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        txt = ""
                        for cand in (data.get("candidates") or []):
                            if not isinstance(cand, dict):
                                continue
                            for part in ((cand.get("content") or {}).get("parts") or []):
                                if isinstance(part, dict) and part.get("text") and not part.get("thought"):
                                    txt += str(part["text"])
                        if txt.strip():
                            parsed = _extract_json_object(txt)
                            if transport is None:
                                _BLIND_EYE_MODEL_CACHE[cache_key] = model_name
                            return parsed, model_name
                except Exception:
                    if models_override is not None:
                        continue
                    break
                if models_override is not None or resp.status_code in (400, 404):
                    continue
                break
    except Exception:
        return None, None
    return None, None


_POS_ORD_TOKENS = frozenset({
    "primary", "secondary", "first", "second", "third", "left", "right", "center", "middle",
    "top", "bottom", "upper", "lower", "large", "small", "main", "distant", "foreground",
    "background", "mini", "big", "little", "tall", "short", "front", "back", "central",
})
_PLURAL_COUNT_RE = re.compile(
    r"\b(?:two|three|four|five|pair\s+of|couple\s+of|dual|double|multiple|several|both|2|3|4|5)\b",
    re.IGNORECASE,
)


def _singularize_noun(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and tok[-3] in ("s", "x", "z", "h"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _token_subject_match(
    observed_blob: str,
    expected_subjects: Sequence[str],
    prompt: str,
    observed_objects: Optional[Sequence[str]] = None,
) -> Tuple[bool, List[str]]:
    """Count-aware lexical recognition check preventing 1 observed object from matching 2 same-noun heroes."""
    obs_low = observed_blob.lower()
    stop = {
        "with", "from", "into", "over", "under", "near", "that", "this", "cozy", "glowing",
        "layered", "paper", "cardstock", "shadowbox", "scene", "primary", "hero", "silhouette",
        "silhouettes", "crashing", "soaring", "coastal", "arch", "oval", "circle", "scalloped",
        "lightbox", "backlit", "diecut", "ornament", "topper", "cake", "frame", "framed",
        "monochrome", "ivory", "craft", "floating", "classic", "wooden", "hot", "air",
    }

    # Group expected subjects by their normalized base noun(s) to enforce count-aware multi-hero matching
    groups: Dict[Tuple[str, ...], List[Tuple[str, List[str], List[str]]]] = {}
    for subj in expected_subjects:
        s_str = str(subj).strip()
        if not s_str:
            continue
        raw_toks = re.findall(r"[a-z]{3,}", s_str.lower())
        pos_toks = [t for t in raw_toks if t in _POS_ORD_TOKENS]
        base_toks = [_singularize_noun(t) for t in raw_toks if t not in stop and t not in _POS_ORD_TOKENS]
        if not base_toks:
            base_toks = [_singularize_noun(t) for t in raw_toks if t not in stop]
        if not base_toks:
            continue
        gkey = tuple(sorted(set(base_toks)))
        groups.setdefault(gkey, []).append((s_str, base_toks, pos_toks))

    obs_obj_list = [str(x).lower() for x in (observed_objects or []) if str(x).strip()]
    matched: List[str] = []
    shortfall_multi_group = False

    for gkey, items in groups.items():
        needed = len(items)
        # Check whether any base token appears in obs_low (singular or plural)
        any_present = any(
            re.search(rf"\b{re.escape(bt)}s?\b", obs_low) is not None
            for bt in gkey
        )
        if not any_present:
            if needed >= 2:
                shortfall_multi_group = True
            continue

        if needed == 1:
            matched.append(items[0][0])
            continue

        # Multi-instance hero group (e.g. primary hot air balloon + secondary hot air balloon):
        # verify count via distinct observed_objects, plural/count phrasing, or distinct spatial positions!
        distinct_obj_hits = sum(
            1
            for ob in obs_obj_list
            if any(re.search(rf"\b{re.escape(bt)}s?\b", ob) is not None for bt in gkey)
        )
        plural_hits = 0
        for bt in gkey:
            if re.search(rf"\b(?:two|three|four|pair\s+of|couple\s+of|dual|double|multiple|several|both|2|3|4)\b[^.,;:\n]{{0,24}}\b{re.escape(bt)}s?\b", obs_low):
                plural_hits = max(plural_hits, 2)
            elif re.search(rf"\b{re.escape(bt)}s\b", obs_low) and not re.search(rf"\b(?:a|one|single|1)\s+(?:[a-z]+\s+){{0,2}}{re.escape(bt)}\b", obs_low):
                plural_hits = max(plural_hits, 2)
        # Check distinct positional markers (e.g. left + right, or second) mentioned alongside this noun
        pos_markers_in_obs = {
            p
            for p in ("left", "right", "center", "second", "two", "both", "pair")
            if re.search(rf"\b{p}\b", obs_low) is not None
        }
        distinct_pos_hits = 0
        if ("left" in pos_markers_in_obs and "right" in pos_markers_in_obs) or ("second" in pos_markers_in_obs):
            distinct_pos_hits = 2

        observed_count = max(distinct_obj_hits, plural_hits, distinct_pos_hits, 1)
        if observed_count >= needed:
            matched.extend(it[0] for it in items)
        else:
            shortfall_multi_group = True
            matched.extend(it[0] for it in items[:observed_count])

    if shortfall_multi_group:
        return False, matched
    if matched:
        return True, matched
    ptoks = [t for t in re.findall(r"[a-z]{4,}", (prompt or "").lower()) if t not in stop]
    hits = [t for t in ptoks if t in obs_low]
    return bool(hits), hits[:4]


def _collect_targeted_hero_names(
    focal_heroes: Sequence[Dict[str, Any]],
    adaptation_plan: Optional[Dict[str, Any]],
) -> List[str]:
    """Collect deduplicated solid foreground hero names from adaptation_plan['focal_heroes'] and peeler focal_heroes."""
    raw_entries: List[Dict[str, Any]] = []
    if isinstance(adaptation_plan, dict):
        for container in (adaptation_plan, adaptation_plan.get("raw_plan")):
            if isinstance(container, dict) and isinstance(container.get("focal_heroes"), list):
                raw_entries.extend(h for h in container["focal_heroes"] if isinstance(h, dict))
    for h in focal_heroes or ():
        if isinstance(h, dict):
            raw_entries.append(h)

    names: List[str] = []
    seen: set[str] = set()
    for hr in raw_entries:
        name = " ".join(str(hr.get("name") or hr.get("role") or "").strip().split())
        if not name:
            continue
        is_solid = bool(_SOLID_OBJECT_HERO_RE.search(name))
        raw_tz = hr.get("target_z_idx")
        if (not is_solid) and (
            _SKY_PHENOM_RE.search(name)
            or _THIN_WIRE_LANTERN_RE.search(name)
            or (raw_tz is not None and int(raw_tz) <= 1)
        ):
            continue
        key = re.sub(r"[\s_-]+", "_", name.lower())
        if key not in seen:
            seen.add(key)
            names.append(name)
    return names


def _blind_eye_mode_domain_text(craft_mode: str) -> Tuple[str, str, str]:
    """Return canonical (craft_label, domain_rule, rating_target) for Blind-Eye VLM prompts."""
    if craft_mode == "led_lightbox":
        return (
            "physical backlit monochrome LED paper-cut lightbox render",
            "IMPORTANT LED LIGHTBOX DOMAIN RULE: Backlit ivory-paper LED lightboxes are INTENTIONALLY MONOCHROME "
            "(every sheet is the same warm-ivory cardstock lit from behind, creating glowing cream-to-amber-to-dark "
            "luminance gradient silhouettes purely through stacked paper thickness). NEVER dock visual_craft_score "
            "for being monochrome, warm ivory/amber/sepia, or single-hue! Judge strictly on crisp, unmistakable "
            "silhouette recognizability, smooth backlit depth progression from bright glowing background to dark "
            "foreground, and absence of shredded silhouettes or accidental holes in solid subjects.\n",
            "a gallery-worthy illuminated backlit paper LED lightbox a human would be proud to display",
        )
    if craft_mode == "diecut_ornament":
        return (
            "standalone unframed layered-cardstock die-cut ornament render",
            "IMPORTANT DIE-CUT ORNAMENT DOMAIN RULE: This is a STANDALONE, UNFRAMED SHAPED DIE-CUT PAPER ORNAMENT "
            "displayed on a studio backdrop — it intentionally has NO outer rectangular mat frame or shadowbox border, "
            "and it intentionally includes a circular hanging eyelet loop at the top (plus an optional welded bottom "
            "text plaque). NEVER dock visual_craft_score for lacking an outer mat frame or for the top hanging eyelet! "
            "Small bright stars, windows, or sparkles revealed through clean cutouts are classic paper craft, NOT defects. "
            "If a welded bottom plaque uses single-piece stencil-cutout lettering, intentional thin (~1.2 mm) stencil "
            "bridges on enclosed letters/digits (O, 0, 8, A, B, D, P, Q, R) keep interior counters attached for 1-piece "
            "Cricut cutting and are NOT defects when clean and legible.\n",
            "a gift-worthy standalone layered-cardstock die-cut ornament a human would be proud to hang or gift",
        )
    if craft_mode == "diecut_cake_topper":
        return (
            "standalone unframed layered-cardstock die-cut cake topper render",
            "IMPORTANT DIE-CUT CAKE TOPPER DOMAIN RULE: This is a STANDALONE, UNFRAMED SHAPED DIE-CUT PAPER CAKE TOPPER "
            "displayed on a studio backdrop — it intentionally has NO outer rectangular mat frame or shadowbox border, "
            "and it may include a welded bottom text banner plaque with layered cut letters. NEVER dock visual_craft_score "
            "for lacking an outer mat frame or for the welded bottom text banner! Small bright stars, windows, or highlights "
            "revealed through clean cutouts are classic paper craft, NOT defects. "
            "If a welded bottom plaque uses single-piece stencil-cutout lettering, intentional thin (~1.2 mm) stencil "
            "bridges on enclosed letters/digits (O, 0, 8, A, B, D, P, Q, R) keep interior counters attached for 1-piece "
            "Cricut cutting and are NOT defects when clean and legible.\n",
            "a gift-worthy standalone layered-cardstock die-cut cake topper a human would be proud to display",
        )
    return (
        "physical layered-cardstock shadowbox render",
        "IMPORTANT PAPER-CRAFT DOMAIN RULE: Luminous/celestial sky or window elements (crescent moons, stars, sun, "
        "aurora ribbons, glowing light beams, and lit interior windows) are INTENTIONALLY placed on bright "
        "recessed backing sheets revealed through clean cutouts in darker sky/wall sheets—that is classic shadowbox craft, "
        "NOT a defect! Reserve 'has_recessed_hole_subject' and score deductions strictly for SOLID PHYSICAL OBJECTS "
        "(structures, towers, vessels, animals, trees, cliffs, figures) that appear hollow/sunken/inverted. "
        "If a greeting plaque uses single-piece stencil-cutout lettering, intentional thin (~1.2 mm) stencil bridges "
        "on enclosed letters/digits (O, 0, 8, A, B, D, P, Q, R) keep interior counters attached for 1-piece Cricut "
        "cutting and are NOT defects when clean and legible.\n",
        "a gallery-worthy physical paper shadowbox a human would be proud to frame",
    )


def build_blind_eye_step1_prompt(
    *,
    mode: str = "shadowbox_framed",
    style_profile: str = "classic",
) -> str:
    """Canonical Step 1 zero-prior Blind-Eye VLM prompt shared by GeminiApiDriver and HostAgentArtifactDriver."""
    craft_mode = str(mode or "shadowbox_framed").strip().lower()
    craft_label, domain_rule, rating_target = _blind_eye_mode_domain_text(craft_mode)
    contour_rule = (
        "STYLE NOTE — 14-16L CONTOUR-RELIEF SHADOWBOX: Smooth concentric iso-contour color bands and intentional "
        "braided/slotted water or texture lattices are deliberate sculptural paper-craft layers, NOT shredded scraps. "
        "Still flag broken lattices, collapsed slabs, or broken geometric motif symmetry.\n"
        if str(style_profile or "classic").strip().lower() == "contour_relief"
        else ""
    )
    return (
        f"You are an independent, skeptical human-eye quality inspector evaluating a {craft_label}.\n"
        "You have ZERO information about what the creator intended to depict. Do NOT guess generously.\n"
        "Inspect the full craft preview (Image 1) and any zoomed unlabeled crops (Image 2 if provided).\n"
        "First analyze the actual pixels carefully, then judge:\n"
        f"{domain_rule}"
        f"{contour_rule}"
        "1. What concrete physical objects do you clearly recognize as solid, coherent paper-cut shapes?\n"
        "2. Check strictly for these fatal paper-cut craft defects:\n"
        "   - has_recessed_hole_subject: Does any SOLID focal object (structures, towers, vessels, animals, trees, cliffs, figures) "
        "look 'suggested at' or carved as a SUNKEN NEGATIVE HOLE in the background instead of a solid raised foreground cardstock object?\n"
        "   - has_shredded_or_floating_subject: Is any main subject broken into confusing disconnected strips/shards, warbled blobs, "
        "messy blotchy/Rorschach cutouts on walls (e.g., ragged steam/smoke holes), or awkward unnatural tethers reaching across the sky?\n"
        "   - has_depth_inversion: Does a foreground element (e.g., cliff, bushes, building, animal) appear sunken behind ocean, clouds, or sky?\n"
        f"3. Rate visual_craft_score (0.0 to 10.0) strictly as {rating_target} "
        "(score <= 5.5 if any solid main subject is sunken, shredded, unrecognizable, camouflaged into the background, or marred by messy "
        "warbled cutouts; >= 8.0 ONLY if the hero pops clearly with crisp, unmistakable craft details and balanced aesthetics).\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "observed_scene": "plain 1-2 sentence description of what is actually visible",\n'
        '  "observed_objects": ["solid recognizable object 1", "..."],\n'
        '  "crop_observations": [{"crop": 1, "looks_like": "...", "is_solid_object": true, "defect": "none|recessed_hole|shredded|depth_inverted|unrecognizable"}],\n'
        '  "has_recessed_hole_subject": false,\n'
        '  "has_shredded_or_floating_subject": false,\n'
        '  "has_depth_inversion": false,\n'
        '  "visual_craft_score": 8.0,\n'
        '  "defect_notes": ["specific concrete flaw if any"]\n'
        "}"
    )


def build_blind_eye_step2b_prompt(
    target_hero_names: Sequence[str],
    *,
    mode: str = "shadowbox_framed",
    custom_text: Optional[str] = None,
    allow_multipiece_applique: Optional[bool] = None,
    text_style: Optional[str] = None,
) -> str:
    """Canonical Step 2B targeted per-hero, symmetry, and punctuation prompt shared by both AI drivers."""
    craft_mode = str(mode or "shadowbox_framed").strip().lower()
    craft_label, _, _ = _blind_eye_mode_domain_text(craft_mode)
    clean_custom_text = " ".join(str(custom_text or "").strip().split())
    norm_text_style = str(text_style or "").strip().lower()
    is_stencil_cutout = bool(
        clean_custom_text
        and (
            norm_text_style == "stencil_cutout"
            or (norm_text_style != "loose_letters" and allow_multipiece_applique is False)
        )
    )
    stencil_rule_2b = (
        "STENCIL-CUTOUT PLAQUE RULE: This text is cut as a single-piece cardstock stencil plaque "
        "(zero loose drop-out counter islands). Enclosed-counter glyphs (O, 0, 8, A, B, D, P, Q, R, %, "
        "a, b, d, e, g, o, p, q) INTENTIONALLY have thin (~1.2 mm) stencil bridges holding their interior "
        "counters attached to the plaque face. Do NOT mark exact_match_including_punctuation=false or list "
        "a glyph in missing_or_merged_glyphs solely because of clean, legible stencil bridges; DO fail missing "
        "punctuation dots (e.g. '!' or '?' missing its dot), fused unreadable blobs, or missing characters.\n"
        if is_stencil_cutout
        else ""
    )
    typo_block = (
        f"Expected exact banner/greeting text (MUST verify every letter, counter hole in A/B/D/O/P/Q/R, "
        f"and punctuation dots such as '!' and '?' — an exclamation mark missing its dot is a SEVERE defect): "
        f"{clean_custom_text!r}\n{stencil_rule_2b}"
        if clean_custom_text
        else "Expected exact banner/greeting text: null (no custom text requested).\n"
    )
    return (
        f"You are a strict physical craft forensic auditor inspecting the compiled SVG preview (Image 1) of a {craft_label}.\n"
        f"Intended primary focal subjects (inspect EVERY SINGLE ONE individually in Image 1): {json.dumps(list(target_hero_names))}\n"
        f"{typo_block}"
        "For EVERY listed focal hero, judge strictly:\n"
        "- present: Is the hero visibly present as a solid paper-cut object (not missing, vanished, or carved as a sunken hole)?\n"
        "- recognizable: Is it unmistakably recognizable as that object?\n"
        "- shape_crisp: Is its overall silhouette true to form (NOT severely melted, blobby, or collapsed into an amorphous slab)? "
        "Note: physical >= 1.0 mm Cricut drag-blade cardstock peel-necks naturally round or omit sub-millimeter miniature details "
        "(tiny dock pilings, canoe tips, window mullions, noren slits, fine twigs); do NOT mark shape_crisp=false for normal "
        "paper-craft simplification when the hero's primary silhouette is recognizable and clean.\n"
        "- distinct_from_background: Does it pop clearly from its immediate background (NOT camouflaged or tone-on-tone)?\n"
        "- symmetry_intact: For intentionally symmetric/radial geometric motifs (multi-petal flowers, snowflakes, starbursts, mandalas, medallions, circular wreaths), verify matching petals/spokes/lobes WITHOUT missing petals or amputated spokes (set symmetry_intact=true for naturally asymmetric organic subjects like wolves, pine trees, mountains, castles).\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "hero_verdicts": [\n'
        '    {"hero_name": "...", "present": true, "recognizable": true, "shape_crisp": true, '
        '"distinct_from_background": true, "symmetry_intact": true, '
        '"defect_type": "none|missing|unrecognizable|gloopy_shape|low_contrast|broken_symmetry", "evidence": "..."}\n'
        "  ],\n"
        '  "typography_verdict": {\n'
        f'    "expected_text": {json.dumps(clean_custom_text or "")},\n'
        '    "observed_text": "...",\n'
        '    "exact_match_including_punctuation": true,\n'
        '    "missing_or_merged_glyphs": []\n'
        "  }\n"
        "}"
    )


def _run_blind_eye_vlm_audit(
    preview_path: Path,
    focal_heroes: Sequence[Dict[str, Any]],
    interior_shape: Tuple[int, int],
    pad_px: int,
    full_shape: Tuple[int, int],
    expected_subjects: Sequence[str],
    prompt: str,
    api_key: Optional[str],
    transport: Optional[Any] = None,
    craft_mode: str = "shadowbox_framed",
    *,
    adaptation_plan: Optional[Dict[str, Any]] = None,
    custom_text: Optional[str] = None,
    allow_multipiece_applique: Optional[bool] = None,
    text_style: Optional[str] = None,
    style_profile: str = "classic",
    ai_driver: Optional[Any] = None,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """Gate 3: Fresh-context zero-prior Blind-Eye VLM inspection + Step 2B targeted per-hero & punctuation audit."""
    defects: List[str] = []
    use_external_driver = ai_driver is not None and getattr(ai_driver, "driver_name", "") != "gemini_api"
    if not use_external_driver and not (api_key and str(api_key).strip()) and transport is None:
        return True, {
            "mode": "offline_skipped",
            "craft_mode": craft_mode,
            "visual_craft_score": None,
            "primary_subject_recognized": None,
            "has_recessed_hole_subject": False,
            "has_shredded_or_floating_subject": False,
            "has_depth_inversion": False,
            "observed_scene": "",
            "observed_objects": [],
            "hero_verdicts": [],
            "typography_verdict": None,
            "severe_defects": [],
        }, defects

    if not preview_path.is_file():
        return False, {"mode": "missing_preview", "craft_mode": craft_mode, "visual_craft_score": 0.0}, [
            "Missing preview_25d.png for Blind-Eye audit."
        ]

    with Image.open(preview_path) as im_p:
        imgs_b64 = [_encode_pil_jpeg_b64(im_p, max_side=768)]
    crop_strip = _build_blind_focal_crop_strip(preview_path, focal_heroes, interior_shape, pad_px, full_shape)
    if crop_strip is not None:
        imgs_b64.append(_encode_pil_jpeg_b64(crop_strip, max_side=768))

    craft_label, _, _ = _blind_eye_mode_domain_text(craft_mode)
    # STEP 1: Zero-prior blind inspection (ZERO prompt, ZERO expected subject names!)
    blind_prompt = build_blind_eye_step1_prompt(mode=craft_mode, style_profile=style_profile)
    retried = False
    if use_external_driver:
        obs = ai_driver.visual_judge(
            "blind_eye_step1",
            {
                "mode": craft_mode,
                "style_profile": style_profile,
                "preview_25d_path": str(preview_path),
            },
            [preview_path],
        )
        model_used = str(getattr(ai_driver, "driver_name", "host_artifact"))
        if isinstance(obs, dict) and obs.get("mode") == "offline_skipped" and "observed_scene" not in obs:
            return True, {
                "mode": "offline_skipped",
                "craft_mode": craft_mode,
                "visual_craft_score": None,
                "primary_subject_recognized": None,
                "has_recessed_hole_subject": False,
                "has_shredded_or_floating_subject": False,
                "has_depth_inversion": False,
                "observed_scene": "",
                "observed_objects": [],
                "hero_verdicts": [],
                "typography_verdict": None,
                "severe_defects": [],
            }, defects
    else:
        obs, model_used = _call_gemini_json_blind(api_key, blind_prompt, imgs_b64, transport=transport)
        if not isinstance(obs, dict):
            retried = True
            time.sleep(BLIND_EYE_RETRY_BACKOFF_S)
            obs, model_used = _call_gemini_json_blind(
                api_key,
                blind_prompt,
                imgs_b64,
                transport=transport,
                models_override=BLIND_EYE_FALLBACK_MODELS,
            )
    if not isinstance(obs, dict):
        # Never return a vacuous 3/3 PASS when online Blind-Eye verification fails (vlm_unavailable)
        defects.append(
            "Blind-Eye VLM audit unavailable after fallback retry across "
            f"{list(BLIND_EYE_FALLBACK_MODELS)} (vlm_unavailable)."
        )
        return False, {
            "mode": "vlm_unavailable",
            "craft_mode": craft_mode,
            "model_used": model_used,
            "visual_craft_score": None,
            "primary_subject_recognized": None,
            "has_recessed_hole_subject": False,
            "has_shredded_or_floating_subject": False,
            "has_depth_inversion": False,
            "retry_attempted": retried,
        }, defects

    score = float(obs.get("visual_craft_score", 0.0) or 0.0)
    recessed_flag = bool(obs.get("has_recessed_hole_subject", False))
    shredded_flag = bool(obs.get("has_shredded_or_floating_subject", False))
    inverted_flag = bool(obs.get("has_depth_inversion", False))
    obs_scene = str(obs.get("observed_scene") or "").strip()
    obs_objs = [str(x).strip() for x in (obs.get("observed_objects") or []) if str(x).strip()]
    crop_obs = list(obs.get("crop_observations") or [])
    notes = [str(x).strip() for x in (obs.get("defect_notes") or []) if str(x).strip()]

    # STEP 2: Strictly post-hoc recognition match (text-only, count-aware comparison of blind observations to intended focal subjects)
    obs_blob = f"{obs_scene} | {' '.join(obs_objs)} | {json.dumps(crop_obs)}"
    exp_list = [str(s).strip() for s in expected_subjects if str(s).strip()]
    recognized, matched = _token_subject_match(obs_blob, exp_list, prompt, observed_objects=obs_objs)
    match_reason = "lexical_match" if recognized else "no_lexical_match"
    if (not recognized) and (not use_external_driver) and (api_key or transport is not None) and (exp_list or (prompt or "").strip()):
        match_prompt = (
            f"A blind visual inspector (who never saw the prompt) looked at a {craft_label} and reported:\n"
            f"Observed scene: {obs_scene}\n"
            f"Observed solid objects: {json.dumps(obs_objs)}\n"
            f"Crop observations: {json.dumps(crop_obs)}\n"
            f"Intended prompt: {prompt!r}\n"
            f"Intended primary focal subjects: {json.dumps(exp_list)}\n"
            "Did the blind inspector clearly recognize EVERY expected primary focal subject AND matching count "
            "(allowing synonyms like house/cottage, sea/ocean, ship/sailboat, dog/retriever, but NEVER letting 1 single "
            "observed object satisfy 2 distinct expected objects of the same type)?\n"
            'Return ONLY JSON: {"primary_subject_recognized": true|false, "matched_subjects": [...], "reason": "..."}'
        )
        m_override = (model_used,) if model_used else None
        m_res, _ = _call_gemini_json_blind(
            api_key, match_prompt, (), transport=transport, models_override=m_override
        )
        if not isinstance(m_res, dict):
            time.sleep(BLIND_EYE_RETRY_BACKOFF_S)
            m_res, _ = _call_gemini_json_blind(
                api_key,
                match_prompt,
                (),
                transport=transport,
                models_override=BLIND_EYE_FALLBACK_MODELS,
            )
        if isinstance(m_res, dict) and "primary_subject_recognized" in m_res:
            recognized = bool(m_res.get("primary_subject_recognized"))
            matched = [str(x) for x in (m_res.get("matched_subjects") or [])]
            match_reason = str(m_res.get("reason") or "vlm_semantic_match")

    # STEP 2B: Targeted Per-Hero & Exact-Punctuation VLM Audit (strictly AFTER zero-prior Step 1 so Step 1 has zero leakage!)
    vlm_severe_defects: List[Dict[str, Any]] = []
    hero_verdicts_out: List[Dict[str, Any]] = []
    typography_verdict_out: Optional[Dict[str, Any]] = None
    target_hero_names = _collect_targeted_hero_names(focal_heroes, adaptation_plan)
    clean_custom_text = " ".join(str(custom_text or "").strip().split())
    if (use_external_driver or api_key or transport is not None) and (target_hero_names or clean_custom_text) and imgs_b64:
        step2b_prompt = build_blind_eye_step2b_prompt(
            target_hero_names,
            mode=craft_mode,
            custom_text=clean_custom_text or None,
            allow_multipiece_applique=allow_multipiece_applique,
            text_style=text_style,
        )
        if use_external_driver:
            s2b_res = ai_driver.visual_judge(
                "blind_eye_step2b",
                {
                    "mode": craft_mode,
                    "target_hero_names": target_hero_names,
                    "custom_text": clean_custom_text or None,
                    "allow_multipiece_applique": allow_multipiece_applique,
                    "text_style": text_style,
                    "style_profile": style_profile,
                    "preview_25d_path": str(preview_path),
                },
                [preview_path],
            )
            if isinstance(s2b_res, dict) and s2b_res.get("mode") == "offline_skipped" and "hero_verdicts" not in s2b_res:
                s2b_res = None
        else:
            s2b_override = (model_used,) if model_used else None
            s2b_res, _ = _call_gemini_json_blind(
                api_key, step2b_prompt, [imgs_b64[0]], transport=transport, models_override=s2b_override
            )
            if not isinstance(s2b_res, dict):
                time.sleep(BLIND_EYE_RETRY_BACKOFF_S)
                s2b_res, _ = _call_gemini_json_blind(
                    api_key,
                    step2b_prompt,
                    [imgs_b64[0]],
                    transport=transport,
                    models_override=BLIND_EYE_FALLBACK_MODELS,
                )
        if isinstance(s2b_res, dict):
            raw_hvs = s2b_res.get("hero_verdicts")
            if isinstance(raw_hvs, list):
                for hv in raw_hvs:
                    if not isinstance(hv, dict):
                        continue
                    h_name = str(hv.get("hero_name") or "focal_hero").strip()
                    present = bool(hv.get("present", True))
                    recog_h = bool(hv.get("recognizable", True))
                    crisp = bool(hv.get("shape_crisp", True))
                    distinct = bool(hv.get("distinct_from_background", True))
                    sym_ok = bool(hv.get("symmetry_intact", True))
                    dtype = str(hv.get("defect_type") or "none").strip().lower()
                    evid = str(hv.get("evidence") or "").strip()
                    hv_clean = {
                        "hero_name": h_name,
                        "present": present,
                        "recognizable": recog_h,
                        "shape_crisp": crisp,
                        "distinct_from_background": distinct,
                        "symmetry_intact": sym_ok,
                        "defect_type": dtype,
                        "evidence": evid,
                    }
                    hero_verdicts_out.append(hv_clean)
                    if not (present and recog_h and crisp and distinct and sym_ok):
                        step1_clean_crops = bool(
                            (not use_external_driver)
                            and score >= 8.0
                            and (not recessed_flag)
                            and (not shredded_flag)
                            and all(
                                not isinstance(co, dict)
                                or (
                                    bool(co.get("is_solid_object", True))
                                    and str(co.get("defect") or "none").strip().lower() in ("", "none", "null", "n/a")
                                )
                                for co in crop_obs
                            )
                        )
                        is_minor_crisp_only = bool(
                            step1_clean_crops
                            and present
                            and recog_h
                            and distinct
                            and sym_ok
                            and (not crisp)
                            and not any(
                                k in dtype
                                for k in ("symmetr", "asymmetr", "petal", "missing", "occlud", "hole", "vanish", "contrast", "camouflag", "blend", "unrecogniz")
                            )
                        )
                        if is_minor_crisp_only:
                            notes.append(
                                f"Step 2B minor cardstock detail simplification advisory on '{h_name}'"
                                + (f": {evid}" if evid else ".")
                            )
                            continue
                        if (not sym_ok) or any(k in dtype for k in ("symmetr", "asymmetr", "petal")):
                            code_h = "SEVERE_BROKEN_MOTIF_SYMMETRY"
                        elif (not present) or any(k in dtype for k in ("missing", "occlud", "hole", "vanish")):
                            code_h = "SEVERE_HERO_MISSING_OR_OCCLUDED"
                        elif (not distinct) or any(k in dtype for k in ("contrast", "camouflag", "blend")):
                            code_h = "SEVERE_HERO_LOW_CONTRAST"
                        elif (not crisp) or any(k in dtype for k in ("gloop", "melt", "blob", "lump", "warp", "shape")):
                            code_h = "SEVERE_HERO_GLOOPY_SHAPE"
                        else:
                            code_h = "SEVERE_HERO_UNRECOGNIZABLE_VLM"
                        flags_failed = [
                            lbl
                            for lbl, ok_f in (
                                ("present", present),
                                ("recognizable", recog_h),
                                ("shape_crisp", crisp),
                                ("distinct_from_background", distinct),
                                ("symmetry_intact", sym_ok),
                            )
                            if not ok_f
                        ]
                        msg_hv = (
                            f"Targeted VLM audit failed hero '{h_name}' ({', '.join(flags_failed)})"
                            + (f": {evid}" if evid else ".")
                        )
                        vlm_severe_defects.append(
                            SevereDefect(
                                code=code_h,
                                category=("symmetry" if code_h == "SEVERE_BROKEN_MOTIF_SYMMETRY" else "vlm_recognition"),
                                target=h_name,
                                message=msg_hv,
                            ).to_dict()
                        )
                        defects.append(msg_hv)
                        score = min(score, 4.5)

            raw_tv = s2b_res.get("typography_verdict")
            if clean_custom_text and isinstance(raw_tv, dict):
                obs_txt = str(raw_tv.get("observed_text") or "").strip()
                exact_ok = raw_tv.get("exact_match_including_punctuation")
                raw_mm = raw_tv.get("missing_or_merged_glyphs")
                missing_glyphs = [
                    str(g).strip()
                    for g in (raw_mm if isinstance(raw_mm, list) else [])
                    if str(g).strip() and str(g).strip().lower() not in ("none", "n/a", "null")
                ]
                typography_verdict_out = {
                    "expected_text": clean_custom_text,
                    "observed_text": obs_txt,
                    "exact_match_including_punctuation": bool(exact_ok) if exact_ok is not None else (not missing_glyphs),
                    "missing_or_merged_glyphs": missing_glyphs,
                }
                if (exact_ok is False) or bool(missing_glyphs):
                    msg_tv = (
                        f"Targeted VLM typography audit failed for '{clean_custom_text}': "
                        f"observed={obs_txt!r}, exact_match={exact_ok}, missing_or_merged={missing_glyphs}."
                    )
                    vlm_severe_defects.append(
                        SevereDefect(
                            code="SEVERE_TYPOGRAPHY_MISMATCH_VLM",
                            category="typography",
                            target=clean_custom_text,
                            message=msg_tv,
                        ).to_dict()
                    )
                    defects.append(msg_tv)
                    score = min(score, 4.5)

    if recessed_flag:
        defects.append("Blind-Eye VLM flagged a focal subject carved as a sunken recessed negative hole instead of a solid cardstock object.")
    if shredded_flag:
        defects.append("Blind-Eye VLM flagged a shredded, fragmented, or floating subject silhouette.")
    if inverted_flag:
        defects.append("Blind-Eye VLM flagged foreground-behind-background depth inversion.")
    if not recognized:
        defects.append(
            f"Blind-Eye VLM failed to recognize primary subject ({exp_list[:2] or [prompt[:40]]}) "
            f"— saw only: {obs_objs[:5] or [obs_scene[:80]]}."
        )
    if score < MIN_BLIND_EYE_SCORE:
        defects.append(f"Blind-Eye visual craft score {score:.1f}/10 < {MIN_BLIND_EYE_SCORE:.1f}/10.")
    for dn in notes[:3]:
        if dn and dn.lower() not in ("none", "no defects"):
            defects.append(f"Blind-Eye note: {dn}")

    passed = bool(
        score >= MIN_BLIND_EYE_SCORE
        and (not recessed_flag)
        and (not shredded_flag)
        and (not inverted_flag)
        and recognized
        and (not vlm_severe_defects)
    )
    return passed, {
        "mode": "live_zero_prior",
        "craft_mode": craft_mode,
        "model_used": model_used,
        "visual_craft_score": round(score, 2),
        "primary_subject_recognized": bool(recognized),
        "matched_subjects": matched,
        "match_reason": match_reason,
        "has_recessed_hole_subject": recessed_flag,
        "has_shredded_or_floating_subject": shredded_flag,
        "has_depth_inversion": inverted_flag,
        "observed_scene": obs_scene,
        "observed_objects": obs_objs,
        "crop_observations": crop_obs,
        "defect_notes": notes,
        "hero_verdicts": hero_verdicts_out,
        "typography_verdict": typography_verdict_out,
        "severe_defects": vlm_severe_defects,
    }, defects


def render_depth_map_viz(
    out_path: Path,
    ref_depth: np.ndarray,
    z_vis: np.ndarray,
    n_int: int,
    defect_overlay: np.ndarray,
    focal_heroes: Sequence[Dict[str, Any]],
    summary_text: str,
    *,
    is_led: bool = False,
) -> Path:
    """Render 3-panel diagnostic depth plate (Target Depth | Actual Cardstock Z-Stack | Hero Solidity & Defects)."""
    h, w = z_vis.shape
    tw = 260
    th = max(160, min(360, int(round(tw * float(h) / max(float(w), 1.0)))))

    # Panel 1: Target semantic depth (0=far dark purple -> 1=near bright yellow)
    d_rs = cv2.resize(np.clip(ref_depth, 0.0, 1.0).astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
    p1_bgr = cv2.applyColorMap(np.clip(np.round(d_rs * 255.0), 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    p1_rgb = cv2.cvtColor(p1_bgr, cv2.COLOR_BGR2RGB)

    # Panel 2: Actual cardstock visible Z-index map
    z_norm = np.clip(z_vis.astype(np.float32) / max(float(n_int - 1), 1.0), 0.0, 1.0)
    z_rs = cv2.resize(z_norm, (tw, th), interpolation=cv2.INTER_NEAREST)
    p2_bgr = cv2.applyColorMap(np.clip(np.round(z_rs * 255.0), 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    p2_rgb = cv2.cvtColor(p2_bgr, cv2.COLOR_BGR2RGB)
    # Mark z=0 glow cutouts in crisp cyan-white so they stand out from recessed z=1 holes
    z0_rs = cv2.resize((z_vis == 0).astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    p2_rgb[z0_rs] = (230, 250, 255)
    # Render exterior empty background on unframed die-cuts (z_vis < 0) in clean neutral slate
    bg_rs = cv2.resize((z_vis < 0).astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    if bg_rs.any():
        p2_rgb[bg_rs] = (24, 26, 32)

    # Panel 3: Discrepancy & Hero Solidity overlay
    diff = np.abs(z_rs - d_rs)
    p3_rgb = np.full((th, tw, 3), (30, 34, 42), dtype=np.uint8)
    # Subtle depth error heat background
    err_u8 = np.clip(np.round(diff * 255.0), 0, 255).astype(np.uint8)
    p3_rgb[:, :, 0] = np.clip(30 + (err_u8 * 0.7).astype(np.int32), 0, 255).astype(np.uint8)
    p3_rgb[:, :, 1] = np.clip(34 + ((255 - err_u8) * 0.25).astype(np.int32), 0, 255).astype(np.uint8)
    ov_rs = cv2.resize(defect_overlay.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST)
    p3_rgb[ov_rs == 1] = (52, 208, 128)   # Solid intact foreground hero = emerald
    p3_rgb[ov_rs == 2] = (255, 56, 118)   # Recessed hole / depth inversion = bright crimson/magenta
    p3_rgb[ov_rs == 3] = (255, 224, 112)  # Preserved z=0 glowing window = warm gold

    # Draw white hero outlines onto Panels 1 & 2
    for hr in focal_heroes:
        if not isinstance(hr, dict) or hr.get("mask") is None:
            continue
        hm_rs = cv2.resize((np.asarray(hr["mask"]) > 0).astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(hm_rs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(p1_rgb, cnts, -1, (255, 255, 255), 1)
        cv2.drawContours(p2_rgb, cnts, -1, (255, 255, 255), 1)

    pad = 14
    top_h = 46
    lbl_h = 20
    foot_h = 26
    canvas_w = 3 * tw + 4 * pad
    canvas_h = top_h + lbl_h + th + foot_h + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)
    header_txt = "LED BACKLIT DEPTH & PERCEPTUAL AUDIT" if is_led else "DEPTH & FOCAL-HERO PERCEPTUAL AUDIT"
    draw.text((pad, 10), header_txt, fill=(242, 238, 228))
    draw.text((pad, 26), summary_text[:132], fill=(176, 212, 232))

    titles = (
        ["1. Target Backlit Depth", "2. Monotonic LED Z-Stack", "3. Backlit Thickness Fidelity"]
        if is_led
        else ["1. Target Semantic Depth", "2. Actual Cardstock Z-Stack", "3. Hero Solidity (Green=OK, Red=Hole)"]
    )
    for idx, (title, arr) in enumerate(zip(titles, (p1_rgb, p2_rgb, p3_rgb))):
        x0 = pad + idx * (tw + pad)
        draw.text((x0, top_h), title, fill=(214, 218, 226))
        sheet.paste(Image.fromarray(arr, mode="RGB"), (x0, top_h + lbl_h))

    footer_txt = (
        "Colormap: Cyan=z=0 Diffuser Glow -> Bright=Front Foreground (z=N-1) | Monotonic Beer-Lambert Stack"
        if is_led
        else "Colormap: Dark=Far Sky (z=1) -> Bright=Front Foreground (z=N-1) | Cyan=z=0 Glow Cutout | White=Hero Outline"
    )
    draw.text((pad, top_h + lbl_h + th + 6), footer_txt, fill=(155, 162, 174))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".tmp.png")
    sheet.save(tmp, format="PNG")
    tmp.replace(out_p)
    return out_p


def run_perceptual_validation_gate(
    masks: Sequence[np.ndarray],
    preview_25d_path: Optional[Path],
    *,
    peeler_result: Optional[Dict[str, Any]] = None,
    adaptation_plan: Optional[Dict[str, Any]] = None,
    adapted_rgb: Optional[np.ndarray] = None,
    source_rgb: Optional[np.ndarray] = None,
    prompt: str = "",
    pad_px: int = 0,
    frame_tail: int = 0,
    pinned_tail: int = 0,
    api_key: Optional[str] = None,
    transport: Optional[Any] = None,
    depth_viz_out_path: Optional[Path] = None,
    is_led: bool = False,
    mode: Optional[str] = None,
    hero_shift_dx_px: int = 0,
    hero_shift_dy_px: int = 0,
    interior_ppm: Optional[float] = None,
    ppm: Optional[float] = None,
    colors: Optional[Sequence[str]] = None,
    custom_text: Optional[str] = None,
    allow_multipiece_applique: Optional[bool] = None,
    text_style: Optional[str] = None,
    style_profile: str = "classic",
    ai_driver: Optional[Any] = None,
    layer_metadata: Optional[Sequence[Any]] = None,
    layer_meta: Optional[Sequence[Any]] = None,
    support_layer_indices: Optional[Any] = None,
    true_aperture_bboxes_px: Optional[Sequence[Any]] = None,
    object_assemblies: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run all 4 orthogonal perceptual validation gates and optionally render depth_map_viz.png."""
    del support_layer_indices, true_aperture_bboxes_px
    if not masks:
        return {
            "overall": "PASS",
            "score": "4/4",
            "checks": {
                "1_depth_order_consistency": True,
                "2_focal_hero_integrity": True,
                "3_blind_eye_recognition": True,
                "4_aesthetic_judge": True,
            },
            "metrics": {"skipped_reason": "empty_stack"},
            "defects": [],
            "severe_defects": [],
            "fatal_aesthetic_flaw": False,
            "re_stage_recommended": False,
        }

    craft_mode = _resolve_craft_mode(mode, is_led, adaptation_plan, masks, pad_px, frame_tail, pinned_tail)
    is_unframed_diecut = craft_mode in ("diecut_ornament", "diecut_cake_topper")

    z_vis, n_int = _extract_interior_z_vis(masks, pad_px=pad_px, frame_tail=frame_tail, pinned_tail=pinned_tail)
    full_shape = (int(masks[0].shape[0]), int(masks[0].shape[1]))
    int_shape = (int(z_vis.shape[0]), int(z_vis.shape[1]))

    plan = adaptation_plan if isinstance(adaptation_plan, dict) else {}
    expected_subjects = list(plan.get("focal_subjects") or [])
    if not expected_subjects and isinstance(plan.get("raw_plan"), dict):
        expected_subjects = list(plan["raw_plan"].get("focal_subjects") or [])

    is_diecut_cumulative = False
    is_flat_art_diecut = False
    if is_led:
        ref_depth = _led_reference_depth(z_vis, n_int, source_rgb if source_rgb is not None else adapted_rgb)
        defect_overlay = np.zeros(z_vis.shape, dtype=np.uint8)
        g1_ok = True
        g1_metrics: Dict[str, Any] = {
            "order_consistency": 1.0,
            "strict_inversion_rate": 0.0,
            "pairs_evaluated": 0,
            "inverted_heroes": 0,
            "hero_depth_checks": [],
            "led_beer_lambert": True,
        }
        g1_defects: List[str] = []
        g2_ok = True
        g2_metrics: Dict[str, Any] = {
            "heroes_checked": 0,
            "heroes": [],
            "all_solid": True,
            "led_beer_lambert": True,
        }
        g2_defects: List[str] = []
        focal_heroes: List[Dict[str, Any]] = []
    else:
        peeler = peeler_result if isinstance(peeler_result, dict) else {}
        focal_heroes = list(peeler.get("focal_heroes") or [])
        ref_depth = peeler.get("reference_depth_map")
        if ref_depth is None or not isinstance(ref_depth, np.ndarray):
            ref_depth = _fallback_reference_depth(z_vis, adapted_rgb if adapted_rgb is not None else source_rgb)

        fg_mask_eval: Optional[np.ndarray] = None
        aligned_adapted_rgb: Optional[np.ndarray] = None
        if is_unframed_diecut:
            peeler_z_map = peeler.get("z_map") if isinstance(peeler.get("z_map"), np.ndarray) else None
            ref_depth, focal_heroes, fg_mask_eval, aligned_adapted_rgb = _align_diecut_peeler_to_canvas(
                z_vis,
                masks,
                n_int,
                int(pinned_tail),
                ref_depth,
                focal_heroes,
                peeler_z_map,
                adapted_rgb,
                craft_mode,
                hero_shift_dx_px=int(hero_shift_dx_px),
                hero_shift_dy_px=int(hero_shift_dy_px),
                interior_ppm=interior_ppm,
                ppm=ppm,
            )
        elif isinstance(adapted_rgb, np.ndarray) and adapted_rgb.ndim == 3 and adapted_rgb.shape[2] >= 3:
            aligned_adapted_rgb = _fit_cover_rgb_u8(adapted_rgb, int_shape[1], int_shape[0])

        interior_layer_masks = _extract_interior_layer_masks(
            masks, pad_px=pad_px, frame_tail=frame_tail, pinned_tail=pinned_tail
        )
        explicit_colors = (
            colors
            if (colors is not None and len(colors) >= n_int)
            else (
                plan.get("compiled_colors")
                if isinstance(plan.get("compiled_colors"), (list, tuple)) and len(plan["compiled_colors"]) >= n_int
                else (
                    peeler.get("compiled_colors")
                    if isinstance(peeler.get("compiled_colors"), (list, tuple)) and len(peeler["compiled_colors"]) >= n_int
                    else None
                )
            )
        )
        swatch_info = _resolve_compiled_layer_swatches(
            z_vis,
            n_int,
            plan,
            aligned_adapted_rgb,
            fg_mask_eval,
            layer_colors=explicit_colors,
        )
        eff_layer_meta = (
            layer_metadata
            if layer_metadata is not None
            else (layer_meta if layer_meta is not None else (plan.get("layer_metadata") or peeler.get("layer_metadata")))
        )
        eff_object_assemblies = (
            object_assemblies
            if object_assemblies is not None
            else (
                plan.get("object_assemblies")
                or (plan.get("raw_plan") or {}).get("object_assemblies")
                or peeler.get("object_assemblies")
            )
        )
        is_diecut_cumulative = _detect_diecut_cumulative_aperture_stack(
            craft_mode,
            interior_layer_masks,
            peeler,
            plan,
            bool(swatch_info.get("swatches_reordered", False)),
            layer_metadata=eff_layer_meta,
        )
        cum_target_z = swatch_info.get("target_z_map") if is_diecut_cumulative else None
        if is_diecut_cumulative and cum_target_z is None:
            pzm_raw = peeler.get("z_map")
            p2c = swatch_info.get("plan_to_comp_full") or {}
            p_ids = swatch_info.get("plan_z_ids") or []
            if isinstance(pzm_raw, np.ndarray) and pzm_raw.ndim == 2 and p2c and p_ids:
                id_to_c = {int(pid): int(p2c[pos]) for pos, pid in enumerate(p_ids) if pos in p2c}
                if id_to_c:
                    pzm_rs = (
                        cv2.resize(pzm_raw.astype(np.uint8), (int_shape[1], int_shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int32)
                        if pzm_raw.shape[:2] != int_shape
                        else pzm_raw.astype(np.int32)
                    )
                    cum_target_z = np.zeros_like(pzm_rs, dtype=np.int32)
                    for pid, cid in id_to_c.items():
                        cum_target_z = np.where(pzm_rs == pid, cid, cum_target_z)
                    swatch_info["target_z_map"] = cum_target_z
        if is_diecut_cumulative and isinstance(cum_target_z, np.ndarray) and cum_target_z.shape == int_shape:
            ref_depth = cum_target_z.astype(np.float32) / max(float(n_int - 1), 1.0)
        else:
            has_peeler_depth = isinstance(peeler.get("reference_depth_map"), np.ndarray)
            has_plan_planes = bool(
                plan.get("z_planes")
                or (isinstance(plan.get("raw_plan"), dict) and plan["raw_plan"].get("z_planes"))
            )
            is_flat_art_diecut = bool(
                is_unframed_diecut
                and (not has_peeler_depth)
                and (not has_plan_planes)
                and (adapted_rgb is None)
                and (not is_diecut_cumulative)
            )
            if is_flat_art_diecut:
                ref_depth = np.where(
                    z_vis >= 0,
                    np.clip(z_vis.astype(np.float32) / max(float(n_int - 1), 1.0), 0.0, 1.0),
                    0.0,
                ).astype(np.float32)
            elif not has_peeler_depth and has_plan_planes:
                raw_zps = list(plan.get("z_planes") or ((plan.get("raw_plan") or {}).get("z_planes") or []))
                non_base_zps = [zp for zp in raw_zps[1:] if isinstance(zp, dict)]
                ppm_map = swatch_info.get("plan_pos_map")
                if (
                    non_base_zps
                    and all(bool(zp.get("allow_multipiece")) or str(zp.get("anchor_mode") or "") == "multipiece_applique" for zp in non_base_zps)
                    and isinstance(ppm_map, np.ndarray)
                    and ppm_map.shape == int_shape
                ):
                    ref_depth = np.clip(
                        ppm_map.astype(np.float32) / max(float(len(raw_zps) - 1), 1.0),
                        0.0,
                        1.0,
                    ).astype(np.float32)

        # Gate 1: Pairwise Ordinal Depth-Order Consistency
        g1_ok, g1_metrics, g1_defects = _evaluate_depth_order_consistency(
            z_vis,
            n_int,
            ref_depth,
            focal_heroes,
            fg_mask=fg_mask_eval,
            cumulative_aperture=is_diecut_cumulative,
            target_z_map=cum_target_z,
            flat_art_support_ordered=is_flat_art_diecut,
            adapted_rgb_aligned=aligned_adapted_rgb,
            adaptation_plan=plan,
        )

        # Gate 2: Focal-Subject Solidity, Non-Hole & Multi-Color Integrity (enabled for BOTH framed & diecut stacks)
        g2_ok, g2_metrics, g2_defects, defect_overlay = _evaluate_focal_hero_integrity(
            z_vis,
            n_int,
            focal_heroes,
            fg_mask=fg_mask_eval,
            adapted_rgb_aligned=aligned_adapted_rgb,
            adaptation_plan=plan,
            layer_masks=interior_layer_masks,
            cumulative_aperture=is_diecut_cumulative,
            compiled_swatch_info=swatch_info,
            layer_metadata=eff_layer_meta,
            object_assemblies=eff_object_assemblies,
            style_profile=style_profile,
            craft_mode=craft_mode,
        )

        if not expected_subjects:
            expected_subjects = [str(hr.get("name")) for hr in focal_heroes if isinstance(hr, dict) and hr.get("name")]

    # Gates 3 & 4: Run Zero-Prior Blind-Eye VLM Audit (+ Step 2B per-hero/punctuation) & Master Aesthetic Judge concurrently!
    has_preview_arg = preview_25d_path is not None and bool(str(preview_25d_path).strip())
    preview_path = Path(preview_25d_path) if has_preview_arg else Path("")
    cs_cand = (preview_path.parent / "layer_contact_sheet.png") if has_preview_arg else None
    contact_sheet_path = cs_cand if (cs_cand is not None and cs_cand.is_file()) else None
    eval_mode = "led_lightbox" if is_led else craft_mode

    eff_text_style = text_style
    if (
        eff_text_style is None
        and allow_multipiece_applique is None
        and bool(str(custom_text or "").strip())
        and int(pinned_tail) > 0
        and len(masks) >= 2
    ):
        top_u8 = (np.asarray(masks[-1]) > 0).astype(np.uint8)
        n_top_cc = int(cv2.connectedComponents(top_u8, connectivity=8)[0] - 1)
        if n_top_cc == 1:
            eff_text_style = "stencil_cutout"

    use_external_driver = ai_driver is not None and getattr(ai_driver, "driver_name", "") != "gemini_api"
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_be = pool.submit(
            _run_blind_eye_vlm_audit,
            preview_path,
            focal_heroes,
            int_shape,
            int(pad_px),
            full_shape,
            expected_subjects,
            prompt,
            None if use_external_driver else api_key,
            None if use_external_driver else transport,
            eval_mode,
            adaptation_plan=plan,
            custom_text=custom_text,
            allow_multipiece_applique=allow_multipiece_applique,
            text_style=eff_text_style,
            style_profile=style_profile,
            ai_driver=ai_driver if use_external_driver else None,
        )
        if use_external_driver:
            aes_imgs = [preview_path] + ([contact_sheet_path] if contact_sheet_path else [])
            fut_aes = pool.submit(
                ai_driver.visual_judge,
                "aesthetic_judge",
                {
                    "mode": eval_mode,
                    "prompt": prompt,
                    "has_contact_sheet": bool(contact_sheet_path),
                    "contact_sheet_path": str(contact_sheet_path) if contact_sheet_path else None,
                    "custom_text": custom_text,
                    "allow_multipiece_applique": allow_multipiece_applique,
                    "text_style": eff_text_style,
                    "style_profile": style_profile,
                },
                aes_imgs,
            )
        else:
            fut_aes = pool.submit(
                evaluate_aesthetic_quality,
                preview_path,
                contact_sheet_path=contact_sheet_path,
                mode=eval_mode,
                prompt=prompt,
                custom_text=custom_text,
                allow_multipiece_applique=allow_multipiece_applique,
                text_style=eff_text_style,
                style_profile=style_profile,
                api_key=api_key,
                transport=transport,
            )
        g3_ok, g3_metrics, g3_defects = fut_be.result()
        aes_res = fut_aes.result()

    g4_ok = bool(aes_res.get("passed", False))
    g4_defects: List[str] = []
    if not g4_ok:
        aes_score = aes_res.get("aesthetic_score")
        aes_mode_val = str(aes_res.get("mode") or "")
        if aes_mode_val == "vlm_unavailable":
            g4_defects.append(
                str(aes_res.get("verdict_summary") or "Aesthetic Judge unavailable (vlm_unavailable).")
            )
        elif aes_score is not None:
            aes_score_f = float(aes_score)
            if aes_score_f < MIN_AESTHETIC_SCORE:
                g4_defects.append(
                    f"Aesthetic Judge score {aes_score_f:.1f}/10 < {MIN_AESTHETIC_SCORE:.1f}/10"
                )
            else:
                min_ax = aes_res.get("min_axis_score")
                veto_bits: List[str] = []
                if min_ax is not None and float(min_ax) < 6.0:
                    veto_bits.append(f"min_axis={float(min_ax):.1f}/10 < 6.0")
                if bool(aes_res.get("fatal_aesthetic_flaw")):
                    veto_bits.append("fatal_aesthetic_flaw")
                suffix = f" ({', '.join(veto_bits)})" if veto_bits else ""
                g4_defects.append(f"Aesthetic Judge score {aes_score_f:.1f}/10 vetoed{suffix}")
        else:
            g4_defects.append(str(aes_res.get("verdict_summary") or "Aesthetic Judge failed."))
        for fix in (aes_res.get("art_direction_fixes") or [])[:3]:
            fix_s = str(fix or "").strip()
            if fix_s:
                g4_defects.append(f"Aesthetic fix: {fix_s}")

    # Collect & deduplicate structured SevereDefect entries across Gate 2 (deterministic), Gate 3 (Step 2B VLM), and Gate 4 (Aesthetic)
    raw_sdefs: List[Dict[str, Any]] = []
    for src_list in (
        g2_metrics.get("severe_defects"),
        g3_metrics.get("severe_defects"),
        aes_res.get("severe_defects"),
    ):
        for item in (src_list or ()):
            if isinstance(item, dict):
                raw_sdefs.append(dict(item))
    all_severe_defects: List[Dict[str, Any]] = []
    seen_sd: set[Tuple[str, str]] = set()
    for sd in raw_sdefs:
        sd_key = (str(sd.get("code") or ""), str(sd.get("target") or "").lower())
        if sd_key not in seen_sd:
            seen_sd.add(sd_key)
            all_severe_defects.append(sd)

    fatal_aes_flaw = bool(aes_res.get("fatal_aesthetic_flaw", False))
    checks = {
        "1_depth_order_consistency": bool(g1_ok),
        "2_focal_hero_integrity": bool(g2_ok),
        "3_blind_eye_recognition": bool(g3_ok),
        "4_aesthetic_judge": bool(g4_ok),
    }
    passed_cnt = sum(1 for v in checks.values() if v)
    overall = "FAIL" if (passed_cnt < 4 or bool(all_severe_defects) or fatal_aes_flaw) else "PASS"
    all_defects = g1_defects + g2_defects + g3_defects + g4_defects

    if depth_viz_out_path is not None:
        be_val = g3_metrics.get("visual_craft_score")
        be_mode_lbl = str(g3_metrics.get("mode") or "offline")
        be_str = (
            f"{float(be_val):.1f}/10"
            if be_val is not None
            else ("offline" if be_mode_lbl == "offline_skipped" else ("unavail" if be_mode_lbl == "vlm_unavailable" else be_mode_lbl))
        )
        aes_val = aes_res.get("aesthetic_score")
        aes_mode_lbl = str(aes_res.get("mode") or "offline")
        aes_str = (
            f"{float(aes_val):.1f}/10"
            if aes_val is not None
            else ("offline" if aes_mode_lbl == "offline_skipped" else ("unavail" if aes_mode_lbl == "vlm_unavailable" else aes_mode_lbl))
        )
        summary = (
            f"LED {passed_cnt}/4 ({overall}) | L={n_int} (monotonic) | BlindEye={be_str} | Aesthetic={aes_str}"
            if is_led
            else (
                f"Perceptual {passed_cnt}/4 ({overall}) | Order={g1_metrics['order_consistency']:.2f} "
                f"(inv={g1_metrics['strict_inversion_rate']:.2f}) | Heroes={g2_metrics['heroes_checked']} "
                f"(solid={g2_metrics['all_solid']}) | BlindEye={be_str} | Aesthetic={aes_str}"
            )
        )
        render_depth_map_viz(
            Path(depth_viz_out_path),
            ref_depth,
            z_vis,
            n_int,
            defect_overlay,
            focal_heroes,
            summary,
            is_led=is_led,
        )

    return {
        "overall": overall,
        "score": f"{passed_cnt}/4",
        "checks": checks,
        "metrics": {
            "depth_order": g1_metrics,
            "focal_heroes": g2_metrics,
            "blind_eye": g3_metrics,
            "aesthetic_judge": aes_res,
            "n_interior_layers": n_int,
            "craft_mode": craft_mode,
            "diecut_cumulative_aperture_stack": bool(is_diecut_cumulative),
        },
        "defects": all_defects,
        "severe_defects": all_severe_defects,
        "fatal_aesthetic_flaw": fatal_aes_flaw,
        "re_stage_recommended": bool(overall == "FAIL" or bool(all_severe_defects)),
    }
