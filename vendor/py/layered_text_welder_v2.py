"""Generate bar-free 3D cut-out layered typography with Mode-B Joy Pen faint glue-placement guides on the shadow backer."""
from __future__ import annotations

import heapq
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from contracts import (
    CUTTABLE_TEXT_RE,
    GLITTER_MIN_PEEL_NECK_MM,
    PLACEMENT_GUIDE_HEX,
    VALID_FONT_STYLES,
    VALID_LETTERING_MODES,
)

FONT_ROUNDED = "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"
FONT_SCRIPT = "/System/Library/Fonts/Supplemental/Brush Script.ttf"
GLYPH_REINFORCE_FLOOR_MM = 1.12

# Curated 6-family typography catalog: verified macOS system fonts + Linux DejaVu/Liberation fallbacks.
# Each entry is (font_path, ttc_face_index) ordered bold-first so strokes survive Joy Xtra drag-blade cutting.
CURATED_FONT_CATALOG: Dict[str, Tuple[Tuple[str, int], ...]] = {
    "classic_serif": (
        ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0),
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 1),
        ("/System/Library/Fonts/Supplemental/PTSerif.ttc", 3),
        ("/System/Library/Fonts/Times.ttc", 1),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 0),
    ),
    "storybook_display": (
        ("/System/Library/Fonts/Supplemental/Cochin.ttc", 1),
        ("/System/Library/Fonts/Palatino.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Palatino.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Didot.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 0),
    ),
    "retro_rounded": (
        ("/System/Library/Fonts/Supplemental/AmericanTypewriter.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Rockwell.ttc", 2),
        ("/Library/Fonts/CooperBlackStd.otf", 0),
        (FONT_ROUNDED, 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    ),
    "art_deco": (
        ("/System/Library/Fonts/Supplemental/Futura.ttc", 2),
        ("/System/Library/Fonts/Optima.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Optima.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Copperplate.ttc", 2),
        ("/System/Library/Fonts/Avenir Next.ttc", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    ),
    "script_bold": (
        ("/System/Library/Fonts/Supplemental/SignPainter.ttc", 1),
        ("/System/Library/Fonts/Supplemental/SignPainter.ttc", 0),
        (FONT_SCRIPT, 0),
        ("/Library/Fonts/BrushScriptStd.otf", 0),
        ("/System/Library/Fonts/Supplemental/Apple Chancery.ttf", 0),
        ("/System/Library/Fonts/MarkerFelt.ttc", 1),
        ("/System/Library/Fonts/Supplemental/SnellRoundhand.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Georgia Bold Italic.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf", 0),
    ),
    "clean_sans": (
        ("/System/Library/Fonts/Helvetica.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ),
}

_FONT_STYLE_ALIASES: Dict[str, str] = {
    "rounded": "retro_rounded",
    "script": "script_bold",
    "serif": "classic_serif",
    "display": "storybook_display",
    "deco": "art_deco",
    "sans": "clean_sans",
}


def resolve_auto_font_style(
    prompt: str = "",
    custom_text: str = "",
    mode: str = "",
    frame_shape: str = "",
) -> str:
    """Select an expressive curated font family when font_style is 'auto' from craft mood & framing."""
    blob = f" {prompt or ''} {custom_text or ''} ".lower()
    mode_l = str(mode or "").strip().lower()
    frame_l = str(frame_shape or "").strip().lower()

    if any(k in blob for k in ("space", "astronaut", "rocket", "tech", "minimal", "clean", "modern")):
        if not any(k in blob for k in ("art deco", "gatsby", "jazz", "1920", "champagne")):
            return "clean_sans"
    if any(k in blob for k in ("art deco", "gatsby", "jazz", "1920", "champagne", "geometric", "gallery", "skyline", "aurora", "mandala")):
        return "art_deco"
    if any(k in blob for k in ("script", "cursive", "calligraphy", "handwritten", "brush script", "love ", "valentine")):
        return "script_bold"
    if any(k in blob for k in ("road trip", "retro", "camper", "surf", "coastal", "beach", "travel", "summer", "diner", "groovy")):
        return "retro_rounded"
    if any(k in blob for k in ("castle", "fairytale", "fairy tale", "storybook", "dragon", "unicorn", "princess", "birthday", "cake topper")) or mode_l == "diecut_cake_topper":
        return "storybook_display"
    if any(k in blob for k in ("christmas", "holiday", "merry", "noel", "wreath", "cardinal", "holly", "nutcracker", "fireplace", "victorian", "botanical", "wedding", "anniversary", "thank you")):
        return "classic_serif"
    if mode_l in ("shadowbox_framed", "photo_shadowbox") or frame_l in ("oval", "arch", "scalloped"):
        return "classic_serif"
    return "retro_rounded"


def normalize_font_style_name(
    style: Optional[str],
    *,
    prompt: str = "",
    custom_text: str = "",
    mode: str = "",
    frame_shape: str = "",
) -> str:
    """Resolve explicit font_style, legacy alias, or 'auto' into one of the 6 curated font families."""
    raw = str(style or "auto").strip().lower() or "auto"
    if raw == "auto":
        return resolve_auto_font_style(prompt=prompt, custom_text=custom_text, mode=mode, frame_shape=frame_shape)
    mapped = _FONT_STYLE_ALIASES.get(raw, raw)
    if mapped in CURATED_FONT_CATALOG:
        return mapped
    if mapped in VALID_FONT_STYLES:
        return resolve_auto_font_style(prompt=prompt, custom_text=custom_text, mode=mode, frame_shape=frame_shape)
    return "classic_serif"


def _load_font_safe(
    style: str,
    size: int,
    *,
    prompt: str = "",
    custom_text: str = "",
    mode: str = "",
    frame_shape: str = "",
):
    """Load curated 6-family or fallback TrueType/OpenType font deterministically."""
    fam = normalize_font_style_name(
        style, prompt=prompt, custom_text=custom_text, mode=mode, frame_shape=frame_shape
    )
    cands: List[Tuple[str, int]] = list(CURATED_FONT_CATALOG.get(fam, ()))
    cands.extend(CURATED_FONT_CATALOG["clean_sans"])
    sz = max(8, int(size))
    for fp, face_idx in cands:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=sz, index=int(face_idx))
            except Exception:
                if face_idx != 0:
                    try:
                        return ImageFont.truetype(fp, size=sz, index=0)
                    except Exception:
                        pass
    return ImageFont.load_default()


def _wrap_long_lines(lines, styles, max_chars=18):
    """Wrap overly long single-line banner text into at most 2 balanced lines."""
    out_l, out_s = [], []
    for txt, st in zip(lines, styles):
        t = txt.strip()
        if len(t) <= max_chars:
            out_l.append(t)
            out_s.append(st)
            continue
        words = t.split()
        if len(words) >= 2:
            mid = len(t) // 2
            best_i = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - mid))
            out_l.extend([" ".join(words[:best_i]), " ".join(words[best_i:])])
            out_s.extend([st, st])
        else:
            half = len(t) // 2
            out_l.extend([t[:half], t[half:]])
            out_s.extend([st, st])
    return out_l, out_s


def _fast_fill_holes(mask_b: np.ndarray) -> np.ndarray:
    """Bit-exact 4-connected interior hole fill via OpenCV C++ floodFill (~45x faster than scipy binary_fill_holes)."""
    m = np.asarray(mask_b, dtype=bool)
    if not m.any():
        return m.copy()
    inv = np.pad((~m).astype(np.uint8), 1, mode="constant", constant_values=1)
    cv2.floodFill(inv, None, (0, 0), 2)
    return inv[1:-1, 1:-1] != 2


def _fast_edt(mask_b: np.ndarray) -> np.ndarray:
    """Exact L2 Euclidean distance transform via OpenCV C++ Felzenszwalb kernel (~10x faster than scipy)."""
    u8 = np.ascontiguousarray(mask_b, dtype=np.uint8)
    if not u8.any():
        return np.zeros(u8.shape, dtype=np.float32)
    if u8.all():
        return np.full(u8.shape, float(max(u8.shape)), dtype=np.float32)
    return cv2.distanceTransform(u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _count_interior_holes(mask_b: np.ndarray) -> int:
    """Count distinct interior counter holes inside a binary glyph mask."""
    m = mask_b > 0
    if not m.any():
        return 0
    holes = _fast_fill_holes(m) & (~m)
    if not holes.any():
        return 0
    return int(cv2.connectedComponents(holes.astype(np.uint8), connectivity=8)[0] - 1)


def _count_real_interior_holes(mask_b: np.ndarray, ppm: float, min_hole_mm2: float = 1.0) -> int:
    """Count physical interior counter holes with area >= min_hole_mm2 (ignoring 1px AA specks)."""
    m = mask_b > 0
    if not m.any() or float(ppm) <= 0.0:
        return 0
    holes = _fast_fill_holes(m) & (~m)
    if not holes.any():
        return 0
    n_h, _cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    p2 = float(ppm) * float(ppm)
    return sum(
        1
        for lbl in range(1, n_h)
        if (float(st_h[lbl, cv2.CC_STAT_AREA]) / p2) >= float(min_hole_mm2)
    )


def _fill_subkerf_aa_holes(mask_b: np.ndarray, ppm: float, max_speck_mm2: float = 0.25) -> np.ndarray:
    """Fill tiny sub-kerf (<max_speck_mm2) interior raster AA pinholes without touching real letter counters."""
    m = (mask_b > 0).copy()
    if not m.any() or float(ppm) <= 0.0:
        return m
    holes = _fast_fill_holes(m) & (~m)
    if not holes.any():
        return m
    n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    p2 = float(ppm) * float(ppm)
    for lbl in range(1, n_h):
        if (float(st_h[lbl, cv2.CC_STAT_AREA]) / p2) < float(max_speck_mm2):
            m[cc_h == lbl] = True
    return m


def _thicken_hairline_glyph_strokes(
    glyph_b: np.ndarray,
    ppm: float,
    *,
    min_stroke_mm: float = 0.55,
) -> np.ndarray:
    """Thicken only sub-min_stroke_mm hairline strokes/serifs on an isolated glyph while shielding bays and counter holes."""
    arr = glyph_b > 0
    ppm_f = float(ppm)
    if not arr.any() or ppm_f <= 0.0:
        return arr
    pad = 3
    p = np.pad(arr.astype(np.uint8), pad, mode="constant", constant_values=0)
    k_3 = np.ones((3, 3), dtype=np.uint8)
    k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    k_bay_d = max(5, int(math.ceil(1.30 * ppm_f)) | 1)
    k_bay = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bay_d, k_bay_d))
    k_open_d = max(3, int(round(max(0.55, float(min_stroke_mm)) * ppm_f)) | 1)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_d, k_open_d)) if k_open_d > 3 else k_3
    n_cc0 = int(cv2.connectedComponents(p, connectivity=8)[0])
    n_h0 = _count_real_interior_holes(p > 0, ppm_f, min_hole_mm2=0.80)
    max_iters = 2 if float(min_stroke_mm) >= 0.80 else 1
    cur = p
    for _ in range(max_iters):
        opened = cv2.morphologyEx(cur, cv2.MORPH_OPEN, k_open)
        thin = (cur > 0) & (opened == 0)
        if not thin.any():
            break
        holes = _fast_fill_holes(cur > 0) & (cur == 0)
        holes_guard = (cv2.dilate(holes.astype(np.uint8), k_3) > 0) if holes.any() else np.zeros_like(cur, dtype=bool)
        inward_bays = (cv2.morphologyEx(cur, cv2.MORPH_CLOSE, k_bay) > 0) & (cur == 0)
        if inward_bays.any():
            holes_guard = holes_guard | (cv2.dilate(inward_bays.astype(np.uint8), k_3) > 0)
        dil_thin = (cv2.dilate(thin.astype(np.uint8), k_cross) > 0) & (~holes_guard)
        # If an ultra-thin (<=0.45 mm) diagonal hairline (e.g. 'M' in Georgia Bold) is completely shielded
        # by 1.30 mm inward_bays, fall back to a 1.05 mm bay guard when doing so does not pinch background slits.
        ultra_thin = (cur > 0) & (cv2.morphologyEx(cur, cv2.MORPH_OPEN, k_3) == 0)
        if ultra_thin.any() and float(min_stroke_mm) < 0.72:
            dil_u = cv2.dilate(ultra_thin.astype(np.uint8), k_cross) > 0
            blocked = ultra_thin & (cv2.dilate((dil_u & (~holes_guard)).astype(np.uint8), k_3) == 0)
            if blocked.any():
                k_slit_2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(1.05 * ppm_f)) | 1),) * 2)
                strict_bay = (cv2.morphologyEx(cur, cv2.MORPH_CLOSE, k_slit_2) > 0) & (cur == 0)
                strict_guard = ((cv2.dilate(holes.astype(np.uint8), k_3) > 0) if holes.any() else np.zeros_like(cur, dtype=bool)) | (cv2.dilate(strict_bay.astype(np.uint8), k_3) > 0)
                extra_dil = (cv2.dilate(blocked.astype(np.uint8), k_cross) > 0) & (~strict_guard)
                if extra_dil.any():
                    bg_b = (cur == 0).astype(np.uint8)
                    bg_a = (~((cur > 0) | dil_thin | extra_dil)).astype(np.uint8)
                    bg_thin_b = int(np.count_nonzero(bg_b & (~cv2.morphologyEx(bg_b, cv2.MORPH_OPEN, k_3))))
                    bg_thin_a = int(np.count_nonzero(bg_a & (~cv2.morphologyEx(bg_a, cv2.MORPH_OPEN, k_3))))
                    if bg_thin_a <= bg_thin_b:
                        dil_thin = dil_thin | extra_dil
        cand = (cur > 0) | dil_thin
        if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0]) != n_cc0:
            break
        if _count_real_interior_holes(cand, ppm_f, min_hole_mm2=0.80) != n_h0:
            break
        if not np.any(cand != (cur > 0)):
            break
        cur = cand.astype(np.uint8)
    return (cur > 0)[pad:-pad, pad:-pad]


def _ensure_punctuation_dot_separation(
    glyph_b: np.ndarray,
    ch: str,
    ppm: float,
    *,
    min_gap_mm: float = 0.68,
) -> np.ndarray:
    """Guarantee '!'/'?' keep a clean >=min_gap_mm gap and bold >=1.85 mm stem-aligned dot on expressive script fonts."""
    arr = (glyph_b > 0).copy()
    ppm_f = float(ppm)
    if ch not in ("!", "?") or not arr.any() or ppm_f <= 0.0:
        return arr
    n_cc, cc_lab, st, _ = cv2.connectedComponentsWithStats(arr.astype(np.uint8), connectivity=8)
    ys, xs = np.where(arr)
    y0, y1 = int(ys.min()), int(ys.max())
    gh = y1 - y0 + 1
    if gh < max(6, int(round(2.5 * ppm_f))):
        return arr
    gap_px = max(2, int(math.ceil(float(min_gap_mm) * ppm_f)))
    min_dot_px = max(3, int(round(1.90 * ppm_f)))
    if n_cc - 1 >= 2:
        by_top = sorted(range(1, n_cc), key=lambda l: int(st[l, cv2.CC_STAT_TOP]))
        stem_lbl, dot_lbl = by_top[0], by_top[-1]
        stem_bot = int(st[stem_lbl, cv2.CC_STAT_TOP] + st[stem_lbl, cv2.CC_STAT_HEIGHT] - 1)
        dot_top = int(st[dot_lbl, cv2.CC_STAT_TOP])
        stem_x0 = int(st[stem_lbl, cv2.CC_STAT_LEFT])
        stem_x1 = stem_x0 + int(st[stem_lbl, cv2.CC_STAT_WIDTH]) - 1
        dot_cx = float(st[dot_lbl, cv2.CC_STAT_LEFT] + 0.5 * st[dot_lbl, cv2.CC_STAT_WIDTH])
        stem_cx = 0.5 * float(stem_x0 + stem_x1)
        dot_a_mm2 = float(st[dot_lbl, cv2.CC_STAT_AREA]) / (ppm_f * ppm_f)
        dot_w_mm = float(st[dot_lbl, cv2.CC_STAT_WIDTH]) / ppm_f
        dot_h_mm = float(st[dot_lbl, cv2.CC_STAT_HEIGHT]) / ppm_f
        if (
            (dot_top - stem_bot - 1) >= gap_px
            and abs(dot_cx - stem_cx) <= 0.85 * ppm_f
            and dot_a_mm2 >= 2.10
            and min(dot_w_mm, dot_h_mm) >= 1.55
        ):
            return arr
        if dot_top > int(st[stem_lbl, cv2.CC_STAT_TOP]) + 1 and float(st[stem_lbl, cv2.CC_STAT_HEIGHT]) >= 1.15 * float(st[dot_lbl, cv2.CC_STAT_HEIGHT]):
            # Preserve the entire detached '?' hook / '!' stem intact and only replace/re-space the separate lower dot!
            arr[cc_lab == dot_lbl] = False
            ys_s, xs_s = np.where(arr)
            if len(ys_s) > 0:
                g0 = int(ys_s.max()) + 1
                g1 = g0 + gap_px
                dot_r = max(1.0, 1.02 * ppm_f)
                need_h = g1 + int(math.ceil(2.0 * dot_r)) + 2
                if need_h > arr.shape[0]:
                    arr = np.pad(arr, ((0, need_h - arr.shape[0]), (0, 0)), mode="constant", constant_values=False)
                bot_stem_xs = np.where(arr[max(int(ys_s.min()), g0 - max(2, int(round(1.0 * ppm_f)))):g0, :])[1]
                s_cx = 0.5 * float(int(xs_s.min()) + int(xs_s.max()))
                b_cx = float(bot_stem_xs.mean()) if len(bot_stem_xs) > 0 else s_cx
                cx_dot = int(round((0.55 * s_cx + 0.45 * b_cx) if ch == "?" else (0.65 * s_cx + 0.35 * b_cx)))
                cx_dot = max(int(math.ceil(dot_r)) + 1, min(arr.shape[1] - 2 - int(math.ceil(dot_r)), cx_dot))
                cy_dot = g1 + int(math.ceil(dot_r))
                yy_d, xx_d = np.ogrid[:arr.shape[0], :arr.shape[1]]
                arr[(xx_d - cx_dot) ** 2 + (yy_d - cy_dot) ** 2 <= dot_r ** 2] = True
                return arr
    sr_a = y0 + max(2, int(round(0.58 * gh)))
    sr_b = y0 + min(gh - min_dot_px - 1, int(round(0.84 * gh)))
    if sr_b <= sr_a:
        sr_a = max(y0 + 2, y1 - min_dot_px - gap_px - 1)
        sr_b = max(sr_a + 1, y1 - min_dot_px)
    row_widths = [int(arr[r, :].sum()) for r in range(sr_a, sr_b + 1)]
    mid_row = sr_a + int(np.argmin(row_widths)) if row_widths else (y1 - min_dot_px - gap_px // 2)
    min_stem_px = max(int(round(0.58 * gh)), int(round(3.0 * ppm_f))) if ch == "!" else max(int(round(0.58 * gh)), int(round(2.65 * ppm_f)))
    g0 = max(y0 + min_stem_px, mid_row - gap_px // 2)
    g1 = g0 + gap_px
    dot_r = max(1.0, 1.02 * ppm_f)
    need_h = g1 + int(math.ceil(2.0 * dot_r)) + 2
    if need_h > arr.shape[0]:
        arr = np.pad(arr, ((0, need_h - arr.shape[0]), (0, 0)), mode="constant", constant_values=False)
    arr[g0:, :] = False
    stem_xs = np.where(arr[y0:g0, :])[1]
    bot_stem_xs = np.where(arr[max(y0, g0 - max(2, int(round(1.0 * ppm_f)))):g0, :])[1]
    if len(stem_xs) > 0:
        s_cx = 0.5 * float(int(stem_xs.min()) + int(stem_xs.max()))
        b_cx = float(bot_stem_xs.mean()) if len(bot_stem_xs) > 0 else s_cx
        cx_dot = int(round(0.65 * s_cx + 0.35 * b_cx))
    else:
        cx_dot = int(round(float(xs.mean())))
    cx_dot = max(int(math.ceil(dot_r)) + 1, min(arr.shape[1] - 2 - int(math.ceil(dot_r)), cx_dot))
    cy_dot = g1 + int(math.ceil(dot_r))
    yy_d, xx_d = np.ogrid[:arr.shape[0], :arr.shape[1]]
    arr[(xx_d - cx_dot) ** 2 + (yy_d - cy_dot) ** 2 <= dot_r ** 2] = True
    arr[g0:g1, :] = False
    return arr


def _upsize_punctuation_dots(
    mask_b: np.ndarray,
    ppm: float,
    *,
    target_diam_mm: float = 2.25,
    min_gap_mm: float = 1.28,
    min_non_dot_area_mm2: float = 3.55,
) -> np.ndarray:
    """Ensure compact punctuation dots (! ? i j : ;) render >= target_diam_mm with >= min_gap_mm stem clearance."""
    cur = (mask_b > 0).copy()
    ppm_f = float(ppm)
    if not cur.any() or ppm_f <= 0.0:
        return cur
    H, W = cur.shape
    p2 = ppm_f * ppm_f
    n_cc0, cc_lab, st, cents = cv2.connectedComponentsWithStats(cur.astype(np.uint8), connectivity=8)
    n_outer0 = n_cc0 - 1
    if n_outer0 < 2:
        return cur
    real_holes0 = _count_real_interior_holes(cur, ppm_f, min_hole_mm2=1.0)

    # Precompute component bounding boxes and centroids in mm for stem-alignment queries
    comp_meta = []
    for lbl in range(1, n_cc0):
        area_mm2 = float(st[lbl, cv2.CC_STAT_AREA]) / p2
        x0 = float(st[lbl, cv2.CC_STAT_LEFT]) / ppm_f
        y0 = float(st[lbl, cv2.CC_STAT_TOP]) / ppm_f
        w_mm = float(st[lbl, cv2.CC_STAT_WIDTH]) / ppm_f
        h_mm = float(st[lbl, cv2.CC_STAT_HEIGHT]) / ppm_f
        cx_mm = float(cents[lbl, 0]) / ppm_f
        cy_mm = float(cents[lbl, 1]) / ppm_f
        comp_meta.append((lbl, area_mm2, x0, y0, x0 + w_mm, y0 + h_mm, w_mm, h_mm, cx_mm, cy_mm))

    eff_diam_mm = max(float(target_diam_mm), 1.85)
    r_mm = 0.5 * eff_diam_mm
    r_px = r_mm * ppm_f + 0.08
    min_target_area_mm2 = math.pi * (0.5 * (eff_diam_mm - 0.08)) ** 2
    # Edge-to-edge clearance threshold in EDT pixel-center distance
    req_dist_mm = float(min_gap_mm) + (0.60 / ppm_f)

    # Identify compact punctuation dot candidates aligned vertically with a nearby stem (<= 5.0 mm).
    # Dots smaller than eff_diam_mm are upsized to a crisp circle; larger dots keep native bold shape
    # while still enforcing >= min_gap_mm stem clearance.
    dot_targets = []
    dot_lbls = set()
    for idx_i, (lbl, area_mm2, x0_i, y0_i, x1_i, y1_i, w_mm, h_mm, cx_i, cy_i) in enumerate(comp_meta):
        if area_mm2 < 0.35 or area_mm2 >= max(float(min_non_dot_area_mm2), 4.2):
            continue
        if max(w_mm, h_mm) >= max(eff_diam_mm + 0.55, 2.70):
            continue
        aspect = w_mm / max(h_mm, 1e-6)
        if not (0.55 <= aspect <= 1.80):
            continue
        solidity = area_mm2 / max(w_mm * h_mm, 1e-6)
        if solidity < 0.45:
            continue
        # Must not have an interior counter hole (excludes tiny '%' rings)
        comp_sub = cc_lab[
            int(st[lbl, cv2.CC_STAT_TOP]):int(st[lbl, cv2.CC_STAT_TOP] + st[lbl, cv2.CC_STAT_HEIGHT]),
            int(st[lbl, cv2.CC_STAT_LEFT]):int(st[lbl, cv2.CC_STAT_LEFT] + st[lbl, cv2.CC_STAT_WIDTH]),
        ] == lbl
        if _count_interior_holes(comp_sub) > 0:
            continue
        # Check vertical alignment with a nearby stem/partner CC within <= 5.0 mm
        best_stem = None
        for idx_j, (_lj, _aj, x0_j, y0_j, x1_j, y1_j, _wj, _hj, _cxj, cy_j) in enumerate(comp_meta):
            if idx_j == idx_i:
                continue
            if not ((x0_j - 0.70) <= cx_i <= (x1_j + 0.70)):
                continue
            if y1_j <= y0_i + 0.35:
                if area_mm2 > 1.85 * _aj or h_mm > 1.75 * _hj:
                    continue  # idx_i is an 'i'/'j' stem below a tiny tittle, never a dot
                vgap = max(0.0, y0_i - y1_j)
                away_dir = 1.0  # stem is above -> nudge downward
            elif y0_j >= y1_i - 0.35:
                if area_mm2 > 1.40 * _aj or h_mm > 1.35 * _hj:
                    continue  # idx_i is a '?' hook or '!' stem above a tiny dot, never a dot
                vgap = max(0.0, y0_j - y1_i)
                away_dir = -1.0  # stem is below -> nudge upward
            else:
                continue
            if vgap <= 5.0:
                if best_stem is None or vgap < best_stem[0]:
                    best_stem = (vgap, away_dir)
        if best_stem is None:
            continue
        dot_lbls.add(lbl)
        needs_upsize = (area_mm2 < min_target_area_mm2) or (min(w_mm, h_mm) < eff_diam_mm - 0.05)
        needs_gap_fix = best_stem[0] < req_dist_mm
        if needs_upsize or needs_gap_fix:
            dot_targets.append((lbl, cx_i, cy_i, best_stem[1], needs_upsize))

    # Process dots in deterministic order, re-evaluating live clearance against all other components
    for lbl, cx_orig_mm, cy_orig_mm, away_dir, needs_upsize in dot_targets:
        comp_mask = cc_lab == lbl
        if not comp_mask.any():
            continue
        other_mask = cur & (~comp_mask)
        if not other_mask.any():
            continue
        other_dist_mm = _fast_edt(~other_mask) / ppm_f

        cur_gap_ok = float(other_dist_mm[comp_mask].min()) >= req_dist_mm
        if (not needs_upsize) and cur_gap_ok:
            continue

        placed = False
        if not needs_upsize:
            ys_c, xs_c = np.where(comp_mask)
            for dy_px in range(1, max(2, int(math.ceil(2.2 * ppm_f))) + 1):
                ny = ys_c + int(round(away_dir * dy_px))
                if ny.min() < 0 or ny.max() >= H:
                    break
                if float(other_dist_mm[ny, xs_c].min()) < req_dist_mm:
                    continue
                cand = other_mask.copy()
                cand[ny, xs_c] = True
                if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) != n_outer0:
                    continue
                if _count_real_interior_holes(cand, ppm_f, min_hole_mm2=1.0) != real_holes0:
                    continue
                cur = cand
                placed = True
                break
        else:
            cy_px0 = cy_orig_mm * ppm_f
            cx_px0 = cx_orig_mm * ppm_f
            rad_ceil = int(math.ceil(r_px)) + 1

            shift_cands = [
                (0.0, away_dir * dy_mm)
                for dy_mm in (0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.00, 1.20, 1.45, 1.70, 2.00)
            ] + [
                (dx_mm, away_dir * dy_mm)
                for dy_mm in (0.0, 0.30, 0.60, 0.90, 1.25, 1.60, 2.00)
                for dx_mm in (-0.20, 0.20, -0.40, 0.40, -0.60, 0.60)
            ]

            for dx_mm, dy_mm in shift_cands:
                cx_c = cx_px0 + dx_mm * ppm_f
                cy_c = cy_px0 + dy_mm * ppm_f
                y_lo = int(math.floor(cy_c - rad_ceil))
                y_hi = int(math.ceil(cy_c + rad_ceil)) + 1
                x_lo = int(math.floor(cx_c - rad_ceil))
                x_hi = int(math.ceil(cx_c + rad_ceil)) + 1
                if y_lo < 0 or y_hi > H or x_lo < 0 or x_hi > W:
                    continue
                yy, xx = np.ogrid[y_lo:y_hi, x_lo:x_hi]
                disk_sub = ((xx - cx_c) ** 2 + (yy - cy_c) ** 2) <= (r_px * r_px)
                if not disk_sub.any():
                    continue
                if float(other_dist_mm[y_lo:y_hi, x_lo:x_hi][disk_sub].min()) < req_dist_mm:
                    continue
                cand = other_mask.copy()
                cand[y_lo:y_hi, x_lo:x_hi] |= disk_sub
                if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) != n_outer0:
                    continue
                if _count_real_interior_holes(cand, ppm_f, min_hole_mm2=1.0) != real_holes0:
                    continue
                cur = cand
                placed = True
                break
        if placed:
            cc_lab[comp_mask] = 0

    # Ensure tiny non-dot punctuation cutouts (apostrophe ', quote ", semicolon tail ;, standalone period .) also stay >= min_non_dot_area_mm2
    if float(min_non_dot_area_mm2) > 0.0:
        k_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for _step in range(6):
            n_g, cc_g, st_g, _ = cv2.connectedComponentsWithStats(cur.astype(np.uint8), connectivity=8)
            grew = False
            for lbl in range(1, n_g):
                a_mm2 = float(st_g[lbl, cv2.CC_STAT_AREA]) / p2
                if a_mm2 >= float(min_non_dot_area_mm2):
                    continue
                comp = cc_g == lbl
                other = cur & (~comp)
                if not other.any():
                    continue
                dil = cv2.dilate(comp.astype(np.uint8), k_3) > 0
                d_oth = _fast_edt(~other) / ppm_f
                if float(d_oth[dil].min()) >= req_dist_mm:
                    dil_safe = dil
                else:
                    # Directional growth: expand only into neighbor-safe pixels (e.g. upward/outward on "Let's" apostrophe)
                    dil_safe = comp | (dil & (d_oth >= req_dist_mm))
                    if not np.any(dil_safe != comp):
                        continue
                cand = other | dil_safe
                if (
                    int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) == n_outer0
                    and _count_real_interior_holes(cand, ppm_f, min_hole_mm2=1.0) == real_holes0
                ):
                    cur = cand
                    grew = True
            if not grew:
                break
    return cur


def _enforce_min_aperture_gaps(
    mask_b: np.ndarray,
    ppm: float,
    *,
    min_gap_mm: float = 1.28,
    max_iters: int = 10,
) -> np.ndarray:
    """Nudge closely spaced sibling glyph pieces (e.g. '=', '\"', '%', ';') apart until solid-paper webs stay >= min_gap_mm."""
    cur = (mask_b > 0).copy()
    ppm_f = float(ppm)
    if not cur.any() or ppm_f <= 0.0:
        return cur
    H, W = cur.shape
    req_dist_mm = float(min_gap_mm) + (0.60 / ppm_f)
    n_cc0 = int(cv2.connectedComponents(cur.astype(np.uint8), connectivity=8)[0] - 1)
    if n_cc0 < 2:
        return cur
    real_holes0 = _count_real_interior_holes(cur, ppm_f, min_hole_mm2=1.0)

    for _ in range(max_iters):
        n_cc, cc_lab, st, cents = cv2.connectedComponentsWithStats(cur.astype(np.uint8), connectivity=8)
        if n_cc - 1 != n_cc0:
            break
        worst_pair = None
        r_win = max(4, int(math.ceil(req_dist_mm * ppm_f)) + 3)
        for lbl in range(1, n_cc):
            bx0 = int(st[lbl, cv2.CC_STAT_LEFT])
            by0 = int(st[lbl, cv2.CC_STAT_TOP])
            bw_c = int(st[lbl, cv2.CC_STAT_WIDTH])
            bh_c = int(st[lbl, cv2.CC_STAT_HEIGHT])
            wy0 = max(0, by0 - r_win)
            wy1 = min(H, by0 + bh_c + r_win)
            wx0 = max(0, bx0 - r_win)
            wx1 = min(W, bx0 + bw_c + r_win)
            sub_cc = cc_lab[wy0:wy1, wx0:wx1]
            sub_other = (sub_cc > 0) & (sub_cc != lbl)
            if not sub_other.any():
                continue
            sub_comp = sub_cc == lbl
            d_oth_sub = _fast_edt(~sub_other) / ppm_f
            min_d = float(d_oth_sub[sub_comp].min())
            if min_d < req_dist_mm:
                # Find closest neighboring component label
                ys_c_sub, xs_c_sub = np.where(sub_comp)
                k_min = int(np.argmin(d_oth_sub[ys_c_sub, xs_c_sub]))
                py = int(ys_c_sub[k_min]) + wy0
                px = int(xs_c_sub[k_min]) + wx0
                r_q = max(3, int(math.ceil(req_dist_mm * ppm_f)) + 2)
                y0, y1 = max(0, py - r_q), min(H, py + r_q + 1)
                x0, x1 = max(0, px - r_q), min(W, px + r_q + 1)
                sub_l = cc_lab[y0:y1, x0:x1]
                nb_lbls = [int(v) for v in np.unique(sub_l) if v > 0 and v != lbl]
                if not nb_lbls:
                    continue
                best_nb = min(
                    nb_lbls,
                    key=lambda nb: float(
                        ((np.where(sub_l == nb)[0] + y0 - py) ** 2 + (np.where(sub_l == nb)[1] + x0 - px) ** 2).min()
                    ),
                )
                if worst_pair is None or min_d < worst_pair[0]:
                    worst_pair = (min_d, lbl, best_nb, (px, py))
        if worst_pair is None:
            break
        _, l1, l2, _ = worst_pair
        # Move the smaller component away from the larger along the dominant axis separating their centroids
        a1 = int(st[l1, cv2.CC_STAT_AREA])
        a2 = int(st[l2, cv2.CC_STAT_AREA])
        mover, anchor = (l1, l2) if a1 <= a2 else (l2, l1)
        dx_c = float(cents[mover, 0] - cents[anchor, 0])
        dy_c = float(cents[mover, 1] - cents[anchor, 1])
        if abs(dy_c) >= abs(dx_c):
            step_dirs = [(0, 1 if dy_c >= 0 else -1), (1 if dx_c >= 0 else -1, 0)]
        else:
            step_dirs = [(1 if dx_c >= 0 else -1, 0), (0, 1 if dy_c >= 0 else -1)]
        if abs(dx_c) > 0.5 and abs(dy_c) > 0.5:
            step_dirs.insert(0, (1 if dx_c >= 0 else -1, 1 if dy_c >= 0 else -1))

        moved = False
        for target_lbl, sign in ((mover, 1), (anchor, -1)):
            comp = cc_lab == target_lbl
            other = cur & (~comp)
            ys_c, xs_c = np.where(comp)
            d_oth = _fast_edt(~other) / ppm_f
            base_min = float(d_oth[comp].min())
            for sx, sy in step_dirs:
                dx_px, dy_px = sx * sign, sy * sign
                ny = ys_c + dy_px
                nx = xs_c + dx_px
                if ny.min() < 0 or ny.max() >= H or nx.min() < 0 or nx.max() >= W:
                    continue
                new_min = float(d_oth[ny, nx].min())
                if new_min <= base_min + 1e-4:
                    continue
                cand = other.copy()
                cand[ny, nx] = True
                if (
                    int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) == n_cc0
                    and _count_real_interior_holes(cand, ppm_f, min_hole_mm2=1.0) == real_holes0
                ):
                    cur = cand
                    moved = True
                    break
            if moved:
                break
        if not moved:
            break
    return cur


def _min_inter_cc_gap_mm(mask_b: np.ndarray, ppm: float) -> float:
    """Return minimum edge-to-edge Euclidean gap (mm) between any two distinct CCs in mask_b."""
    m = mask_b > 0
    ppm_f = max(float(ppm), 1e-6)
    H, W = m.shape[:2]
    n_cc, cc_lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return 999.0
    best_px = float("inf")
    for lbl in range(1, n_cc):
        bx0 = int(st[lbl, cv2.CC_STAT_LEFT])
        by0 = int(st[lbl, cv2.CC_STAT_TOP])
        bw_c = int(st[lbl, cv2.CC_STAT_WIDTH])
        bh_c = int(st[lbl, cv2.CC_STAT_HEIGHT])
        if math.isfinite(best_px):
            r_w = max(3, int(math.ceil(best_px)) + 2)
            wy0, wy1 = max(0, by0 - r_w), min(H, by0 + bh_c + r_w)
            wx0, wx1 = max(0, bx0 - r_w), min(W, bx0 + bw_c + r_w)
        else:
            wy0, wy1, wx0, wx1 = 0, H, 0, W
        sub_cc = cc_lab[wy0:wy1, wx0:wx1]
        sub_oth = (sub_cc > 0) & (sub_cc != lbl)
        if not sub_oth.any():
            continue
        d_px = float(_fast_edt(~sub_oth)[sub_cc == lbl].min())
        if d_px < best_px:
            best_px = d_px
    if not math.isfinite(best_px):
        return 999.0
    return max(0.0, best_px - 1.0) / ppm_f


def validate_stencil_plaque_mask(
    stencil_fg: np.ndarray,
    ppm: float,
    *,
    min_web_mm: float = 1.05,
    min_aperture_mm2: float = 3.0,
    min_sliver_mm: float = 0.80,
    min_expected_apertures: int = 0,
    allow_raster_dust: bool = False,
) -> bool:
    """Verify a single-piece stencil-cutout sheet has pieces==1, peel-safe >=min_web_mm webs/bridges, and clean apertures."""
    m = stencil_fg > 0
    ppm_f = float(ppm)
    if not m.any() or ppm_f <= 0.0:
        return False
    if int(cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1) != 1:
        return False
    holes = _fast_fill_holes(m) & (~m)
    if not holes.any():
        return False
    p2 = ppm_f * ppm_f
    n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    n_ap = n_h - 1
    if n_ap < max(1, int(min_expected_apertures)):
        return False
    for lbl in range(1, n_h):
        a_mm2 = float(st_h[lbl, cv2.CC_STAT_AREA]) / p2
        if a_mm2 < float(min_aperture_mm2):
            return False
        hm = (cc_h == lbl).astype(np.uint8)
        dt_h = cv2.distanceTransform(np.pad(hm, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if (2.0 * float(dt_h.max()) / ppm_f) < float(min_sliver_mm):
            return False

    # High-resolution (20 ppm) exact-EDT peel check: eroding stencil_fg by 0.5*min_web_mm must remain 1 CC
    # AND preserve every stencil cutout aperture (no web/bridge/border tear!).
    ys, xs = np.where(m)
    H, W = m.shape
    y0, y1 = max(0, int(ys.min()) - 2), min(H, int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(W, int(xs.max()) + 3)
    crop = m[y0:y1, x0:x1].astype(np.uint8)
    if ppm_f < 20.0:
        eff_ppm = 20.0
        sc = eff_ppm / ppm_f
        m_hi = (
            cv2.resize(
                crop * 255,
                (max(8, int(round(crop.shape[1] * sc))), max(8, int(round(crop.shape[0] * sc)))),
                interpolation=cv2.INTER_LINEAR,
            )
            >= 128
        ).astype(np.uint8)
    else:
        eff_ppm = ppm_f
        m_hi = crop
    dt = cv2.distanceTransform(np.pad(m_hi, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    r_px = 0.50 * float(min_web_mm) * eff_ppm
    er = (dt >= r_px).astype(np.uint8)
    if allow_raster_dust:
        n_er, _, st_er, _ = cv2.connectedComponentsWithStats(er, connectivity=8)
        min_er_sig_px = max(4, int(round(0.075 * eff_ppm * eff_ppm)))
        sig_er_cc = sum(1 for lbl_e in range(1, n_er) if int(st_er[lbl_e, cv2.CC_STAT_AREA]) >= min_er_sig_px)
        if sig_er_cc != 1:
            return False
    elif int(cv2.connectedComponents(er, connectivity=8)[0] - 1) != 1:
        return False
    er_holes = binary_fill_holes(er > 0) & (er == 0)
    n_er_h = int(cv2.connectedComponents(er_holes.astype(np.uint8), connectivity=8)[0] - 1)
    return n_er_h >= n_ap


def measure_raw_counter_holes(letters_mask: np.ndarray, ppm: float) -> Tuple[int, float, float]:
    """Return (n_counter_holes, min_area_mm2, min_inscribed_diam_mm) for interior counter islands in raw glyphs."""
    m = letters_mask > 0
    ppm_f = max(float(ppm), 1e-6)
    holes = binary_fill_holes(m) & (~m)
    if not holes.any():
        return (0, 0.0, 0.0)
    p2 = ppm_f * ppm_f
    n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    areas_mm2: List[float] = []
    diams_mm: List[float] = []
    for lbl in range(1, n_h):
        a_mm2 = float(st_h[lbl, cv2.CC_STAT_AREA]) / p2
        if a_mm2 < 0.15:
            continue
        hm = (cc_h == lbl).astype(np.uint8)
        dt_h = cv2.distanceTransform(np.pad(hm, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
        areas_mm2.append(a_mm2)
        diams_mm.append(2.0 * float(dt_h.max()) / ppm_f)
    if not areas_mm2:
        return (0, 0.0, 0.0)
    return (len(areas_mm2), min(areas_mm2), min(diams_mm))


def reinforce_stencil_sheet_webs(
    stencil_fg: np.ndarray,
    plaque_mask: Optional[np.ndarray],
    ppm: float,
    *,
    min_neck_mm: float = 1.09,
    min_comp_area_mm2: float = 0.22,
    min_aperture_mm2: float = 3.2,
    bridge_px: Optional[int] = None,
    max_pairs_per_comp: int = 1,
) -> np.ndarray:
    """Reinforce narrow solid-paper webs/pinches (<min_neck_mm) in a 1-piece stencil sheet without closing letter apertures."""
    fg = (stencil_fg > 0).copy()
    plq = (plaque_mask > 0) if plaque_mask is not None else _fast_fill_holes(fg)
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    H, W = fg.shape
    floor_mm = 1.06
    eff_neck = max(floor_mm, float(min_neck_mm))
    b_px = int(bridge_px) if bridge_px is not None else max(3, int(math.ceil(eff_neck * ppm_f)))
    base_h = _fast_fill_holes(fg) & (~fg)
    n_bh, cc_bh, st_bh, _ = cv2.connectedComponentsWithStats(base_h.astype(np.uint8), connectivity=8)
    n_ap_lock = n_bh - 1
    if n_ap_lock < 1:
        return fg
    orig_ap_areas_mm2 = {
        b_lbl: float(st_bh[b_lbl, cv2.CC_STAT_AREA]) / p2
        for b_lbl in range(1, n_bh)
    }
    eff_min_ap = max(1.8, min(float(min_aperture_mm2), 0.78 * min(orig_ap_areas_mm2.values(), default=float(min_aperture_mm2))))
    thick_set = {
        b_px,
        max(3, int(math.ceil(eff_neck * ppm_f))),
        max(3, int(round(eff_neck * ppm_f))),
    }
    if eff_neck >= 1.25:
        thick_set.add(max(3, b_px - 2))
    reinf_thicks = sorted(thick_set, reverse=True)
    eff_max_pairs = max(4, int(max_pairs_per_comp)) if eff_neck >= 1.25 else max(1, int(max_pairs_per_comp))
    max_pinch_gap_px = 4.2 * ppm_f
    k_slit_chk = np.ones((max(3, int(round(0.50 * ppm_f)) | 1),) * 2, dtype=np.uint8)
    for _r_it in range(18):
        ok_st, pinch_pairs = _find_glyph_edt_issues(
            fg,
            ppm_f,
            min_neck_mm=float(eff_neck),
            min_max_w_mm=2.0,
            min_area_mm2=25.0,
            min_comp_area_mm2=float(min_comp_area_mm2),
            max_pairs_per_comp=eff_max_pairs,
        )
        tried_low = False
        if (ok_st or not pinch_pairs) and eff_neck > 1.03:
            tried_low = True
            ok_low, pairs_low = _find_glyph_edt_issues(
                fg,
                ppm_f,
                min_neck_mm=1.02,
                min_max_w_mm=2.0,
                min_area_mm2=25.0,
                min_comp_area_mm2=float(min_comp_area_mm2),
                max_pairs_per_comp=eff_max_pairs,
            )
            if not ok_low and pairs_low:
                pinch_pairs = list(pairs_low)
                ok_st = False
        if ok_st or not pinch_pairs:
            break

        def _try_bridge_pairs(cand_pairs):
            nonlocal fg
            for pt1, pt2 in cand_pairs:
                if math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1]) > max_pinch_gap_px:
                    continue
                for t_px in reinf_thicks:
                    line_u8 = np.zeros((H, W), dtype=np.uint8)
                    cv2.line(line_u8, pt1, pt2, 1, thickness=t_px)
                    cand_fg = (fg | (line_u8 > 0)) & plq
                    if not np.any(cand_fg != fg):
                        continue
                    if int(cv2.connectedComponents(cand_fg.astype(np.uint8), connectivity=8)[0] - 1) != 1:
                        continue
                    cand_h = _fast_fill_holes(cand_fg) & (~cand_fg)
                    n_ch, cc_ch, st_ch, _ = cv2.connectedComponentsWithStats(cand_h.astype(np.uint8), connectivity=8)
                    if (n_ch - 1) != n_ap_lock:
                        continue
                    ap_ok = True
                    for h_lbl in range(1, n_ch):
                        new_a = float(st_ch[h_lbl, cv2.CC_STAT_AREA]) / p2
                        if new_a < eff_min_ap:
                            ap_ok = False
                            break
                        hx0 = int(st_ch[h_lbl, cv2.CC_STAT_LEFT])
                        hy0 = int(st_ch[h_lbl, cv2.CC_STAT_TOP])
                        hw_c = int(st_ch[h_lbl, cv2.CC_STAT_WIDTH])
                        hh_c = int(st_ch[h_lbl, cv2.CC_STAT_HEIGHT])
                        hm_sub = cc_ch[hy0 : hy0 + hh_c, hx0 : hx0 + hw_c] == h_lbl
                        ov_bh = cc_bh[hy0 : hy0 + hh_c, hx0 : hx0 + hw_c][hm_sub]
                        src_ids = ov_bh[ov_bh > 0]
                        if src_ids.size > 0:
                            orig_a = max(orig_ap_areas_mm2.get(int(bid), new_a) for bid in np.unique(src_ids))
                            if new_a < 0.78 * orig_a:
                                ap_ok = False
                                break
                        dt_hm = cv2.distanceTransform(
                            np.pad(hm_sub.astype(np.uint8), 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                        )[1:-1, 1:-1]
                        if (2.0 * float(dt_hm.max()) / ppm_f) < 0.82:
                            ap_ok = False
                            break
                    if not ap_ok:
                        continue
                    x0_l = max(0, min(pt1[0], pt2[0]) - t_px - 4)
                    x1_l = min(W, max(pt1[0], pt2[0]) + t_px + 5)
                    y0_l = max(0, min(pt1[1], pt2[1]) - t_px - 4)
                    y1_l = min(H, max(pt1[1], pt2[1]) + t_px + 5)
                    lb_l = (~fg[y0_l:y1_l, x0_l:x1_l]).astype(np.uint8)
                    la_l = (~cand_fg[y0_l:y1_l, x0_l:x1_l]).astype(np.uint8)
                    tb_l = int(np.count_nonzero(lb_l & (~cv2.morphologyEx(lb_l, cv2.MORPH_OPEN, k_slit_chk))))
                    ta_l = int(np.count_nonzero(la_l & (~cv2.morphologyEx(la_l, cv2.MORPH_OPEN, k_slit_chk))))
                    slit_reject = (
                        (eff_neck >= 1.25 and ta_l > tb_l + 2)
                        or (ta_l - tb_l >= 5)
                        or (
                            (tb_l >= 4 and ta_l - tb_l >= 4)
                            if int(max_pairs_per_comp) > 1
                            else (ta_l >= 7 and ta_l - tb_l >= 2)
                        )
                    )
                    if slit_reject:
                        continue
                    fg = cand_fg
                    return True
                else:
                    mx, my = (pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2
                    r_ease = max(2, int(math.ceil(0.85 * eff_neck * ppm_f)))
                    y0_e, y1_e = max(0, my - r_ease), min(H, my + r_ease + 1)
                    x0_e, x1_e = max(0, mx - r_ease), min(W, mx + r_ease + 1)
                    sub_fg = fg[y0_e:y1_e, x0_e:x1_e]
                    if sub_fg.any() and (~sub_fg).any():
                        k_c = max(5, int(math.ceil((eff_neck + 0.35) * ppm_f)) | 1)
                        k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c, k_c))
                        sub_closed = cv2.morphologyEx(sub_fg.astype(np.uint8), cv2.MORPH_CLOSE, k_el) > 0
                        edge_flip = (cv2.dilate(sub_fg.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0) & (~sub_fg) & sub_closed
                        if edge_flip.any():
                            cand_sub = (sub_fg | edge_flip) & plq[y0_e:y1_e, x0_e:x1_e]
                            let_b = (~sub_fg).astype(np.uint8)
                            let_a = (~cand_sub).astype(np.uint8)
                            thin_b = int(np.count_nonzero(let_b & (~cv2.morphologyEx(let_b, cv2.MORPH_OPEN, k_slit_chk))))
                            thin_a = int(np.count_nonzero(let_a & (~cv2.morphologyEx(let_a, cv2.MORPH_OPEN, k_slit_chk))))
                            if thin_a <= thin_b + 1:
                                cand_fg = fg.copy()
                                cand_fg[y0_e:y1_e, x0_e:x1_e] = cand_sub
                                if int(cv2.connectedComponents(cand_fg.astype(np.uint8), connectivity=8)[0] - 1) == 1:
                                    cand_h = _fast_fill_holes(cand_fg) & (~cand_fg)
                                    n_ch, cc_ch, st_ch, _ = cv2.connectedComponentsWithStats(cand_h.astype(np.uint8), connectivity=8)
                                    if (n_ch - 1) == n_ap_lock:
                                        ap_ok2 = True
                                        for h_lbl in range(1, n_ch):
                                            new_a = float(st_ch[h_lbl, cv2.CC_STAT_AREA]) / p2
                                            if new_a < eff_min_ap:
                                                ap_ok2 = False
                                                break
                                            hx0 = int(st_ch[h_lbl, cv2.CC_STAT_LEFT])
                                            hy0 = int(st_ch[h_lbl, cv2.CC_STAT_TOP])
                                            hw_c = int(st_ch[h_lbl, cv2.CC_STAT_WIDTH])
                                            hh_c = int(st_ch[h_lbl, cv2.CC_STAT_HEIGHT])
                                            hm_sub = cc_ch[hy0 : hy0 + hh_c, hx0 : hx0 + hw_c] == h_lbl
                                            ov_bh = cc_bh[hy0 : hy0 + hh_c, hx0 : hx0 + hw_c][hm_sub]
                                            src_ids = ov_bh[ov_bh > 0]
                                            if src_ids.size > 0:
                                                orig_a = max(orig_ap_areas_mm2.get(int(bid), new_a) for bid in np.unique(src_ids))
                                                if new_a < 0.78 * orig_a:
                                                    ap_ok2 = False
                                                    break
                                            dt_hm = cv2.distanceTransform(
                                                np.pad(hm_sub.astype(np.uint8), 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                                            )[1:-1, 1:-1]
                                            if (2.0 * float(dt_hm.max()) / ppm_f) < 0.82:
                                                ap_ok2 = False
                                                break
                                        if ap_ok2 and np.any(cand_fg != fg):
                                            fg = cand_fg
                                            return True
                        k_tip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                        sub_op = cv2.morphologyEx(sub_fg.astype(np.uint8), cv2.MORPH_OPEN, k_tip) > 0
                        tip_diff = sub_fg & (~sub_op)
                        if tip_diff.any() and int(tip_diff.sum()) <= max(3, int(round(0.16 * p2))):
                            cand_fg = fg.copy()
                            cand_fg[y0_e:y1_e, x0_e:x1_e] = sub_op
                            if int(cv2.connectedComponents(cand_fg.astype(np.uint8), connectivity=8)[0] - 1) == 1:
                                cand_h = _fast_fill_holes(cand_fg) & (~cand_fg)
                                n_ch, _, st_ch, _ = cv2.connectedComponentsWithStats(cand_h.astype(np.uint8), connectivity=8)
                                if (n_ch - 1) == n_ap_lock and all(
                                    (float(st_ch[h_lbl, cv2.CC_STAT_AREA]) / p2) >= eff_min_ap for h_lbl in range(1, n_ch)
                                ):
                                    fg = cand_fg
                                    return True
            return False

        progressed = _try_bridge_pairs(pinch_pairs)
        if (not progressed) and (not tried_low) and eff_neck > 1.03:
            ok_low, pairs_low = _find_glyph_edt_issues(
                fg,
                ppm_f,
                min_neck_mm=1.02,
                min_max_w_mm=2.0,
                min_area_mm2=25.0,
                min_comp_area_mm2=float(min_comp_area_mm2),
                max_pairs_per_comp=eff_max_pairs,
            )
            if not ok_low and pairs_low:
                seen_p = set(pinch_pairs)
                extra_low = [pr for pr in pairs_low if pr not in seen_p]
                if extra_low:
                    progressed = _try_bridge_pairs(extra_low)
        if not progressed:
            # Geodesic throat widener strictly inside fg: widens narrow open-bowl throats (e.g. capital 'G'/'C')
            # without crossing letter strokes or splitting cutout apertures.
            dt_fg = _fast_edt(fg)
            r_thr = 0.50 * (eff_neck + 0.08) * ppm_f
            er_fg = (dt_fg >= r_thr).astype(np.uint8)
            n_ec, cc_ec, st_ec, _ = cv2.connectedComponentsWithStats(er_fg, connectivity=8)
            min_core_px = max(2, int(round(0.18 * p2)))
            sig_ids = [lid for lid in range(1, n_ec) if int(st_ec[lid, cv2.CC_STAT_AREA]) >= min_core_px]
            if len(sig_ids) >= 2:
                main_eid = max(sig_ids, key=lambda lid: int(st_ec[lid, cv2.CC_STAT_AREA]))
                for sub_eid in sig_ids:
                    if sub_eid == main_eid:
                        continue
                    # Shortest medial-weighted 8-connected path inside fg from sub_eid to main_eid
                    sy_arr, sx_arr = np.nonzero(cc_ec == sub_eid)
                    if len(sy_arr) == 0:
                        continue
                    cost_g = np.full((H, W), np.inf, dtype=np.float64)
                    parent_y = np.full((H, W), -1, dtype=np.int32)
                    parent_x = np.full((H, W), -1, dtype=np.int32)
                    pq: List[Tuple[float, int, int]] = []
                    for sy0, sx0 in zip(sy_arr.tolist(), sx_arr.tolist()):
                        cost_g[sy0, sx0] = 0.0
                        heapq.heappush(pq, (0.0, sy0, sx0))
                    hit_goal: Optional[Tuple[int, int]] = None
                    while pq:
                        c_cur, cy_p, cx_p = heapq.heappop(pq)
                        if c_cur > cost_g[cy_p, cx_p] + 1e-9:
                            continue
                        if cc_ec[cy_p, cx_p] == main_eid:
                            hit_goal = (cy_p, cx_p)
                            break
                        for dy_n, dx_n, step_d in (
                            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
                        ):
                            ny_p, nx_p = cy_p + dy_n, cx_p + dx_n
                            if 0 <= ny_p < H and 0 <= nx_p < W and fg[ny_p, nx_p]:
                                w_step = step_d / (float(dt_fg[ny_p, nx_p]) + 0.25)
                                nc = c_cur + w_step
                                if nc < cost_g[ny_p, nx_p]:
                                    cost_g[ny_p, nx_p] = nc
                                    parent_y[ny_p, nx_p] = cy_p
                                    parent_x[ny_p, nx_p] = cx_p
                                    heapq.heappush(pq, (nc, ny_p, nx_p))
                    if hit_goal is None:
                        continue
                    throat_pts: List[Tuple[int, int]] = []
                    gy, gx = hit_goal
                    while gy >= 0 and gx >= 0:
                        if float(dt_fg[gy, gx]) < r_thr + 0.65:
                            throat_pts.append((gx, gy))
                        py_prev, px_prev = int(parent_y[gy, gx]), int(parent_x[gy, gx])
                        gy, gx = py_prev, px_prev
                    if not throat_pts:
                        continue
                    for d_th in (b_px, b_px + 1, max(3, b_px - 1)):
                        th_u8 = np.zeros((H, W), dtype=np.uint8)
                        r_dot = max(1, d_th // 2)
                        for tx_p, ty_p in throat_pts:
                            cv2.circle(th_u8, (tx_p, ty_p), r_dot, 1, -1)
                        if d_th % 2 == 0:
                            th_u8 = cv2.dilate(th_u8, np.ones((2, 2), dtype=np.uint8))
                        cand_fg = (fg | (th_u8 > 0)) & plq
                        if not np.any(cand_fg != fg):
                            continue
                        if int(cv2.connectedComponents(cand_fg.astype(np.uint8), connectivity=8)[0] - 1) != 1:
                            continue
                        cand_h = _fast_fill_holes(cand_fg) & (~cand_fg)
                        n_ch, cc_ch, st_ch, _ = cv2.connectedComponentsWithStats(cand_h.astype(np.uint8), connectivity=8)
                        if (n_ch - 1) != n_ap_lock:
                            continue
                        ap_th_ok = True
                        for h_lbl in range(1, n_ch):
                            new_a = float(st_ch[h_lbl, cv2.CC_STAT_AREA]) / p2
                            if new_a < eff_min_ap:
                                ap_th_ok = False
                                break
                            hx0 = int(st_ch[h_lbl, cv2.CC_STAT_LEFT])
                            hy0 = int(st_ch[h_lbl, cv2.CC_STAT_TOP])
                            hw_c = int(st_ch[h_lbl, cv2.CC_STAT_WIDTH])
                            hh_c = int(st_ch[h_lbl, cv2.CC_STAT_HEIGHT])
                            hm_bool = cc_ch[hy0 : hy0 + hh_c, hx0 : hx0 + hw_c] == h_lbl
                            orig_a_th = new_a
                            ov_bh_th = cc_bh[hy0 : hy0 + hh_c, hx0 : hx0 + hw_c][hm_bool]
                            src_ids_th = ov_bh_th[ov_bh_th > 0]
                            if src_ids_th.size > 0:
                                orig_a_th = max(orig_ap_areas_mm2.get(int(bid), new_a) for bid in np.unique(src_ids_th))
                                if new_a < 0.78 * orig_a_th:
                                    ap_th_ok = False
                                    break
                                if orig_a_th >= 1.52 and new_a < 1.52:
                                    ap_th_ok = False
                                    break
                            dt_hm = cv2.distanceTransform(
                                np.pad(hm_bool.astype(np.uint8), 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                            )[1:-1, 1:-1]
                            cur_d_mm = 2.0 * float(dt_hm.max()) / ppm_f
                            min_d_th = 1.26 if (1.50 <= orig_a_th <= 5.5) else 0.80
                            if cur_d_mm < min_d_th:
                                ap_th_ok = False
                                break
                        if ap_th_ok:
                            fg = cand_fg
                            progressed = True
                            break
                    if progressed:
                        break
        if not progressed:
            break
    return fg


def build_stencil_plaque_layer(
    plaque_mask: np.ndarray,
    letters_mask: np.ndarray,
    ppm: float,
    *,
    bridge_w_mm: float = 1.09,
    min_border_mm: float = 2.15,
    min_web_mm: float = 1.09,
    clip_mask: Optional[np.ndarray] = None,
    paper_finish: str = "matte",
    font_style: str = "auto",
) -> Dict[str, Any]:
    """Build a 1-piece-per-sheet inverted stencil-window plaque (solid dark bg + single-piece bridged light fg)."""
    del font_style
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    is_glitter = str(paper_finish or "").strip().lower() == "glitter"
    floor_mm = float(GLITTER_MIN_PEEL_NECK_MM) if is_glitter else 1.06
    eff_bridge_mm = max(floor_mm, float(bridge_w_mm), 1.12 if not is_glitter else 1.40)
    eff_min_web_mm = max(floor_mm, float(min_web_mm), 1.12 if not is_glitter else 1.40)
    eff_gap_mm = max(eff_min_web_mm + 0.03, 1.38 if is_glitter else 1.14)

    # Crop full-canvas plaque/letter masks to tight active ROI so morphology & EDT never scan empty die-cut canvas
    H_orig, W_orig = plaque_mask.shape[:2]
    active_union = (plaque_mask > 0) | (letters_mask > 0)
    ys_act, xs_act = np.nonzero(active_union)
    roi_offset = None
    if len(ys_act) > 0:
        roi_m = max(8, int(math.ceil((float(min_border_mm) + 2.8) * ppm_f)))
        ry0 = max(0, int(ys_act.min()) - roi_m)
        ry1 = min(H_orig, int(ys_act.max()) + 1 + roi_m)
        rx0 = max(0, int(xs_act.min()) - roi_m)
        rx1 = min(W_orig, int(xs_act.max()) + 1 + roi_m)
        if (ry1 - ry0) * (rx1 - rx0) < int(0.65 * H_orig * W_orig):
            roi_offset = (ry0, ry1, rx0, rx1)
            plaque_mask = plaque_mask[ry0:ry1, rx0:rx1]
            letters_mask = letters_mask[ry0:ry1, rx0:rx1]
            if clip_mask is not None:
                clip_mask = clip_mask[ry0:ry1, rx0:rx1]

    plq = binary_fill_holes(plaque_mask > 0)
    n_p, cc_p, st_p, _ = cv2.connectedComponentsWithStats(plq.astype(np.uint8), connectivity=8)
    if n_p > 2:
        plq = cc_p == (1 + int(np.argmax(st_p[1:, cv2.CC_STAT_AREA])))

    cur_letters = _fill_subkerf_aa_holes(letters_mask > 0, ppm_f, max_speck_mm2=0.25)
    cur_letters = _upsize_punctuation_dots(
        cur_letters, ppm_f, target_diam_mm=2.15, min_gap_mm=eff_gap_mm, min_non_dot_area_mm2=3.55
    )
    cur_letters = _enforce_min_aperture_gaps(
        cur_letters, ppm_f, min_gap_mm=eff_gap_mm
    )

    # Guarantee solid >= min_border_mm outer plaque frame around every letter/punctuation cutout
    if cur_letters.any():
        dist_in_plq = distance_transform_edt(plq) / ppm_f
        if float(dist_in_plq[cur_letters].min()) < float(min_border_mm) + 0.10:
            r_b = max(2, int(math.ceil((float(min_border_mm) + 0.35) * ppm_f)))
            k_b = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_b + 1, 2 * r_b + 1))
            exp_plq = plq | (cv2.dilate(cur_letters.astype(np.uint8), k_b) > 0)
            if clip_mask is not None:
                exp_plq = exp_plq & (clip_mask > 0)
            exp_plq = binary_fill_holes(exp_plq)
            n_ep, cc_ep, st_ep, _ = cv2.connectedComponentsWithStats(exp_plq.astype(np.uint8), connectivity=8)
            if n_ep > 2:
                exp_plq = cc_ep == (1 + int(np.argmax(st_ep[1:, cv2.CC_STAT_AREA])))
            if exp_plq.any():
                plq = exp_plq
        cur_letters = cur_letters & plq

    # Iteratively connect every enclosed counter island (A, B, D, O, P, Q, R, 0, 4, 6, 8, 9, %) into the outer plaque
    # at natural thin-stroke / stem-junction points with delicate 1.06-1.12 mm hair-bridges (>= 1.35 mm for glitter).
    H, W = plq.shape
    bridge_px = max(3, int(math.ceil(eff_bridge_mm * ppm_f)))
    lo_b = (bridge_px - 1) // 2
    hi_b = bridge_px - 1 - lo_b
    k_sliv_d = 3
    k_sliv = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sliv_d, k_sliv_d))
    k_roi = np.ones((3, 3), dtype=np.uint8)

    stencil_fg = plq & (~cur_letters)
    n0_init, cc0_init, st0_init, _ = cv2.connectedComponentsWithStats(stencil_fg.astype(np.uint8), connectivity=8)
    if n0_init > 1:
        orig_main_lbl = 1 + int(np.argmax(st0_init[1:, cv2.CC_STAT_AREA]))
        orig_main_mask = cc0_init == orig_main_lbl
        orig_islands_mask = stencil_fg & (~orig_main_mask)
    else:
        orig_main_mask = stencil_fg.copy()
        orig_islands_mask = np.zeros_like(stencil_fg, dtype=bool)

    bridges_added = 0
    bridge_records: List[Dict[str, Any]] = []
    cardinal_dirs = (("up", 0, -1), ("down", 0, 1), ("left", -1, 0), ("right", 1, 0))

    for _guard in range(64):
        n_cc, cc_lab, st, cents = cv2.connectedComponentsWithStats(stencil_fg.astype(np.uint8), connectivity=8)
        if n_cc <= 2:
            break
        main_lbl = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        main_mask = cc_lab == main_lbl
        n_ap_before, cc_ap_before = cv2.connectedComponents(cur_letters.astype(np.uint8), connectivity=8)
        n_ap_before -= 1

        best_choice = None
        for isl_lbl in range(1, n_cc):
            if isl_lbl == main_lbl:
                continue
            isl_mask = cc_lab == isl_lbl
            dt_isl = distance_transform_edt(isl_mask)
            if float(dt_isl.max()) > 0.0:
                cy, cx = np.unravel_index(int(np.argmax(dt_isl)), dt_isl.shape)
                cx, cy = int(cx), int(cy)
            else:
                cx, cy = int(round(cents[isl_lbl, 0])), int(round(cents[isl_lbl, 1]))

            # Identify the specific letter aperture enclosing this counter island so bridge never clips sibling letters
            touch_ap = cc_ap_before[cv2.dilate(isl_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0]
            host_ap_ids = [int(v) for v in np.unique(touch_ap) if v > 0]
            host_ap_mask = np.isin(cc_ap_before, host_ap_ids) if host_ap_ids else cur_letters
            allowed_bridge_env = plq & (isl_mask | host_ap_mask | main_mask)
            other_orig_isl = orig_islands_mask & (~isl_mask)

            hys, hxs = np.where(host_ap_mask)
            ocy = float(cy)
            if len(hys) > 0:
                hx0, hx1 = int(hxs.min()), int(hxs.max())
                hy0, hy1 = int(hys.min()), int(hys.max())
                stem_w = min(max(1, (hx1 - hx0) // 4), max(2, int(round(0.70 * ppm_f))))
                left_cov = float(host_ap_mask[hy0:hy1 + 1, hx0:hx0 + stem_w].any(axis=1).mean())
                right_cov = float(host_ap_mask[hy0:hy1 + 1, max(0, hx1 - stem_w + 1):hx1 + 1].any(axis=1).mean())
                tall_enough = (hy1 - hy0) >= int(round(4.0 * ppm_f))
                has_left_stem = tall_enough and (left_cov >= 0.80)
                has_right_stem = tall_enough and (not has_left_stem) and (right_cov >= 0.80)
                other_in_host = other_orig_isl[hy0:hy1 + 1, hx0:hx1 + 1]
                is_stacked_dual_8 = False
                stacked_want_dir = "up"
                if (not has_left_stem) and (not has_right_stem) and other_in_host.any():
                    oys, oxs = np.where(other_in_host)
                    ocy = float(hy0) + float(oys.mean())
                    ocx = float(hx0) + float(oxs.mean())
                    if abs(float(cy) - ocy) >= max(3.0, 1.5 * ppm_f) and abs(float(cx) - ocx) <= max(4.0, 1.5 * ppm_f):
                        is_stacked_dual_8 = True
                        stacked_want_dir = "up" if float(cy) < ocy else "down"
                gh_ap = hy1 - hy0 + 1
                top_band = host_ap_mask[hy0:hy0 + max(2, gh_ap // 4), :]
                bot_band = host_ap_mask[max(hy0, hy1 - max(2, gh_ap // 4) + 1):hy1 + 1, :]
                top_xs = np.where(top_band.any(axis=0))[0]
                bot_xs = np.where(bot_band.any(axis=0))[0]
                top_span = int(top_xs.max() - top_xs.min()) if len(top_xs) else (hx1 - hx0)
                bot_span = int(bot_xs.max() - bot_xs.min()) if len(bot_xs) else (hx1 - hx0)
                mid_x = (hx0 + hx1) // 2
                open_bot_arch = not host_ap_mask[max(hy0, hy1 - max(1, gh_ap // 8)):hy1 + 1, max(0, mid_x - 1):min(W, mid_x + 2)].any()
                is_apex_arch_glyph = bool(
                    tall_enough
                    and (not has_left_stem)
                    and (not has_right_stem)
                    and (top_span <= 0.58 * max(1, bot_span))
                    and (cy < hy0 + 0.55 * float(gh_ap))
                    and open_bot_arch
                )
            else:
                hx0, hx1, hy0, hy1 = 0, W - 1, 0, H - 1
                has_left_stem = False
                has_right_stem = False
                is_stacked_dual_8 = False
                stacked_want_dir = "up"
                is_apex_arch_glyph = False

            # Build multi-anchor thin-stroke / stem-junction candidate origins inside isl_mask
            iys, ixs = np.where(isl_mask)
            anchors: List[Tuple[str, int, int]] = [("center", cx, cy)]
            if len(iys) > 0:
                iy0, iy1 = int(iys.min()), int(iys.max())
                ix0, ix1 = int(ixs.min()), int(ixs.max())
                ih = iy1 - iy0 + 1
                # Top-third thin-stroke apex (O/0/Q/D/B upper hairline)
                top_slice = dt_isl.copy()
                top_slice[iy0 + max(1, ih // 3):, :] = -1.0
                if float(top_slice.max()) > 0.0:
                    ty_a, tx_a = np.unravel_index(int(np.argmax(top_slice)), top_slice.shape)
                    anchors.append(("top", int(tx_a), int(ty_a)))
                # Bottom-third thin-stroke nadir / bowl-stem join (O/0/9/R/P/B/4/8 waist)
                bot_slice = dt_isl.copy()
                bot_slice[:max(0, iy1 - max(1, ih // 3) + 1), :] = -1.0
                if float(bot_slice.max()) > 0.0:
                    by_a, bx_a = np.unravel_index(int(np.argmax(bot_slice)), bot_slice.shape)
                    anchors.append(("bot", int(bx_a), int(by_a)))
                if has_left_stem or has_right_stem:
                    # Bowl-to-stem junction anchor rows (upper ~22% and lower ~78% of counter height)
                    for tag_s, y_frac in (("stem_top", 0.22), ("stem_bot", 0.78)):
                        ry_s = max(iy0, min(iy1, iy0 + int(round(y_frac * (ih - 1)))))
                        xs_row = np.where(isl_mask[ry_s, :])[0]
                        if len(xs_row) > 0:
                            sx_s = int(xs_row[len(xs_row) // 2])
                            anchors.append((tag_s, sx_s, int(ry_s)))
                if is_stacked_dual_8:
                    # Waist anchor near crossover pinch for natural calligraphic '8' waist bridge
                    wy_8 = max(iy0, min(iy1, iy1 - max(0, ih // 5) if float(cy) < ocy else iy0 + max(0, ih // 5)))
                    xs_w8 = np.where(isl_mask[wy_8, :])[0]
                    if len(xs_w8) > 0:
                        anchors.append(("waist_8", int(xs_w8[len(xs_w8) // 2]), int(wy_8)))
                if is_apex_arch_glyph:
                    # Upper-half lateral leg anchor (preserves apex & horizontal crossbar on 'A')
                    ay_a = max(iy0, min(iy1, iy0 + max(1, int(round(0.35 * (ih - 1))))))
                    xs_aa = np.where(isl_mask[ay_a, :])[0]
                    if len(xs_aa) > 0:
                        anchors.append(("leg_upper", int(xs_aa[len(xs_aa) // 2]), int(ay_a)))

            seen_anc: set = set()
            uniq_anchors: List[Tuple[str, int, int]] = []
            for a_tag, ax, ay in anchors:
                if (ax, ay, a_tag) not in seen_anc:
                    seen_anc.add((ax, ay, a_tag))
                    uniq_anchors.append((a_tag, ax, ay))

            for allow_merged_target in (False, True):
                found_in_pass = False
                for a_tag, ax, ay in uniq_anchors:
                    for dname, dx, dy in cardinal_dirs:
                        x, y = ax, ay
                        hit_target = False
                        cut_steps = 0
                        in_letter = False
                        tx, ty = ax, ay
                        while True:
                            x += dx
                            y += dy
                            if not (0 <= x < W and 0 <= y < H):
                                break
                            if not plq[y, x]:
                                break
                            if (not allow_merged_target) and other_orig_isl[y, x]:
                                # Never shoot across an interior crossbar into a sibling counter island (e.g. '8', 'B')
                                break
                            target_hit = main_mask[y, x] if allow_merged_target else orig_main_mask[y, x]
                            if target_hit:
                                hit_target = True
                                tx = min(W - 1, max(0, x + dx)) if plq[min(H - 1, max(0, y + dy)), min(W - 1, max(0, x + dx))] else x
                                ty = min(H - 1, max(0, y + dy)) if plq[min(H - 1, max(0, y + dy)), min(W - 1, max(0, x + dx))] else y
                                break
                            if cur_letters[y, x]:
                                in_letter = True
                                cut_steps += 1
                            elif cc_lab[y, x] != isl_lbl:
                                break
                        if not hit_target or not in_letter or cut_steps <= 0:
                            continue

                        exits_outer = (
                            (dx < 0 and tx <= hx0)
                            or (dx > 0 and tx >= hx1)
                            or (dy < 0 and ty <= hy0)
                            or (dy > 0 and ty >= hy1)
                        )
                        b_raw = np.zeros((H, W), dtype=bool)
                        if dx != 0:
                            x_a, x_b = min(ax, tx), max(ax, tx)
                            # Anchor cleanly into the wide core of isl_mask when a pointed counter corner tapers < bridge_px
                            if (isl_mask[:, ax].sum()) < bridge_px and ((cx - ax) * dx) < 0:
                                x_a, x_b = min(x_a, cx), max(x_b, cx)
                            b_raw[max(0, ay - lo_b):min(H, ay + hi_b + 1), x_a:x_b + 1] = True
                        else:
                            y_a, y_b = min(ay, ty), max(ay, ty)
                            # Anchor cleanly into the wide core of isl_mask (prevents 2px pointed apex tip pinches on 'A'/'4')
                            if (isl_mask[ay, :].sum()) < bridge_px and ((cy - ay) * dy) < 0:
                                y_a, y_b = min(y_a, cy), max(y_b, cy)
                            b_raw[y_a:y_b + 1, max(0, ax - lo_b):min(W, ax + hi_b + 1)] = True
                        b_mask = b_raw & allowed_bridge_env
                        cand_letters = cur_letters & (~b_mask)
                        # Trim only tiny isolated 1px spurs directly touching the bridge mouth without eroding bowls/serifs
                        if eff_bridge_mm >= 1.20:
                            roi_b = (cv2.dilate(b_mask.astype(np.uint8), k_roi) > 0) & host_ap_mask
                            if roi_b.any():
                                ys_r, xs_r = np.where(roi_b)
                                ry0, ry1 = max(0, int(ys_r.min()) - k_sliv_d), min(H, int(ys_r.max()) + k_sliv_d + 1)
                                rx0, rx1 = max(0, int(xs_r.min()) - k_sliv_d), min(W, int(xs_r.max()) + k_sliv_d + 1)
                                sub_l = cand_letters[ry0:ry1, rx0:rx1].astype(np.uint8)
                                op_sub = cv2.morphologyEx(sub_l, cv2.MORPH_OPEN, k_sliv) > 0
                                spur = (sub_l > 0) & (~op_sub) & roi_b[ry0:ry1, rx0:rx1]
                                if spur.any() and int(spur.sum()) <= max(3, int(round(0.25 * p2))):
                                    cand_letters[ry0:ry1, rx0:rx1][spur] = False
                        cand_stencil = plq & (~cand_letters)
                        n_cc_after = int(cv2.connectedComponents(cand_stencil.astype(np.uint8), connectivity=8)[0] - 1)
                        if n_cc_after >= (n_cc - 1):
                            continue

                        n_ap_after, _, st_ap_after, _ = cv2.connectedComponentsWithStats(cand_letters.astype(np.uint8), connectivity=8)
                        n_ap_after -= 1
                        splits = max(0, n_ap_after - n_ap_before)
                        min_ap_a = min(
                            (float(st_ap_after[k, cv2.CC_STAT_AREA]) / p2 for k in range(1, n_ap_after + 1)),
                            default=0.0,
                        )
                        creates_confetti = 1 if min_ap_a < 2.8 else 0
                        cut_mm = float(cut_steps) / ppm_f

                        if has_left_stem:
                            # Prefer natural bowl-to-stem junction ('up'/'down' at top/bottom bowl join) so the solid
                            # left vertical spine stays unbroken on 'P', 'R', 'D', and both loops of 'B' ('B' top='up', bottom='down').
                            # For tall single-counter left-stem glyphs ('D'), prefer 'down' so the closed top bar stays intact.
                            is_tall_d = (
                                not other_in_host.any()
                                and len(iys) > 0
                                and (int(iys.max()) - int(iys.min()) + 1) >= 0.45 * max(1, hy1 - hy0 + 1)
                            )
                            anc_pen = 0 if a_tag in ("stem_top", "stem_bot", "top", "bot") else 1
                            pref_dir = (
                                {"down": 0, "up": 1, "left": 2, "right": 3}[dname]
                                if is_tall_d
                                else {"up": 0, "down": 1, "left": 2, "right": 3}[dname]
                            )
                            rank = (
                                1 if allow_merged_target else 0,
                                creates_confetti,
                                splits,
                                0 if exits_outer else 1,
                                pref_dir,
                                anc_pen,
                                int(round(cut_mm / 0.25)),
                                cut_mm,
                            )
                        elif has_right_stem:
                            anc_pen = 0 if a_tag in ("stem_top", "stem_bot", "top", "bot") else 1
                            pref_dir = {"up": 0, "down": 1, "right": 2, "left": 3}[dname]
                            rank = (
                                1 if allow_merged_target else 0,
                                creates_confetti,
                                splits,
                                0 if exits_outer else 1,
                                pref_dir,
                                anc_pen,
                                int(round(cut_mm / 0.25)),
                                cut_mm,
                            )
                        elif is_stacked_dual_8:
                            # '8' symmetrical apex/nadir bridges: top counter bridges 'up' (12 o'clock) and bottom counter
                            # bridges 'down' (6 o'clock) so left/right figure-8 outer curves and middle crossbar stay 100% intact.
                            is_sym_vert = (dname == stacked_want_dir and a_tag in ("top", "bot", "center"))
                            is_waist_lat = (a_tag == "waist_8" and dx != 0)
                            waist_pref = 0 if is_sym_vert else (1 if dname == stacked_want_dir else (2 if is_waist_lat else 3))
                            rank = (
                                1 if allow_merged_target else 0,
                                creates_confetti,
                                splits,
                                0 if exits_outer else 1,
                                waist_pref,
                                int(round(cut_mm / 0.25)),
                                cut_mm,
                            )
                        elif is_apex_arch_glyph:
                            exits_row_outer = (
                                (dx < 0 and not host_ap_mask[ty, :max(0, tx)].any())
                                or (dx > 0 and not host_ap_mask[ty, min(W, tx + 1):].any())
                                or (dy < 0 and ty <= hy0)
                                or (dy > 0 and ty >= hy1)
                            )
                            # Preserve both pointed apex peak & horizontal crossbar on 'A' by bridging laterally at thin upper leg
                            anc_pen = 0 if a_tag == "leg_upper" else 1
                            pref_dir = {"left": 0, "right": 1, "up": 2, "down": 3}[dname]
                            rank = (
                                1 if allow_merged_target else 0,
                                creates_confetti,
                                splits,
                                0 if exits_row_outer else 1,
                                0 if dx != 0 else 1,
                                anc_pen,
                                pref_dir,
                                int(round(cut_mm / 0.25)),
                                cut_mm,
                            )
                        else:
                            # Round/oval counters ('O', '0', 'Q', '6', '9'): prefer thin 12/6 o'clock hairline ('up'/'down')
                            anc_pen = 0 if (dy != 0 and a_tag in ("top", "bot", "center")) else 1
                            pref_dir = (
                                {"up": 0, "down": 1, "left": 2, "right": 3}[dname]
                                if exits_outer
                                else {"left": 0, "right": 1, "up": 2, "down": 3}[dname]
                            )
                            rank = (
                                1 if allow_merged_target else 0,
                                creates_confetti,
                                splits,
                                0 if exits_outer else 1,
                                int(round(cut_mm / 0.25)),
                                0 if dy != 0 else 1,
                                anc_pen,
                                pref_dir,
                                cut_mm,
                            )
                        if best_choice is None or rank < best_choice[0]:
                            span_rec = {
                                "dir": dname,
                                "anchor_mm": (round(float(ax) / ppm_f, 3), round(float(ay) / ppm_f, 3)),
                                "target_mm": (round(float(tx) / ppm_f, 3), round(float(ty) / ppm_f, 3)),
                                "width_mm": round(eff_bridge_mm, 3),
                            }
                            best_choice = (rank, cand_letters, cand_stencil, span_rec)
                        found_in_pass = True
                if found_in_pass and not allow_merged_target:
                    break

        if best_choice is None:
            # Euclidean fallback: connect nearest remaining counter island directly to main_mask
            d_main, (iy_m, ix_m) = distance_transform_edt(~main_mask, return_indices=True)
            rem_mask = stencil_fg & (~main_mask)
            ry, rx = np.where(rem_mask)
            if len(ry) == 0:
                break
            k_best = int(np.argmin(d_main[ry, rx]))
            y1, x1 = int(ry[k_best]), int(rx[k_best])
            y2, x2 = int(iy_m[y1, x1]), int(ix_m[y1, x1])
            b_u8 = np.zeros((H, W), dtype=np.uint8)
            cv2.line(b_u8, (x1, y1), (x2, y2), 1, thickness=bridge_px)
            cur_letters = cur_letters & (~((b_u8 > 0) & plq))
            stencil_fg = plq & (~cur_letters)
            bridges_added += 1
        else:
            _, cur_letters, stencil_fg, span_rec = best_choice
            bridge_records.append(span_rec)
            bridges_added += 1

    # Prune any sub-1.5 mm^2 stray cutout specks inside stencil_fg (never real letters or >= 3.5 mm^2 dots)
    holes_final = binary_fill_holes(stencil_fg) & (~stencil_fg)
    n_hf, cc_hf, st_hf, _ = cv2.connectedComponentsWithStats(holes_final.astype(np.uint8), connectivity=8)
    for lbl in range(1, n_hf):
        if (float(st_hf[lbl, cv2.CC_STAT_AREA]) / p2) < 1.50:
            stencil_fg[cc_hf == lbl] = True
            cur_letters[cc_hf == lbl] = False

    # Reinforce any narrow (<eff_min_web_mm) solid-paper bay mouths (e.g. inside 'S', 'E', 'C', '3', '5', '2') or tight webs
    # in stencil_fg so mat-peel erosion stays strictly 1 CC without encroaching into adjacent letter bowls/counters.
    stencil_fg = reinforce_stencil_sheet_webs(
        stencil_fg,
        plq,
        ppm_f,
        min_neck_mm=eff_min_web_mm,
        min_comp_area_mm2=0.22,
        min_aperture_mm2=3.2,
        bridge_px=bridge_px,
        max_pairs_per_comp=1,
    )
    if not validate_stencil_plaque_mask(
        stencil_fg,
        ppm_f,
        min_web_mm=max(1.06, eff_min_web_mm - 0.03),
        min_aperture_mm2=3.05,
        min_sliver_mm=0.80,
    ):
        cand_multi = reinforce_stencil_sheet_webs(
            stencil_fg,
            plq,
            ppm_f,
            min_neck_mm=eff_min_web_mm,
            min_comp_area_mm2=0.22,
            min_aperture_mm2=3.2,
            bridge_px=bridge_px,
            max_pairs_per_comp=16,
        )
        if validate_stencil_plaque_mask(
            cand_multi,
            ppm_f,
            min_web_mm=max(1.06, eff_min_web_mm - 0.03),
            min_aperture_mm2=3.05,
            min_sliver_mm=0.80,
            allow_raster_dust=True,
        ):
            stencil_fg = cand_multi
    # Resolve any 2x2 diagonal checkerboard saddles in stencil_fg so 16-ppm SDF contours never self-pinch <0.05 mm
    a_sd, b_sd, c_sd, d_sd = stencil_fg[:-1, :-1], stencil_fg[:-1, 1:], stencil_fg[1:, :-1], stencil_fg[1:, 1:]
    ys_s1, xs_s1 = np.where(a_sd & (~b_sd) & (~c_sd) & d_sd)
    ys_s2, xs_s2 = np.where((~a_sd) & b_sd & c_sd & (~d_sd))
    if len(ys_s1) > 0 or len(ys_s2) > 0:
        h_cnt0 = int(cv2.connectedComponents((_fast_fill_holes(stencil_fg) & (~stencil_fg)).astype(np.uint8), connectivity=8)[0] - 1)
        for sy, sx in zip(ys_s1.tolist(), xs_s1.tolist()):
            for cy_s, cx_s in ((sy, sx + 1), (sy + 1, sx)):
                if plq[cy_s, cx_s] and not stencil_fg[cy_s, cx_s]:
                    stencil_fg[cy_s, cx_s] = True
                    if int(cv2.connectedComponents((_fast_fill_holes(stencil_fg) & (~stencil_fg)).astype(np.uint8), connectivity=8)[0] - 1) == h_cnt0:
                        break
                    stencil_fg[cy_s, cx_s] = False
        for sy, sx in zip(ys_s2.tolist(), xs_s2.tolist()):
            for cy_s, cx_s in ((sy, sx), (sy + 1, sx + 1)):
                if plq[cy_s, cx_s] and not stencil_fg[cy_s, cx_s]:
                    stencil_fg[cy_s, cx_s] = True
                    if int(cv2.connectedComponents((_fast_fill_holes(stencil_fg) & (~stencil_fg)).astype(np.uint8), connectivity=8)[0] - 1) == h_cnt0:
                        break
                    stencil_fg[cy_s, cx_s] = False
    cur_letters = plq & (~stencil_fg)

    n_final_cc = int(cv2.connectedComponents(stencil_fg.astype(np.uint8), connectivity=8)[0] - 1)
    assert n_final_cc == 1, f"Stencil foreground sheet must be strictly 1 piece, got {n_final_cc}"
    holes_clean = binary_fill_holes(stencil_fg) & (~stencil_fg)
    expected_apertures = int(cv2.connectedComponents(holes_clean.astype(np.uint8), connectivity=8)[0] - 1)
    if roi_offset is not None:
        ry0, ry1, rx0, rx1 = roi_offset
        plq_full = np.zeros((H_orig, W_orig), dtype=bool)
        fg_full = np.zeros((H_orig, W_orig), dtype=bool)
        let_full = np.zeros((H_orig, W_orig), dtype=bool)
        plq_full[ry0:ry1, rx0:rx1] = plq
        fg_full[ry0:ry1, rx0:rx1] = stencil_fg
        let_full[ry0:ry1, rx0:rx1] = cur_letters
        plq, stencil_fg, cur_letters = plq_full, fg_full, let_full
    return {
        "plaque_bg_mask": plq,
        "stencil_fg_mask": stencil_fg,
        "bridged_letters_mask": cur_letters,
        "expected_text_apertures": expected_apertures,
        "bridges_added": bridges_added,
        "bridge_w_mm": round(eff_bridge_mm, 3),
        "bridge_spans_mm": bridge_records,
    }


def _find_glyph_edt_issues(
    mask_b: np.ndarray,
    ppm: float,
    min_neck_mm: float = 1.0,
    min_max_w_mm: float = 2.05,
    min_area_mm2: float = 26.0,
    min_comp_area_mm2: float = 1.05,
    max_pairs_per_comp: int = 1,
    return_pairs: bool = True,
):
    """Audit glyphs via Gate #10 exact-EDT (20 px/mm) and return (ok, pinch_pairs_native_xy)."""
    m_full = mask_b > 0
    if not m_full.any() or float(ppm) <= 0.0:
        return False, []
    ys, xs = np.where(m_full)
    H_f, W_f = m_full.shape
    y0 = max(0, int(ys.min()) - 2)
    y1 = min(H_f, int(ys.max()) + 3)
    x0 = max(0, int(xs.min()) - 2)
    x1 = min(W_f, int(xs.max()) + 3)
    crop = m_full[y0:y1, x0:x1].astype(np.uint8)
    ch_n, cw_n = crop.shape

    ppm_f = float(ppm)
    if ppm_f < 20.0:
        eff_ppm = 20.0
        scale = eff_ppm / ppm_f
        nh = max(8, int(round(ch_n * scale)))
        nw = max(8, int(round(cw_n * scale)))
        m_hi = (cv2.resize(crop * 255, (nw, nh), interpolation=cv2.INTER_LINEAR) >= 128).astype(np.uint8)
    else:
        eff_ppm = ppm_f
        m_hi = crop
    if cv2.countNonZero(m_hi) == 0:
        return False, []

    sx_to_native = float(cw_n) / float(m_hi.shape[1])
    sy_to_native = float(ch_n) / float(m_hi.shape[0])

    dist = cv2.distanceTransform(np.pad(m_hi, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    max_w_mm = 2.0 * float(dist.max()) / eff_ppm
    area_mm2 = float(cv2.countNonZero(m_hi)) / (eff_ppm * eff_ppm)
    if max_w_mm < float(min_max_w_mm) or area_mm2 < float(min_area_mm2):
        return False, []

    r_open = 0.50 * float(min_neck_mm) * eff_ppm
    r_fine = 0.375 * float(min_neck_mm) * eff_ppm
    min_eroded_lobe_px = max(4, int(round(0.18 * eff_ppm * eff_ppm)))
    min_pinch_seed_px = max(2, int(round(0.015 * eff_ppm * eff_ppm)))
    min_comp_px = max(4, int(round(float(min_comp_area_mm2) * eff_ppm * eff_ppm)))

    er_open = (dist >= (r_open + 0.5)).astype(np.uint8)
    er_pinch = (dist >= r_open).astype(np.uint8)
    er_fine = (dist >= (r_fine + 0.5)).astype(np.uint8)
    if cv2.countNonZero(er_open) > 0:
        d_open = cv2.distanceTransform((er_open == 0).astype(np.uint8), cv2.DIST_L2, 5)
        opened = ((d_open <= r_open) & (m_hi > 0)).astype(np.uint8)
    else:
        return False, []

    n_b, cc_b, st_b, _ = cv2.connectedComponentsWithStats(m_hi, connectivity=8)
    if n_b <= 1:
        return False, []

    all_ok = True
    pinch_pairs = []
    pad_lobe = max(32, int(round(5.0 * eff_ppm)))

    def _all_pairs_native(sub_cc, lobe_ids, ox, oy):
        # Connect each secondary lobe to the largest lobe (sorted shortest bridge first) using tight local ROI EDT
        areas = [int(np.count_nonzero(sub_cc == lid)) for lid in lobe_ids]
        main_id = lobe_ids[int(np.argmax(areas))]
        main_m = sub_cc == main_id
        sh_h, sh_w = sub_cc.shape
        full_edt_cache = None
        out_pairs = []
        for lid in lobe_ids:
            if lid == main_id:
                continue
            ly, lx = np.where(sub_cc == lid)
            if len(ly) == 0:
                continue
            wy0 = max(0, int(ly.min()) - pad_lobe)
            wy1 = min(sh_h, int(ly.max()) + pad_lobe + 1)
            wx0 = max(0, int(lx.min()) - pad_lobe)
            wx1 = min(sh_w, int(lx.max()) + pad_lobe + 1)
            sub_main = main_m[wy0:wy1, wx0:wx1]
            if sub_main.any():
                d_loc, (iy_l, ix_l) = distance_transform_edt(~sub_main, return_indices=True)
                ly_rel = ly - wy0
                lx_rel = lx - wx0
                k = int(np.argmin(d_loc[ly_rel, lx_rel]))
                dv = float(d_loc[ly_rel[k], lx_rel[k]])
                y2_h, x2_h = int(ly[k]), int(lx[k])
                y1_h = int(iy_l[ly_rel[k], lx_rel[k]]) + wy0
                x1_h = int(ix_l[ly_rel[k], lx_rel[k]]) + wx0
            else:
                if full_edt_cache is None:
                    full_edt_cache = distance_transform_edt(~main_m, return_indices=True)
                d_map, (iy_m, ix_m) = full_edt_cache
                k = int(np.argmin(d_map[ly, lx]))
                dv = float(d_map[ly[k], lx[k]])
                y2_h, x2_h = int(ly[k]), int(lx[k])
                y1_h, x1_h = int(iy_m[y2_h, x2_h]), int(ix_m[y2_h, x2_h])
            p1 = (x0 + int(round((ox + x1_h) * sx_to_native)), y0 + int(round((oy + y1_h) * sy_to_native)))
            p2 = (x0 + int(round((ox + x2_h) * sx_to_native)), y0 + int(round((oy + y2_h) * sy_to_native)))
            out_pairs.append((dv, p1, p2))
        out_pairs.sort(key=lambda t: t[0])
        return [(p1, p2) for _, p1, p2 in out_pairs[:max(1, int(max_pairs_per_comp))]]

    for lbl in range(1, n_b):
        if int(st_b[lbl, cv2.CC_STAT_AREA]) < min_comp_px:
            return False, []
        bx = int(st_b[lbl, cv2.CC_STAT_LEFT])
        by = int(st_b[lbl, cv2.CC_STAT_TOP])
        bw = int(st_b[lbl, cv2.CC_STAT_WIDTH])
        bh = int(st_b[lbl, cv2.CC_STAT_HEIGHT])
        comp = cc_b[by:by + bh, bx:bx + bw] == lbl

        sub_open = (comp & (opened[by:by + bh, bx:bx + bw] > 0)).astype(np.uint8)
        n_op, cc_op = cv2.connectedComponents(sub_open, connectivity=8)
        if n_op - 1 == 0:
            return False, []
        if n_op - 1 > 1:
            if not return_pairs:
                return False, []
            all_ok = False
            pinch_pairs.extend(_all_pairs_native(cc_op, list(range(1, n_op)), bx, by))
            continue

        sub_eo = (comp & (er_open[by:by + bh, bx:bx + bw] > 0)).astype(np.uint8)
        sub_ep = (comp & (er_pinch[by:by + bh, bx:bx + bw] > 0)).astype(np.uint8)
        n_ep, cc_ep = cv2.connectedComponents(sub_ep, connectivity=8)
        if n_ep > 2:
            eo_vals = cc_ep[sub_eo > 0]
            if eo_vals.size > 0:
                counts = np.bincount(eo_vals, minlength=n_ep)
                sig_ep = [el for el in range(1, n_ep) if int(counts[el]) >= min_pinch_seed_px]
                if len(sig_ep) > 1:
                    if not return_pairs:
                        return False, []
                    all_ok = False
                    pinch_pairs.extend(_all_pairs_native(cc_ep, sig_ep, bx, by))
                    continue

        sub_ef = (comp & (er_fine[by:by + bh, bx:bx + bw] > 0)).astype(np.uint8)
        n_er, cc_er, st_er, _ = cv2.connectedComponentsWithStats(sub_ef, connectivity=8)
        sig_er = [el for el in range(1, n_er) if int(st_er[el, cv2.CC_STAT_AREA]) >= min_eroded_lobe_px]
        if len(sig_er) > 1:
            if not return_pairs:
                return False, []
            all_ok = False
            pinch_pairs.extend(_all_pairs_native(cc_er, sig_er, bx, by))

    return all_ok, pinch_pairs


def validate_cuttable_glyph_mask(
    mask_b: np.ndarray,
    ppm: float,
    min_neck_mm: float = 1.0,
    min_max_w_mm: float = 2.05,
    min_area_mm2: float = 26.0,
    min_comp_area_mm2: float = 1.05,
) -> bool:
    """Return True iff every glyph in mask_b satisfies Gate #10 exact-EDT peel, width, and area thresholds at ppm."""
    ok, _ = _find_glyph_edt_issues(
        mask_b,
        ppm,
        min_neck_mm=min_neck_mm,
        min_max_w_mm=min_max_w_mm,
        min_area_mm2=min_area_mm2,
        min_comp_area_mm2=min_comp_area_mm2,
        return_pairs=False,
    )
    return bool(ok)


def reinforce_glyph_pinches(
    mask_b: np.ndarray,
    ppm: float,
    min_neck_mm: float = GLYPH_REINFORCE_FLOOR_MM,
    clip_mask: np.ndarray = None,
    max_iters: int = 5,
) -> np.ndarray:
    """Locally reinforce sub-floor internal glyph pinches and slender stems without fusing letters or counter holes."""
    cur = (mask_b > 0).copy()
    if not cur.any() or float(ppm) <= 0.0:
        return cur
    ppm_f = float(ppm)
    eff_neck_mm = max(float(min_neck_mm), GLYPH_REINFORCE_FLOOR_MM)
    n_cc0 = int(cv2.connectedComponents(cur.astype(np.uint8), connectivity=8)[0] - 1)
    n_holes0 = _count_real_interior_holes(cur, ppm_f, min_hole_mm2=1.0)
    thick_cands = sorted(
        {
            max(3, int(math.ceil((eff_neck_mm + 0.30) * ppm_f))),
            max(3, int(math.ceil((eff_neck_mm + 0.15) * ppm_f))),
            max(3, int(round(eff_neck_mm * ppm_f))),
            max(2, int(round(0.75 * eff_neck_mm * ppm_f))),
        },
        reverse=True,
    )
    max_gap_px = 3.2 * ppm_f
    k_stem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for _ in range(max_iters):
        ok, pairs = _find_glyph_edt_issues(cur, ppm_f, min_neck_mm=eff_neck_mm)
        if ok:
            break
        holes_cur = _fast_fill_holes(cur) & (~cur)
        progressed = False
        unbridged_pts: list[tuple[int, int]] = []
        if pairs:
            for p1, p2 in pairs:
                pair_done = False
                if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) <= max_gap_px:
                    for thick_px in thick_cands:
                        line_u8 = np.zeros_like(cur, dtype=np.uint8)
                        cv2.line(line_u8, p1, p2, 1, thickness=thick_px)
                        cand_b = cur | ((line_u8 > 0) & (~holes_cur))
                        if clip_mask is not None:
                            cand_b &= (clip_mask > 0)
                        n_cc1 = int(cv2.connectedComponents(cand_b.astype(np.uint8), connectivity=8)[0] - 1)
                        if n_cc1 != n_cc0:
                            continue
                        if _count_real_interior_holes(cand_b, ppm_f, min_hole_mm2=1.0) != n_holes0:
                            continue
                        if np.any(cand_b != cur):
                            cur = cand_b
                            progressed = True
                            pair_done = True
                            break
                if not pair_done:
                    unbridged_pts.append(p1)
                    unbridged_pts.append(p2)
        if (not progressed) or unbridged_pts:
            # Outward-only 1px thickening on any component still failing eff_neck_mm while freezing interior counter holes
            n_g, cc_g = cv2.connectedComponents(cur.astype(np.uint8), connectivity=8)
            for lbl in range(1, n_g):
                comp = cc_g == lbl
                if validate_cuttable_glyph_mask(
                    comp, ppm_f, min_neck_mm=eff_neck_mm, min_max_w_mm=0.5, min_area_mm2=0.5, min_comp_area_mm2=0.5
                ):
                    continue
                other_g = cur & (~comp)
                d_oth_px = _fast_edt(~other_g) if other_g.any() else None
                k_close_v = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (max(5, int(math.ceil(eff_neck_mm * ppm_f)) | 1),) * 2
                )
                closed_comp = (cv2.morphologyEx(comp.astype(np.uint8), cv2.MORPH_CLOSE, k_close_v) > 0) & (~holes_cur)
                if d_oth_px is not None:
                    closed_comp = comp | (closed_comp & (d_oth_px >= 1.8))
                best_cand_b = None
                for cand_mode in ("close_freeze", "close_and_dil_freeze", "dil_open"):
                    if cand_mode == "close_freeze":
                        dil_raw = closed_comp
                    elif cand_mode == "close_and_dil_freeze":
                        dil_raw = (cv2.dilate(closed_comp.astype(np.uint8), k_stem) > 0) & (~holes_cur)
                    else:
                        dil_raw = cv2.dilate(closed_comp.astype(np.uint8), k_stem) > 0
                    if d_oth_px is not None:
                        dil_c = comp | (dil_raw & (d_oth_px >= 1.8))
                    else:
                        dil_c = dil_raw
                    cand_b = cur | dil_c
                    if clip_mask is not None:
                        cand_b &= (clip_mask > 0)
                    if int(cv2.connectedComponents(cand_b.astype(np.uint8), connectivity=8)[0] - 1) != n_cc0:
                        continue
                    if _count_real_interior_holes(cand_b, ppm_f, min_hole_mm2=1.0) != n_holes0:
                        continue
                    if np.any(cand_b != cur):
                        if best_cand_b is None:
                            best_cand_b = cand_b
                        if validate_cuttable_glyph_mask(
                            dil_c & (clip_mask > 0) if clip_mask is not None else dil_c,
                            ppm_f,
                            min_neck_mm=eff_neck_mm,
                            min_max_w_mm=0.5,
                            min_area_mm2=0.5,
                            min_comp_area_mm2=0.5,
                        ):
                            best_cand_b = cand_b
                            break
                        best_cand_b = cand_b
                if best_cand_b is not None:
                    cur = best_cand_b
                    progressed = True
        if not progressed:
            break
    return cur


def _split_double_quote_ticks(arr_q: np.ndarray, ppm_f: float, min_stroke_mm: float = 0.85) -> list[np.ndarray]:
    """Split a straight double-quote glyph into two individually thickened ticks so layout tracking enforces peel-safe web width."""
    lh = arr_q.shape[0]
    pad_x = max(4, int(math.ceil(1.6 * float(ppm_f))))
    n_q, cc_q, st_q, cen_q = cv2.connectedComponentsWithStats(arr_q.astype(np.uint8), connectivity=8)
    lbls = [lb for lb in range(1, n_q) if int(st_q[lb, cv2.CC_STAT_AREA]) >= 2]
    raw_ticks: list[np.ndarray] = []
    if len(lbls) >= 2:
        top2 = sorted(lbls, key=lambda lb: int(st_q[lb, cv2.CC_STAT_AREA]), reverse=True)[:2]
        top2.sort(key=lambda lb: float(cen_q[lb, 0]))
        for lb in top2:
            x0 = int(st_q[lb, cv2.CC_STAT_LEFT])
            w_c = int(st_q[lb, cv2.CC_STAT_WIDTH])
            raw_ticks.append((cc_q[:, x0 : x0 + w_c] == lb))
    else:
        _, xs_all = np.where(arr_q)
        if len(xs_all) == 0:
            return []
        x0_a, x1_a = int(xs_all.min()), int(xs_all.max())
        mid_x = (x0_a + x1_a) // 2
        raw_ticks.append(arr_q[:, x0_a : max(x0_a + 1, mid_x)])
        raw_ticks.append(arr_q[:, min(x1_a, mid_x + 1) : x1_a + 1])

    out_ticks: list[np.ndarray] = []
    for rt in raw_ticks:
        if not rt.any():
            continue
        padded = np.zeros((lh, rt.shape[1] + 2 * pad_x), dtype=bool)
        padded[:, pad_x : pad_x + rt.shape[1]] = rt
        thick = _thicken_hairline_glyph_strokes(padded, ppm_f, min_stroke_mm=min_stroke_mm)
        _, xs_t = np.where(thick)
        if len(xs_t) > 0:
            out_ticks.append(thick[:, int(xs_t.min()) : int(xs_t.max()) + 1])
    return out_ticks


def _render_clean_text_mask(lines, target_w_mm=140.0, ppm=5.0,
                            halo_step_mm=2.4, n_halos=2, styles=None,
                            *, track_mm=1.35, stencil_mode=True,
                            paper_finish="matte", prompt="", mode="", frame_shape=""):
    """Render pristine tracked cut-out letters guaranteed to fit strictly inside target_w_mm with stencil-safe webs."""
    for raw_ln in lines:
        cleaned = (raw_ln or "").strip()
        if not cleaned or not CUTTABLE_TEXT_RE.fullmatch(cleaned):
            raise ValueError(
                "Custom text must use cuttable ASCII letters, numbers, and basic punctuation "
                "(emoji and non-Latin glyphs cannot be cut cleanly on cardstock)."
            )
    if styles is None:
        styles = ["auto"] * len(lines)
    lines, styles = _wrap_long_lines(lines, styles, max_chars=18)
    ppm_f = float(ppm)
    is_glitter = str(paper_finish or "").strip().lower() == "glitter"
    eff_floor = float(GLITTER_MIN_PEEL_NECK_MM) if is_glitter else 1.09
    margin_mm = n_halos * halo_step_mm + (2.0 if stencil_mode else 5.0)
    in_w_px = max(32, int(round((target_w_mm - 2.0 * margin_mm) * ppm_f)))
    pad_px = max(18, int(round((margin_mm + 2.0) * ppm_f)))
    W = in_w_px + 2 * pad_px
    max_line_w = max(24, W - 2 * max(4, pad_px // 2))

    tmp = Image.new("L", (max(2400, W * 2), 600), 0)
    dt = ImageDraw.Draw(tmp)
    dot_diam_mm = 2.15 if stencil_mode else 1.85
    dot_gap_mm = max(eff_floor + 0.03, 1.38 if is_glitter else 1.12) if stencil_mode else 0.70
    min_web_req_mm = max(eff_floor, 1.35 if is_glitter else 1.09) if stencil_mode else 0.0
    eff_track_px = max(2, int(math.ceil(max(float(track_mm), min_web_req_mm + 0.05) * ppm_f))) if stencil_mode else 0
    space_px = max(6, int(round(2.8 * ppm_f)))

    def _all_glyphs_cuttable(mask_b: np.ndarray) -> bool:
        if stencil_mode:
            if _min_inter_cc_gap_mm(mask_b, ppm_f) < min_web_req_mm - 0.02:
                return False
            return validate_cuttable_glyph_mask(
                mask_b,
                ppm_f,
                min_neck_mm=0.80,
                min_max_w_mm=1.35,
                min_area_mm2=20.0,
                min_comp_area_mm2=1.05,
            )
        return validate_cuttable_glyph_mask(
            mask_b,
            ppm_f,
            min_neck_mm=max(1.02, eff_floor - 0.04),
            min_max_w_mm=2.05,
            min_area_mm2=26.0,
            min_comp_area_mm2=1.05,
        )

    def _render_single_line_tracked(txt: str, st: str, f_sz: int) -> np.ndarray:
        fam = normalize_font_style_name(st, prompt=prompt, custom_text=txt, mode=mode, frame_shape=frame_shape)
        font = _load_font_safe(fam, f_sz, prompt=prompt, custom_text=txt, mode=mode, frame_shape=frame_shape)
        is_all_caps = txt == txt.upper()
        if (not stencil_mode) and fam == "script_bold" and (not is_all_caps) and ('"' not in txt):
            body = txt.rstrip("!?")
            tail = txt[len(body):]
            lbb_s = dt.textbbox((0, 0), txt, font=font)
            lh_s = max(12, lbb_s[3] - lbb_s[1] + 16)
            y_off_s = 8 - lbb_s[1]
            script_min_stroke = 1.42 if is_glitter else 1.18
            seg_tokens = [tok for tok in re.split(r"([ '])", body) if tok != ""]
            s_parts = []
            for stok in seg_tokens:
                if stok == " ":
                    s_parts.append(None)
                    continue
                sb = dt.textbbox((0, 0), stok, font=font)
                sw = max(4, sb[2] - sb[0] + 12)
                ims = Image.new("L", (sw, lh_s), 0)
                ImageDraw.Draw(ims).text((6 - sb[0], y_off_s), stok, fill=255, font=font)
                arr_tok = np.array(ims) > 127
                arr_tok = _thicken_hairline_glyph_strokes(arr_tok, ppm_f, min_stroke_mm=script_min_stroke)
                if stok == "'" and arr_tok.any():
                    k_ap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    arr_tok = cv2.dilate(arr_tok.astype(np.uint8), k_ap) > 0
                elif arr_tok.any():
                    h_tok0 = _count_real_interior_holes(arr_tok, ppm_f, min_hole_mm2=0.85)
                    reinf_tok = reinforce_glyph_pinches(arr_tok, ppm_f, min_neck_mm=script_min_stroke)
                    if _count_real_interior_holes(reinf_tok, ppm_f, min_hole_mm2=0.85) >= h_tok0:
                        arr_tok = reinf_tok
                _, xs_tok = np.where(arr_tok)
                if len(xs_tok) > 0:
                    s_parts.append(arr_tok[:, int(xs_tok.min()):int(xs_tok.max()) + 1])
            for tch in tail:
                cb = dt.textbbox((0, 0), tch, font=font)
                cw = max(2, cb[2] - cb[0] + 8)
                imt = Image.new("L", (cw, lh_s), 0)
                ImageDraw.Draw(imt).text((4 - cb[0], y_off_s), tch, fill=255, font=font)
                arr_t = _ensure_punctuation_dot_separation(np.array(imt) > 127, tch, ppm_f)
                arr_t = _thicken_hairline_glyph_strokes(arr_t, ppm_f, min_stroke_mm=script_min_stroke)
                _, xs_t = np.where(arr_t)
                if len(xs_t) > 0:
                    s_parts.append(arr_t[:, int(xs_t.min()):int(xs_t.max()) + 1])
            if not any(p is not None for p in s_parts):
                return np.zeros((lh_s, 16), dtype=bool)
            rc_h_s = max([lh_s] + [p.shape[0] for p in s_parts if p is not None])
            tw_s = sum((space_px if p is None else p.shape[1]) for p in s_parts) + eff_track_px * max(0, len(s_parts) - 1)
            arr_s = np.zeros((rc_h_s, tw_s + 16), dtype=bool)
            x_s = 8
            for p in s_parts:
                if p is None:
                    x_s += space_px + eff_track_px
                else:
                    arr_s[:p.shape[0], x_s:x_s + p.shape[1]] |= p
                    x_s += p.shape[1] + eff_track_px
            ys_s, xs_s = np.where(arr_s)
            if len(ys_s) == 0:
                return arr_s
            return arr_s[int(ys_s.min()):int(ys_s.max()) + 1, int(xs_s.min()):int(xs_s.max()) + 1]
        lbb = dt.textbbox((0, 0), txt, font=font)
        lh = max(12, lbb[3] - lbb[1] + 16)
        y_off = 8 - lbb[1]
        cimgs = []
        tick_stroke_mm = (1.38 if is_glitter else 1.14) if not stencil_mode else (0.85 if is_glitter else 0.75)
        for ch in txt:
            if ch == " ":
                cimgs.append(None)
                continue
            cb = dt.textbbox((0, 0), ch, font=font)
            cw = max(2, cb[2] - cb[0] + 8)
            im = Image.new("L", (cw, lh), 0)
            ImageDraw.Draw(im).text((4 - cb[0], y_off), ch, fill=255, font=font)
            arr_c = np.array(im) > 127
            if ch == '"':
                cimgs.extend(_split_double_quote_ticks(arr_c, ppm_f, min_stroke_mm=tick_stroke_mm))
                continue
            if ch in ("!", "?"):
                arr_c = _ensure_punctuation_dot_separation(
                    arr_c, ch, ppm_f, min_gap_mm=((1.46 if is_glitter else 1.15) if stencil_mode else 0.72)
                )
            elif ch not in ("i", "j", ":", ";", ".", ","):
                arr_c = _thicken_hairline_glyph_strokes(arr_c, ppm_f)
            _, xs_c = np.where(arr_c)
            if len(xs_c) > 0:
                cimgs.append(arr_c[:, int(xs_c.min()):int(xs_c.max()) + 1])
        if not any(c is not None for c in cimgs):
            return np.zeros((lh, 16), dtype=bool)
        rc_h = max([lh] + [c.shape[0] for c in cimgs if c is not None])
        tw_row = (
            sum((space_px if c is None else c.shape[1]) for c in cimgs)
            + eff_track_px * max(0, len(cimgs) - 1)
        )
        rc = np.zeros((rc_h, tw_row + 16), dtype=bool)
        x = 8
        for c in cimgs:
            if c is None:
                x += space_px + eff_track_px
            else:
                rc[:c.shape[0], x:x + c.shape[1]] |= c
                x += c.shape[1] + eff_track_px
        ys_r, xs_r = np.where(rc)
        if len(ys_r) == 0:
            return rc
        return rc[int(ys_r.min()):int(ys_r.max()) + 1, int(xs_r.min()):int(xs_r.max()) + 1]

    def _try_render_and_harden(cur_lines, cur_styles, *, uniform_font: bool = False):
        line_imgs = []
        raw_sizes = []
        max_f_sz = max(48, int(round(16.0 * ppm_f))) if stencil_mode else 120
        for txt, st in zip(cur_lines, cur_styles):
            fam = normalize_font_style_name(st, prompt=prompt, custom_text=txt, mode=mode, frame_shape=frame_shape)
            f_ref = _load_font_safe(fam, 120, prompt=prompt, custom_text=txt, mode=mode, frame_shape=frame_shape)
            if (fam == "script_bold" and not stencil_mode) or not stencil_mode:
                bb = dt.textbbox((0, 0), txt, font=f_ref)
                tw = max(1, bb[2] - bb[0])
                scale = min(1.0, (in_w_px * 0.92) / float(tw))
            else:
                n_sp = txt.count(" ")
                fixed_px = eff_track_px * max(0, len(txt) + txt.count('"') - 1) + space_px * n_sp
                ink_budget = max(20.0, in_w_px * 0.94 - float(fixed_px))
                ink_120 = 0
                for ch in txt:
                    if ch == " ":
                        continue
                    cb = dt.textbbox((0, 0), ch, font=f_ref)
                    ink_120 += max(1, cb[2] - cb[0])
                scale = min(1.0, ink_budget / float(max(1, ink_120)))
            if len(cur_lines) > 1 and fam == "script_bold":
                scale *= 0.85
            raw_sizes.append(min(max_f_sz, max(10, int(round(120 * scale)))))
        if uniform_font and len(raw_sizes) > 1:
            uni_sz = min(raw_sizes)
            raw_sizes = [uni_sz] * len(raw_sizes)
        for txt, st, f_sz in zip(cur_lines, cur_styles, raw_sizes):
            arr = _render_single_line_tracked(txt, st, f_sz)
            while arr.shape[1] > max_line_w and f_sz > 8:
                f_sz = max(8, int(f_sz * 0.88))
                arr = _render_single_line_tracked(txt, st, f_sz)
            if arr.shape[1] > max_line_w:
                nh = max(8, int(round(arr.shape[0] * (max_line_w / float(arr.shape[1])))))
                arr = cv2.resize(arr.astype(np.uint8) * 255, (max_line_w, nh), interpolation=cv2.INTER_AREA) > 127
            line_imgs.append(arr)

        gap_px = max(6, int(round((2.6 if stencil_mode else 2.2) * ppm_f)))
        tot_h = sum(im.shape[0] for im in line_imgs) + gap_px * max(0, len(line_imgs) - 1)
        H = tot_h + 2 * pad_px
        raw_canvas = np.zeros((H, W), dtype=bool)

        y_cur = pad_px
        for lim in line_imgs:
            lh, lw = lim.shape
            x_off = max(0, (W - lw) // 2)
            w_fit = min(lw, W - x_off)
            raw_canvas[y_cur:y_cur + lh, x_off:x_off + w_fit] |= lim[:, :w_fit]
            y_cur += lh + gap_px

        raw_canvas = _fill_subkerf_aa_holes(raw_canvas, ppm_f, max_speck_mm2=0.25)
        is_cursive_script_app = (
            (not stencil_mode)
            and any(
                normalize_font_style_name(st, prompt=prompt, custom_text=txt, mode=mode, frame_shape=frame_shape) == "script_bold"
                and txt != txt.upper()
                and ('"' not in txt)
                for txt, st in zip(cur_lines, cur_styles)
            )
        )
        min_hole_keep = 0.45 if is_cursive_script_app else 1.0
        n_raw = int(cv2.connectedComponents(raw_canvas.astype(np.uint8), connectivity=8)[0] - 1)
        h_raw = _count_real_interior_holes(raw_canvas, ppm_f, min_hole_mm2=min_hole_keep)

        def _polish_dots_and_gaps(m_in: np.ndarray) -> np.ndarray:
            m_out = _upsize_punctuation_dots(
                m_in,
                ppm_f,
                target_diam_mm=dot_diam_mm,
                min_gap_mm=dot_gap_mm,
                min_non_dot_area_mm2=(3.55 if stencil_mode else (2.25 if is_glitter else 0.0)),
            )
            if stencil_mode:
                m_out = _enforce_min_aperture_gaps(m_out, ppm_f, min_gap_mm=dot_gap_mm)
            return m_out

        canvas = _polish_dots_and_gaps(raw_canvas)

        if _all_glyphs_cuttable(canvas):
            return canvas

        reinf_floor = (0.85 if stencil_mode else GLYPH_REINFORCE_FLOOR_MM)
        reinf = _polish_dots_and_gaps(reinforce_glyph_pinches(canvas, ppm_f, min_neck_mm=reinf_floor))
        if (
            int(cv2.connectedComponents(reinf.astype(np.uint8), connectivity=8)[0] - 1) == n_raw
            and _count_real_interior_holes(reinf, ppm_f, min_hole_mm2=min_hole_keep) == h_raw
            and _all_glyphs_cuttable(reinf)
        ):
            return reinf

        # Allow subtle 1px boldening only if it NEVER merges CCs, seals real counter holes, or breaks stencil webs
        if is_cursive_script_app:
            return None
        k_b3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bold_raw = cv2.dilate(raw_canvas.astype(np.uint8), k_b3) > 0
        n_after = int(cv2.connectedComponents(bold_raw.astype(np.uint8), connectivity=8)[0] - 1)
        h_after = _count_real_interior_holes(bold_raw, ppm_f, min_hole_mm2=min_hole_keep)
        bold_cand = None
        if n_after == n_raw and h_after == h_raw:
            bold_cand = bold_raw
        else:
            # Per-component safe 1px bolding when global dilation would pinch a dot or counter hole
            cur_pb = raw_canvas.copy()
            n_g, cc_g = cv2.connectedComponents(cur_pb.astype(np.uint8), connectivity=8)
            safe_g = (dot_gap_mm + 0.40 / ppm_f) if stencil_mode else (0.50 / ppm_f)
            for lbl in range(1, n_g):
                comp = cc_g == lbl
                other = cur_pb & (~comp)
                dil_c = cv2.dilate(comp.astype(np.uint8), k_b3) > 0
                if other.any() and float((distance_transform_edt(~other) / ppm_f)[dil_c].min()) < safe_g:
                    continue
                cand_b = other | dil_c
                if (
                    int(cv2.connectedComponents(cand_b.astype(np.uint8), connectivity=8)[0] - 1) == n_raw
                    and _count_real_interior_holes(cand_b, ppm_f, min_hole_mm2=1.0) == h_raw
                ):
                    cur_pb = cand_b
            if np.any(cur_pb != raw_canvas):
                bold_cand = cur_pb
        if bold_cand is not None:
            bold = _polish_dots_and_gaps(bold_cand)
            if _all_glyphs_cuttable(bold):
                bold_reinf = _polish_dots_and_gaps(
                    reinforce_glyph_pinches(bold, ppm_f, min_neck_mm=GLYPH_REINFORCE_FLOOR_MM)
                )
                if (
                    int(cv2.connectedComponents(bold_reinf.astype(np.uint8), connectivity=8)[0] - 1) == n_raw
                    and _count_real_interior_holes(bold_reinf, ppm_f, min_hole_mm2=1.0) == h_raw
                    and _all_glyphs_cuttable(bold_reinf)
                ):
                    return bold_reinf
                return bold
            bold_reinf = _polish_dots_and_gaps(
                reinforce_glyph_pinches(bold, ppm_f, min_neck_mm=GLYPH_REINFORCE_FLOOR_MM)
            )
            if (
                int(cv2.connectedComponents(bold_reinf.astype(np.uint8), connectivity=8)[0] - 1) == n_raw
                and _count_real_interior_holes(bold_reinf, ppm_f, min_hole_mm2=1.0) == h_raw
                and _all_glyphs_cuttable(bold_reinf)
            ):
                return bold_reinf
        return None

    canvas = _try_render_and_harden(lines, styles, uniform_font=False)
    if canvas is None and len(lines) == 1 and len(lines[0].split()) >= 2:
        # Balanced 2-line fallback when a multi-word single line (e.g. "MERRY CHRISTMAS!" at 100mm) is too fine on 1 line
        wrapped_l, wrapped_s = _wrap_long_lines(lines, styles, max_chars=0)
        if len(wrapped_l) > 1:
            canvas = _try_render_and_harden(wrapped_l, wrapped_s, uniform_font=True)
            if canvas is None:
                canvas = _try_render_and_harden(wrapped_l, wrapped_s, uniform_font=False)
    if canvas is None:
        raise ValueError(
            "Custom banner text is too long or fine to cut cleanly at this craft size "
            "(strokes fall below 1.0 mm Joy Xtra peel / 2.0 mm minimum cardstock width thresholds). "
            "Shorten the text or choose a larger size preset."
        )
    return canvas


def extract_placement_guide_polylines(letter_mask, ppm, host_layer_idx,
                                      inset_mm=0.45, pen_color=PLACEMENT_GUIDE_HEX):
    """Extract inset closed-loop Mode-B Joy Pen placement guide polylines hidden beneath glued letters."""
    er_px = max(1, int(round(inset_mm * ppm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_px + 1, 2 * er_px + 1))
    eroded = cv2.erode(letter_mask.astype(np.uint8) * 255, k)
    cnts, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    eps = max(0.8, 0.35 * ppm)
    polylines = []
    for c in cnts:
        if cv2.contourArea(c) < 4.0:
            continue
        ap = cv2.approxPolyDP(c, eps, True)
        pts = [(float(p[0][0]), float(p[0][1])) for p in ap]
        if len(pts) >= 3:
            pts.append(pts[0])
            polylines.append(pts)
    if not polylines:
        return []
    return [{"host_layer_idx": int(host_layer_idx), "color": pen_color.upper(), "polylines_px": polylines}]
