"""LayerPeeler-inspired semantic object-peeling and depth-coherent Z-map assignment for cardstock stacks.

Extracts pixel-accurate focal hero silhouettes and discrete front-to-back object depth layers from
adapted_rgb + AdaptationPlan via Gemini 4 spatial grounding and GrabCut/contour-edge refinement,
preventing multi-tone hero shredding and back-sky vs. foreground color-depth aliasing.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import httpx
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from .cardstock_r13_core import rgb_to_true_lab
from .object_native_amodal import (
    _compute_descendants_and_siblings,
    _normalize_assemblies,
    build_true_aperture_mask,
    classify_occlusion_and_apertures,
    complete_amodal_part_mask,
    infer_object_assemblies,
    is_object_native_mode_enabled,
)
from .semantic_adaptation_director import (
    CANDIDATE_TEXT_VISION_MODELS,
    _extract_json_object,
    _hex_to_lab,
    _normalize_hex,
    _to_uint8_rgb,
    _validate_api_key,
)

_PEELER_MODEL_CACHE: Dict[str, str] = {}
_K3 = np.ones((3, 3), dtype=np.uint8)
_K5 = np.ones((5, 5), dtype=np.uint8)
_NON_SKY_BASE_ROLE_TOKENS: Tuple[str, ...] = (
    "pedestal", "base", "ground", "water", "ocean", "pond", "wave", "river",
    "floor", "mountain", "peak", "hill", "cliff", "forest", "tree", "building",
    "arch", "frame", "border", "sunburst", "tail", "feather", "backing",
    "ripple", "swirl", "foliage", "leaf", "petal", "flower", "botanical",
    "window", "lantern", "gold", "accent",
)
_SKY_ROLE_TOKENS: frozenset[str] = frozenset({
    "sky", "cloud", "clouds", "twilight", "atmosphere", "mist", "fog", "aurora",
})
_CELESTIAL_HERO_TOKENS: frozenset[str] = frozenset({
    "moon", "moonlight", "sun", "sunburst", "sunbeam", "aurora", "sky",
    "horizon", "backlight", "backlit", "halo", "starfield",
})
_LUMINOUS_HERO_TOKENS: frozenset[str] = _CELESTIAL_HERO_TOKENS | frozenset({
    "glow", "glowing", "backdrop", "backing",
})
_BACKGROUND_ROLE_TOKENS: Tuple[str, ...] = (
    "sky", "cloud", "water", "ocean", "sea", "pond", "lake", "ripple",
    "swirl", "horizon", "distant", "backdrop", "backing",
)
_GENERIC_SUBJECT_TOKENS: frozenset[str] = frozenset({
    "layer", "plane", "hero", "focal", "accent", "accents", "detail", "details",
    "foreground", "midground", "background", "base", "backing", "color", "swatch",
    "sheet", "shadow", "shadows", "highlight", "highlights", "body", "bodies",
    "shell", "marking", "markings", "pattern", "patterned", "silhouette", "cutout",
    "lower", "upper", "left", "right", "center", "centered", "front", "back",
    "bold", "classic", "vintage", "regal", "blooming", "curving", "floating",
    "two", "tone", "and", "the", "of", "with", "in", "on",
})
_LACY_SPOKED_HERO_RE = re.compile(
    r"(?:^|[_\W])("
    r"snowflake|snowflakes|starburst|starbursts|filigree|wreath|wreaths|"
    r"lace|lacy|web|webs|mandala|mandalas|rigging|lantern|lanterns|"
    r"lattice|trellis|chandelier|antler|antlers|spoked|tracery|rose_window|"
    r"stag|stags|deer|elk|reindeer|moose|buck|caribou|gazelle|ibex"
    r")(?:$|[_\W])",
    re.IGNORECASE,
)


def _mask_raw_solidity(mask_bool: Optional[np.ndarray]) -> float:
    """Compute area / convex_hull_area solidity of a binary mask (returns 1.0 when empty)."""
    if mask_bool is None or not isinstance(mask_bool, np.ndarray) or mask_bool.ndim != 2:
        return 1.0
    area = float(np.count_nonzero(mask_bool))
    if area < 24.0:
        return 1.0
    contours, _ = cv2.findContours((mask_bool > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 1.0
    pts = np.vstack(contours)
    if len(pts) < 3:
        return 1.0
    hull_area = float(cv2.contourArea(cv2.convexHull(pts)))
    if hull_area <= 1e-6:
        return 1.0
    return float(min(1.0, area / hull_area))


def _is_lacy_or_spoked_hero(
    name: Any = "",
    role: Any = "",
    mask_bool: Optional[np.ndarray] = None,
) -> bool:
    """Return True for spoked/lacy/hollow heroes (snowflakes, starbursts, wreaths, filigree, rigging) or solidity <= 0.65."""
    txt = f"{name or ''} {role or ''}"
    if _LACY_SPOKED_HERO_RE.search(txt):
        return True
    if mask_bool is not None and int(np.count_nonzero(mask_bool)) >= 36:
        if _mask_raw_solidity(mask_bool) <= 0.65:
            return True
    return False


def _role_tokens(role: Any) -> set[str]:
    """Split a snake/space-separated z_plane role into lowercase alphanumeric tokens."""
    txt = str(role or "").lower()
    out: set[str] = set()
    cur: List[str] = []
    for ch in txt:
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.add("".join(cur))
            cur = []
    if cur:
        out.add("".join(cur))
    return out


def _is_centered_hero_plane(zp: Dict[str, Any]) -> bool:
    """Return True when z_plane declares anchor_mode == 'centered_foam_hero'."""
    return str(zp.get("anchor_mode", "")).strip().lower() == "centered_foam_hero"


def _estimate_px_per_mm(h: int, w: int, plan: Optional[Dict[str, Any]] = None) -> float:
    """Estimate effective pixels-per-mm from plan dimensions when present, else standard Joy Xtra aspect scale."""
    if isinstance(plan, dict):
        w_mm = plan.get("w_mm")
        h_mm = plan.get("h_mm")
        if isinstance(w_mm, (int, float)) and isinstance(h_mm, (int, float)) and w_mm > 10.0 and h_mm > 10.0:
            return max(1.0, 0.5 * (float(w) / float(w_mm) + float(h) / float(h_mm)))
    long_px = float(max(h, w, 1))
    short_px = float(max(min(h, w), 1))
    aspect = long_px / short_px
    # Standard 5x7 in (177.8 mm) for rectangular prints vs 6x6 in (152.4 mm) for square shadowboxes.
    ref_long_mm = 152.4 if aspect <= 1.15 else 177.8
    return max(1.0, long_px / ref_long_mm)


def _inscribed_width_mm(comp_mask: np.ndarray, eff_ppm: float, bbox: Optional[Tuple[int, int, int, int]] = None) -> float:
    """Compute exact maximum inscribed diameter (mm) of a connected component using tight-bbox padded EDT."""
    if bbox is not None:
        bx, by, bw, bh = bbox
        if bw <= 0 or bh <= 0:
            return 0.0
        sub = np.zeros((bh + 2, bw + 2), dtype=bool)
        sub[1:-1, 1:-1] = comp_mask[by:by + bh, bx:bx + bw]
    else:
        ys, xs = np.where(comp_mask)
        if ys.size == 0:
            return 0.0
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub = np.zeros((y1 - y0 + 2, x1 - x0 + 2), dtype=bool)
        sub[1:-1, 1:-1] = comp_mask[y0:y1, x0:x1]
    return float(distance_transform_edt(sub).max() * 2.0 / max(float(eff_ppm), 1e-6))


def _identify_exterior_sky_planes(
    z_planes: Sequence[Dict[str, Any]],
    parsed_regions: Sequence[Dict[str, Any]],
    raw_z_map: np.ndarray,
    *,
    is_framed: bool,
) -> set[int]:
    """Identify exterior ambient sky/cloud z-planes while excluding backed_window and non-sky contrast backings."""
    n_planes = len(z_planes)
    if (not is_framed) or n_planes < 2:
        return set()

    reg_sky_ids: set[int] = set()
    for reg in parsed_regions:
        if str(reg.get("region_kind", "")).strip().lower() in ("sky", "clouds"):
            rz = int(reg.get("target_z_idx", -1))
            if 0 < rz < n_planes:
                reg_sky_ids.add(rz)

    sky_ids: set[int] = set()
    for i, zp in enumerate(z_planes):
        zi = int(zp.get("z_idx", i))
        if zi <= 0 or zi >= n_planes:
            continue
        am = str(zp.get("anchor_mode", "")).strip().lower()
        if am == "backed_window" or bool(zp.get("allow_multipiece", False)) or _is_centered_hero_plane(zp):
            continue
        toks = _role_tokens(zp.get("role", ""))
        if any(nt in toks for nt in _NON_SKY_BASE_ROLE_TOKENS):
            continue
        if (toks & _SKY_ROLE_TOKENS) or (zi in reg_sky_ids):
            sky_ids.add(zi)

    if not sky_ids and n_planes >= 3:
        zp1 = z_planes[1]
        am1 = str(zp1.get("anchor_mode", "")).strip().lower()
        toks1 = _role_tokens(zp1.get("role", ""))
        if (
            am1 != "backed_window"
            and not bool(zp1.get("allow_multipiece", False))
            and not _is_centered_hero_plane(zp1)
            and not any(nt in toks1 for nt in _NON_SKY_BASE_ROLE_TOKENS)
            and float((raw_z_map[0, :] == 1).mean()) >= 0.25
        ):
            sky_ids.add(1)
    return sky_ids


def _is_celestial_or_sky_backdrop_hero(
    hr: Dict[str, Any],
    raw_tz: int,
    pmask: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    sky_z_set: set[int],
    glow_z0_mask: np.ndarray,
    *,
    is_framed: bool,
) -> bool:
    """Return True when a hero entry is a z=0 sky disc, celestial aperture, or sky/backdrop plane that must not overwrite z>=1."""
    if raw_tz <= 0:
        return True
    if not is_framed or not z_planes:
        return False
    tz = max(0, min(len(z_planes) - 1, int(raw_tz)))
    hr_toks = _role_tokens(hr.get("name", ""))
    zp = z_planes[tz]
    zp_am = str(zp.get("anchor_mode", "")).strip().lower()
    zp_toks = _role_tokens(zp.get("role", ""))

    if tz <= 1:
        if (
            bool(hr_toks & _LUMINOUS_HERO_TOKENS)
            or zp_am in ("backed_window", "base_full")
            or tz in sky_z_set
            or bool(zp_toks & _LUMINOUS_HERO_TOKENS)
        ):
            return True
    if zp_am == "backed_window" or tz in sky_z_set:
        if bool(hr_toks & _LUMINOUS_HERO_TOKENS):
            return True
    if bool(hr_toks & _CELESTIAL_HERO_TOKENS) and pmask.any():
        glow_share = float((glow_z0_mask & pmask).sum()) / float(max(int(pmask.sum()), 1))
        if glow_share >= 0.35:
            return True
    norm_hr_name = re.sub(r"[_\-]+", " ", str(hr.get("name") or ""))
    if (
        pmask.any()
        and re.search(
            r"\b(archway|stone\s+arch|arch\s+surround|arch\s+frame|portal|facade|colonnade|colonade|outer\s+wall|stone\s+frame|masonry\s+arch)\b",
            norm_hr_name,
            re.IGNORECASE,
        )
        and not re.search(
            r"\b(rose\s+window|lantern|stained\s+glass|cabin|cottage|stag|deer|bauble|ornament|wreath)\b",
            norm_hr_name,
            re.IGNORECASE,
        )
    ):
        ys_p, xs_p = np.where(pmask > 0)
        if ys_p.size > 0:
            p_span = float((int(ys_p.max()) - int(ys_p.min()) + 1) * (int(xs_p.max()) - int(xs_p.min()) + 1)) / float(max(1, pmask.size))
            if p_span >= 0.50:
                return True
    return False


def _merge_mullion_split_glow_windows(
    cand_glow: np.ndarray,
    inner_core: np.ndarray,
    eff_ppm: float,
    *,
    min_w_mm: float = 1.9,
    min_area_mm2: float = 5.5,
    close_safe_core: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Unite sub-cuttable mullion-divided glowing z=0 panes inside a hero into crisp cuttable architectural windows."""
    if not cand_glow.any():
        return np.zeros_like(cand_glow, dtype=bool)
    p2 = max(float(eff_ppm) * float(eff_ppm), 1e-6)
    # Tight 1.2 mm bridge works even near lantern/hero rims; wide 1.9 mm bridge stays strictly inside close_safe_core.
    r_tight = max(1, min(6, int(round(0.60 * float(eff_ppm)))))
    r_mull = max(r_tight, min(12, int(round(0.95 * float(eff_ppm)))))
    k_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_tight + 1, 2 * r_tight + 1))
    k_mull = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_mull + 1, 2 * r_mull + 1))
    r_mull_chk = max(1, int(round(0.28 * float(eff_ppm))))
    k_mull_chk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_mull_chk + 1, 2 * r_mull_chk + 1))

    u8_cand = cand_glow.astype(np.uint8)
    if close_safe_core is not None and close_safe_core.shape == cand_glow.shape:
        safe_core = close_safe_core & inner_core
        closed_tight = (cv2.morphologyEx(u8_cand, cv2.MORPH_CLOSE, k_tight) > 0) & inner_core
        closed_wide = (cv2.morphologyEx(u8_cand, cv2.MORPH_CLOSE, k_mull) > 0) & safe_core
        closed = (cand_glow & inner_core) | closed_tight | closed_wide
    else:
        safe_core = inner_core
        closed = (cv2.morphologyEx(u8_cand, cv2.MORPH_CLOSE, k_mull) > 0) & inner_core
    n_orig, orig_lbl, orig_st, _ = cv2.connectedComponentsWithStats(u8_cand, connectivity=8)
    n_cl, cl_lbl, cl_st, _ = cv2.connectedComponentsWithStats(closed.astype(np.uint8), connectivity=8)

    r_trim = max(1, min(3, int(round(0.40 * float(eff_ppm)))))
    k_trim = np.ones((2 * r_trim + 1, 2 * r_trim + 1), dtype=np.uint8)
    r_sep = max(2, int(round(1.5 * float(eff_ppm))))
    k_sep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sep + 1, 2 * r_sep + 1))

    out = np.zeros_like(cand_glow, dtype=bool)
    for cid in range(1, n_cl):
        c_area_px = int(cl_st[cid, cv2.CC_STAT_AREA])
        c_area_mm2 = float(c_area_px) / p2
        if c_area_mm2 < min(3.0, min_area_mm2):
            continue
        comp_cl = cl_lbl == cid
        orig_ids = np.unique(orig_lbl[comp_cl])
        orig_ids = orig_ids[orig_ids > 0]
        if orig_ids.size == 0:
            continue
        if orig_ids.size == 1:
            oid = int(orig_ids[0])
            o_area_mm2 = float(orig_st[oid, cv2.CC_STAT_AREA]) / p2
            if o_area_mm2 < min_area_mm2:
                continue
            bbox_o = (
                int(orig_st[oid, cv2.CC_STAT_LEFT]),
                int(orig_st[oid, cv2.CC_STAT_TOP]),
                int(orig_st[oid, cv2.CC_STAT_WIDTH]),
                int(orig_st[oid, cv2.CC_STAT_HEIGHT]),
            )
            if _inscribed_width_mm(orig_lbl == oid, eff_ppm, bbox=bbox_o) >= min_w_mm:
                out |= (orig_lbl == oid)
            continue

        # Preserve crisp architectural mullions & radial rose-window spokes whenever closing only sub-0.92 mm hairlines
        # yields >=2 individually cuttable panes (>=5.8 mm^2, >=1.9 mm wide), dropping tiny corner slivers cleanly
        # into timber/stone framing instead of merging A-frame gable panes into one amorphous blob!
        sep_merged_by_thin = (
            cv2.morphologyEx(np.isin(orig_lbl, orig_ids).astype(np.uint8), cv2.MORPH_CLOSE, k_mull_chk) > 0
        ) & inner_core
        n_sm, sm_lbl, sm_st, _ = cv2.connectedComponentsWithStats(sep_merged_by_thin.astype(np.uint8), connectivity=8)
        kept_sm: List[np.ndarray] = []
        for sm_id in range(1, n_sm):
            sm_a_mm2 = float(sm_st[sm_id, cv2.CC_STAT_AREA]) / p2
            if sm_a_mm2 < max(min_area_mm2, 5.8):
                continue
            bb_sm = (
                int(sm_st[sm_id, cv2.CC_STAT_LEFT]),
                int(sm_st[sm_id, cv2.CC_STAT_TOP]),
                int(sm_st[sm_id, cv2.CC_STAT_WIDTH]),
                int(sm_st[sm_id, cv2.CC_STAT_HEIGHT]),
            )
            sm_m = sm_lbl == sm_id
            if _inscribed_width_mm(sm_m, eff_ppm, bbox=bb_sm) >= max(min_w_mm, 1.9):
                kept_sm.append(sm_m)
        if len(kept_sm) >= 2:
            for km in kept_sm:
                out |= km
            continue

        # Multi-pane candidate separated by <= 1.9 mm mullions: keep unified aperture if glowing glass dominates (>= 50%).
        orig_px = int((cand_glow & comp_cl).sum())
        glass_frac = float(orig_px) / float(max(c_area_px, 1))
        bbox_cl = (
            int(cl_st[cid, cv2.CC_STAT_LEFT]),
            int(cl_st[cid, cv2.CC_STAT_TOP]),
            int(cl_st[cid, cv2.CC_STAT_WIDTH]),
            int(cl_st[cid, cv2.CC_STAT_HEIGHT]),
        )
        inscr_cl = _inscribed_width_mm(comp_cl, eff_ppm, bbox=bbox_cl)
        if glass_frac >= 0.50 and c_area_mm2 >= min_area_mm2 and inscr_cl >= min_w_mm:
            out |= comp_cl
        elif (
            glass_frac >= 0.50
            and c_area_mm2 >= 3.0
            and inscr_cl >= 1.35
            and (float(bbox_cl[2]) / max(float(eff_ppm), 1e-6)) <= 8.0
            and (float(bbox_cl[3]) / max(float(eff_ppm), 1e-6)) <= 8.0
            and bool((comp_cl & safe_core).all())
        ):
            # Absorb up to 0.40 mm of sub-cuttable dark wooden window casing on arch-scaled multi-pane cottage windows
            # strictly inside safe_core (>=2.0 mm from sky/exterior) and >=1.5 mm clear of neighboring windows.
            others_excl = cv2.dilate((closed & (~comp_cl)).astype(np.uint8), k_sep) > 0
            exp = (cv2.dilate(comp_cl.astype(np.uint8), k_trim) > 0) & safe_core & (~others_excl)
            exp_area_mm2 = float(exp.sum()) / p2
            if min_area_mm2 <= exp_area_mm2 <= 16.0:
                ys_e, xs_e = np.where(exp)
                bbox_e = (int(xs_e.min()), int(ys_e.min()), int(xs_e.max() - xs_e.min() + 1), int(ys_e.max() - ys_e.min() + 1))
                if _inscribed_width_mm(exp, eff_ppm, bbox=bbox_e) >= min_w_mm:
                    out |= exp
        else:
            for oid in orig_ids.tolist():
                o_area_mm2 = float(orig_st[oid, cv2.CC_STAT_AREA]) / p2
                if o_area_mm2 < min_area_mm2:
                    continue
                bbox_o = (
                    int(orig_st[oid, cv2.CC_STAT_LEFT]),
                    int(orig_st[oid, cv2.CC_STAT_TOP]),
                    int(orig_st[oid, cv2.CC_STAT_WIDTH]),
                    int(orig_st[oid, cv2.CC_STAT_HEIGHT]),
                )
                if _inscribed_width_mm(orig_lbl == oid, eff_ppm, bbox=bbox_o) >= min_w_mm:
                    out |= (orig_lbl == oid)
    return out


_WINDOW_GLOW_ROLE_TOKENS = frozenset({
    "window", "windows", "lantern", "lanterns", "glow", "glowing", "lamp", "light", "hearth",
    "stained", "glass", "luminous", "rose", "star", "stars", "starlight", "candle", "candles",
    "flame", "moon", "sun", "amber", "gold", "golden",
})


def extract_luminous_z0_openings(
    lab_img: np.ndarray,
    dists_raw: np.ndarray,
    z_map: np.ndarray,
    pal_lab: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    eff_ppm: float,
    *,
    fg_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract crisp enclosed luminous z=0 openings (>=5.5 mm^2, >=1.9 mm wide) uniting <=1.9 mm mullion-split windows."""
    h, w = z_map.shape[:2]
    out = np.zeros((h, w), dtype=bool)
    if not z_planes or len(pal_lab) < 2:
        return out
    z0_l = float(pal_lab[0, 0])
    z0_is_bw = str(z_planes[0].get("anchor_mode", "")).strip().lower() == "backed_window"
    z0_is_win_glow = bool(_role_tokens(z_planes[0].get("role", "")) & _WINDOW_GLOW_ROLE_TOKENS)
    if z0_l < 74.0 and not z0_is_bw and not (z0_l >= 62.0 and z0_is_win_glow):
        return out

    raw_z = np.argmin(dists_raw, axis=2)
    min_pix_l = 75.0 if z0_l >= 78.0 else max(68.0, z0_l - 6.0)
    cand = (raw_z == 0) & (dists_raw[:, :, 0] <= 20.0) & (lab_img[:, :, 0] >= min_pix_l)
    # Do not pull pixels on z_map > 0 down to z=0 when that higher plane intentionally shares z=0's swatch hex (palette_locked alternating layers)
    if z_map.shape == (h, w):
        same_as_z0 = np.array(
            [bool(zi > 0 and np.linalg.norm(pal_lab[zi] - pal_lab[0]) <= 3.0) for zi in range(len(pal_lab))],
            dtype=bool,
        )
        if same_as_z0.any():
            zm_clip = np.clip(z_map, 0, len(pal_lab) - 1)
            cand &= ~same_as_z0[zm_clip]
    if fg_mask is not None and fg_mask.shape == (h, w):
        cand &= fg_mask
    if not cand.any():
        return out

    # Separate border-touching ambient sky/beam from enclosed interior glowing windows inside buildings/heroes.
    inner_core = np.ones((h, w), dtype=bool)
    inner_core[0, :] = inner_core[-1, :] = inner_core[:, 0] = inner_core[:, -1] = False
    if fg_mask is not None and fg_mask.shape == (h, w):
        inner_core &= (cv2.erode(fg_mask.astype(np.uint8), _K3) > 0)

    n_cc, lbls = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    border_lbls = (
        set(np.unique(lbls[0, :]).tolist())
        | set(np.unique(lbls[-1, :]).tolist())
        | set(np.unique(lbls[:, 0]).tolist())
        | set(np.unique(lbls[:, -1]).tolist())
    )
    border_lbls.discard(0)
    enclosed_cand = cand & (~np.isin(lbls, list(border_lbls))) & inner_core if border_lbls else (cand & inner_core)
    if not enclosed_cand.any():
        return out

    # Restrict wider 1.9 mm mullion closing strictly to >= 2.0 mm inside the non-sky hero interior so it never leaks to sky.
    r_2mm = max(2, int(round(2.0 * float(eff_ppm))))
    k_2mm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_2mm + 1, 2 * r_2mm + 1))
    non_sky_hero = inner_core.copy()
    if border_lbls:
        non_sky_hero &= ~np.isin(lbls, list(border_lbls))
    z1_toks = _role_tokens(z_planes[1].get("role", ""))
    if bool(z1_toks & {"sky", "night", "twilight", "clouds", "cloud", "backdrop"}):
        non_sky_hero &= (raw_z != 1)
    safe_interior_core = cv2.erode(non_sky_hero.astype(np.uint8), k_2mm, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0

    # Merge thin <= 1.9 mm mullion-divided glowing panes into cuttable >= 5.5 mm^2 / >= 1.9 mm windows,
    # keeping only compact architectural windows (never flooding > 25% of canvas).
    merged = _merge_mullion_split_glow_windows(
        enclosed_cand,
        inner_core,
        eff_ppm,
        min_w_mm=1.9,
        min_area_mm2=5.5,
        close_safe_core=safe_interior_core,
    )
    if not merged.any():
        return out
    max_win_px = int(round(0.25 * float(h * w)))
    nm, mlbl, mst, _ = cv2.connectedComponentsWithStats(merged.astype(np.uint8), connectivity=8)
    for cid in range(1, nm):
        if int(mst[cid, cv2.CC_STAT_AREA]) <= max_win_px:
            out |= (mlbl == cid)
    return out


def _detect_diecut_white_void_mask(
    lab_raw: np.ndarray,
    eff_ppm: float,
    *,
    fg_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Detect exterior #FFFFFF canvas and interior enclosed #FFFFFF sky pockets (L*>=97, C<=3.5, >=35 mm^2) on frameless die-cuts."""
    h, w = lab_raw.shape[:2]
    chroma = np.hypot(lab_raw[:, :, 1], lab_raw[:, :, 2])
    white = (lab_raw[:, :, 0] >= 97.0) & (chroma <= 3.5)
    void = (~fg_mask).copy() if (fg_mask is not None and fg_mask.shape == (h, w)) else np.zeros((h, w), dtype=bool)
    if not white.any():
        return void

    # Detect border-connected pure-white exterior background when fg_mask wasn't provided or missed border white.
    n_cc, lbls = cv2.connectedComponents(white.astype(np.uint8), connectivity=4)
    if n_cc > 1:
        border_lbls = (
            set(np.unique(lbls[0, :]).tolist())
            | set(np.unique(lbls[-1, :]).tolist())
            | set(np.unique(lbls[:, 0]).tolist())
            | set(np.unique(lbls[:, -1]).tolist())
        )
        border_lbls.discard(0)
        if border_lbls:
            bg_ext = np.isin(lbls, list(border_lbls))
            bg_frac = float(bg_ext.mean())
            if 0.05 <= bg_frac <= 0.97:
                void |= bg_ext

    # Only carve interior enclosed pure-white sky pockets when a pure-white die-cut exterior exists.
    if not void.any():
        return void
    enc_white = white & (~void)
    if not enc_white.any():
        return void
    p2 = max(float(eff_ppm) * float(eff_ppm), 1e-6)
    min_pocket_px = max(25, int(round(35.0 * p2)))
    n_e, elbl, est, _ = cv2.connectedComponentsWithStats(enc_white.astype(np.uint8), connectivity=8)
    for cid in range(1, n_e):
        if int(est[cid, cv2.CC_STAT_AREA]) >= min_pocket_px:
            void |= (elbl == cid)
    return void


def _preserve_interior_lower_apertures(
    solid_m: np.ndarray,
    body_m: np.ndarray,
    tz: int,
    z_map: np.ndarray,
    raw_z_map: np.ndarray,
    dists_raw: np.ndarray,
    pal_lab: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    sky_z_set: set[int],
    *,
    z0_is_bright: bool,
    eff_ppm: float,
    is_framed: bool,
    hero_name: str = "",
    glow_z0_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Preserve clean enclosed non-sky lower-plane contrast apertures and luminous windows inside a hero silhouette."""
    h, w = solid_m.shape
    preserve = np.zeros((h, w), dtype=bool)
    if tz <= 0 or not body_m.any():
        return preserve

    p2 = max(float(eff_ppm) * float(eff_ppm), 1e-6)
    hero_outer_rim = solid_m & (~(cv2.erode(solid_m.astype(np.uint8), _K3) > 0))
    hn_low = str(hero_name or "").lower()
    is_firebox_hero = any(tok in hn_low for tok in ("firebox", "hearth", "fireplace"))
    is_ornament_hero = any(
        tok in hn_low for tok in ("bauble", "ornament", "medallion", "wreath", "rose_window", "stained_glass", "lantern", "tracery", "mandala")
    )
    body_px = max(1, int(body_m.sum()))

    for lz in range(0, tz):
        ov_l = (z_map == lz) & body_m
        if not ov_l.any():
            continue
        lz_am = str(z_planes[lz].get("anchor_mode", "")).strip().lower()
        is_luminous_win = bool((lz == 0 and z0_is_bright) or lz_am == "backed_window")
        is_ext_sky = bool(lz in sky_z_set)
        allow_intent_sky = bool(is_framed and (is_firebox_hero or is_ornament_hero) and (is_ext_sky or lz == 0))
        if is_ext_sky and (not is_luminous_win) and (not allow_intent_sky):
            # Exterior ambient sky/backdrop leaks always heal solid!
            continue
        if (not is_luminous_win) and lz == 0 and is_framed and (not allow_intent_sky):
            # Non-luminous z=0 pond/backdrop base leaks inside framed heroes heal solid.
            continue

        pal_de = float(np.linalg.norm(pal_lab[lz] - pal_lab[tz]))
        if not is_luminous_win:
            if pal_de < 22.0:
                continue
            if sky_z_set and not allow_intent_sky:
                min_sky_lz = min(float(np.linalg.norm(pal_lab[lz] - pal_lab[s])) for s in sky_z_set)
                if min_sky_lz < 20.0:
                    continue

        min_w_mm = 1.9 if is_luminous_win else 1.6
        min_area_mm2 = 5.5 if is_luminous_win else 4.5
        r_safe = max(2, int(round(2.0 * float(eff_ppm))))
        k_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_safe + 1, 2 * r_safe + 1))
        hero_safe_core = (cv2.erode(solid_m.astype(np.uint8), k_safe, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0) & body_m
        eval_mask = (
            _merge_mullion_split_glow_windows(
                ov_l, body_m & (~hero_outer_rim), eff_ppm, min_w_mm=1.9, min_area_mm2=5.5, close_safe_core=hero_safe_core
            )
            if is_luminous_win
            else ov_l
        )
        if not eval_mask.any():
            continue
        n_lcc, llbl, lstats, _ = cv2.connectedComponentsWithStats(eval_mask.astype(np.uint8), connectivity=8)
        for lcid in range(1, n_lcc):
            area_px = int(lstats[lcid, cv2.CC_STAT_AREA])
            area_mm2 = float(area_px) / p2
            min_cand_mm2 = 5.5 if is_luminous_win else (3.2 if (allow_intent_sky and is_ornament_hero) else 8.0)
            if area_mm2 < min_cand_mm2:
                continue
            comp = llbl == lcid
            if allow_intent_sky and not is_luminous_win:
                if is_ornament_hero:
                    if (comp & hero_outer_rim).any() or area_mm2 < 3.2 or pal_de < 30.0:
                        continue
                    frac_b = float(area_px) / float(body_px)
                    if not (0.003 <= frac_b <= 0.45):
                        continue
                elif is_firebox_hero:
                    if area_mm2 < 25.0 or pal_de < 24.0:
                        continue
                else:
                    continue
            if (not (allow_intent_sky and is_firebox_hero)) and (comp & hero_outer_rim).any():
                rim_px = int((comp & hero_outer_rim).sum())
                if is_luminous_win and area_mm2 >= 18.0 and float(rim_px) <= 0.10 * float(max(area_px, 1)):
                    comp = comp & (~hero_outer_rim)
                    area_px = int(comp.sum())
                    area_mm2 = float(area_px) / p2
                    if area_mm2 < 12.0:
                        continue
                else:
                    # Chewed edge bite touching the hero's outer perimeter heals solid!
                    continue
            bbox_c = (
                int(lstats[lcid, cv2.CC_STAT_LEFT]),
                int(lstats[lcid, cv2.CC_STAT_TOP]),
                int(lstats[lcid, cv2.CC_STAT_WIDTH]),
                int(lstats[lcid, cv2.CC_STAT_HEIGHT]),
            )
            inscr_w_mm = _inscribed_width_mm(comp, eff_ppm, bbox=bbox_c)
            if inscr_w_mm < ((1.35 if is_ornament_hero else 2.5) if (allow_intent_sky and not is_luminous_win) else min_w_mm):
                continue
            sample_m = (comp & ov_l) if (is_luminous_win and (comp & ov_l).any()) else comp
            raw_frac = float((raw_z_map[sample_m] == lz).mean())
            mean_de_l = float(dists_raw[sample_m, lz].mean())
            mean_de_tz = float(dists_raw[sample_m, tz].mean())
            de_margin = 10.0 if (is_luminous_win and lz == 0 and float(pal_lab[0, 0]) >= 74.0) else (18.0 if is_luminous_win else 16.0)
            if raw_frac < 0.55 or mean_de_l > (20.0 if is_luminous_win else 24.0):
                continue
            if mean_de_tz < (mean_de_l + de_margin):
                continue
            if area_mm2 < min_area_mm2:
                # Allow compact high-contrast enclosed architectural windows (8..12 mm^2, >= 2.4 mm wide, crisp match).
                if not (pal_de >= 26.0 and mean_de_l <= 16.0 and raw_frac >= 0.70):
                    continue
            preserve |= comp

    return preserve


def _bbox_px_to_1000(bbox_px: Sequence[int], h: int, w: int) -> List[int]:
    """Convert pixel [y0, x0, y1, x1] into normalized [ymin, xmin, ymax, xmax] in 0..1000."""
    y0, x0, y1, x1 = (int(v) for v in bbox_px[:4])
    hf = max(float(h), 1.0)
    wf = max(float(w), 1.0)
    return [
        max(0, min(1000, int(round(1000.0 * float(y0) / hf)))),
        max(0, min(1000, int(round(1000.0 * float(x0) / wf)))),
        max(0, min(1000, int(round(1000.0 * float(y1) / hf)))),
        max(0, min(1000, int(round(1000.0 * float(x1) / wf)))),
    ]


def _scale_bbox_px(
    bbox_px: Sequence[Any],
    h: int,
    w: int,
    src_hw: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Scale and clamp a [y0, x0, y1, x1] pixel box into target (h, w) image coordinates."""
    if not isinstance(bbox_px, (list, tuple)) or len(bbox_px) != 4:
        return None
    try:
        y0, x0, y1, x1 = [float(v) for v in bbox_px]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (y0, x0, y1, x1)):
        return None
    if y1 < y0:
        y0, y1 = y1, y0
    if x1 < x0:
        x0, x1 = x1, x0
    if src_hw is not None and src_hw[0] > 0 and src_hw[1] > 0:
        sy = float(h) / float(src_hw[0])
        sx = float(w) / float(src_hw[1])
    elif y1 > float(h) + 1.5 or x1 > float(w) + 1.5:
        # Legacy hero_summaries lacking image_hw were generated at ~1024px longest side.
        src_max = max(1024.0, y1, x1)
        scale = float(max(h, w)) / src_max
        sy = sx = scale
    else:
        sy = sx = 1.0
    iy0 = max(0, min(h - 1, int(round(y0 * sy))))
    ix0 = max(0, min(w - 1, int(round(x0 * sx))))
    iy1 = max(iy0 + 1, min(h, int(round(y1 * sy))))
    ix1 = max(ix0 + 1, min(w, int(round(x1 * sx))))
    if (iy1 - iy0) < 4 or (ix1 - ix0) < 4:
        return None
    return iy0, ix0, iy1, ix1


def _extract_declared_hero_boxes(
    plan: Dict[str, Any],
    peeled_heroes: Optional[Sequence[Dict[str, Any]]],
    h: int,
    w: int,
    *,
    src_hw: Optional[Tuple[int, int]] = None,
) -> Dict[int, List[Dict[str, Any]]]:
    """Collect declared focal hero boxes/masks per target_z_idx in target (h, w) coordinates."""
    by_z: Dict[int, List[Dict[str, Any]]] = {}
    if peeled_heroes:
        for hr in peeled_heroes:
            if not isinstance(hr, dict) or hr.get("target_z_idx") is None:
                continue
            try:
                tz = int(hr["target_z_idx"])
            except (TypeError, ValueError):
                continue
            hm = hr.get("mask")
            mask_ok: Optional[np.ndarray] = None
            if isinstance(hm, np.ndarray) and hm.ndim == 2:
                if hm.shape == (h, w):
                    mask_ok = hm > 0
                else:
                    mask_ok = cv2.resize((hm > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            bbox = _scale_bbox_px(hr.get("bbox_px"), h, w, src_hw=src_hw) if hr.get("bbox_px") is not None else None
            if bbox is None and mask_ok is not None and mask_ok.any():
                ys, xs = np.where(mask_ok)
                bbox = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)
            if bbox is not None:
                by_z.setdefault(tz, []).append({
                    "name": str(hr.get("name") or f"hero_z{tz}"),
                    "target_z_idx": tz,
                    "bbox_px": bbox,
                    "mask": mask_ok,
                })
        if by_z:
            return by_z

    meta_sources: List[Dict[str, Any]] = []
    if isinstance(plan, dict):
        if isinstance(plan.get("peeler_meta"), dict):
            meta_sources.append(plan["peeler_meta"])
        raw_inner = plan.get("raw_plan")
        if isinstance(raw_inner, dict) and isinstance(raw_inner.get("peeler_meta"), dict):
            meta_sources.append(raw_inner["peeler_meta"])
        if isinstance(plan.get("hero_summaries"), list):
            meta_sources.append({"hero_summaries": plan["hero_summaries"], "image_hw": plan.get("image_hw")})
        if isinstance(plan.get("focal_heroes"), list) and plan["focal_heroes"]:
            meta_sources.append({"hero_summaries": plan["focal_heroes"], "image_hw": plan.get("image_hw")})
        if isinstance(raw_inner, dict) and isinstance(raw_inner.get("focal_heroes"), list) and raw_inner["focal_heroes"]:
            meta_sources.append({"hero_summaries": raw_inner["focal_heroes"], "image_hw": raw_inner.get("image_hw")})

    for meta in meta_sources:
        summaries = meta.get("hero_summaries")
        if not isinstance(summaries, list) or not summaries:
            continue
        meta_hw = src_hw
        raw_hw = meta.get("image_hw")
        if isinstance(raw_hw, (list, tuple)) and len(raw_hw) == 2:
            try:
                mh, mw = int(raw_hw[0]), int(raw_hw[1])
                if mh > 0 and mw > 0:
                    meta_hw = (mh, mw)
            except (TypeError, ValueError):
                pass
        for hs in summaries:
            if not isinstance(hs, dict) or hs.get("target_z_idx") is None:
                continue
            try:
                tz = int(hs["target_z_idx"])
            except (TypeError, ValueError):
                continue
            bbox = None
            if hs.get("bbox_1000") is not None:
                bbox = _parse_bbox_1000(hs.get("bbox_1000"), h, w)
            if bbox is None and hs.get("bbox_px") is not None:
                bbox = _scale_bbox_px(hs.get("bbox_px"), h, w, src_hw=meta_hw)
            if bbox is not None:
                by_z.setdefault(tz, []).append({
                    "name": str(hs.get("name") or f"hero_z{tz}"),
                    "target_z_idx": tz,
                    "bbox_px": bbox,
                    "mask": None,
                })
        if by_z:
            break
    return by_z


def select_hero_aware_cc(
    mask: np.ndarray,
    hero_boxes_px: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    *,
    hero_masks: Optional[Sequence[np.ndarray]] = None,
    is_centered_hero: bool = False,
) -> Tuple[np.ndarray, int]:
    """Select the surviving connected component prioritizing overlap with declared hero bboxes over unrelated scraps."""
    mb = np.asarray(mask) > 0
    if not mb.any():
        return np.zeros_like(mb, dtype=bool), 0
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(mb.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return np.zeros_like(mb, dtype=bool), 0
    if n_cc == 2:
        return (lbls == 1), 1

    h, w = mb.shape[:2]
    hero_union = np.zeros((h, w), dtype=bool)
    for hm in (hero_masks or ()):
        if isinstance(hm, np.ndarray) and hm.ndim == 2:
            if hm.shape == (h, w):
                hero_union |= (hm > 0)
            else:
                hero_union |= (cv2.resize((hm > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0)
    for bb in (hero_boxes_px or ()):
        if len(bb) == 4:
            y0, x0, y1, x1 = (int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]))
            y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
            x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
            if y1 > y0 and x1 > x0:
                hero_union[y0:y1, x0:x1] = True

    has_hero = bool(hero_union.any())
    hero_area = max(int(hero_union.sum()), 1)
    max_area = max(int(stats[c, cv2.CC_STAT_AREA]) for c in range(1, n_cc))

    best_cid = 1
    best_key: Tuple[int, float, int] = (-1, -1.0, -1)
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        comp = lbls == cid
        edges = (
            int(comp[0, :].any())
            + int(comp[-1, :].any())
            + int(comp[:, 0].any())
            + int(comp[:, -1].any())
        )
        if has_hero:
            ov = int((comp & hero_union).sum())
            min_ov = max(16, int(round(0.05 * float(min(area, hero_area)))))
            ov_frac = float(ov) / float(max(area, 1))
            cov_frac = float(ov) / float(hero_area)
            if ov >= min_ov or ov_frac >= 0.15 or cov_frac >= 0.08:
                # Prefer hero-overlapping components; penalize frame-corner attachment on centered heroes.
                edge_pen = 0.65 if (is_centered_hero and edges >= 2) else (0.85 if (is_centered_hero and edges == 1) else 1.0)
                key = (2, (10.0 * float(ov) + float(area)) * edge_pen, ov)
            elif is_centered_hero and edges == 0 and area >= max(64, int(0.15 * max_area)):
                key = (1, float(area), 0)
            else:
                key = (0, float(area) * (0.5 if (is_centered_hero and edges >= 2) else 1.0), 0)
        else:
            if is_centered_hero and edges == 0 and area >= max(120, int(0.20 * max_area)):
                key = (1, float(area), 0)
            else:
                key = (0, float(area) * (0.5 if (is_centered_hero and edges >= 2) else 1.0), 0)
        if key > best_key:
            best_key = key
            best_cid = cid

    return (lbls == best_cid), int(best_cid)


def _prune_non_hero_strays_on_hero_planes(
    z_map: np.ndarray,
    dists_raw: Optional[np.ndarray],
    pal_lab: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    heroes_by_z: Dict[int, List[Dict[str, Any]]],
    *,
    is_framed: bool = True,
    glow_z0_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Reassign unrelated stray CCs off single-piece hero planes so hero-aware retention preserves declared focal heroes."""
    h, w = z_map.shape
    n_planes = len(z_planes)
    if n_planes < 2:
        return z_map

    out = z_map.copy()
    margin_px = max(4, int(round(0.015 * float(max(h, w)))))
    k_mar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1, 2 * margin_px + 1))

    def _reassign_comp(comp: np.ndarray, src_z: int) -> None:
        ring = (cv2.dilate(comp.astype(np.uint8), _K5) > 0) & (~comp)
        ring_vals = out[ring] if ring.any() else np.empty(0, dtype=np.int32)
        cands = [
            kz for kz in range(n_planes)
            if kz != src_z
            and not bool(z_planes[kz].get("allow_multipiece", False))
            and not _is_centered_hero_plane(z_planes[kz])
        ]
        if not cands:
            cands = [kz for kz in range(n_planes) if kz != src_z]
        if not cands:
            return
        ring_tot = float(max(ring_vals.size, 1))
        # Restrict reassignment strictly to physically bordering structural planes (>= 8% perimeter share) whenever
        # available so pruning an interior stray (e.g. a brown boulder sitting on z=8 Ice Blue snow) NEVER teleports
        # to a non-bordering lower plane (e.g. z=5 Forest Pine) and punches holes through intermediate snow/water sheets!
        if ring_vals.size > 0:
            # If a single structural plane encloses >= 50% of comp's perimeter, absorb directly into that host plane
            # so pruning a stray never punches a cryptic cutout hole through its enclosing foreground terrace/sheet.
            dom_cand = max(cands, key=lambda kz: int((ring_vals == kz).sum()))
            if float((ring_vals == dom_cand).sum()) / ring_tot >= 0.50:
                out[comp] = dom_cand
                return
            min_ring_cnt = max(4, int(round(0.08 * ring_tot)))
            border_cands = [kz for kz in cands if int((ring_vals == kz).sum()) >= min_ring_cnt]
            if not border_cands:
                border_cands = [kz for kz in cands if int((ring_vals == kz).sum()) >= 1]
            if border_cands:
                cands = border_cands
        z0_share = float((ring_vals == 0).sum()) / ring_tot if ring_vals.size > 0 else 0.0
        if (
            0 in cands
            and len(cands) > 1
            and is_framed
            and float(pal_lab[0, 0]) >= 62.0
            and float(pal_lab[src_z, 0]) < 45.0
            and z0_share < 0.55
        ):
            cands = [kz for kz in cands if kz != 0]

        def _score_cand(kz: int) -> float:
            share = float((ring_vals == kz).sum()) / ring_tot if ring_vals.size > 0 else 0.0
            if dists_raw is not None:
                de_term = float(dists_raw[comp, kz].mean())
            else:
                de_term = float(np.linalg.norm(pal_lab[src_z] - pal_lab[kz]))
            return de_term - 38.0 * share

        best_z = min(cands, key=_score_cand)
        out[comp] = best_z

    for tz in range(1, n_planes):
        zp = z_planes[tz]
        if bool(zp.get("allow_multipiece", False)):
            continue
        is_ch = _is_centered_hero_plane(zp)
        hero_entries = heroes_by_z.get(tz) or []
        if (not is_ch) and (not hero_entries):
            continue
        mk = out == tz
        if not mk.any():
            continue
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
        if n_cc <= 2:
            continue

        hero_boxes = [e["bbox_px"] for e in hero_entries if e.get("bbox_px") is not None]
        hero_masks = [e["mask"] for e in hero_entries if isinstance(e.get("mask"), np.ndarray)]
        if hero_boxes or hero_masks:
            hero_zone = np.zeros((h, w), dtype=bool)
            for hm in hero_masks:
                if hm.shape == (h, w):
                    hero_zone |= (hm > 0)
            for y0, x0, y1, x1 in hero_boxes:
                hero_zone[y0:y1, x0:x1] = True
            hero_zone_dil = cv2.dilate(hero_zone.astype(np.uint8), k_mar) > 0
            winner_mask, winner_cid = select_hero_aware_cc(
                mk, hero_boxes, hero_masks=hero_masks, is_centered_hero=is_ch
            )
            winner_area = int(stats[winner_cid, cv2.CC_STAT_AREA]) if winner_cid > 0 else 0
            if winner_cid <= 0 or not (winner_mask & hero_zone_dil).any():
                continue
            for cid in range(1, n_cc):
                if cid == winner_cid:
                    continue
                comp = lbls == cid
                area = int(stats[cid, cv2.CC_STAT_AREA])
                # Keep companion fragments that actually overlap the declared hero zone (e.g. split sail/train car).
                if (comp & hero_zone_dil).any():
                    continue
                if is_ch:
                    # Centered hero sheet: reassign all unrelated stray CCs outside the hero zone.
                    _reassign_comp(comp, tz)
                elif (not is_framed) and area >= max(64, int(round(0.45 * float(winner_area)))):
                    # Die-cut single-CC hero sheet: reassign any non-hero CC large enough to rival the hero!
                    _reassign_comp(comp, tz)
        elif is_ch:
            # Offline centered_foam_hero without hero_summaries: drop stray border-anchored shadows when a sturdy interior CC exists.
            winner_mask, winner_cid = select_hero_aware_cc(mk, None, is_centered_hero=True)
            if winner_cid <= 0:
                continue
            winner_touches = bool(
                winner_mask[0, :].any()
                or winner_mask[-1, :].any()
                or winner_mask[:, 0].any()
                or winner_mask[:, -1].any()
            )
            if winner_touches:
                continue
            for cid in range(1, n_cc):
                if cid == winner_cid:
                    continue
                comp = lbls == cid
                comp_touches = bool(
                    comp[0, :].any()
                    or comp[-1, :].any()
                    or comp[:, 0].any()
                    or comp[:, -1].any()
                )
                if comp_touches:
                    _reassign_comp(comp, tz)

    if glow_z0_mask is not None and glow_z0_mask.shape == (h, w):
        out = np.where(glow_z0_mask & (z_map == 0), 0, out)
    return out


def _compute_hero_backing_masks(
    z_map: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    heroes_by_z: Dict[int, List[Dict[str, Any]]],
    bg_plane_ids: Sequence[int],
    glow_z0_mask: Optional[np.ndarray],
    *,
    is_framed: bool = True,
    object_assemblies: Optional[Sequence[Dict[str, Any]]] = None,
    true_aperture_mask: Optional[np.ndarray] = None,
    style_profile: Optional[str] = None,
    diecut_cumulative_aperture_stack: bool = False,
    mode: Optional[str] = None,
    adapted_rgb: Optional[np.ndarray] = None,
    fg_mask: Optional[np.ndarray] = None,
    ppm: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Compute cumulative solid hero backing masks so multi-swatch heroes never shatter into jigsaw shards."""
    h, w = z_map.shape
    n_planes = len(z_planes)
    if n_planes < 3:
        return z_map, {}

    bg_set: set[int] = {0} | {int(b) for b in (bg_plane_ids or ()) if 0 <= int(b) < n_planes}
    for i, zp in enumerate(z_planes):
        zi = int(zp.get("z_idx", i))
        if not (0 <= zi < n_planes):
            continue
        am = str(zp.get("anchor_mode", "")).strip().lower()
        toks = _role_tokens(zp.get("role", ""))
        if am == "base_full" or (am == "backed_window" and zi <= 1):
            bg_set.add(zi)
        elif zi <= 2 and any(bt in toks for bt in _BACKGROUND_ROLE_TOKENS):
            bg_set.add(zi)

    # Protect genuine luminous backed_window openings (bright z=0 glow and z=1 backed_window) from ever being filled!
    # Do NOT treat dark non-luminous z=0 bases (e.g. Deep Ocean Blue pond water L*<62) as luminous glow cutouts!
    luminous_open = np.zeros((h, w), dtype=bool)
    z0_hex = _normalize_hex(str(z_planes[0].get("swatch_hex") or "#808080")) or "#808080"
    z0_l = float(_hex_to_lab(z0_hex)[0])
    z0_is_luminous = bool(
        (glow_z0_mask is not None and glow_z0_mask.shape == (h, w) and glow_z0_mask.any())
        or z0_l >= 75.0
        or str(z_planes[0].get("anchor_mode", "")).strip().lower() == "backed_window"
    )
    if glow_z0_mask is not None and glow_z0_mask.shape == (h, w) and glow_z0_mask.any():
        luminous_open |= (glow_z0_mask > 0)
    if z0_is_luminous:
        luminous_open |= (z_map == 0)
    if n_planes > 1 and str(z_planes[1].get("anchor_mode", "")).strip().lower() == "backed_window":
        luminous_open |= (z_map == 1)

    # Identify full-bleed foreground framing layers (touching >= 3 outer borders) so heroes don't absorb border trees.
    frame_border_fg: set[int] = set()
    if is_framed:
        for kz in range(2, n_planes):
            zp_k = z_planes[kz]
            if bool(zp_k.get("allow_multipiece", False)) or _is_centered_hero_plane(zp_k):
                continue
            mk_k = z_map == kz
            if not mk_k.any():
                continue
            edges_k = (
                int(mk_k[0, :].any())
                + int(mk_k[-1, :].any())
                + int(mk_k[:, 0].any())
                + int(mk_k[:, -1].any())
            )
            if edges_k >= 3:
                frame_border_fg.add(kz)

    r_adj = max(3, int(round(0.006 * float(max(h, w)))))
    k_adj = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_adj + 1, 2 * r_adj + 1))
    r_adj_hero = max(r_adj + 1, int(round(0.012 * float(max(h, w)))))
    k_adj_hero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_adj_hero + 1, 2 * r_adj_hero + 1))
    r_in = max(2, int(round(0.003 * float(max(h, w)))))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))
    r_seam = max(2, int(round(0.008 * float(max(h, w)))))
    k_seam = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_seam + 1, 2 * r_seam + 1))
    max_enc_hole_px = max(160, int(round(0.006 * float(h * w))))

    # Restrict seam/flank-hole sealing strictly to ambient non-luminous sky/water/pond backdrop planes so intentional
    # non-sky contrast apertures (e.g. Antique Gold feather backing inside an Emerald peacock) are NEVER sealed!
    _AMBIENT_SEAL_TOKENS = frozenset({
        "sky", "cloud", "clouds", "water", "ocean", "sea", "pond", "lake",
        "ripple", "ripples", "swirl", "swirls", "horizon", "distant",
    })
    seal_bg_set: set[int] = set()
    if not z0_is_luminous:
        seal_bg_set.add(0)
    for zi in bg_set:
        if zi <= 0 or zi >= n_planes:
            continue
        toks_z = _role_tokens(z_planes[zi].get("role", ""))
        if toks_z & _AMBIENT_SEAL_TOKENS:
            seal_bg_set.add(zi)

    backing_by_z: Dict[int, np.ndarray] = {}
    out_z = z_map.copy()

    eff_mode = str(mode or ("shadowbox_framed" if is_framed else "diecut_ornament")).strip().lower()
    object_native_enabled = is_object_native_mode_enabled(
        style_profile=style_profile,
        diecut_cumulative_aperture_stack=diecut_cumulative_aperture_stack,
        mode=eff_mode,
    )
    eff_fg = (
        (fg_mask > 0)
        if (isinstance(fg_mask, np.ndarray) and fg_mask.shape == (h, w))
        else np.ones((h, w), dtype=bool)
    )
    t_ap = luminous_open.copy()
    assembly_linked_pairs: set[Tuple[int, int]] = set()
    amodal_completed_zs: set[int] = set()

    if object_native_enabled:
        long_px = float(max(h, w, 1))
        short_px = float(max(min(h, w), 1))
        eff_ppm = (
            float(ppm)
            if (ppm is not None and float(ppm) > 0.1)
            else max(1.0, long_px / (152.4 if (long_px / short_px) <= 1.15 else 177.8))
        )
        focal_heroes_flat = [hr for hrs in (heroes_by_z or {}).values() for hr in (hrs or ())]
        has_explicit_tap = isinstance(true_aperture_mask, np.ndarray) and true_aperture_mask.shape == (h, w)
        if has_explicit_tap:
            t_ap = (true_aperture_mask > 0) | luminous_open
        else:
            ap_info = build_true_aperture_mask(
                z_map,
                z_planes,
                object_assemblies=object_assemblies,
                adapted_rgb=adapted_rgb,
                glow_z0_in=glow_z0_mask,
                luminous_win_open=luminous_open,
                bg_set=bg_set,
                fg_mask=eff_fg,
                focal_heroes=focal_heroes_flat,
                is_framed=is_framed,
                ppm=eff_ppm,
            )
            t_ap = ap_info["true_aperture_mask"] | luminous_open

        if object_assemblies:
            eff_assemblies = _normalize_assemblies(object_assemblies, n_planes=n_planes)
        else:
            eff_assemblies = infer_object_assemblies(
                z_map,
                z_planes,
                focal_heroes=focal_heroes_flat,
                bg_set=bg_set,
                fg_mask=eff_fg,
                true_aperture_mask=t_ap,
                is_framed=is_framed,
                ppm=eff_ppm,
            )
            if eff_assemblies and not has_explicit_tap:
                ap_info = build_true_aperture_mask(
                    z_map,
                    z_planes,
                    object_assemblies=eff_assemblies,
                    adapted_rgb=adapted_rgb,
                    glow_z0_in=glow_z0_mask,
                    luminous_win_open=luminous_open,
                    bg_set=bg_set,
                    fg_mask=eff_fg,
                    focal_heroes=focal_heroes_flat,
                    is_framed=is_framed,
                    ppm=eff_ppm,
                )
                t_ap = ap_info["true_aperture_mask"] | luminous_open

        if eff_assemblies:
            classify_occlusion_and_apertures(
                z_map,
                z_planes,
                eff_assemblies,
                t_ap,
                adapted_rgb=adapted_rgb,
                bg_set=bg_set,
                fg_mask=eff_fg,
                ppm=eff_ppm,
            )
            asm_part_zs: set[int] = set()
            for asm in eff_assemblies:
                for pt in asm.get("parts") or ():
                    pz = int(pt["z_idx"])
                    asm_part_zs.add(pz)
                    desc_pz, _, _, _ = _compute_descendants_and_siblings(pz, asm)
                    for dz in desc_pz:
                        assembly_linked_pairs.add((pz, dz))
            for kz_asm in sorted(asm_part_zs):
                if kz_asm <= 0 or kz_asm >= n_planes or kz_asm in bg_set or kz_asm in frame_border_fg:
                    continue
                comp_res = complete_amodal_part_mask(
                    kz_asm,
                    z_map,
                    z_planes,
                    eff_assemblies,
                    t_ap,
                    fg_mask=eff_fg,
                    bg_set=bg_set,
                    ppm=eff_ppm,
                    adapted_rgb=adapted_rgb,
                )
                if comp_res.get("amodal_completed"):
                    amodal_m = (comp_res["mask"] > 0) & (~t_ap) & eff_fg
                    if amodal_m.any():
                        backing_by_z[kz_asm] = amodal_m
                        amodal_completed_zs.add(kz_asm)

    def _add_backing_for_pair(
        z_base: int,
        z_acc: int,
        roi: np.ndarray,
        *,
        is_hero_roi: bool = False,
        hero_name: str = "",
    ) -> None:
        if z_base <= 0 or z_acc <= z_base or z_base in bg_set or z_acc in bg_set:
            return
        if z_acc in frame_border_fg:
            return
        base_in = (out_z == z_base) & roi
        prev_back = backing_by_z.get(z_base)
        cur_base = (base_in | (prev_back & roi)) if prev_back is not None else base_in
        acc_in = (out_z == z_acc) & roi
        if int(base_in.sum()) < 24 or int(acc_in.sum()) < 24:
            return
        k_use = k_adj_hero if is_hero_roi else k_adj
        dil_base = cv2.dilate(cur_base.astype(np.uint8), k_use) > 0
        if not (dil_base & acc_in).any():
            return

        # Keep ONLY contiguous z_acc components touching z_base inside this hero ROI (iterate once so multi-patch
        # calico markings separated by a dark shading crease inside a hero silhouette unify cleanly!).
        n_ac, albl, astats, _ = cv2.connectedComponentsWithStats(acc_in.astype(np.uint8), connectivity=8)
        touching_acc = np.zeros((h, w), dtype=bool)
        for acid in range(1, n_ac):
            if int(astats[acid, cv2.CC_STAT_AREA]) < 16:
                continue
            acomp = albl == acid
            if (acomp & dil_base).any():
                touching_acc |= acomp
        if not touching_acc.any():
            return
        if is_hero_roi and n_ac > 2:
            dil_combo = cv2.dilate((base_in | touching_acc).astype(np.uint8), k_adj_hero) > 0
            for acid in range(1, n_ac):
                if int(astats[acid, cv2.CC_STAT_AREA]) < 16:
                    continue
                acomp = albl == acid
                if not (acomp & touching_acc).any() and (acomp & dil_combo).any():
                    touching_acc |= acomp

        # Distinguish unclaimed/applique hero accent layers (e.g. koi Tangerine calico on Ivory, lotus Yellow on Rose)
        # from separate distinct hero layers OR external applique extensions (e.g. brown tree branch sticking outside
        # a crimson cardinal) so z_base NEVER grows ugly matching struts/halos beneath external branch/foliage pieces!
        acc_has_own_hero = bool(heroes_by_z.get(z_acc)) and not bool(z_planes[z_acc].get("allow_multipiece", False))
        if acc_has_own_hero:
            acc_backed = cv2.erode(touching_acc.astype(np.uint8), k_in, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            # Always keep crossing seam pixels bridging two sides of base_in (e.g. mast splitting left/right sails).
            seam_bridge = (cv2.morphologyEx(base_in.astype(np.uint8), cv2.MORPH_CLOSE, k_adj) > 0) & touching_acc
            acc_backed |= seam_bridge
        else:
            acc_backed = np.zeros((h, w), dtype=bool)
            enc_base = binary_fill_holes(cur_base)
            hull_base = np.zeros((h, w), dtype=bool)
            if is_hero_roi and int(cur_base.sum()) >= 36:
                cnts_hb, _ = cv2.findContours(cur_base.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts_hb:
                    pts_hb = np.vstack(cnts_hb) if len(cnts_hb) > 1 else cnts_hb[0]
                    hull_pts = cv2.convexHull(pts_hb)
                    hull_u8 = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(hull_u8, [hull_pts], 1)
                    hull_base = (hull_u8 > 0) & roi
            is_ornament_roi = any(tok in str(hero_name or "").lower() for tok in ("bauble", "ornament", "medallion"))
            is_fig_hero = any(tok in str(hero_name or "").lower() for tok in ("nutcracker", "soldier"))
            hull_thr = 0.58 if is_ornament_roi else 0.72
            n_tb, tlbl, tstats, _ = cv2.connectedComponentsWithStats(touching_acc.astype(np.uint8), connectivity=8)
            for tcid in range(1, n_tb):
                tcomp = tlbl == tcid
                t_area = max(1, int(tstats[tcid, cv2.CC_STAT_AREA]))
                inside_frac = float((tcomp & (enc_base | dil_base)).sum()) / float(t_area)
                in_hull_frac = (
                    float((tcomp & hull_base).sum()) / float(t_area)
                    if hull_base.any()
                    else 0.0
                )
                if is_fig_hero:
                    if float((tcomp & enc_base).sum()) / float(t_area) >= 0.85:
                        acc_backed |= tcomp
                    else:
                        t_enc = cv2.erode((tcomp & enc_base).astype(np.uint8), k_in, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                        if t_enc.any():
                            acc_backed |= t_enc
                elif inside_frac >= 0.72 or (is_hero_roi and in_hull_frac >= hull_thr and t_area <= max(120, int(round(0.85 * float(cur_base.sum()))))):
                    # Interior/enclosed accent patch or edge-to-edge hero band/ribbon inside convex hull -> keep solidly backed!
                    acc_backed |= tcomp
                else:
                    # External branch/foliage extending past z_base -> back ONLY enclosed interior under base_in,
                    # inset away from the external extension so z_base NEVER grows red branch halos outside!
                    t_enc = cv2.erode((tcomp & enc_base).astype(np.uint8), k_in, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                    if t_enc.any():
                        acc_backed |= t_enc
            if not acc_backed.any():
                return

        combo = base_in | acc_backed
        hn_low = str(hero_name or "").lower()
        is_firebox_h = any(tok in hn_low for tok in ("firebox", "hearth", "fireplace"))
        is_ornament_h = any(tok in hn_low for tok in ("bauble", "ornament", "medallion", "wreath"))
        role_lacy_ctx = "" if str(hero_name or "").strip() else str(z_planes[z_base].get("role", "") or "")
        is_lacy_hero = is_firebox_h or _is_lacy_or_spoked_hero(hero_name, role_lacy_ctx, combo)
        if is_lacy_hero:
            # Never run binary_fill_holes or heavy MORPH_CLOSE across lacy/spoked/hollow hero cutouts
            # (e.g. 6-point snowflakes, starbursts, wreaths, filigree, firebox arch, rigging)!
            seam_slit = np.zeros((h, w), dtype=bool)
        else:
            # Seal dark shading notches & ambient water/sky seam slits strictly between base_in and acc_backed (never glowing or contrast apertures,
            # and NEVER closing intentional bow loops / hanger rings on base_in far away from acc_backed!).
            bg_or_base = np.isin(out_z, list(seal_bg_set | {z_base}))
            near_acc_seam = (cv2.dilate(acc_backed.astype(np.uint8), k_seam) > 0) if acc_backed.any() else np.ones((h, w), dtype=bool)
            combo_closed = (cv2.morphologyEx(combo.astype(np.uint8), cv2.MORPH_CLOSE, k_seam) > 0) & roi
            seam_slit = combo_closed & (~combo) & (~luminous_open) & bg_or_base & near_acc_seam

            # Seal enclosed non-luminous ambient water/sky flank holes AND interior stacked upper-z applique motifs
            # inside the unified hero silhouette (e.g. koi flank notches; Warm Ivory stars inside Honey Gold bauble bands).
            closed_body = combo | seam_slit
            allow_fill_px = bg_or_base.copy()
            for z_hi in range(z_base + 1, n_planes):
                if z_hi not in bg_set and z_hi not in frame_border_fg and bool(z_planes[z_hi].get("allow_multipiece", False)):
                    allow_fill_px |= (out_z == z_hi)
            enc_holes = binary_fill_holes(closed_body) & (~closed_body) & (~luminous_open) & roi & allow_fill_px
            if enc_holes.any():
                nh_e, hlbl_e, hst_e, _ = cv2.connectedComponentsWithStats(enc_holes.astype(np.uint8), connectivity=8)
                for hcid in range(1, nh_e):
                    if int(hst_e[hcid, cv2.CC_STAT_AREA]) <= max_enc_hole_px:
                        if is_ornament_h:
                            hm_e = hlbl_e == hcid
                            hm_area = int(hst_e[hcid, cv2.CC_STAT_AREA])
                            combo_area = max(1, int(closed_body.sum()))
                            # Leave central open-cutout ornament apertures AND pure bow-loop / hanger-ring sky cutouts
                            # (not bordering acc_backed!) open; only seal multi-swatch seam slits touching acc_backed!
                            if (not acc_backed.any()) or (not (hm_e & near_acc_seam).any()) or float(hm_area) >= 0.16 * float(combo_area):
                                if int((hm_e & bg_or_base).sum()) >= int(0.6 * float(hm_area)):
                                    continue
                        seam_slit |= (hlbl_e == hcid)
            # Also back any enclosed upper-z applique patches directly inside closed_body even if separated from base_in by z_acc
            inner_upper = binary_fill_holes(closed_body) & (~closed_body) & (~luminous_open) & roi & allow_fill_px & (~bg_or_base)
            if inner_upper.any():
                combo |= inner_upper

        solid_back = (combo | seam_slit) & (~luminous_open) & (~t_ap)
        if solid_back.any():
            if z_base in backing_by_z:
                backing_by_z[z_base] |= solid_back
            else:
                backing_by_z[z_base] = solid_back
            if seam_slit.any():
                # Strictly preserve crisp upper-swatch hero accents on out_z > z_base; only seal ambient backdrop slits.
                seal_safe = seam_slit & np.isin(out_z, list(seal_bg_set | {z_base})) & (~t_ap)
                if seal_safe.any():
                    out_z[seal_safe] = z_base

    def _hero_entry_roi(hr: Dict[str, Any], z_anchor: Optional[int] = None) -> np.ndarray:
        hn_l = str(hr.get("name") or "").lower()
        hm = hr.get("mask")
        if ("bauble" in hn_l or "ornament" in hn_l) and hr.get("bbox_px"):
            y0, x0, y1, x1 = hr["bbox_px"]
            r_m = np.zeros((h, w), dtype=bool)
            r_m[max(0, int(y0) - 6):min(h, int(y1) + 6), max(0, int(x0) - 6):min(w, int(x1) + 6)] = True
            if z_anchor is not None and 0 < int(z_anchor) < n_planes:
                za_m = (z_map == int(z_anchor))
                if za_m.any() and (za_m & r_m).any():
                    n_za, lbl_za, st_za, _ = cv2.connectedComponentsWithStats(za_m.astype(np.uint8), connectivity=8)
                    max_za = int(round(0.35 * float(h * w)))
                    for zid in range(1, n_za):
                        if int(st_za[zid, cv2.CC_STAT_AREA]) > max_za:
                            continue
                        if ((lbl_za == zid) & r_m).any():
                            zx0 = max(0, int(st_za[zid, cv2.CC_STAT_LEFT]) - 4)
                            zy0 = max(0, int(st_za[zid, cv2.CC_STAT_TOP]) - 4)
                            zx1 = min(w, int(st_za[zid, cv2.CC_STAT_LEFT] + st_za[zid, cv2.CC_STAT_WIDTH]) + 4)
                            zy1 = min(h, int(st_za[zid, cv2.CC_STAT_TOP] + st_za[zid, cv2.CC_STAT_HEIGHT]) + 4)
                            r_m[zy0:zy1, zx0:zx1] = True
            return r_m
        if isinstance(hm, np.ndarray) and hm.shape == (h, w) and hm.any():
            return cv2.dilate((hm > 0).astype(np.uint8), _K5) > 0
        y0, x0, y1, x1 = hr["bbox_px"]
        r_m = np.zeros((h, w), dtype=bool)
        r_m[y0:y1, x0:x1] = True
        return r_m

    # 1a. Process all declared focal heroes from peeler / adaptation_plan hero_summaries (hero declared on z_base).
    for z_base, entries in sorted(heroes_by_z.items()):
        if z_base <= 0 or z_base >= n_planes - 1 or z_base in bg_set:
            continue
        for hr in entries:
            roi = _hero_entry_roi(hr, z_anchor=z_base)
            h_name = str(hr.get("name") or "")
            for z_acc in range(z_base + 1, n_planes):
                if z_acc in bg_set or z_acc in frame_border_fg:
                    continue
                is_asm_linked = (z_base, z_acc) in assembly_linked_pairs
                if is_asm_linked and z_base in amodal_completed_zs:
                    continue
                if not is_asm_linked:
                    # Never pair across an intervening structural plane (e.g. z=3 steam plume across z=4 viaduct to z=5 train!).
                    if any(not bool(z_planes[zm].get("allow_multipiece", False)) for zm in range(z_base + 1, z_acc)):
                        continue
                    # Pair adjacent accent planes (z_base + 1) or directly stacked applique markings.
                    is_adj_pair = (z_acc == z_base + 1) or bool(z_planes[z_acc].get("allow_multipiece", False))
                    if not is_adj_pair:
                        continue
                    # Do not pair a higher non-applique plane that belongs strictly to separate non-overlapping heroes elsewhere.
                    if heroes_by_z.get(z_acc) and not bool(z_planes[z_acc].get("allow_multipiece", False)):
                        acc_hero_zone = np.zeros((h, w), dtype=bool)
                        for ahr in heroes_by_z[z_acc]:
                            ay0, ax0, ay1, ax1 = ahr["bbox_px"]
                            acc_hero_zone[ay0:ay1, ax0:ax1] = True
                        if not (acc_hero_zone & roi).any():
                            continue
                _add_backing_for_pair(z_base, z_acc, roi, is_hero_roi=True, hero_name=h_name)
            # Also back multi-plane face/skin parts (e.g. Coral Peach z=3) strictly behind enclosed eyes/mustache WITHOUT expanding skin halo around hat/pants/boots!
            if "nutcracker" in h_name.lower() or "soldier" in h_name.lower():
                for z_sub in range(1, n_planes - 1):
                    if z_sub == z_base or z_sub in bg_set or z_sub in frame_border_fg:
                        continue
                    sub_m = (out_z == z_sub) & roi
                    if int(sub_m.sum()) < 48:
                        continue
                    upper_mp = np.zeros((h, w), dtype=bool)
                    for z_acc in range(z_sub + 1, n_planes):
                        if z_acc in bg_set or z_acc in frame_border_fg or not bool(z_planes[z_acc].get("allow_multipiece", False)):
                            continue
                        upper_mp |= (out_z == z_acc)
                    enc_sub = binary_fill_holes(sub_m) & (~sub_m) & upper_mp & roi & (~luminous_open)
                    if enc_sub.any():
                        if z_sub in backing_by_z:
                            backing_by_z[z_sub] |= enc_sub
                        else:
                            backing_by_z[z_sub] = enc_sub

    # 1c. Back centered_foam_hero silhouettes (e.g. Emerald Christmas tree on z=1) behind enclosed upper-z baubles/accents
    #     even when Gemini Peeler omitted that hero from focal_heroes.
    for z_cf in range(1, n_planes - 1):
        if z_cf in bg_set or z_cf in frame_border_fg or not _is_centered_hero_plane(z_planes[z_cf]):
            continue
        cf_role = str(z_planes[z_cf].get("role") or "")
        cf_m = out_z == z_cf
        if int(cf_m.sum()) < 100:
            continue
        full_roi = np.ones((h, w), dtype=bool)
        for z_acc in range(z_cf + 1, n_planes):
            if z_acc in bg_set or z_acc in frame_border_fg or not bool(z_planes[z_acc].get("allow_multipiece", False)):
                continue
            if z_cf in amodal_completed_zs and (z_cf, z_acc) in assembly_linked_pairs:
                continue
            _add_backing_for_pair(z_cf, z_acc, full_roi, is_hero_roi=True, hero_name=cf_role)

    # 1b. Also back any hero instance declared on z_acc whose silhouette spans (z_acc - 1, z_acc..z_up)
    #     (e.g. left_koi_fish dominated by orange z=5 over ivory z=4, or baubles declared on Crimson z=4 over Burgundy z=3
    #     with Warm Ivory z=5 and Amber Ochre z=6 accents stacked on top!).
    for z_acc, entries in sorted(heroes_by_z.items()):
        z_base = z_acc - 1
        if z_base <= 0 or z_acc >= n_planes or z_base in bg_set or z_acc in bg_set or z_acc in frame_border_fg:
            continue
        is_mp_acc = bool(z_planes[z_acc].get("allow_multipiece", False))
        if not is_mp_acc:
            t_b = _role_tokens(z_planes[z_base].get("role", "")) - _GENERIC_SUBJECT_TOKENS
            t_a = _role_tokens(z_planes[z_acc].get("role", "")) - _GENERIC_SUBJECT_TOKENS
            if not (t_b & t_a):
                continue
        for hr in entries:
            roi = _hero_entry_roi(hr, z_anchor=z_base)
            h_name = str(hr.get("name") or "")
            if not (z_base in amodal_completed_zs and (z_base, z_acc) in assembly_linked_pairs):
                _add_backing_for_pair(z_base, z_acc, roi, is_hero_roi=True, hero_name=h_name)
            if is_mp_acc:
                # Back directly stacked upper applique accent planes (e.g. Ivory medallions, Gold caps) onto z_base
                # while keeping every upper accent crisp on its own layer in out_z!
                for z_up in range(z_acc + 1, n_planes):
                    if z_up in bg_set or z_up in frame_border_fg or not bool(z_planes[z_up].get("allow_multipiece", False)):
                        break
                    if any(not bool(z_planes[zm].get("allow_multipiece", False)) for zm in range(z_acc, z_up)):
                        break
                    if z_base in amodal_completed_zs and (z_base, z_up) in assembly_linked_pairs:
                        continue
                    _add_backing_for_pair(z_base, z_up, roi, is_hero_roi=True, hero_name=h_name)

    # 2. Offline fallback: pair adjacent foreground hero+accent planes sharing a subject token (e.g. koi_fish / lotus).
    full_roi = np.ones((h, w), dtype=bool)
    for z_base in range(1, n_planes - 1):
        z_acc = z_base + 1
        if z_base in bg_set or z_acc in bg_set or z_acc in frame_border_fg:
            continue
        if z_base in amodal_completed_zs and (z_base, z_acc) in assembly_linked_pairs:
            continue
        t_base = _role_tokens(z_planes[z_base].get("role", "")) - _GENERIC_SUBJECT_TOKENS
        t_acc = _role_tokens(z_planes[z_acc].get("role", "")) - _GENERIC_SUBJECT_TOKENS
        if t_base & t_acc:
            paired_rois = (heroes_by_z.get(z_base) or []) + (heroes_by_z.get(z_acc) or [])
            for hr in paired_rois:
                _add_backing_for_pair(z_base, z_acc, _hero_entry_roi(hr), is_hero_roi=True, hero_name=str(hr.get("name") or ""))
            _add_backing_for_pair(z_base, z_acc, full_roi, is_hero_roi=False)

    return out_z, backing_by_z


def sanitize_peeler_z_map_for_plan(
    peeler_result: Dict[str, Any],
    plan: Dict[str, Any],
    *,
    is_framed: bool = True,
    src_hw: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Ensure a precomputed peeler_result has hero-aware stray pruning and cumulative hero_backing_masks."""
    if not isinstance(peeler_result, dict) or peeler_result.get("z_map") is None:
        return peeler_result
    z_planes = list(plan.get("z_planes") or [])
    if not z_planes:
        raw_inner = plan.get("raw_plan") if isinstance(plan.get("raw_plan"), dict) else {}
        z_planes = list(raw_inner.get("z_planes") or [])
    if not z_planes:
        return peeler_result

    out = dict(peeler_result)
    z_map = np.asarray(peeler_result["z_map"], dtype=np.int32).copy()
    h, w = z_map.shape[:2]
    n_planes = len(z_planes)
    colors = [_normalize_hex(str(p.get("swatch_hex") or "#808080")) or "#808080" for p in z_planes]
    pal_lab = np.stack([_hex_to_lab(hx) for hx in colors], axis=0)
    z0_is_bright = float(pal_lab[0, 0]) >= 62.0 or str(z_planes[0].get("anchor_mode", "")) == "backed_window"
    glow_z0_mask = (z_map == 0) if z0_is_bright else np.zeros((h, w), dtype=bool)

    peeler_used_llm = bool((peeler_result.get("peeler_meta") or {}).get("used_llm", False))
    plan_heroes_by_z = (
        _extract_declared_hero_boxes(plan, None, h, w, src_hw=src_hw)
        if not peeler_used_llm
        else {}
    )
    heroes_by_z = plan_heroes_by_z or _extract_declared_hero_boxes(
        plan, peeler_result.get("focal_heroes"), h, w, src_hw=src_hw
    )
    if not heroes_by_z and isinstance(peeler_result.get("peeler_meta"), dict):
        heroes_by_z = _extract_declared_hero_boxes(
            {"peeler_meta": peeler_result["peeler_meta"]}, None, h, w, src_hw=src_hw
        )

    bg_ids: List[int] = []
    if is_framed:
        for i, zp in enumerate(z_planes):
            zi = int(zp.get("z_idx", i))
            toks = _role_tokens(zp.get("role", ""))
            if 0 < zi < n_planes and any(bt in toks for bt in _BACKGROUND_ROLE_TOKENS):
                bg_ids.append(zi)

    z_map = _prune_non_hero_strays_on_hero_planes(
        z_map, None, pal_lab, z_planes, heroes_by_z, is_framed=is_framed, glow_z0_mask=glow_z0_mask
    )
    existing_backing = peeler_result.get("hero_backing_masks")
    if isinstance(existing_backing, dict) and existing_backing:
        backing_masks = existing_backing
    else:
        raw_inner_p = plan.get("raw_plan") if isinstance(plan.get("raw_plan"), dict) else {}
        z_map, backing_masks = _compute_hero_backing_masks(
            z_map,
            z_planes,
            heroes_by_z,
            bg_ids,
            glow_z0_mask,
            is_framed=is_framed,
            object_assemblies=plan.get("object_assemblies") or raw_inner_p.get("object_assemblies"),
            style_profile=str(plan.get("style_profile") or raw_inner_p.get("style_profile") or "classic"),
            diecut_cumulative_aperture_stack=bool(
                plan.get("diecut_cumulative_aperture_stack")
                or raw_inner_p.get("diecut_cumulative_aperture_stack", False)
            ),
            mode=str(plan.get("mode") or raw_inner_p.get("mode") or ("shadowbox_framed" if is_framed else "diecut_ornament")),
        )
    out["z_map"] = z_map
    out["hero_backing_masks"] = backing_masks
    return out


def _encode_jpeg_b64(img_rgb: np.ndarray, max_side: int = 768) -> str:
    """Encode uint8 RGB array as compact base64 JPEG for Gemini spatial grounding."""
    rgb_u8 = _to_uint8_rgb(img_rgb)
    h, w = rgb_u8.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    if scale < 1.0:
        arr = cv2.resize(
            rgb_u8,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        arr = rgb_u8
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_bbox_1000(raw: Any, h: int, w: int) -> Optional[Tuple[int, int, int, int]]:
    """Parse [ymin, xmin, ymax, xmax] normalized to 0..1000 into clamped (y0, x0, y1, x1) pixel coordinates."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    ymin, xmin, ymax, xmax = vals
    if max(vals) <= 1.05 and min(vals) >= -0.05:
        ymin, xmin, ymax, xmax = ymin * 1000.0, xmin * 1000.0, ymax * 1000.0, xmax * 1000.0
    if ymax < ymin:
        ymin, ymax = ymax, ymin
    if xmax < xmin:
        xmin, xmax = xmax, xmin
    y0 = max(0, min(h - 1, int(round(ymin * h / 1000.0))))
    x0 = max(0, min(w - 1, int(round(xmin * w / 1000.0))))
    y1 = max(y0 + 1, min(h, int(round(ymax * h / 1000.0))))
    x1 = max(x0 + 1, min(w, int(round(xmax * w / 1000.0))))
    if (y1 - y0) < 6 or (x1 - x0) < 6:
        return None
    return y0, x0, y1, x1


def _rasterize_polygon_1000(
    poly_raw: Any,
    bbox_px: Optional[Tuple[int, int, int, int]],
    h: int,
    w: int,
) -> Optional[np.ndarray]:
    """Rasterize [[x, y], ...] normalized 0..1000 polygon (falling back to bbox_px) into an HxW bool mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    pts: List[Tuple[int, int]] = []
    if isinstance(poly_raw, (list, tuple)) and len(poly_raw) >= 3:
        raw_pairs: List[Tuple[float, float]] = []
        for item in poly_raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    x_v, y_v = float(item[0]), float(item[1])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x_v) and math.isfinite(y_v):
                    raw_pairs.append((x_v, y_v))
        if len(raw_pairs) >= 3:
            max_c = max(max(abs(a), abs(b)) for a, b in raw_pairs)
            scale = 1000.0 if max_c <= 1.05 else 1.0
            pts = [
                (
                    max(0, min(w - 1, int(round((px * scale) * w / 1000.0)))),
                    max(0, min(h - 1, int(round((py * scale) * h / 1000.0)))),
                )
                for px, py in raw_pairs
            ]
            arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [arr], 1)
            # If the model accidentally swapped (y, x) vs (x, y), compare overlap with bbox_px and pick better alignment
            if bbox_px is not None:
                y0, x0, y1, x1 = bbox_px
                bmask = np.zeros((h, w), dtype=bool)
                bmask[y0:y1, x0:x1] = True
                iou_xy = float(((mask > 0) & bmask).sum()) / max(float(((mask > 0) | bmask).sum()), 1.0)
                if iou_xy < 0.12:
                    pts_sw = [
                        (
                            max(0, min(w - 1, int(round((py * scale) * w / 1000.0)))),
                            max(0, min(h - 1, int(round((px * scale) * h / 1000.0)))),
                        )
                        for px, py in raw_pairs
                    ]
                    mask_sw = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(mask_sw, [np.array(pts_sw, dtype=np.int32).reshape(-1, 1, 2)], 1)
                    iou_yx = float(((mask_sw > 0) & bmask).sum()) / max(float(((mask_sw > 0) | bmask).sum()), 1.0)
                    if iou_yx > iou_xy + 0.15:
                        mask = mask_sw
    if int(mask.sum()) < 24 and bbox_px is not None:
        y0, x0, y1, x1 = bbox_px
        mask[y0:y1, x0:x1] = 1
    return (mask > 0) if int(mask.sum()) >= 24 else None


def _build_peeler_prompt(plan: Dict[str, Any]) -> str:
    """Build structured LayerPeeler spatial grounding prompt for Gemini 4 Vision."""
    z_planes = plan.get("z_planes") or []
    planes_lines = "\n".join(
        f"  - z={int(p.get('z_idx', i))}: role={p.get('role', f'plane_{i}')!r}, "
        f"swatch={p.get('swatch_name', '')} ({p.get('swatch_hex', '')}), "
        f"anchor={p.get('anchor_mode', 'frame_anchored')}"
        for i, p in enumerate(z_planes)
    )
    focal = ", ".join(str(s) for s in (plan.get("focal_subjects") or [])[:6]) or "primary hero silhouette"
    return (
        "You are a precision LayerPeeler spatial decomposition specialist for layered paper-cut shadow boxes.\n"
        "Examine the provided flat cardstock illustration and segment the COMPLETE SOLID SILHOUETTES of every "
        "focal hero object and major depth band so multi-tone shading NEVER splits a single physical object across Z-planes.\n"
        f"Focal subjects: {focal}\n"
        f"Planned Z-planes (back-to-front, z=0 deepest backing .. z={max(0, len(z_planes) - 1)} frontmost):\n"
        f"{planes_lines}\n"
        "RULES:\n"
        "1. For each primary focal hero object (e.g. lighthouse tower+lantern dome+cottage, wolf, cabin, sailboat, tree), "
        "assign ONE coherent foreground target_z_idx matching its planned structural plane. "
        "NEVER include z=0 luminous backdrops, sky cutouts, moons, suns, auroras, or backdrop planes (z<=1) in focal_heroes—list those only in depth_regions.\n"
        "2. Trace its COMPLETE outer silhouette with polygon_1000 (10 to 28 [x, y] points in 0..1000 where x=0 is left, "
        "x=1000 is right, y=0 is top, y=1000 is bottom) AND tight bbox_1000 ([ymin, xmin, ymax, xmax] in 0..1000). "
        "Include dark roofs, lantern domes, shaded sides, and supporting rock/base in the hero polygon so they stay solid!\n"
        "3. Set keep_z0_glow_cutouts=true when the hero contains glowing windows, lantern light, moon, or bright z=0 cutouts.\n"
        "4. Also provide depth_regions for major background/foreground bands (region_kind in 'sky', 'clouds', 'water', 'midground', 'foreground') "
        "so dark foreground cliffs/bushes/fences at the bottom NEVER alias with dark twilight sky at the top.\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "horizon_y_1000": 550,\n'
        '  "focal_heroes": [\n'
        '    {"name": "...", "target_z_idx": 5, "bbox_1000": [ymin, xmin, ymax, xmax], '
        '"polygon_1000": [[x1, y1], ...], "keep_z0_glow_cutouts": true, "anchor_edge": "bottom|left|right|top|floating"}\n'
        "  ],\n"
        '  "depth_regions": [\n'
        '    {"role": "...", "target_z_idx": 1, "region_kind": "sky|clouds|water|midground|foreground", '
        '"bbox_1000": [ymin, xmin, ymax, xmax], "polygon_1000": [[x1, y1], ...]}\n'
        "  ]\n"
        "}"
    )


def _call_gemini_peeler(
    img_rgb: np.ndarray,
    plan: Dict[str, Any],
    api_key: Optional[str],
    transport: Optional[Any] = None,
    timeout: float = 60.0,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Query Gemini 4 Vision for LayerPeeler semantic silhouettes and depth regions."""
    clean_key = (api_key or "").strip()
    if not clean_key and transport is None:
        return None, None
    if clean_key and transport is None:
        _validate_api_key(clean_key)

    prompt_text = _build_peeler_prompt(plan)
    img_b64 = _encode_jpeg_b64(img_rgb, max_side=768)
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt_text},
                {"inlineData": {"mimeType": "image/jpeg", "data": img_b64}},
            ]
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.15,
        },
    }
    headers = {"x-goog-api-key": clean_key or "test-key", "Content-Type": "application/json"}
    cache_key = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16] if clean_key else "mock"
    memo = _PEELER_MODEL_CACHE.get(cache_key) if transport is None else None
    candidates = (
        [memo] + [m for m in CANDIDATE_TEXT_VISION_MODELS if m != memo]
        if memo
        else list(CANDIDATE_TEXT_VISION_MODELS)
    )
    if transport is not None:
        candidates = [CANDIDATE_TEXT_VISION_MODELS[0]]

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
                resp = client.post(url, json=req_payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    raw_text = ""
                    for cand in (data.get("candidates") or []):
                        if not isinstance(cand, dict):
                            continue
                        for part in ((cand.get("content") or {}).get("parts") or []):
                            if isinstance(part, dict) and part.get("text") and not part.get("thought"):
                                raw_text += str(part["text"])
                    if raw_text.strip():
                        parsed = _extract_json_object(raw_text)
                        if transport is None:
                            _PEELER_MODEL_CACHE[cache_key] = model_name
                        return parsed, model_name
                if resp.status_code in (400, 404):
                    continue
                break
    except Exception:
        return None, None
    return None, None


def _refine_hero_silhouette(
    interior_rgb: np.ndarray,
    raw_z_map: np.ndarray,
    poly_mask: np.ndarray,
    target_z: int,
    bg_plane_ids: Sequence[int],
    glow_z0_mask: np.ndarray,
    keep_z0_glow: bool,
    high_contrast_z0: bool = False,
    pal_lab: Optional[np.ndarray] = None,
    eff_ppm: float = 5.0,
    diecut_void_mask: Optional[np.ndarray] = None,
    is_lacy_hero: bool = False,
    hero_name: str = "",
    hero_role: str = "",
    is_framed: bool = True,
    bypass_mullion_merge: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Snap coarse semantic hero polygon to exact painted color edges via GrabCut + exterior sky exclusion."""
    h, w = poly_mask.shape
    ys, xs = np.where(poly_mask)
    if len(ys) < 24:
        return poly_mask.copy(), np.zeros((h, w), dtype=bool)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    pad = max(12, int(round(0.14 * max(bh, bw))))
    cy0, cy1 = max(0, y0 - pad), min(h, y1 + pad)
    cx0, cx1 = max(0, x0 - pad), min(w, x1 + pad)

    crop_rgb = interior_rgb[cy0:cy1, cx0:cx1]
    crop_poly = poly_mask[cy0:cy1, cx0:cx1]
    crop_z = raw_z_map[cy0:cy1, cx0:cx1]
    crop_void = (
        diecut_void_mask[cy0:cy1, cx0:cx1]
        if (diecut_void_mask is not None and diecut_void_mask.shape == (h, w))
        else np.zeros_like(crop_poly, dtype=bool)
    )
    ch, cw = crop_poly.shape

    # Identify exterior background pixels: colors in bg_plane_ids (strictly < target_z) connected to the crop exterior
    bg_set = {int(b) for b in bg_plane_ids if int(b) < int(target_z)}
    if bg_set:
        bg_color_mask = np.isin(crop_z, list(bg_set))
    else:
        bg_color_mask = np.zeros((ch, cw), dtype=bool)

    # Also detect exterior sky/background colors touching the outer collar around poly_mask
    collar_r = max(3, int(round(0.05 * min(bh, bw))))
    k_col = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * collar_r + 1, 2 * collar_r + 1))
    outer_collar = (cv2.dilate(crop_poly.astype(np.uint8), k_col) > 0) & (~crop_poly)
    if outer_collar.any():
        vals, cnts = np.unique(crop_z[outer_collar], return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            if int(v) < int(target_z) and int(v) != 0 and float(c) / float(outer_collar.sum()) >= 0.14:
                bg_set.add(int(v))
        bg_color_mask = np.isin(crop_z, list(bg_set)) if bg_set else bg_color_mask

    # Flood-fill background-colored pixels starting strictly from outside poly_mask so enclosed dark roofs/walls stay FG!
    # Close 1px pinhole breaks along the hero's own outer rim inside crop_poly as a flood-barrier so thin dome crown ribs
    # (e.g. patterned balloon domes) don't leak exterior cloud flood-fill and chop the balloon top flat!
    ext_bg_connected = np.zeros((ch, cw), dtype=bool)
    if bg_color_mask.any():
        own_rim_barrier = (cv2.morphologyEx((crop_poly & (crop_z == int(target_z))).astype(np.uint8), cv2.MORPH_CLOSE, _K3) > 0) & crop_poly
        flood_bg_mask = bg_color_mask & (~own_rim_barrier)
        n_cc, lbls = cv2.connectedComponents(flood_bg_mask.astype(np.uint8), connectivity=4)
        outside_seeds = (~crop_poly) & flood_bg_mask
        if outside_seeds.any():
            seed_lbls = np.unique(lbls[outside_seeds])
            seed_lbls = seed_lbls[seed_lbls > 0]
            if len(seed_lbls) > 0:
                ext_bg_connected = np.isin(lbls, seed_lbls)

    # Restrict exterior-connected background trimming:
    # - Always trim exterior bg in the outer polygon margin band (crop_poly & ~eroded_core).
    # - Inside eroded_core, ONLY carve exterior-connected bg pixels whose background plane is non-dark (L* >= 40)
    #   and well-separated (Delta-E >= 20) from all foreground planes (e.g. bright sunset sky shining cleanly between
    #   a sailboat's jib and mainsail, or golden moonlight between a wolf's legs!). Never carve dark shadow-colliding
    #   sky hues (L* < 40 or Delta-E < 20 to a foreground plane) out of eroded_core so two-tone shaded heroes stay solid!
    er_r = max(2, min(10, int(round(0.06 * min(bh, bw)))))
    dil_r = max(4, min(18, int(round(0.10 * min(bh, bw)))))
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_r + 1, 2 * er_r + 1))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))

    clear_open_bg = np.zeros((ch, cw), dtype=bool)
    if ext_bg_connected.any() and pal_lab is not None:
        fg_ids = [kz for kz in range(int(target_z), len(pal_lab))]
        safe_open_planes = []
        for b_id in bg_set:
            if not (0 <= b_id < len(pal_lab)):
                continue
            b_l = float(pal_lab[b_id, 0])
            min_fg_de = min((float(np.linalg.norm(pal_lab[b_id] - pal_lab[f])) for f in fg_ids), default=50.0)
            if (b_id == 0) or (b_l >= 40.0 and min_fg_de >= 20.0) or (b_l >= 18.0 and min_fg_de >= 28.0):
                safe_open_planes.append(b_id)
        if safe_open_planes:
            clear_open_bg = ext_bg_connected & np.isin(crop_z, safe_open_planes)

    own_raw_crop = (crop_z == int(target_z)) & (~crop_void)
    own_in_poly_init = crop_poly & own_raw_crop
    if is_lacy_hero and own_raw_crop.any() and own_in_poly_init.any():
        # Preserve complete connected snowflake/starburst/antler spokes when a coarse VLM polygon_1000 clips 1 spoke tip!
        n_oc_l, oc_lbl_l, oc_st_l, _ = cv2.connectedComponentsWithStats(own_raw_crop.astype(np.uint8), connectivity=8)
        own_full_cc = np.zeros_like(own_in_poly_init)
        for oc_i in range(1, n_oc_l):
            c_m = oc_lbl_l == oc_i
            c_a = int(oc_st_l[oc_i, cv2.CC_STAT_AREA])
            if int((c_m & crop_poly).sum()) >= max(16, int(0.25 * float(c_a))):
                own_full_cc |= c_m
        if own_full_cc.any():
            own_in_poly_init = own_full_cc
    # Also exclude flat-painted high-contrast lower midground/background concavity bays (crop_z < target_z, L* >= 32 or
    # non-shadow-colliding bg_set, Delta-E >= 24 from target_z) that sit inside convexHull(own_in_poly_init) outside
    # binary_fill_holes(own_in_poly_init) (e.g. trees/snow between open legs or sky inside bow V-notches/spokes) so
    # eroded_core never fuses them, without amputating two-tone shaded hero walls/domes outside own_in_poly_init's hull!
    if pal_lab is not None and 0 <= int(target_z) < len(pal_lab) and int(own_in_poly_init.sum()) >= 24:
        own_filled_init = binary_fill_holes(own_in_poly_init)
        own_hull_u8 = np.zeros((ch, cw), dtype=np.uint8)
        ys_own, xs_own = np.nonzero(own_in_poly_init)
        if ys_own.size >= 3:
            pts_own = np.column_stack((xs_own, ys_own)).astype(np.int32)
            hull_pts = cv2.convexHull(pts_own)
            if hull_pts is not None and len(hull_pts) >= 3:
                cv2.fillConvexPoly(own_hull_u8, hull_pts[:, 0, :], 1)
        own_concavity = (own_hull_u8 > 0) & (~own_filled_init)
        if own_concavity.any():
            fg_ids_lo = [kz for kz in range(int(target_z), len(pal_lab))]
            crop_lab_init = rgb_to_true_lab(crop_rgb).astype(np.float32)
            d_tgt_init = np.linalg.norm(crop_lab_init - pal_lab[int(target_z)][None, None, :], axis=2)
            open_contrast_cand = np.zeros((ch, cw), dtype=bool)
            for lo_z in range(0, int(target_z)):
                de_lo_tgt = float(np.linalg.norm(pal_lab[lo_z] - pal_lab[int(target_z)]))
                min_fg_de_lo = min(
                    (float(np.linalg.norm(pal_lab[lo_z] - pal_lab[f])) for f in fg_ids_lo),
                    default=de_lo_tgt,
                )
                lo_l = float(pal_lab[lo_z, 0])
                is_dark_sky_bg = bool((lo_z == 0 or (lo_z in bg_set and lo_l >= 18.0)) and min_fg_de_lo >= 28.0)
                if lo_l < 32.0 and not is_dark_sky_bg:
                    continue
                if de_lo_tgt < 24.0:
                    continue
                cz_m = crop_poly & (~own_filled_init) & (crop_z == lo_z) & (~crop_void)
                if not cz_m.any():
                    continue
                d_lo = np.linalg.norm(crop_lab_init - pal_lab[lo_z][None, None, :], axis=2)
                open_contrast_cand |= cz_m & (d_lo <= 14.0) & (d_tgt_init >= d_lo + 14.0)
            if open_contrast_cand.any():
                n_oc, oclbl, ocst, _ = cv2.connectedComponentsWithStats(open_contrast_cand.astype(np.uint8), connectivity=8)
                for ocid in range(1, n_oc):
                    oc_area = int(ocst[ocid, cv2.CC_STAT_AREA])
                    if oc_area < 20:
                        continue
                    oc_comp = oclbl == ocid
                    if int((oc_comp & own_concavity).sum()) >= max(8, int(0.25 * float(oc_area))):
                        clear_open_bg |= oc_comp
    # Detect large deliberate enclosed interior cutouts inside ornamental medallions/baubles (e.g. 4-point star
    # cutout in a gold ornament) or recessed firebox/hearth archways enclosing a z=0 luminous fire so GrabCut's
    # eroded_core force-fill never seals them solid!
    enclosed_intent_open = np.zeros((ch, cw), dtype=bool)
    hn_low = f"{hero_name} {hero_role}".lower()
    is_firebox_ctx = any(tok in hn_low for tok in ("firebox", "hearth", "fireplace"))
    is_ornament_ctx = any(tok in hn_low for tok in ("bauble", "ornament", "medallion", "wreath"))
    if is_framed and bg_color_mask.any() and pal_lab is not None and (is_firebox_ctx or is_ornament_ctx):
        enc_bg_cand = bg_color_mask & crop_poly & (~ext_bg_connected) & (~crop_void)
        if enc_bg_cand.any():
            p2_c = max(float(eff_ppm) * float(eff_ppm), 1e-6)
            poly_area_c = max(1.0, float((crop_poly & (~crop_void)).sum()))
            r_in_ring = max(2, int(round(1.2 * float(eff_ppm))))
            k_in_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in_ring + 1, 2 * r_in_ring + 1))
            poly_inner_ring = cv2.erode(crop_poly.astype(np.uint8), k_in_ring) > 0
            crop_glow_m = glow_z0_mask[cy0:cy1, cx0:cx1] if (glow_z0_mask is not None and glow_z0_mask.shape == (h, w)) else np.zeros((ch, cw), dtype=bool)
            n_eb, eblbl, ebst, _ = cv2.connectedComponentsWithStats(enc_bg_cand.astype(np.uint8), connectivity=8)
            for ebid in range(1, n_eb):
                eb_px = int(ebst[ebid, cv2.CC_STAT_AREA])
                eb_mm2 = float(eb_px) / p2_c
                if eb_mm2 < (25.0 if is_firebox_ctx else 3.2):
                    continue
                eb_m = eblbl == ebid
                if is_ornament_ctx and not is_firebox_ctx:
                    if (eb_m & (~poly_inner_ring)).any():
                        continue
                    eb_frac = float(eb_px) / poly_area_c
                    if not (0.003 <= eb_frac <= 0.45):
                        continue
                eb_vals = crop_z[eb_m]
                dom_eb = int(np.bincount(eb_vals).argmax()) if eb_vals.size > 0 else 0
                if not (0 <= dom_eb < len(pal_lab)) or dom_eb == int(target_z):
                    continue
                de_eb = float(np.linalg.norm(pal_lab[dom_eb] - pal_lab[int(target_z)]))
                if de_eb < (24.0 if is_firebox_ctx else 30.0):
                    continue
                eb_bbox = (int(ebst[ebid, cv2.CC_STAT_LEFT]), int(ebst[ebid, cv2.CC_STAT_TOP]), int(ebst[ebid, cv2.CC_STAT_WIDTH]), int(ebst[ebid, cv2.CC_STAT_HEIGHT]))
                if _inscribed_width_mm(eb_m, eff_ppm, bbox=eb_bbox) < (2.5 if is_firebox_ctx else 1.35):
                    continue
                if is_firebox_ctx:
                    eb_dil = cv2.dilate(eb_m.astype(np.uint8), _K5) > 0
                    if keep_z0_glow and crop_glow_m.any() and not (eb_dil & crop_glow_m).any() and eb_mm2 < 60.0:
                        continue
                enclosed_intent_open |= eb_m

    if is_lacy_hero and int(own_in_poly_init.sum()) >= 24:
        # For spoked/lacy heroes (6-point snowflakes, starbursts, filigree), NEVER force the solid coarse polygon's
        # eroded_core as GC_FGD — seed strictly from actual target_z pixels so concave V-valleys never melt into hexagons!
        eroded_core = own_in_poly_init & (~enclosed_intent_open)
        rim_bg_trim = (ext_bg_connected & (~own_in_poly_init)) | clear_open_bg | crop_void | enclosed_intent_open
        sure_fg = eroded_core
        prob_fg = own_in_poly_init & (~enclosed_intent_open)
    else:
        eroded_core = (cv2.erode(crop_poly.astype(np.uint8), k_er) > 0) & (~clear_open_bg) & (~crop_void) & (~enclosed_intent_open)
        rim_bg_trim = (ext_bg_connected & (~eroded_core)) | clear_open_bg | crop_void | enclosed_intent_open
        sure_fg = eroded_core
        prob_fg = crop_poly & (~rim_bg_trim)
    outside_dil = ~(cv2.dilate(crop_poly.astype(np.uint8), k_dil) > 0)
    sure_bg = outside_dil | (ext_bg_connected & (~crop_poly)) | clear_open_bg | crop_void | enclosed_intent_open

    refined_crop = prob_fg.copy()
    if (not is_lacy_hero) and int(sure_fg.sum()) >= 16 and int(sure_bg.sum()) >= 16 and ch >= 16 and cw >= 16:
        gc_mask = np.full((ch, cw), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[crop_poly] = cv2.GC_PR_FGD
        gc_mask[sure_bg] = cv2.GC_BGD
        gc_mask[rim_bg_trim] = cv2.GC_PR_BGD
        gc_mask[crop_void] = cv2.GC_BGD
        gc_mask[sure_fg] = cv2.GC_FGD
        # Protect pixels already snapped to target_z inside poly_mask as sure foreground
        own_in_poly = own_in_poly_init
        if int(own_in_poly.sum()) >= 12:
            gc_mask[own_in_poly] = cv2.GC_FGD
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        try:
            cv2.grabCut(
                cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                4,
                cv2.GC_INIT_WITH_MASK,
            )
            gc_fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) & (~crop_void)
            # Keep GrabCut result only if it preserves strong support of the semantic polygon core (>= 65%)
            core_kept = float((gc_fg & eroded_core).sum()) / max(float(eroded_core.sum()), 1.0)
            ratio = float(gc_fg.sum()) / max(float((crop_poly & (~crop_void)).sum()), 1.0)
            if 0.55 <= ratio <= 1.35 and core_kept >= 0.80:
                refined_crop = gc_fg | eroded_core
        except cv2.error:
            refined_crop = prob_fg.copy()

    # Keep contiguous components that overlap the original semantic polygon significantly; discard detached specks
    refined_crop &= ~crop_void
    n_c, clbl, cstats, _ = cv2.connectedComponentsWithStats(refined_crop.astype(np.uint8), connectivity=8)
    clean_crop = np.zeros((ch, cw), dtype=bool)
    if n_c > 1:
        comp_rows = []
        for cid in range(1, n_c):
            cm = clbl == cid
            ov = int((cm & crop_poly).sum())
            area = int(cstats[cid, cv2.CC_STAT_AREA])
            if ov >= max(16, int(0.10 * area)):
                comp_rows.append((ov, area, cid))
        comp_rows.sort(reverse=True)
        if comp_rows:
            top_area = comp_rows[0][1]
            for ov, area, cid in comp_rows:
                if area >= max(36, int(0.08 * top_area)):
                    clean_crop |= (clbl == cid)
    poly_non_void = crop_poly & (~crop_void)
    if int(clean_crop.sum()) < max(24, int(0.20 * poly_non_void.sum())):
        clean_crop = prob_fg if int(prob_fg.sum()) >= max(24, int(0.25 * poly_non_void.sum())) else poly_non_void

    # Fill ONLY tiny noise pinholes (<= 60 px) or sky-color-colliding cavities (Delta-E < 22 with hero swatch);
    # PRESERVE deliberate high-contrast open background gaps, lacy/spoked hero cutouts, AND die-cut enclosed #FFFFFF sky pockets!
    eff_lacy = bool(is_lacy_hero or _mask_raw_solidity(clean_crop) <= 0.65)
    solid_crop = clean_crop.copy()
    if not eff_lacy:
        filled_all = binary_fill_holes(clean_crop)
        holes_crop = filled_all & (~clean_crop)
        if holes_crop.any():
            hero_lab_vec = pal_lab[int(target_z)] if (pal_lab is not None and 0 <= int(target_z) < len(pal_lab)) else None
            nh, hlbl, hstats, _ = cv2.connectedComponentsWithStats(holes_crop.astype(np.uint8), connectivity=4)
            min_contr_hole_px = max(16, int(round(1.5 * float(eff_ppm) * float(eff_ppm))))
            for hid in range(1, nh):
                hm_c = hlbl == hid
                h_area = int(hstats[hid, cv2.CC_STAT_AREA])
                if crop_void.any() and float((hm_c & crop_void).sum()) >= 0.35 * float(max(h_area, 1)):
                    # Enclosed pure-white #FFFFFF die-cut sky pocket -> NEVER fill with hero cardstock!
                    continue
                if h_area <= 36:
                    solid_crop |= hm_c
                    continue
                # Check whether this hole's raw plane color is a high-contrast intentional background gap
                # OR a contrasting foreground/lower swatch feature inside a multi-color hero (face, windows, beard)!
                hz_vals = crop_z[hm_c]
                dom_hz = int(np.bincount(hz_vals).argmax()) if hz_vals.size > 0 else 0
                if dom_hz == 0:
                    # Intentional z=0 glowing window or bright sky gap -> leave open!
                    continue
                if hero_lab_vec is not None and pal_lab is not None and 0 <= dom_hz < len(pal_lab):
                    de_h = float(np.linalg.norm(pal_lab[dom_hz] - hero_lab_vec))
                    dom_frac = float((hz_vals == dom_hz).mean()) if hz_vals.size > 0 else 0.0
                    if de_h >= 24.0 and dom_hz in bg_set:
                        continue
                    if (
                        dom_hz != int(target_z)
                        and de_h >= 18.0
                        and h_area >= min_contr_hole_px
                        and dom_frac >= 0.55
                        and (dom_hz not in bg_set or dom_hz > int(target_z))
                    ):
                        continue
                if enclosed_intent_open.any() and float((hm_c & enclosed_intent_open).sum()) >= 0.35 * float(max(h_area, 1)):
                    continue
                if h_area <= 60:
                    solid_crop |= hm_c
                    continue
                solid_crop |= hm_c
        # Gently smooth jagged 1px GrabCut boundary noise without leaking into die-cut white sky pockets
        solid_crop = (cv2.morphologyEx(solid_crop.astype(np.uint8), cv2.MORPH_CLOSE, _K3) > 0) & (~crop_void) & (~enclosed_intent_open)
    else:
        solid_crop = solid_crop & (~crop_void) & (~enclosed_intent_open)

    solid_full = np.zeros((h, w), dtype=bool)
    solid_full[cy0:cy1, cx0:cx1] = solid_crop

    # Preserve crisp enclosed z=0 glowing cutouts (windows, lantern glass, or high-contrast negative-space gaps
    # such as golden moonlight shining cleanly between a wolf's standing legs!), uniting sub-cuttable mullion splits!
    glow_full = np.zeros((h, w), dtype=bool)
    if (keep_z0_glow or high_contrast_z0) and glow_z0_mask.any():
        inner_core = cv2.erode(solid_full.astype(np.uint8), _K3) > 0
        cand_glow = glow_z0_mask & inner_core
        if cand_glow.any() and float(cand_glow.sum()) <= 0.30 * max(float(solid_full.sum()), 1.0):
            r_hs = max(2, int(round(2.0 * float(eff_ppm))))
            k_hs = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_hs + 1, 2 * r_hs + 1))
            hero_safe_core = cv2.erode(solid_full.astype(np.uint8), k_hs, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            if bypass_mullion_merge:
                min_pane_px = max(12, int(round(2.0 * float(eff_ppm) * float(eff_ppm))))
                n_gp, glbl, gstats, _ = cv2.connectedComponentsWithStats(cand_glow.astype(np.uint8), connectivity=8)
                kept_g = np.zeros_like(cand_glow, dtype=bool)
                for gid in range(1, n_gp):
                    if int(gstats[gid, cv2.CC_STAT_AREA]) >= min_pane_px:
                        kept_g |= (glbl == gid)
                glow_full = kept_g
            else:
                glow_full = _merge_mullion_split_glow_windows(
                    cand_glow, inner_core, eff_ppm, min_w_mm=1.9, min_area_mm2=5.5, close_safe_core=hero_safe_core
                )

    return solid_full, glow_full


def _reassign_disconnected_lower_sky_components(
    z_map: np.ndarray,
    dists_raw: np.ndarray,
    pal_lab: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    sky_plane_ids: Sequence[int],
    *,
    exclude_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Reassign lower-canvas sky-plane components disconnected from upper sky to closest non-sky structural plane."""
    h, _ = z_map.shape
    n_planes = len(z_planes)
    if n_planes < 3:
        return z_map, {}

    sky_ids: set[int] = {
        int(zi) for zi in (sky_plane_ids or ())
        if 0 < int(zi) < n_planes and not bool(z_planes[int(zi)].get("allow_multipiece", False))
    }
    if (
        n_planes >= 5
        and not bool(z_planes[1].get("allow_multipiece", False))
        and not _is_centered_hero_plane(z_planes[1])
        and str(z_planes[1].get("anchor_mode", "")).strip().lower() != "backed_window"
    ):
        z1_toks = _role_tokens(z_planes[1].get("role", ""))
        if not any(nt in z1_toks for nt in _NON_SKY_BASE_ROLE_TOKENS):
            sky_ids.add(1)
    if not sky_ids:
        return z_map, {}

    max_sky_z = max(sky_ids)
    cand_planes = [
        kz for kz in range(max_sky_z + 1, n_planes)
        if not bool(z_planes[kz].get("allow_multipiece", False))
        and not _is_centered_hero_plane(z_planes[kz])
    ]
    if not cand_planes:
        return z_map, {}

    out = z_map.copy()
    reassigned_by_z: Dict[int, np.ndarray] = {}
    top_band_h = max(1, int(round(0.25 * h)))
    min_y_thr = 0.35 * float(h)
    mean_y_thr = 0.45 * float(h)

    for z_s in sorted(sky_ids):
        mk = out == z_s
        if not mk.any():
            continue
        l_src = float(pal_lab[z_s, 0])
        n_cc, lbls, stats, centroids = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            y_min = int(stats[cid, cv2.CC_STAT_TOP])
            mean_y = float(centroids[cid][1])
            if y_min < min_y_thr or mean_y < mean_y_thr:
                continue
            comp = lbls == cid
            if bool(comp[:top_band_h, :].any()):
                continue
            target_px = (comp & (~exclude_mask)) if exclude_mask is not None else comp
            if not target_px.any():
                continue
            ring = (cv2.dilate(comp.astype(np.uint8), _K3) > 0) & (~comp)
            ring_vals = out[ring] if ring.any() else np.empty(0, dtype=np.int32)
            ring_total = float(max(ring_vals.size, 1))
            best_z = min(
                cand_planes,
                key=lambda kz: (
                    float(dists_raw[target_px, kz].mean())
                    + 0.5 * abs(l_src - float(pal_lab[kz, 0]))
                    - (10.0 * float((ring_vals == kz).sum()) / ring_total if ring_vals.size > 0 else 0.0)
                ),
            )
            # Preserve deliberate crisp architectural openings / dark recessed cavities (e.g. Midnight Navy firebox)
            # when the region is substantial (>= 0.8% canvas), tightly matches z_s, and contrasts sharply against best_z!
            canvas_px = float(max(1, h * z_map.shape[1]))
            if float(target_px.sum()) / canvas_px >= 0.008:
                d_src = float(dists_raw[target_px, z_s].mean())
                d_best = float(dists_raw[target_px, best_z].mean())
                if d_src <= 14.0 and d_best >= max(24.0, d_src + 15.0):
                    continue
            out[target_px] = best_z
            if best_z in reassigned_by_z:
                reassigned_by_z[best_z] |= target_px
            else:
                reassigned_by_z[best_z] = target_px.copy()

    return out, reassigned_by_z


def _offline_spatial_disambiguate(
    z_map: np.ndarray,
    dists_raw: np.ndarray,
    pal_lab: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    *,
    is_framed: bool = True,
    declared_heroes_by_z: Optional[Dict[int, List[Dict[str, Any]]]] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray]:
    """Deterministic spatial-coherence disambiguator and fallback hero detector when Gemini API key is absent."""
    h, w = z_map.shape
    n = len(pal_lab)
    out = z_map.copy()
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    y_grid = np.broadcast_to(y_norm, (h, w))

    if is_framed:
        # Fix close-color back-sky vs foreground aliasing using top-vs-bottom edge connectivity
        for z_far in range(1, max(1, n - 1)):
            for z_near in range(z_far + 1, n):
                if z_near < len(z_planes) and (
                    bool(z_planes[z_near].get("allow_multipiece", False))
                    or _is_centered_hero_plane(z_planes[z_near])
                ):
                    continue
                de_pair = float(np.linalg.norm(pal_lab[z_far] - pal_lab[z_near]))
                if de_pair >= 24.0:
                    continue
                far_m = out == z_far
                if not far_m.any():
                    continue
                n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(far_m.astype(np.uint8), connectivity=8)
                for cid in range(1, n_cc):
                    comp = lbls == cid
                    touches_top = bool(comp[0, :].any())
                    touches_bot = bool(comp[-1, :].any())
                    mean_y = float(y_grid[comp].mean())
                    # If a component is anchored at the bottom (and not the top sky) and within Lab tolerance of z_near,
                    # lift it to foreground z_near instead of letting it sink behind midground oceans/clouds!
                    if (touches_bot and not touches_top) or (not touches_top and mean_y >= 0.68):
                        d_far = float(dists_raw[comp, z_far].mean())
                        d_near = float(dists_raw[comp, z_near].mean())
                        if d_near <= d_far + 18.0:
                            out[comp] = z_near

        # Prevent sky-swatch reuse in lower midground/foreground (e.g. dark navy night-sky swatches inside midground trees)
        offline_sky_ids: set[int] = set()
        for i, zp in enumerate(z_planes):
            r_low = str(zp.get("role", "")).lower()
            zi = int(zp.get("z_idx", i))
            if 0 < zi < n and any(tok in r_low for tok in ("sky", "cloud")):
                offline_sky_ids.add(zi)
        out, _ = _reassign_disconnected_lower_sky_components(
            out, dists_raw, pal_lab, z_planes, sorted(offline_sky_ids)
        )

    # Build deterministic reference depth map (horizon gradient blended with cleaned z-order)
    z_norm = out.astype(np.float32) / max(float(n - 1), 1.0)
    # Exclude z=0 glow holes when constructing smooth reference depth
    z0_mask = out == 0
    if z0_mask.any() and (~z0_mask).any():
        _, idx_nn = distance_transform_edt(z0_mask, return_indices=True)
        z_filled = np.where(z0_mask, z_norm[idx_nn[0], idx_nn[1]], z_norm)
    else:
        z_filled = z_norm
    ref_depth = np.clip(0.55 * z_filled + 0.45 * y_grid, 0.0, 1.0).astype(np.float32)

    # Extract up to 2 salient mid/foreground structural hero components for downstream integrity checks
    heroes: List[Dict[str, Any]] = []
    min_hero_z = max(2, n - 3)
    for kz in range(n - 1, min_hero_z - 1, -1):
        role = str(z_planes[kz].get("role", f"plane_{kz}")) if kz < len(z_planes) else f"plane_{kz}"
        if z_planes[kz].get("allow_multipiece", False):
            continue
        mk = out == kz
        if float(mk.mean()) < 0.025 or float(mk.mean()) > 0.65:
            continue
        is_ch = kz < len(z_planes) and _is_centered_hero_plane(z_planes[kz])
        decl_entries = (declared_heroes_by_z or {}).get(kz) or []
        decl_boxes = [e["bbox_px"] for e in decl_entries if e.get("bbox_px") is not None]
        best_comp, best_cid = select_hero_aware_cc(mk, decl_boxes, is_centered_hero=is_ch)
        if best_cid <= 0:
            continue
        area_frac = float(best_comp.sum()) / float(h * w)
        if area_frac < 0.02:
            continue
        borders_touched = (
            int(bool(best_comp[0, :].any()))
            + int(bool(best_comp[-1, :].any()))
            + int(bool(best_comp[:, 0].any()))
            + int(bool(best_comp[:, -1].any()))
        )
        filled_comp = binary_fill_holes(best_comp)
        hole_added_frac = float((filled_comp & (~best_comp)).sum()) / float(h * w)
        is_perimeter_enclosing = bool(borders_touched >= 3 or hole_added_frac > 0.15)
        if is_perimeter_enclosing:
            if hole_added_frac > 0.15:
                # Border-hugging perimeter frame/eave layer enclosing a >15% canvas courtyard/alley:
                # NEVER flood the enclosed interior with binary_fill_holes! Scope to declared hero
                # boxes on this plane if present; otherwise skip this framing border as a focal hero.
                for de in decl_entries:
                    bb = de.get("bbox_px")
                    if not bb or len(bb) != 4:
                        continue
                    by0, bx0, by1, bx1 = [int(v) for v in bb]
                    sub_m = np.zeros((h, w), dtype=bool)
                    sub_m[by0:by1, bx0:bx1] = mk[by0:by1, bx0:bx1]
                    if float(sub_m.sum()) / float(h * w) < 0.015:
                        continue
                    sc_m, sc_id = select_hero_aware_cc(sub_m, None, is_centered_hero=is_ch)
                    if sc_id <= 0 or float(sc_m.sum()) / float(h * w) < 0.015:
                        continue
                    sc_borders = (
                        int(bool(sc_m[0, :].any()))
                        + int(bool(sc_m[-1, :].any()))
                        + int(bool(sc_m[:, 0].any()))
                        + int(bool(sc_m[:, -1].any()))
                    )
                    sc_lacy = _is_lacy_or_spoked_hero(de.get("name", ""), role, sc_m)
                    sc_filled = sc_m if sc_lacy else binary_fill_holes(sc_m)
                    sc_add = float((sc_filled & (~sc_m)).sum()) / float(h * w)
                    hm_sub = sc_m if (sc_lacy or sc_borders >= 3 or sc_add > 0.08) else sc_filled
                    ys_s, xs_s = np.where(hm_sub)
                    heroes.append({
                        "name": str(de.get("name") or role).replace("_", " "),
                        "target_z_idx": int(kz),
                        "bbox_px": [int(ys_s.min()), int(xs_s.min()), int(ys_s.max()) + 1, int(xs_s.max()) + 1],
                        "mask": hm_sub,
                        "glow_mask": (out == 0) & hm_sub,
                        "anchor_edge": "bottom" if bool(hm_sub[-1, :].any()) else "frame",
                    })
                    if len(heroes) >= 2:
                        break
                if len(heroes) >= 2:
                    break
                continue
            hm = best_comp
        else:
            hm = best_comp if _is_lacy_or_spoked_hero(role, role, best_comp) else filled_comp
        ys, xs = np.where(hm)
        heroes.append({
            "name": role.replace("_", " "),
            "target_z_idx": int(kz),
            "bbox_px": [int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1],
            "mask": hm,
            "glow_mask": (out == 0) & hm,
            "anchor_edge": "bottom" if bool(hm[-1, :].any()) else "frame",
        })
        if len(heroes) >= 2:
            break

    return out, heroes, ref_depth


def peel_semantic_depth_map(
    adapted_rgb: np.ndarray,
    plan: Dict[str, Any],
    *,
    api_key: Optional[str] = None,
    transport: Optional[Any] = None,
    is_framed: bool = True,
    fg_mask: Optional[np.ndarray] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Peel focal objects and depth regions into a coherent discrete Z-map, focal hero masks, and depth map."""
    rgb_u8 = _to_uint8_rgb(adapted_rgb)
    h, w = rgb_u8.shape[:2]
    z_planes = list(plan.get("z_planes") or [])
    raw_inner = plan.get("raw_plan") if isinstance(plan.get("raw_plan"), dict) else {}
    if not z_planes:
        z_planes = list(raw_inner.get("z_planes") or [])
    if not z_planes:
        raise ValueError("plan must contain non-empty z_planes for semantic layer peeling.")
    eff_style_profile = str(plan.get("style_profile") or raw_inner.get("style_profile") or "classic").strip().lower()

    n_planes = len(z_planes)
    colors = [_normalize_hex(str(p.get("swatch_hex") or "#808080")) or "#808080" for p in z_planes]
    pal_lab = np.stack([_hex_to_lab(hx) for hx in colors], axis=0)

    lab_raw = rgb_to_true_lab(rgb_u8).astype(np.float32)
    dists_raw = np.linalg.norm(lab_raw[:, :, None, :] - pal_lab[None, None, :, :], axis=3)
    raw_z_map = np.argmin(dists_raw, axis=2).astype(np.int32)
    mean_snap_de = float(dists_raw.min(axis=2).mean())

    eff_ppm = _estimate_px_per_mm(h, w, plan)
    diecut_void = (
        _detect_diecut_white_void_mask(lab_raw, eff_ppm, fg_mask=fg_mask)
        if not is_framed
        else np.zeros((h, w), dtype=bool)
    )
    eff_fg_mask = (~diecut_void) if diecut_void.any() else fg_mask

    z0_is_bright = float(pal_lab[0, 0]) >= 62.0 or str(z_planes[0].get("anchor_mode", "")) == "backed_window"
    glow_z0_mask = (raw_z_map == 0) & (dists_raw[:, :, 0] <= 18.0) if z0_is_bright else np.zeros((h, w), dtype=bool)
    luminous_win_open = extract_luminous_z0_openings(
        lab_raw, dists_raw, raw_z_map, pal_lab, z_planes, eff_ppm, fg_mask=eff_fg_mask
    )
    if luminous_win_open.any():
        glow_z0_mask = glow_z0_mask | luminous_win_open

    manifest, model_used = _call_gemini_peeler(
        rgb_u8, plan, api_key=api_key, transport=transport, timeout=timeout
    )

    if manifest is None:
        plan_heroes_by_z = _extract_declared_hero_boxes(plan, None, h, w)
        z_map, heroes, ref_depth = _offline_spatial_disambiguate(
            raw_z_map,
            dists_raw,
            pal_lab,
            z_planes,
            is_framed=is_framed,
            declared_heroes_by_z=plan_heroes_by_z,
        )
        if luminous_win_open.any():
            z_map = np.where(luminous_win_open, 0, z_map)
        offline_bg_ids: List[int] = []
        if is_framed:
            for i, zp in enumerate(z_planes):
                zi = int(zp.get("z_idx", i))
                toks = _role_tokens(zp.get("role", ""))
                if 0 < zi < n_planes and any(bt in toks for bt in _BACKGROUND_ROLE_TOKENS):
                    offline_bg_ids.append(zi)
        eff_heroes_by_z = plan_heroes_by_z or _extract_declared_hero_boxes(plan, heroes, h, w)
        z_map = _prune_non_hero_strays_on_hero_planes(
            z_map, dists_raw, pal_lab, z_planes, eff_heroes_by_z, is_framed=is_framed, glow_z0_mask=glow_z0_mask
        )
        plan_mode_val = str(plan.get("mode") or raw_inner.get("mode") or ("shadowbox_framed" if is_framed else "diecut_ornament")).strip()
        plan_assemblies = plan.get("object_assemblies") or raw_inner.get("object_assemblies")
        plan_cum_stack = bool(
            plan.get("diecut_cumulative_aperture_stack")
            or raw_inner.get("diecut_cumulative_aperture_stack", False)
        )
        z_map, hero_backing_masks = _compute_hero_backing_masks(
            z_map,
            z_planes,
            eff_heroes_by_z,
            offline_bg_ids,
            glow_z0_mask,
            is_framed=is_framed,
            object_assemblies=plan_assemblies,
            style_profile=eff_style_profile,
            diecut_cumulative_aperture_stack=plan_cum_stack,
            mode=plan_mode_val,
            adapted_rgb=rgb_u8,
            fg_mask=eff_fg_mask,
            ppm=eff_ppm,
        )
        if luminous_win_open.any():
            z_map = np.where(luminous_win_open, 0, z_map)
            hero_backing_masks = {k: (m & (~luminous_win_open)) for k, m in hero_backing_masks.items() if (m & (~luminous_win_open)).any()}
        if eff_fg_mask is not None and eff_fg_mask.shape == (h, w):
            z_map = np.where(eff_fg_mask, z_map, 0)
            hero_backing_masks = {k: (m & eff_fg_mask) for k, m in hero_backing_masks.items() if (m & eff_fg_mask).any()}
            reassigned_pct = round(float(((z_map != raw_z_map) & eff_fg_mask).sum()) / float(max(int(eff_fg_mask.sum()), 1)) * 100.0, 2)
        else:
            reassigned_pct = round(float((z_map != raw_z_map).mean() * 100.0), 2)
        return {
            "z_map": z_map,
            "mean_snap_de": round(mean_snap_de, 2),
            "reference_depth_map": ref_depth,
            "focal_heroes": heroes,
            "hero_backing_masks": hero_backing_masks,
            "peeler_meta": {
                "used_llm": False,
                "model_used": None,
                "image_hw": [int(h), int(w)],
                "heroes_peeled": len(heroes),
                "regions_peeled": 0,
                "pixels_reassigned_pct": reassigned_pct,
                "hero_summaries": [
                    {
                        "name": hr["name"],
                        "target_z_idx": hr["target_z_idx"],
                        "bbox_px": hr["bbox_px"],
                        "bbox_1000": _bbox_px_to_1000(hr["bbox_px"], h, w),
                        "area_pct": round(float(hr["mask"].mean() * 100.0), 2),
                    }
                    for hr in heroes
                ],
            },
        }

    # Online LayerPeeler synthesis from Gemini 4 spatial manifest + GrabCut silhouette snapping
    z_map = raw_z_map.copy()
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    y_grid_init = np.broadcast_to(y_norm, (h, w))
    z_norm_init = z_map.astype(np.float32) / max(float(n_planes - 1), 1.0)
    ref_depth = np.where(
        z_map > 0,
        np.clip(0.85 * z_norm_init + 0.15 * y_grid_init, 0.0, 1.0),
        np.clip(0.05 + 0.15 * y_grid_init, 0.0, 1.0),
    ).astype(np.float32)

    raw_regions = manifest.get("depth_regions") if isinstance(manifest.get("depth_regions"), list) else []
    raw_heroes = manifest.get("focal_heroes") if isinstance(manifest.get("focal_heroes"), list) else []

    bg_plane_ids: set[int] = set()
    parsed_regions: List[Dict[str, Any]] = []
    for reg in raw_regions:
        if not isinstance(reg, dict):
            continue
        try:
            tz = max(0, min(n_planes - 1, int(round(float(reg.get("target_z_idx", 1))))))
        except (TypeError, ValueError):
            continue
        bbox = _parse_bbox_1000(reg.get("bbox_1000"), h, w)
        rmask = _rasterize_polygon_1000(reg.get("polygon_1000"), bbox, h, w)
        if rmask is None:
            continue
        rkind = str(reg.get("region_kind", "midground")).strip().lower()
        if is_framed and str(z_planes[tz].get("anchor_mode", "")).strip().lower() != "backed_window" and not _is_centered_hero_plane(z_planes[tz]):
            if rkind in ("sky", "clouds", "background", "water", "ocean", "midground"):
                bg_plane_ids.add(tz)
        parsed_regions.append({
            "role": str(reg.get("role") or rkind),
            "target_z_idx": tz,
            "region_kind": rkind,
            "mask": rmask,
        })

    # Identify exterior ambient sky/cloud planes strictly (excluding backed_window, centered_foam_hero, and non-sky contrast swatches).
    sky_plane_ids = _identify_exterior_sky_planes(z_planes, parsed_regions, raw_z_map, is_framed=is_framed)
    bg_plane_ids |= sky_plane_ids
    bg_plane_ids = {zi for zi in bg_plane_ids if not _is_centered_hero_plane(z_planes[zi])}
    if is_framed:
        for zp in z_planes:
            r_low = str(zp.get("role", "")).lower()
            zi = int(zp.get("z_idx", 0))
            if (
                zi > 0
                and str(zp.get("anchor_mode", "")).strip().lower() != "backed_window"
                and any(tok in r_low for tok in ("sky", "cloud", "horizon", "distant", "ocean", "water", "sea", "lake"))
            ):
                bg_plane_ids.add(zi)

    # 1. Refine and collect all focal hero silhouettes first so region passes never overwrite hero pixels.
    #    Skip luminous z=0 sky discs / celestial backdrops (moon, sun, aurora, sky, horizon, halo, backed_window z<=1)
    #    so z=1 night sky and z=0 glow cutouts are NEVER overwritten!
    hero_union = np.zeros((h, w), dtype=bool)
    peeled_heroes: List[Dict[str, Any]] = []
    for hr in raw_heroes:
        if not isinstance(hr, dict):
            continue
        try:
            raw_tz = int(round(float(hr.get("target_z_idx", max(1, n_planes - 2)))))
        except (TypeError, ValueError):
            continue
        bbox = _parse_bbox_1000(hr.get("bbox_1000"), h, w)
        pmask = _rasterize_polygon_1000(hr.get("polygon_1000"), bbox, h, w)
        if pmask is None:
            continue
        if _is_celestial_or_sky_backdrop_hero(
            hr, raw_tz, pmask, z_planes, sky_plane_ids, glow_z0_mask, is_framed=is_framed
        ):
            continue
        tz = max(1, min(n_planes - 1, raw_tz))
        hn_str = str(hr.get("name") or "").lower()
        if tz >= 2 and ("bauble" in hn_str or "ornament" in hn_str) and (tz - 1) not in sky_plane_ids:
            r_prev_l = str(z_planes[tz - 1].get("role") or "").lower()
            if "bauble" in r_prev_l or "ornament" in r_prev_l:
                prev_cnt = int((pmask & (raw_z_map == (tz - 1))).sum())
                cur_cnt = int((pmask & (raw_z_map == tz)).sum())
                if prev_cnt >= max(40, int(round(0.20 * float(max(1, prev_cnt + cur_cnt))))):
                    tz = tz - 1
        elif ("gift" in hn_str or "present" in hn_str) and (tz not in sky_plane_ids):
            # Wrapped gifts have a solid primary box plane (e.g. Warm Ivory) behind a thinner ribbon accent (Honey Gold):
            # assign gift heroes to their dominant non-sky box plane so ribbon layering never flags box pixels as recessed holes!
            best_gz = tz
            best_gcnt = int((pmask & (raw_z_map == tz)).sum())
            for kz_g in range(1, n_planes):
                if kz_g in sky_plane_ids:
                    continue
                g_cnt = int((pmask & (raw_z_map == kz_g)).sum())
                if g_cnt > best_gcnt and g_cnt >= max(40, int(round(0.30 * float(max(1, int(pmask.sum())))))):
                    best_gcnt = g_cnt
                    best_gz = kz_g
            tz = best_gz
        elif ("nutcracker" in hn_str or "soldier" in hn_str) and (tz not in sky_plane_ids):
            for kz_n in range(1, n_planes):
                if kz_n in sky_plane_ids:
                    continue
                r_nl = str(z_planes[kz_n].get("role") or "").lower()
                if ("tunic" in r_nl or "coat" in r_nl or "crimson" in str(z_planes[kz_n].get("swatch_name") or "").lower()):
                    if int((pmask & (raw_z_map == kz_n)).sum()) >= max(60, int(round(0.20 * float(max(1, int(pmask.sum())))))):
                        tz = kz_n
                        break
        anchor_e = str(hr.get("anchor_edge") or "bottom").strip().lower()
        # Only lift large ground/frame-anchored structural heroes off an applique plane onto a non-centered structural plane;
        # NEVER dump an applique pedestal onto a centered_foam_hero plane (e.g. peacock hero)!
        if (
            z_planes[tz].get("allow_multipiece", False)
            and anchor_e != "floating"
            and float(pmask.mean()) >= 0.02
            and tz + 1 < n_planes
            and not z_planes[tz + 1].get("allow_multipiece", False)
            and not _is_centered_hero_plane(z_planes[tz + 1])
        ):
            tz = tz + 1
        keep_glow = bool(hr.get("keep_z0_glow_cutouts", True))
        de_z0_tz = float(np.linalg.norm(pal_lab[0] - pal_lab[tz]))
        hc_z0 = bool(
            (float(pal_lab[0, 0]) >= 75.0 and de_z0_tz >= 22.0)
            or (float(pal_lab[0, 0]) >= 68.0 and de_z0_tz >= 32.0)
        )
        hr_lacy = _is_lacy_or_spoked_hero(
            hr.get("name", ""),
            z_planes[tz].get("role", "") if 0 <= tz < n_planes else "",
            None,
        )
        hr_tex_op = str(z_planes[tz].get("texture_op") or "").strip().lower() if 0 <= tz < n_planes else ""
        bypass_mullion_merge = bool(
            eff_style_profile == "contour_relief"
            or hr_tex_op in ("arch_mullions", "arch_pickets", "arch_logs")
        )
        solid_m, glow_m = _refine_hero_silhouette(
            rgb_u8,
            raw_z_map,
            pmask,
            tz,
            sorted(bg_plane_ids),
            glow_z0_mask,
            keep_glow,
            high_contrast_z0=hc_z0,
            pal_lab=pal_lab,
            eff_ppm=eff_ppm,
            diecut_void_mask=diecut_void if diecut_void.any() else None,
            is_lacy_hero=hr_lacy,
            hero_name=str(hr.get("name") or ""),
            hero_role=str(z_planes[tz].get("role") or "") if 0 <= tz < n_planes else "",
            is_framed=is_framed,
            bypass_mullion_merge=bypass_mullion_merge,
        )
        if int(solid_m.sum()) < 36:
            continue
        ys, xs = np.where(solid_m)
        peeled_heroes.append({
            "name": str(hr.get("name") or f"hero_{len(peeled_heroes) + 1}").strip()[:64],
            "target_z_idx": int(tz),
            "bbox_px": [int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1],
            "mask": solid_m,
            "glow_mask": glow_m,
            "anchor_edge": str(hr.get("anchor_edge") or "bottom").strip().lower(),
        })
        hero_union |= solid_m

    # 2. Apply depth_regions cleanly (fixes dark foreground cliffs/bushes aliasing to sky z=1 and vice versa!)
    parsed_regions.sort(key=lambda r: int(r["target_z_idx"]))
    max_sky_z = max(sky_plane_ids) if sky_plane_ids else min(2, n_planes - 1)
    for reg in parsed_regions:
        tz = int(reg["target_z_idx"])
        rmask = reg["mask"]
        rkind = reg["region_kind"]
        # Stamp reference depth map for this region (hero pixels stamped on top below).
        # Never overwrite foreground/applique pixels (e.g. snowflakes, snow caps, berries, bauble accents) with
        # background 0.0 or lower-plane coarse region polygons!
        if rkind in ("background", "sky", "clouds") or tz == 0:
            stamp_rm = rmask & (z_map == 0)
        elif bool(z_planes[tz].get("allow_multipiece", False)) and rkind == "foreground":
            stamp_rm = rmask & (z_map == tz)
        else:
            stamp_rm = rmask & (z_map > 0) & (z_map <= tz)
        if stamp_rm.any():
            ref_depth = np.where(stamp_rm, float(tz) / max(float(n_planes - 1), 1.0), ref_depth)
        if not is_framed:
            continue

        if sky_plane_ids and (rkind == "foreground" or (rkind == "midground" and tz >= max_sky_z + 2)):
            # Any pixel inside a foreground/midground cliff, bush, or landform region that snapped to a back sky/cloud
            # plane lifts to the closest structural plane >= tz (never carving a sunken sky hole behind ocean/clouds!).
            aliased_sky = rmask & (~hero_union) & np.isin(z_map, list(sky_plane_ids))
            if aliased_sky.any():
                cand_fg_planes = [
                    kz for kz in range(tz, n_planes)
                    if not z_planes[kz].get("allow_multipiece", False)
                    and not _is_centered_hero_plane(z_planes[kz])
                ] or [tz]
                d_cur = dists_raw[aliased_sky, z_map[aliased_sky]]
                d_cands = np.stack([dists_raw[aliased_sky, kz] for kz in cand_fg_planes], axis=1)
                best_rel = np.argmin(d_cands, axis=1)
                best_d = d_cands[np.arange(len(best_rel)), best_rel]
                best_z = np.array([cand_fg_planes[i] for i in best_rel], dtype=np.int32)
                should_lift = (best_d <= d_cur + 28.0) | ((rkind == "foreground") & (d_cur > 12.0) & (best_d <= d_cur + 36.0))
                ay, ax = np.nonzero(aliased_sky)
                z_map[ay[should_lift], ax[should_lift]] = best_z[should_lift]
        elif rkind in ("sky", "clouds"):
            # Keep non-hero sky pixels out of frontmost foreground planes only when colorimetrically plausible as sky
            aliased_fg = rmask & (~hero_union) & (z_map >= max(max_sky_z + 2, n_planes - 2))
            if aliased_fg.any():
                is_app_px = np.zeros((h, w), dtype=bool)
                for k_app in range(1, n_planes):
                    if z_planes[k_app].get("allow_multipiece", False):
                        is_app_px |= (z_map == k_app)
                ay_s, ax_s = np.nonzero(aliased_fg & (~is_app_px) & (~glow_z0_mask))
                if ay_s.size > 0:
                    d_cur_s = dists_raw[ay_s, ax_s, z_map[ay_s, ax_s]]
                    d_tz_s = dists_raw[ay_s, ax_s, tz]
                    ok_pull = d_tz_s <= (d_cur_s + 18.0)
                    z_map[ay_s[ok_pull], ax_s[ok_pull]] = tz

    # Reassign any disconnected lower-midground/foreground sky-swatch components onto their closest non-sky plane
    # (framed scenes only: frameless die-cuts have no sky layer!)
    if is_framed and sky_plane_ids:
        z_map, lifted_lower_sky = _reassign_disconnected_lower_sky_components(
            z_map, dists_raw, pal_lab, z_planes, sorted(sky_plane_ids), exclude_mask=hero_union
        )
        for lifted_z, lifted_m in lifted_lower_sky.items():
            ref_depth = np.where(
                lifted_m,
                np.maximum(ref_depth, float(lifted_z) / max(float(n_planes - 1), 1.0)),
                ref_depth,
            )

    # 3. Pre-compute border-connected foreground components per plane so genuine foreground overlaps (e.g. front bushes)
    #    stay in front of midground heroes, while isolated dark hero parts (lantern domes/roofs) unify into the hero plane!
    border_ring = np.zeros((h, w), dtype=bool)
    border_ring[0, :] = border_ring[-1, :] = border_ring[:, 0] = border_ring[:, -1] = True
    border_connected_by_z: Dict[int, np.ndarray] = {}
    for kz in range(1, n_planes):
        if z_planes[kz].get("allow_multipiece", False):
            continue
        mk = z_map == kz
        if not mk.any():
            continue
        n_cc, lbls = cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)
        b_lbls = np.unique(lbls[mk & border_ring])
        b_lbls = b_lbls[b_lbls > 0]
        if len(b_lbls) > 0:
            border_connected_by_z[kz] = np.isin(lbls, b_lbls)

    # 4. Stamp peeled focal heroes back-to-front so every hero heals sky leaks and edge bites cleanly into target_z_idx,
    #    WHILE preserving (a) genuine higher-z foreground markings/details on top (backed solidly by _compute_hero_backing_masks),
    #    (b) clean enclosed non-sky lower-plane contrast apertures & luminous architectural windows, and
    #    (c) earlier-claimed contrasting hero swatches!
    peeled_heroes.sort(key=lambda hr: int(hr["target_z_idx"]))
    peeled_heroes_by_z = _extract_declared_hero_boxes(plan, peeled_heroes, h, w)
    claimed_hero_z = np.full((h, w), -1, dtype=np.int32)
    sky_ref_ids = sorted(sky_plane_ids) if is_framed else []
    sky_ref_set = set(sky_ref_ids) | ({0} if is_framed else set())
    area_10mm2_px = max(24, int(round(10.0 * eff_ppm * eff_ppm)))
    for hr in peeled_heroes:
        tz = int(hr["target_z_idx"])
        solid_m = hr["mask"]
        glow_m = hr["glow_mask"]
        body_m = solid_m & (~glow_m)

        # Preserve genuine higher-z foreground pixels (z_pixel > tz): border-anchored foreground overlaps AND
        # cohesive higher-z swatch details (>= 10 mm^2 OR >= 0.25% of hero area, e.g. orange calico patches on ivory koi,
        # dark roofs/doors/windows on cottage, peacock navy body/crest & black medallions), while still healing
        # non-applique sky-colliding dark shadows (e.g. dark dome aliasing twilight sky) cleanly into tz!
        keep_higher = np.zeros((h, w), dtype=bool)
        hero_frac_px = max(24, int(round(0.0025 * float(body_m.sum()))))
        higher_thr_px = min(area_10mm2_px, hero_frac_px)
        for kz in range(tz + 1, n_planes):
            ov_k = (z_map == kz) & body_m
            if not ov_k.any():
                continue
            bc = border_connected_by_z.get(kz)
            if bc is not None and int((bc & (~solid_m)).sum()) >= 64:
                keep_higher |= (bc & body_m)
                ov_k = ov_k & (~bc)
                if not ov_k.any():
                    continue
            is_app_k = bool(z_planes[kz].get("allow_multipiece", False))
            # Reject non-applique colors that collide with exterior sky planes (e.g. dark dome aliasing twilight sky).
            min_sky_de = min((float(np.linalg.norm(pal_lab[kz] - pal_lab[s])) for s in sky_ref_ids), default=50.0)
            if (not is_app_k) and min_sky_de < 20.0:
                continue
            kz_thr_px = 16 if is_app_k else min(24, higher_thr_px)
            full_kz = z_map == kz
            _, full_klbl, full_kstats, _ = cv2.connectedComponentsWithStats(full_kz.astype(np.uint8), connectivity=8)
            n_hcc, hlbl, hstats, _ = cv2.connectedComponentsWithStats(ov_k.astype(np.uint8), connectivity=8)
            for hcid in range(1, n_hcc):
                hcomp = hlbl == hcid
                fk_ids = np.unique(full_klbl[hcomp])
                fk_ids = fk_ids[fk_ids > 0]
                full_area_h = max((int(full_kstats[int(fid), cv2.CC_STAT_AREA]) for fid in fk_ids), default=0)
                if int(hstats[hcid, cv2.CC_STAT_AREA]) < kz_thr_px and full_area_h < kz_thr_px:
                    continue
                if int(hstats[hcid, cv2.CC_STAT_AREA]) < 4:
                    continue
                if float((raw_z_map[hcomp] == kz).mean()) < 0.50:
                    continue
                mean_de_k = float(dists_raw[hcomp, kz].mean())
                mean_de_tz = float(dists_raw[hcomp, tz].mean())
                if mean_de_k <= 28.0 and mean_de_tz >= (mean_de_k + 10.0):
                    keep_higher |= hcomp

        # Preserve clean enclosed non-sky lower-plane contrast apertures & luminous windows inside body_m
        # (e.g. Antique Gold eye-feathers inside Emerald peacock fan, glowing windows, recessed carriage windows),
        # while healing exterior sky leaks, tiny noisy speckles, and chewed outer perimeter edge bites solid!
        preserve_lower = _preserve_interior_lower_apertures(
            solid_m,
            body_m,
            tz,
            z_map,
            raw_z_map,
            dists_raw,
            pal_lab,
            z_planes,
            sky_plane_ids,
            z0_is_bright=z0_is_bright,
            eff_ppm=eff_ppm,
            is_framed=is_framed,
            hero_name=str(hr.get("name") or ""),
            glow_z0_mask=glow_z0_mask,
        )

        # Protect pixels already claimed by an earlier peeled hero when adapted_rgb strongly matches that earlier
        # hero's swatch rather than tz (e.g. Pure White sails at z=4 inside Espresso hull+mast hero bbox at z=5!).
        protect_prev = np.zeros((h, w), dtype=bool)
        ov_claimed = body_m & (claimed_hero_z >= 0) & (claimed_hero_z != tz)
        if ov_claimed.any():
            cy, cx = np.nonzero(ov_claimed)
            prev_zs = claimed_hero_z[cy, cx]
            d_prev = dists_raw[cy, cx, prev_zs]
            d_cur = dists_raw[cy, cx, tz]
            keep_prev_px = d_cur >= (d_prev + 8.0)
            protect_prev[cy[keep_prev_px], cx[keep_prev_px]] = True

        # Also protect non-sky high-contrast foreground sub-panels (Delta-E >= 22 from tz & >= 20 from sky)
        # so multi-color heroes (Nutcracker uniform/belt/face, baubles, cardinal beak, stained-glass panels, sails)
        # keep crisp upper-swatch hero accents instead of collapsing into a monochrome slab!
        protect_contrast = np.zeros((h, w), dtype=bool)
        min_contrast_px = (
            max(14, min(48, int(round(1.6 * eff_ppm * eff_ppm))))
            if is_framed
            else max(14, min(40, int(round(1.5 * eff_ppm * eff_ppm))))
        )
        inner_body_er = cv2.erode(body_m.astype(np.uint8), _K5, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        for rz in range(0, n_planes):
            if rz == tz:
                continue
            if rz in sky_ref_set:
                if not (is_framed and rz == 0 and float(pal_lab[0, 0]) >= 65.0 and inner_body_er.any()):
                    continue
                min_sky_rz = min((float(np.linalg.norm(pal_lab[0] - pal_lab[s])) for s in sky_ref_ids), default=50.0)
                if min_sky_rz < 20.0:
                    continue
            if float(np.linalg.norm(pal_lab[rz] - pal_lab[tz])) < 18.0:
                continue
            if rz not in sky_ref_set:
                dark_sky_ids = [
                    s for s in sky_ref_ids
                    if float(pal_lab[s, 0]) < 48.0
                    or not ({"aurora", "glow", "beam", "curtain"} & _role_tokens(z_planes[s].get("role", "")))
                ]
                min_sky_rz = min((float(np.linalg.norm(pal_lab[rz] - pal_lab[s])) for s in dark_sky_ids), default=50.0)
                if min_sky_rz < 20.0:
                    continue
            roi_rz = inner_body_er if (is_framed and rz == 0) else body_m
            cand_rz = roi_rz & (raw_z_map == rz) & (dists_raw[:, :, rz] <= 18.0) & (dists_raw[:, :, tz] >= 18.0)
            if int(cand_rz.sum()) < min_contrast_px:
                continue
            n_rcc, rlbl, rstats, _ = cv2.connectedComponentsWithStats(cand_rz.astype(np.uint8), connectivity=8)
            for rcid in range(1, n_rcc):
                if int(rstats[rcid, cv2.CC_STAT_AREA]) >= min_contrast_px:
                    protect_contrast |= (rlbl == rcid)

        assign_hero = body_m & (~keep_higher) & (~preserve_lower) & (~protect_prev) & (~protect_contrast)
        if bool(z_planes[tz].get("allow_multipiece", False)):
            yy_a, xx_a = np.nonzero(assign_hero)
            if yy_a.size > 0:
                rz_a = raw_z_map[yy_a, xx_a]
                exact_other_flat = (
                    (rz_a != tz)
                    & (dists_raw[yy_a, xx_a, rz_a] <= 12.0)
                    & (dists_raw[yy_a, xx_a, tz] >= 28.0)
                )
                if np.any(exact_other_flat):
                    assign_hero[yy_a[exact_other_flat], xx_a[exact_other_flat]] = False
        z_map = np.where(assign_hero, tz, z_map)
        claimed_hero_z = np.where(assign_hero, tz, claimed_hero_z)
        if glow_m.any():
            z_map = np.where(glow_m, 0, z_map)
        # Clean 1-2 px anti-aliased RGB transition rims immediately outside high-contrast hero silhouettes (e.g. brown
        # antlers over seafoam aurora interpolating to sky-blue/slate) so intermediate structural sheets never grow halos!
        aa_r = max(2, int(round(0.65 * eff_ppm)))
        out_r = max(aa_r + 3, int(round(2.4 * eff_ppm)))
        k_aa = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * aa_r + 1, 2 * aa_r + 1))
        k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * out_r + 1, 2 * out_r + 1))
        dil_aa = cv2.dilate(assign_hero.astype(np.uint8), k_aa) > 0
        dil_out = cv2.dilate(assign_hero.astype(np.uint8), k_out) > 0
        aa_collar = dil_aa & (~solid_m) & (claimed_hero_z < 0)
        ext_shell = dil_out & (~dil_aa) & (~solid_m)
        if aa_collar.any() and ext_shell.any():
            ext_z_vals = set(int(v) for v in np.unique(z_map[ext_shell]).tolist())
            spur_mask = aa_collar & (~np.isin(z_map, list(ext_z_vals))) & (z_map < tz) & (z_map > 0)
            if spur_mask.any():
                valid_ext = ext_shell & np.isin(z_map, [v for v in ext_z_vals if v < tz])
                if valid_ext.any():
                    _, near_ext = distance_transform_edt(~valid_ext, return_indices=True)
                    z_map = np.where(spur_mask, z_map[near_ext[0], near_ext[1]], z_map)

        # Stamp true object depth into reference_depth_map without artificially promoting sky/celestial elements to foreground!
        hr_name_low = str(hr.get("name") or "").lower()
        is_sky_phenom = bool(
            tz <= 1
            or any(tok in hr_name_low for tok in ("aurora", "moon", "sun", "cloud", "sky", "star", "beam"))
        )
        depth_val = (
            min(float(tz) / max(float(n_planes - 1), 1.0), 0.35)
            if is_sky_phenom
            else float(tz) / max(float(n_planes - 1), 1.0)
        )
        assign_ref = solid_m & (z_map <= tz)
        if assign_ref.any():
            ref_depth = np.where(assign_ref, depth_val, ref_depth)

    # 5. Reassign non-hero stray CCs off single-piece hero planes and compute cumulative solid hero backing masks.
    if luminous_win_open.any():
        z_map = np.where(luminous_win_open, 0, z_map)
    z_map = _prune_non_hero_strays_on_hero_planes(
        z_map, dists_raw, pal_lab, z_planes, peeled_heroes_by_z, is_framed=is_framed, glow_z0_mask=glow_z0_mask
    )
    plan_mode_val = str(plan.get("mode") or raw_inner.get("mode") or ("shadowbox_framed" if is_framed else "diecut_ornament")).strip()
    plan_assemblies = plan.get("object_assemblies") or raw_inner.get("object_assemblies")
    plan_cum_stack = bool(
        plan.get("diecut_cumulative_aperture_stack")
        or raw_inner.get("diecut_cumulative_aperture_stack", False)
    )
    z_map, hero_backing_masks = _compute_hero_backing_masks(
        z_map,
        z_planes,
        peeled_heroes_by_z,
        sorted(bg_plane_ids),
        glow_z0_mask,
        is_framed=is_framed,
        object_assemblies=plan_assemblies,
        style_profile=eff_style_profile,
        diecut_cumulative_aperture_stack=plan_cum_stack,
        mode=plan_mode_val,
        adapted_rgb=rgb_u8,
        fg_mask=eff_fg_mask,
        ppm=eff_ppm,
    )
    if luminous_win_open.any():
        z_map = np.where(luminous_win_open, 0, z_map)
        hero_backing_masks = {k: (m & (~luminous_win_open)) for k, m in hero_backing_masks.items() if (m & (~luminous_win_open)).any()}

    if eff_fg_mask is not None and eff_fg_mask.shape == (h, w):
        z_map = np.where(eff_fg_mask, z_map, 0)
        hero_backing_masks = {k: (m & eff_fg_mask) for k, m in hero_backing_masks.items() if (m & eff_fg_mask).any()}
        reassigned_pct = round(float(((z_map != raw_z_map) & eff_fg_mask).sum()) / float(max(int(eff_fg_mask.sum()), 1)) * 100.0, 2)
    else:
        reassigned_pct = round(float((z_map != raw_z_map).mean() * 100.0), 2)
    return {
        "z_map": z_map,
        "mean_snap_de": round(mean_snap_de, 2),
        "reference_depth_map": np.clip(ref_depth, 0.0, 1.0).astype(np.float32),
        "focal_heroes": peeled_heroes,
        "hero_backing_masks": hero_backing_masks,
        "peeler_meta": {
            "used_llm": True,
            "model_used": model_used,
            "image_hw": [int(h), int(w)],
            "heroes_peeled": len(peeled_heroes),
            "regions_peeled": len(parsed_regions),
            "pixels_reassigned_pct": reassigned_pct,
            "hero_summaries": [
                {
                    "name": hr["name"],
                    "target_z_idx": hr["target_z_idx"],
                    "bbox_px": hr["bbox_px"],
                    "bbox_1000": _bbox_px_to_1000(hr["bbox_px"], h, w),
                    "area_pct": round(float(hr["mask"].mean() * 100.0), 2),
                }
                for hr in peeled_heroes
            ],
        },
    }
