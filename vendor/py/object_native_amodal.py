"""Object-native amodal silhouette completion and true-aperture preservation for Cardstock Studio.

Represents layered subjects as constructive overlapping object assemblies (`amodal_base`,
`occluded_subpart`, `overlay_detail`, `enclosing_frame`) rather than hollowed-out 2D puzzle pieces,
while preserving every genuine lower-Z see-through aperture (`T_ap`) and maintaining zero outside
bleed into sky or background.
"""
from __future__ import annotations

from collections import deque
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree

import contracts as _contracts
from .cardstock_r13_core import _zhang_suen_thinning, rgb_to_true_lab
from .geom_ops import _keep_largest_cc

# Pull canonical constants from contracts.py when available, with pure fallbacks for standalone use.
AMODAL_BG_SETBACK_MM: float = float(getattr(_contracts, "AMODAL_BG_SETBACK_MM", 0.45))
VALID_SUPPORT_MODES: Tuple[str, ...] = tuple(
    getattr(
        _contracts,
        "VALID_SUPPORT_MODES",
        ("amodal_base", "occluded_subpart", "overlay_detail", "enclosing_frame"),
    )
)
VALID_TRUE_APERTURE_KINDS: Tuple[str, ...] = tuple(
    getattr(
        _contracts,
        "VALID_TRUE_APERTURE_KINDS",
        ("window", "archway", "frame_opening", "inter_object_gap", "facial_cutout", "spoked_void"),
    )
)

OCCLUDED_OBJECT_SUPPORT: str = "OCCLUDED_OBJECT_SUPPORT"
TRUE_SEE_THROUGH_APERTURE: str = "TRUE_SEE_THROUGH_APERTURE"

_EXCLUDED_STYLE_PROFILES = frozenset({"contour_relief"})
_EXCLUDED_MODES = frozenset({"led_lightbox"})

_OPEN_FRAME_HERO_RE = re.compile(
    r"(?<![a-z0-9])("
    r"arch_?surround|arch_?frame|window_?frame|door_?frame|archway|"
    r"wreath|ring|frame|portal|garland|rim|surround"
    r")s?(?![a-z0-9])",
    re.IGNORECASE,
)
_LACY_SPOKED_HERO_RE = re.compile(
    r"(?:^|[_\W])("
    r"snowflake|snowflakes|starburst|starbursts|filigree|wreath|wreaths|"
    r"lace|lacy|web|webs|mandala|mandalas|rigging|lantern|lanterns|"
    r"lattice|trellis|chandelier|antler|antlers|spoked|tracery|rose_window|"
    r"stag|stags|deer|elk|reindeer|moose|buck|caribou|gazelle|ibex"
    r")(?:$|[_\W])",
    re.IGNORECASE,
)
_BACKGROUND_ROLE_TOKENS: Tuple[str, ...] = (
    "sky", "cloud", "clouds", "water", "ocean", "sea", "pond", "lake",
    "ripple", "ripples", "swirl", "swirls", "horizon", "distant",
    "backdrop", "backing", "background", "twilight", "atmosphere",
)
_NON_BG_SUBJECT_TOKENS: frozenset[str] = frozenset({
    "body", "torso", "head", "face", "hand", "hands", "arm", "arms",
    "leg", "legs", "coat", "cloak", "jacket", "dress", "shirt", "hat",
    "hair", "glove", "gloves", "scarf", "boot", "boots", "cabin", "house",
    "cottage", "wall", "roof", "door", "window", "hull", "sail", "bird",
    "character", "person", "figure", "hero", "tree", "foliage", "flower",
})
_SUBPART_ROLE_TOKENS: frozenset[str] = frozenset({
    "body", "torso", "head", "face", "hand", "hands", "arm", "arms",
    "leg", "legs", "neck", "collar", "wall", "hull", "wing", "wings",
    "feather", "feathers", "hood", "mane", "shell", "base", "silhouette",
})
_HEAD_ROLE_TOKENS: frozenset[str] = frozenset({
    "head", "face", "skin", "hand", "hands", "arm", "arms", "ear", "ears",
})
_HEAD_ACCENT_TOKENS: frozenset[str] = frozenset({
    "hair", "hat", "cap", "crown", "helmet", "hood", "glasses", "beard",
    "mustache", "eye", "eyes", "brow", "brows", "glove", "gloves", "mitten",
    "mittens", "cuff", "cuffs",
})
_K3 = np.ones((3, 3), dtype=np.uint8)
_K5 = np.ones((5, 5), dtype=np.uint8)


def _role_tokens(text: Any) -> Set[str]:
    """Split snake/space-separated text into lowercase alphanumeric tokens."""
    out: Set[str] = set()
    cur: List[str] = []
    for ch in str(text or "").lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.add("".join(cur))
            cur = []
    if cur:
        out.add("".join(cur))
    return out


def _mask_raw_solidity(mask_bool: Optional[np.ndarray]) -> float:
    """Compute area / convex_hull_area solidity of a binary mask."""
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
    """Return True for spoked/lacy/hollow heroes or low-solidity cutouts."""
    txt = f"{name or ''} {role or ''}"
    if _LACY_SPOKED_HERO_RE.search(txt):
        return True
    if mask_bool is not None and int(np.count_nonzero(mask_bool)) >= 36:
        if _mask_raw_solidity(mask_bool) <= 0.65:
            return True
    return False


def _estimate_ppm(h: int, w: int, ppm: Optional[float] = None) -> float:
    """Resolve effective pixels-per-mm."""
    if ppm is not None and float(ppm) > 0.1:
        return float(ppm)
    long_px = float(max(h, w, 1))
    short_px = float(max(min(h, w), 1))
    aspect = long_px / short_px
    ref_long_mm = 152.4 if aspect <= 1.15 else 177.8
    return max(1.0, long_px / ref_long_mm)


def _inscribed_width_mm(mask_bool: np.ndarray, ppm: float) -> float:
    """Exact maximum inscribed width (mm) of a binary mask using 1-px padded EDT."""
    if not mask_bool.any():
        return 0.0
    ys, xs = np.where(mask_bool)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = np.zeros((y1 - y0 + 2, x1 - x0 + 2), dtype=bool)
    sub[1:-1, 1:-1] = mask_bool[y0:y1, x0:x1]
    dt_max = float(distance_transform_edt(sub).max())
    return float(max(0.0, 2.0 * dt_max - 1.0) / max(float(ppm), 1e-6))


def _clamp_bbox_1000(raw_bbox: Any) -> Optional[List[int]]:
    """Normalize a 0..1000 [y0, x0, y1, x1] bounding box."""
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        vals = [int(round(float(v))) for v in raw_bbox]
    except (TypeError, ValueError):
        return None
    y0 = max(0, min(999, min(vals[0], vals[2])))
    y1 = max(y0 + 1, min(1000, max(vals[0], vals[2])))
    x0 = max(0, min(999, min(vals[1], vals[3])))
    x1 = max(x0 + 1, min(1000, max(vals[1], vals[3])))
    return [y0, x0, y1, x1]


def _bbox_1000_to_px(bbox_1000: Sequence[int], h: int, w: int) -> Tuple[int, int, int, int]:
    """Convert [y0, x0, y1, x1] in 0..1000 coordinates to pixel bounds (y0, x0, y1, x1)."""
    y0_k, x0_k, y1_k, x1_k = [int(v) for v in bbox_1000[:4]]
    y0 = max(0, min(h - 1, int(math.floor(y0_k * float(h) / 1000.0))))
    x0 = max(0, min(w - 1, int(math.floor(x0_k * float(w) / 1000.0))))
    y1 = max(y0 + 1, min(h, int(math.ceil(y1_k * float(h) / 1000.0))))
    x1 = max(x0 + 1, min(w, int(math.ceil(x1_k * float(w) / 1000.0))))
    return y0, x0, y1, x1


def _bbox_px_to_1000(bbox_px: Sequence[int], h: int, w: int) -> List[int]:
    """Convert pixel bounds [y0, x0, y1, x1] into 0..1000 coordinates."""
    y0, x0, y1, x1 = [int(v) for v in bbox_px[:4]]
    ny0 = max(0, min(999, int(round(1000.0 * float(y0) / float(max(h, 1))))))
    nx0 = max(0, min(999, int(round(1000.0 * float(x0) / float(max(w, 1))))))
    ny1 = max(ny0 + 1, min(1000, int(round(1000.0 * float(y1) / float(max(h, 1))))))
    nx1 = max(nx0 + 1, min(1000, int(round(1000.0 * float(x1) / float(max(w, 1))))))
    return [ny0, nx0, ny1, nx1]


def _normalize_object_assemblies_local(
    raw_assemblies: Any,
    n_planes: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Pure fallback normalizer matching contracts.normalize_object_assemblies."""
    if not isinstance(raw_assemblies, (list, tuple)):
        return []
    out: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for idx, item in enumerate(raw_assemblies):
        if not isinstance(item, dict):
            continue
        raw_id = str(item.get("assembly_id") or item.get("id") or f"assembly_{idx}").strip()
        aid = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_id).strip("_") or f"assembly_{idx}"
        if aid in seen_ids:
            aid = f"{aid}_{idx}"
        seen_ids.add(aid)

        raw_parts = item.get("parts") if isinstance(item.get("parts"), (list, tuple)) else []
        norm_parts: List[Dict[str, Any]] = []
        seen_z: Set[int] = set()
        for pt in raw_parts:
            if not isinstance(pt, dict) or pt.get("z_idx") is None:
                continue
            try:
                zi = int(pt["z_idx"])
            except (TypeError, ValueError):
                continue
            if n_planes is not None and not (0 <= zi < int(n_planes)):
                continue
            if zi in seen_z:
                continue
            seen_z.add(zi)
            sm = str(pt.get("support_mode") or "overlay_detail").strip().lower()
            if sm not in VALID_SUPPORT_MODES:
                sm = "overlay_detail"
            pzi_raw = pt.get("parent_z_idx")
            pzi: Optional[int] = None
            if pzi_raw is not None and not isinstance(pzi_raw, bool):
                try:
                    pzi_c = int(pzi_raw)
                    if pzi_c != zi and (n_planes is None or 0 <= pzi_c < int(n_planes)):
                        pzi = pzi_c
                except (TypeError, ValueError):
                    pzi = None
            norm_parts.append({
                "z_idx": zi,
                "part_role": str(pt.get("part_role") or pt.get("role") or f"part_{zi}").strip(),
                "support_mode": sm,
                **({"parent_z_idx": pzi} if pzi is not None else {}),
            })
        if not norm_parts:
            continue

        part_z_set = {p["z_idx"] for p in norm_parts}
        raw_base = item.get("base_z_idx")
        try:
            base_z = int(raw_base) if raw_base is not None else min(part_z_set)
        except (TypeError, ValueError):
            base_z = min(part_z_set)
        if base_z not in part_z_set:
            amodal_cands = [p["z_idx"] for p in norm_parts if p["support_mode"] == "amodal_base"]
            base_z = min(amodal_cands) if amodal_cands else min(part_z_set)

        raw_aps = item.get("true_apertures") if isinstance(item.get("true_apertures"), (list, tuple)) else []
        norm_aps: List[Dict[str, Any]] = []
        for ap in raw_aps:
            if not isinstance(ap, dict):
                continue
            kind = str(ap.get("kind") or "window").strip().lower()
            if kind not in VALID_TRUE_APERTURE_KINDS:
                kind = "window"
            try:
                rz = int(ap.get("reveals_z_idx", 0))
            except (TypeError, ValueError):
                rz = 0
            if n_planes is not None:
                rz = max(0, min(int(n_planes) - 1, rz))
            ap_d: Dict[str, Any] = {"kind": kind, "reveals_z_idx": rz}
            b1k = _clamp_bbox_1000(ap.get("bbox_1000"))
            if b1k is not None:
                ap_d["bbox_1000"] = b1k
            bpx = ap.get("bbox_px")
            if isinstance(bpx, (list, tuple)) and len(bpx) == 4:
                try:
                    ap_d["bbox_px"] = [int(v) for v in bpx]
                except (TypeError, ValueError):
                    pass
            norm_aps.append(ap_d)

        entry: Dict[str, Any] = {
            "assembly_id": aid,
            "name": str(item.get("name") or aid).strip(),
            "base_z_idx": base_z,
            "parts": sorted(norm_parts, key=lambda p: int(p["z_idx"])),
            "true_apertures": norm_aps,
        }
        b1k_a = _clamp_bbox_1000(item.get("bbox_1000"))
        if b1k_a is not None:
            entry["bbox_1000"] = b1k_a
        out.append(entry)
    return out


def _normalize_assemblies(raw_assemblies: Any, n_planes: Optional[int] = None) -> List[Dict[str, Any]]:
    """Normalize object_assemblies using contracts.normalize_object_assemblies when available."""
    fn = getattr(_contracts, "normalize_object_assemblies", None)
    if callable(fn):
        try:
            res = fn(raw_assemblies, n_planes=n_planes) if n_planes is not None else fn(raw_assemblies)
            if isinstance(res, list):
                return _normalize_object_assemblies_local(res, n_planes=n_planes)
        except TypeError:
            res = fn(raw_assemblies)
            if isinstance(res, list):
                return _normalize_object_assemblies_local(res, n_planes=n_planes)
        except Exception:
            pass
    return _normalize_object_assemblies_local(raw_assemblies, n_planes=n_planes)


def is_object_native_mode_enabled(
    *,
    style_profile: Optional[str] = None,
    diecut_cumulative_aperture_stack: bool = False,
    mode: Optional[str] = None,
) -> bool:
    """Return False when object_native_amodal is explicitly scoped out."""
    sp = str(style_profile or "classic").strip().lower()
    md = str(mode or "shadowbox_framed").strip().lower()
    if sp in _EXCLUDED_STYLE_PROFILES:
        return False
    if bool(diecut_cumulative_aperture_stack):
        return False
    if md in _EXCLUDED_MODES:
        return False
    return True


def _resolve_bg_set(
    z_planes: Sequence[Dict[str, Any]],
    bg_set: Optional[Sequence[int] | Set[int]] = None,
    *,
    is_framed: bool = True,
) -> Set[int]:
    """Identify background sky/water/base plane indices that must never be absorbed into object assemblies."""
    n_planes = len(z_planes)
    if bg_set is not None:
        return {int(b) for b in bg_set if 0 <= int(b) < n_planes}
    out: Set[int] = set()
    if is_framed and n_planes > 0:
        out.add(0)
    for i, zp in enumerate(z_planes):
        if not isinstance(zp, dict):
            continue
        zi = int(zp.get("z_idx", i))
        if not (0 <= zi < n_planes):
            continue
        am = str(zp.get("anchor_mode", "")).strip().lower()
        if am == "base_full":
            out.add(zi)
            continue
        if am in ("backed_window", "centered_foam_hero") or bool(zp.get("allow_multipiece", False)):
            continue
        toks = _role_tokens(zp.get("role", ""))
        if toks & _NON_BG_SUBJECT_TOKENS:
            continue
        if zi <= 2 and any(bt in toks for bt in _BACKGROUND_ROLE_TOKENS):
            out.add(zi)
    return out


def _plane_index_maps(z_planes: Sequence[Dict[str, Any]]) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Return (z_idx -> pos, pos -> z_idx) maps."""
    z_to_pos: Dict[int, int] = {}
    pos_to_z: Dict[int, int] = {}
    for pos, zp in enumerate(z_planes):
        zi = int(zp.get("z_idx", pos)) if isinstance(zp, dict) else pos
        z_to_pos.setdefault(zi, pos)
        pos_to_z[pos] = zi
    return z_to_pos, pos_to_z


def _parse_focal_heroes_list(
    focal_heroes: Any,
    h: int,
    w: int,
) -> List[Dict[str, Any]]:
    """Flatten focal_heroes (List[Dict] or Dict[z, List[Dict]]) into normalized hero entries."""
    if int(h) <= 0 or int(w) <= 0:
        return []
    raw_list: List[Dict[str, Any]] = []
    if isinstance(focal_heroes, dict):
        top_hw = focal_heroes.get("image_hw")
        for tz_k, items in focal_heroes.items():
            if isinstance(items, (list, tuple)):
                for it in items:
                    if isinstance(it, dict):
                        c = dict(it)
                        if isinstance(tz_k, int) or (
                            isinstance(tz_k, str) and tz_k.lstrip("-").isdigit()
                        ):
                            c.setdefault("target_z_idx", tz_k)
                        if top_hw is not None:
                            c.setdefault("image_hw", top_hw)
                        raw_list.append(c)
    elif isinstance(focal_heroes, (list, tuple)):
        for it in focal_heroes:
            if isinstance(it, dict):
                raw_list.append(dict(it))

    out: List[Dict[str, Any]] = []
    for it in raw_list:
        try:
            tz = int(it.get("target_z_idx", -1))
        except (TypeError, ValueError):
            tz = -1
        hm = it.get("mask")
        hm_hw: Optional[Tuple[int, int]] = None
        mask_b: Optional[np.ndarray] = None
        if isinstance(hm, np.ndarray) and hm.ndim == 2:
            hm_hw = (int(hm.shape[0]), int(hm.shape[1]))
            if hm.shape != (h, w):
                mask_b = cv2.resize((hm > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            else:
                mask_b = hm > 0
        bbox_px: Optional[Tuple[int, int, int, int]] = None
        b1k = _clamp_bbox_1000(it.get("bbox_1000")) if it.get("bbox_1000") is not None else None
        if b1k is not None:
            bbox_px = _bbox_1000_to_px(b1k, h, w)
        elif isinstance(it.get("bbox_px"), (list, tuple)) and len(it["bbox_px"]) == 4:
            try:
                v0, v1, v2, v3 = [float(v) for v in it["bbox_px"]]
                if str(it.get("coord_order") or "").strip().lower() == "xyxy":
                    fx0, fy0, fx1, fy1 = v0, v1, v2, v3
                else:
                    fy0, fx0, fy1, fx1 = v0, v1, v2, v3
                src_hw: Optional[Tuple[int, int]] = None
                raw_ihw = it.get("image_hw")
                if isinstance(raw_ihw, (list, tuple)) and len(raw_ihw) == 2:
                    try:
                        sh, sw = int(raw_ihw[0]), int(raw_ihw[1])
                        if sh > 0 and sw > 0:
                            src_hw = (sh, sw)
                    except (TypeError, ValueError):
                        src_hw = None
                if src_hw is None and hm_hw is not None and hm_hw[0] > 0 and hm_hw[1] > 0:
                    src_hw = hm_hw
                if src_hw is not None and src_hw != (h, w):
                    sy = float(h) / float(src_hw[0])
                    sx = float(w) / float(src_hw[1])
                    y0 = int(math.floor(fy0 * sy))
                    x0 = int(math.floor(fx0 * sx))
                    y1 = int(math.ceil(fy1 * sy))
                    x1 = int(math.ceil(fx1 * sx))
                else:
                    y0 = int(round(fy0))
                    x0 = int(round(fx0))
                    y1 = int(round(fy1))
                    x1 = int(round(fx1))
                y0_c = max(0, min(h - 1, min(y0, y1)))
                x0_c = max(0, min(w - 1, min(x0, x1)))
                y1_c = max(y0_c + 1, min(h, max(y0, y1)))
                x1_c = max(x0_c + 1, min(w, max(x0, x1)))
                bbox_px = (y0_c, x0_c, y1_c, x1_c)
            except (TypeError, ValueError):
                bbox_px = None
        if bbox_px is None and mask_b is not None and mask_b.any():
            ys, xs = np.where(mask_b)
            bbox_px = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)
        if bbox_px is None and mask_b is None:
            continue
        if mask_b is None and bbox_px is not None:
            mask_b = np.zeros((h, w), dtype=bool)
            mask_b[bbox_px[0]:bbox_px[2], bbox_px[1]:bbox_px[3]] = True
        out.append({
            "name": str(it.get("name") or f"hero_{len(out) + 1}").strip(),
            "target_z_idx": tz,
            "bbox_px": bbox_px,
            "mask": mask_b,
        })
    return out


def _compute_palette_lab(z_planes: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Compute (n_planes, 3) float32 CIE Lab table from z_planes swatch_hex."""
    n = len(z_planes)
    out = np.zeros((n, 3), dtype=np.float32)
    for i, zp in enumerate(z_planes):
        hx = str((zp or {}).get("swatch_hex") or "#808080").strip().lstrip("#")
        if len(hx) != 6 or not all(c in "0123456789ABCDEFabcdef" for c in hx):
            hx = "808080"
        rgb = np.array([[[int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]]], dtype=np.uint8)
        out[i] = rgb_to_true_lab(rgb)[0, 0].astype(np.float32)
    return out


def infer_object_assemblies(
    z_map: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    *,
    focal_heroes: Optional[Any] = None,
    bg_set: Optional[Sequence[int] | Set[int]] = None,
    fg_mask: Optional[np.ndarray] = None,
    true_aperture_mask: Optional[np.ndarray] = None,
    is_framed: bool = True,
    ppm: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Deterministically infer object assemblies from focal_heroes, z_planes, and spatial containment in z_map."""
    if not isinstance(z_map, np.ndarray) or z_map.ndim != 2 or not z_planes:
        return []
    h, w = z_map.shape
    n_planes = len(z_planes)
    eff_ppm = _estimate_ppm(h, w, ppm)
    fg = (fg_mask > 0) if (isinstance(fg_mask, np.ndarray) and fg_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
    t_ap = (
        (true_aperture_mask > 0)
        if (isinstance(true_aperture_mask, np.ndarray) and true_aperture_mask.shape == (h, w))
        else np.zeros((h, w), dtype=bool)
    )
    bg_ids = _resolve_bg_set(z_planes, bg_set=bg_set, is_framed=is_framed)

    # Identify full-bleed foreground framing shells (touching >= 3 borders on framed shadowboxes)
    border_frame_planes: Set[int] = set()
    if is_framed:
        for i in range(1, n_planes):
            if i in bg_ids:
                continue
            zp = z_planes[i] if isinstance(z_planes[i], dict) else {}
            if bool(zp.get("allow_multipiece", False)) or str(zp.get("anchor_mode", "")).strip().lower() == "centered_foam_hero":
                continue
            mk = (z_map == i) & fg
            if not mk.any():
                continue
            edges = int(mk[0, :].any()) + int(mk[-1, :].any()) + int(mk[:, 0].any()) + int(mk[:, -1].any())
            if edges >= 3 and float(mk.mean()) >= 0.10:
                border_frame_planes.add(i)

    r_adj = max(2, int(round(1.0 * eff_ppm)))
    k_adj = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_adj + 1, 2 * r_adj + 1))

    heroes = _parse_focal_heroes_list(focal_heroes, h, w)
    # Exclude heroes targeting background planes
    heroes = [hr for hr in heroes if 0 <= hr["target_z_idx"] < n_planes and hr["target_z_idx"] not in bg_ids]

    clusters: List[Dict[str, Any]] = []
    if heroes:
        # Merge overlapping/adjacent hero regions into coherent assembly clusters
        used = [False] * len(heroes)
        for i, hi in enumerate(heroes):
            if used[i]:
                continue
            used[i] = True
            group = [hi]
            union_m = (hi["mask"] > 0).copy()
            changed = True
            while changed:
                changed = False
                dil_u = cv2.dilate(union_m.astype(np.uint8), k_adj) > 0
                for j, hj in enumerate(heroes):
                    if used[j]:
                        continue
                    if (dil_u & (hj["mask"] > 0)).any():
                        used[j] = True
                        group.append(hj)
                        union_m |= (hj["mask"] > 0)
                        changed = True
            ys, xs = np.where(union_m)
            if ys.size == 0:
                continue
            name = group[0]["name"]
            clusters.append({
                "name": name,
                "roi_mask": cv2.dilate(union_m.astype(np.uint8), k_adj) > 0,
                "bbox_px": [int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1],
                "hero_z_hints": {int(g["target_z_idx"]) for g in group},
            })
    else:
        # Pure spatial fallback: connected components of non-bg foreground objects
        non_bg_ids = [i for i in range(1 if is_framed else 0, n_planes) if i not in bg_ids and i not in border_frame_planes]
        if not non_bg_ids:
            non_bg_ids = [i for i in range(n_planes) if i not in bg_ids]
        obj_fg = np.isin(z_map, non_bg_ids) & fg & (~t_ap)
        if obj_fg.any():
            n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(obj_fg.astype(np.uint8), connectivity=8)
            min_cc_px = max(36, int(round(10.0 * eff_ppm * eff_ppm)))
            for cid in range(1, n_cc):
                if int(stats[cid, cv2.CC_STAT_AREA]) < min_cc_px:
                    continue
                comp = lbls == cid
                y0 = int(stats[cid, cv2.CC_STAT_TOP])
                x0 = int(stats[cid, cv2.CC_STAT_LEFT])
                y1 = y0 + int(stats[cid, cv2.CC_STAT_HEIGHT])
                x1 = x0 + int(stats[cid, cv2.CC_STAT_WIDTH])
                clusters.append({
                    "name": f"object_{len(clusters) + 1}",
                    "roi_mask": cv2.dilate(comp.astype(np.uint8), k_adj) > 0,
                    "bbox_px": [y0, x0, y1, x1],
                    "hero_z_hints": set(),
                })

    assemblies: List[Dict[str, Any]] = []
    min_part_px = max(16, int(round(2.5 * eff_ppm * eff_ppm)))

    for cl_idx, cl in enumerate(clusters):
        roi_m = cl["roi_mask"] & fg
        cand_zs: List[int] = []
        part_masks: Dict[int, np.ndarray] = {}
        for zi in range(n_planes):
            if zi in bg_ids:
                continue
            if zi in border_frame_planes and zi not in cl["hero_z_hints"]:
                continue
            mk = (z_map == zi) & roi_m
            cnt = int(mk.sum())
            if cnt >= min_part_px or (cnt >= 9 and zi in cl["hero_z_hints"]):
                cand_zs.append(zi)
                part_masks[zi] = mk

        if len(cand_zs) < 1:
            continue

        # Filter to spatially adjacent/contained parts connected to the primary assembly core
        cand_zs.sort()
        if len(cand_zs) >= 2:
            # Anchor at lowest hero hint or largest/lowest non-bg plane
            anchor_cands = [z for z in cand_zs if z in cl["hero_z_hints"]] or cand_zs
            base_z = min(anchor_cands)
        else:
            base_z = cand_zs[0]

        # Build spatial containment & contact graph among cand_zs
        filled_masks: Dict[int, np.ndarray] = {z: binary_fill_holes(part_masks[z]) for z in cand_zs}
        dil_masks: Dict[int, np.ndarray] = {
            z: (cv2.dilate(part_masks[z].astype(np.uint8), k_adj) > 0) for z in cand_zs
        }

        # Verify each part connects spatially to the assembly (via contact or containment)
        kept_zs: List[int] = [base_z]
        remaining = [z for z in cand_zs if z != base_z]
        changed = True
        while changed:
            changed = False
            union_kept_dil = np.zeros((h, w), dtype=bool)
            union_kept_fill = np.zeros((h, w), dtype=bool)
            for kz in kept_zs:
                union_kept_dil |= dil_masks[kz]
                union_kept_fill |= filled_masks[kz]
            for z in list(remaining):
                mk_z = part_masks[z]
                if (mk_z & (union_kept_dil | union_kept_fill)).any():
                    kept_zs.append(z)
                    remaining.remove(z)
                    changed = True
        kept_zs.sort()

        if len(kept_zs) < 2 and not cl["hero_z_hints"]:
            # Single-plane component with no multi-layer overlap does not need an assembly
            zp_only = z_planes[kept_zs[0]] if isinstance(z_planes[kept_zs[0]], dict) else {}
            if not _OPEN_FRAME_HERO_RE.search(str(zp_only.get("role", ""))):
                continue

        # Determine whether any upper part sits enclosed inside / strongly supported by intermediate part k
        parts_out: List[Dict[str, Any]] = []
        role_by_z: Dict[int, str] = {
            z: str((z_planes[z] or {}).get("role") or f"layer_{z}").strip()
            for z in kept_zs
        }
        mode_by_z: Dict[int, str] = {}
        parent_by_z: Dict[int, Optional[int]] = {}

        for idx_z, z in enumerate(kept_zs):
            zp = z_planes[z] if isinstance(z_planes[z], dict) else {}
            r_str = role_by_z[z]
            r_toks = _role_tokens(r_str)
            am = str(zp.get("anchor_mode", "")).strip().lower()
            is_frame_like = bool(
                am == "backed_window"
                or _OPEN_FRAME_HERO_RE.search(r_str)
                or _is_lacy_or_spoked_hero(cl["name"] if z == base_z else "", r_str, part_masks[z])
            )
            if is_frame_like and (binary_fill_holes(part_masks[z]) & (~part_masks[z]) & fg).any():
                mode_by_z[z] = "enclosing_frame"
                continue
            if z == base_z:
                mode_by_z[z] = "amodal_base"
                continue

            # Check if z supports any higher part u > z inside kept_zs
            supports_upper = False
            mk_z = part_masks[z]
            fill_z = filled_masks[z]
            dil_z = dil_masks[z]
            for u in kept_zs[idx_z + 1:]:
                mk_u = part_masks[u]
                u_area = max(1, int(mk_u.sum()))
                # Strong containment or primary boundary contact with u
                in_fill = float((mk_u & fill_z).sum()) / float(u_area)
                adj_cnt = int((mk_u & dil_z).sum())
                tok_u = _role_tokens(role_by_z[u])
                semantic_pair = bool((r_toks & _HEAD_ROLE_TOKENS) and (tok_u & _HEAD_ACCENT_TOKENS))
                if in_fill >= 0.45 or semantic_pair or (
                    (r_toks & _SUBPART_ROLE_TOKENS) and adj_cnt >= max(16, int(round(0.25 * u_area)))
                ):
                    supports_upper = True
                    break
            mode_by_z[z] = "occluded_subpart" if supports_upper else "overlay_detail"

        # Assign parent_z_idx for each z > base_z
        for idx_z, z in enumerate(kept_zs):
            if z == base_z:
                parent_by_z[z] = None
                continue
            mk_z = part_masks[z]
            z_area = max(1, int(mk_z.sum()))
            tok_z = _role_tokens(role_by_z[z])
            best_p: Optional[int] = None
            best_score = -1.0
            for p in kept_zs[:idx_z]:
                # Prefer amodal_base, occluded_subpart, or enclosing_frame as supporting parents
                p_mode = mode_by_z[p]
                mode_bonus = 0.35 if p_mode in ("occluded_subpart", "amodal_base", "enclosing_frame") else 0.0
                enc_frac = float((mk_z & filled_masks[p]).sum()) / float(z_area)
                edge_frac = float((mk_z & dil_masks[p]).sum()) / float(z_area)
                tok_p = _role_tokens(role_by_z[p])
                sem_bonus = 0.40 if ((tok_p & _HEAD_ROLE_TOKENS) and (tok_z & _HEAD_ACCENT_TOKENS)) else 0.0
                # Prefer direct intermediate occluded_subpart if it encloses or strongly contacts z
                sub_bonus = 0.15 if (p_mode == "occluded_subpart" and (enc_frac >= 0.35 or edge_frac >= 0.20)) else 0.0
                score = enc_frac + 0.65 * edge_frac + mode_bonus + sem_bonus + sub_bonus
                if score > best_score and (enc_frac > 0.02 or edge_frac > 0.02 or sem_bonus > 0.0):
                    best_score = score
                    best_p = p
            parent_by_z[z] = best_p if best_p is not None else base_z

        for z in kept_zs:
            p_dict: Dict[str, Any] = {
                "z_idx": int(z),
                "part_role": role_by_z[z],
                "support_mode": mode_by_z[z],
            }
            if parent_by_z.get(z) is not None:
                p_dict["parent_z_idx"] = int(parent_by_z[z])  # type: ignore[arg-type]
            parts_out.append(p_dict)

        # Detect any enclosed true lower-Z apertures inside enclosing_frame or luminous/bg voids
        aps_out: List[Dict[str, Any]] = []
        union_all = np.zeros((h, w), dtype=bool)
        for z in kept_zs:
            union_all |= part_masks[z]
        ys_a, xs_a = np.where(union_all)
        bbox_px_a = (
            [int(ys_a.min()), int(xs_a.min()), int(ys_a.max()) + 1, int(xs_a.max()) + 1]
            if ys_a.size > 0
            else cl["bbox_px"]
        )
        for z in kept_zs:
            if mode_by_z[z] == "enclosing_frame":
                holes_f = binary_fill_holes(part_masks[z]) & (~part_masks[z]) & fg
                if holes_f.any():
                    nh, hl, hs, _ = cv2.connectedComponentsWithStats(holes_f.astype(np.uint8), connectivity=8)
                    for hid in range(1, nh):
                        if int(hs[hid, cv2.CC_STAT_AREA]) < min_part_px:
                            continue
                        hm = hl == hid
                        lower_px = hm & (z_map < z)
                        if int(lower_px.sum()) >= int(0.5 * int(hs[hid, cv2.CC_STAT_AREA])):
                            vals, cnts = np.unique(z_map[lower_px], return_counts=True)
                            rz = int(vals[int(np.argmax(cnts))])
                            hy0 = int(hs[hid, cv2.CC_STAT_TOP])
                            hx0 = int(hs[hid, cv2.CC_STAT_LEFT])
                            hy1 = hy0 + int(hs[hid, cv2.CC_STAT_HEIGHT])
                            hx1 = hx0 + int(hs[hid, cv2.CC_STAT_WIDTH])
                            aps_out.append({
                                "kind": "frame_opening",
                                "reveals_z_idx": rz,
                                "bbox_1000": _bbox_px_to_1000([hy0, hx0, hy1, hx1], h, w),
                            })

        aid_raw = re.sub(r"[^A-Za-z0-9_-]+", "_", cl["name"].lower()).strip("_") or f"assembly_{cl_idx}"
        assemblies.append({
            "assembly_id": aid_raw,
            "name": cl["name"],
            "bbox_1000": _bbox_px_to_1000(bbox_px_a, h, w),
            "base_z_idx": int(base_z),
            "parts": parts_out,
            "true_apertures": aps_out,
        })

    return _normalize_assemblies(assemblies, n_planes=n_planes)


def build_true_aperture_mask(
    z_map: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    *,
    object_assemblies: Optional[Sequence[Dict[str, Any]]] = None,
    adapted_rgb: Optional[np.ndarray] = None,
    glow_z0_in: Optional[np.ndarray] = None,
    luminous_win_open: Optional[np.ndarray] = None,
    bg_set: Optional[Sequence[int] | Set[int]] = None,
    fg_mask: Optional[np.ndarray] = None,
    focal_heroes: Optional[Any] = None,
    is_framed: bool = True,
    ppm: Optional[float] = None,
) -> Dict[str, Any]:
    """Build T_ap (true_aperture_mask) and per-aperture reveals_z_idx bboxes across all aperture sources."""
    if not isinstance(z_map, np.ndarray) or z_map.ndim != 2 or not z_planes:
        return {
            "true_aperture_mask": np.zeros((1, 1), dtype=bool),
            "reveals_z_map": np.full((1, 1), -1, dtype=np.int32),
            "true_aperture_bboxes_px": [],
        }
    h, w = z_map.shape
    n_planes = len(z_planes)
    eff_ppm = _estimate_ppm(h, w, ppm)
    fg = (fg_mask > 0) if (isinstance(fg_mask, np.ndarray) and fg_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
    bg_ids = _resolve_bg_set(z_planes, bg_set=bg_set, is_framed=is_framed)
    norm_assemblies = _normalize_assemblies(object_assemblies, n_planes=n_planes) if object_assemblies else []

    t_ap = np.zeros((h, w), dtype=bool)
    reveals_z_map = np.full((h, w), -1, dtype=np.int32)
    records: List[Dict[str, Any]] = []

    def _add_aperture_region(
        region_mask: np.ndarray,
        reveals_z_idx: int,
        kind: str,
        assembly_id: Optional[str] = None,
        min_area_px: int = 4,
    ) -> None:
        m = (region_mask > 0) & fg
        if not m.any():
            return
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            area_px = int(stats[cid, cv2.CC_STAT_AREA])
            if area_px < min_area_px:
                continue
            comp = lbls == cid
            t_ap[comp] = True
            # Keep lowest reveals_z_idx if multiple overlap
            upd = comp & ((reveals_z_map < 0) | (int(reveals_z_idx) < reveals_z_map))
            reveals_z_map[upd] = int(reveals_z_idx)
            y0 = int(stats[cid, cv2.CC_STAT_TOP])
            x0 = int(stats[cid, cv2.CC_STAT_LEFT])
            y1 = y0 + int(stats[cid, cv2.CC_STAT_HEIGHT])
            x1 = x0 + int(stats[cid, cv2.CC_STAT_WIDTH])
            records.append({
                "bbox_px": [y0, x0, y1, x1],
                "coord_order": "yxyx",
                "bbox_1000": _bbox_px_to_1000([y0, x0, y1, x1], h, w),
                "reveals_z_idx": int(reveals_z_idx),
                "kind": kind if kind in VALID_TRUE_APERTURE_KINDS else "window",
                "assembly_id": assembly_id,
                "area_px": area_px,
            })

    # 1. Explicit glow_z0_in & luminous_win_open
    if isinstance(glow_z0_in, np.ndarray) and glow_z0_in.shape == (h, w) and glow_z0_in.any():
        _add_aperture_region(glow_z0_in, 0, "window")
    if isinstance(luminous_win_open, np.ndarray) and luminous_win_open.shape == (h, w) and luminous_win_open.any():
        _add_aperture_region(luminous_win_open, 0, "window")

    # 2. anchor_mode == "backed_window" planes
    for i, zp in enumerate(z_planes):
        if not isinstance(zp, dict):
            continue
        if str(zp.get("anchor_mode", "")).strip().lower() == "backed_window":
            zi = int(zp.get("z_idx", i))
            bw_m = (z_map == zi) & fg
            if bw_m.any():
                _add_aperture_region(bw_m, zi, "window")

    # 3. Explicit true_apertures declared on object_assemblies
    for asm in norm_assemblies:
        aid = asm["assembly_id"]
        for ap in asm.get("true_apertures") or []:
            rz = int(ap.get("reveals_z_idx", 0))
            kind = str(ap.get("kind") or "window")
            bpx = ap.get("bbox_px")
            if isinstance(bpx, list) and len(bpx) == 4:
                y0, x0, y1, x1 = [int(v) for v in bpx]
            elif ap.get("bbox_1000") is not None:
                y0, x0, y1, x1 = _bbox_1000_to_px(ap["bbox_1000"], h, w)
            else:
                continue
            y0, x0 = max(0, y0), max(0, x0)
            y1, x1 = min(h, y1), min(w, x1)
            if y1 <= y0 or x1 <= x0:
                continue
            roi = np.zeros((h, w), dtype=bool)
            roi[y0:y1, x0:x1] = True
            # Match pixels revealing rz (or lower/bg planes inside the declared aperture box)
            ap_m = roi & fg & (z_map == rz)
            if not ap_m.any():
                ap_m = roi & fg & (z_map <= rz)
            if not ap_m.any() and kind in ("window", "archway", "frame_opening", "facial_cutout", "spoked_void"):
                # Even if rz pixels are tiny or covered in a raw z_map, honor explicit enclosed lower-z pockets
                part_zs = [int(p["z_idx"]) for p in asm["parts"] if int(p["z_idx"]) > rz]
                if part_zs:
                    ap_m = roi & fg & (~np.isin(z_map, part_zs))
            if ap_m.any():
                _add_aperture_region(ap_m, rz, kind, assembly_id=aid, min_area_px=1)

    # 4. enclosing_frame / _OPEN_FRAME_HERO_RE / lacy/spoked voids
    enclosing_zs: Set[int] = set()
    z_to_aid: Dict[int, str] = {}
    z_to_assembly_upper: Dict[int, Set[int]] = {}
    for asm in norm_assemblies:
        p_zs = [int(p["z_idx"]) for p in asm["parts"]]
        for pt in asm["parts"]:
            pz = int(pt["z_idx"])
            z_to_aid.setdefault(pz, asm["assembly_id"])
            z_to_assembly_upper.setdefault(pz, set()).update(u for u in p_zs if u > pz)
            if pt["support_mode"] == "enclosing_frame":
                enclosing_zs.add(pz)

    hero_names_by_z: Dict[int, str] = {}
    for hr in _parse_focal_heroes_list(focal_heroes, h, w):
        if 0 <= hr["target_z_idx"] < n_planes:
            hero_names_by_z[hr["target_z_idx"]] = f"{hero_names_by_z.get(hr['target_z_idx'], '')} {hr['name']}".strip()

    for i, zp in enumerate(z_planes):
        zi = int(zp.get("z_idx", i)) if isinstance(zp, dict) else i
        if zi in bg_ids:
            continue
        role_s = str((zp or {}).get("role") or "")
        hname_s = hero_names_by_z.get(zi, "")
        mk = (z_map == zi) & fg
        if int(mk.sum()) < 24:
            continue
        is_open_frame = bool(
            zi in enclosing_zs
            or _OPEN_FRAME_HERO_RE.search(role_s)
            or _OPEN_FRAME_HERO_RE.search(hname_s)
            or _is_lacy_or_spoked_hero(hname_s, role_s, mk)
        )
        if not is_open_frame:
            continue

        # Enclosed interior holes inside the frame / lacy hero
        filled_mk = binary_fill_holes(mk)
        # Also bridge bottom opening for U-shaped archways touching lower row
        if _OPEN_FRAME_HERO_RE.search(f"{role_s} {hname_s}") or zi in enclosing_zs:
            ys_f, xs_f = np.where(mk)
            if ys_f.size > 0 and int(ys_f.max()) >= h - 3:
                mk_bot = mk.copy()
                mk_bot[int(ys_f.max()), int(xs_f.min()):int(xs_f.max()) + 1] = True
                filled_mk |= binary_fill_holes(mk_bot)
        voids = filled_mk & (~mk) & fg
        if not voids.any():
            continue
        upper_asm_zs = z_to_assembly_upper.get(zi, set())
        n_v, v_lbl, v_st, _ = cv2.connectedComponentsWithStats(voids.astype(np.uint8), connectivity=8)
        min_void_px = max(9, int(round(1.5 * eff_ppm * eff_ppm)))
        for vid in range(1, n_v):
            v_area = int(v_st[vid, cv2.CC_STAT_AREA])
            if v_area < min_void_px:
                continue
            vm = v_lbl == vid
            # Must reveal lower-Z (< zi) and not be mostly covered by an upper part of the same assembly
            lower_m = vm & (z_map < zi)
            upper_asm_m = vm & np.isin(z_map, list(upper_asm_zs)) if upper_asm_zs else np.zeros_like(vm)
            if int(lower_m.sum()) >= max(1, int(0.45 * v_area)) and int(upper_asm_m.sum()) < int(0.50 * v_area):
                vals, cnts = np.unique(z_map[lower_m], return_counts=True)
                rz = int(vals[int(np.argmax(cnts))])
                v_kind = "spoked_void" if _is_lacy_or_spoked_hero(hname_s, role_s, mk) else (
                    "archway" if "arch" in f"{role_s} {hname_s}".lower() else "frame_opening"
                )
                _add_aperture_region(lower_m, rz, v_kind, assembly_id=z_to_aid.get(zi), min_area_px=min_void_px)

    # 5. Exterior-connected or large high-contrast bg_set gaps inside an assembly silhouette
    #    not bounded by an upper part of the same assembly (e.g., gaps between legs, wings, sails, bow loops).
    if bg_ids:
        pal_lab = _compute_palette_lab(z_planes)
        rgb_lab: Optional[np.ndarray] = None
        if isinstance(adapted_rgb, np.ndarray) and adapted_rgb.ndim == 3 and adapted_rgb.shape[:2] == (h, w):
            rgb_lab = rgb_to_true_lab(np.ascontiguousarray(adapted_rgb[:, :, :3], dtype=np.uint8)).astype(np.float32)

        bg_mask = np.isin(z_map, list(bg_ids)) & fg
        min_gap_px = max(16, int(round(4.0 * eff_ppm * eff_ppm)))
        min_gap_w_mm = 1.0

        candidate_groups: List[Tuple[Optional[str], np.ndarray, Set[int]]] = []
        if norm_assemblies:
            for asm in norm_assemblies:
                p_zs = {int(p["z_idx"]) for p in asm["parts"] if int(p["z_idx"]) not in bg_ids}
                if not p_zs:
                    continue
                roi_a = np.ones((h, w), dtype=bool)
                if asm.get("bbox_1000") is not None:
                    ay0, ax0, ay1, ax1 = _bbox_1000_to_px(asm["bbox_1000"], h, w)
                    roi_a = np.zeros((h, w), dtype=bool)
                    roi_a[ay0:ay1, ax0:ax1] = True
                m_a = np.isin(z_map, list(p_zs)) & fg & roi_a
                if int(m_a.sum()) >= 36:
                    candidate_groups.append((asm["assembly_id"], m_a, p_zs))
        else:
            non_bg_all = [i for i in range(n_planes) if i not in bg_ids]
            if non_bg_all:
                m_all = np.isin(z_map, non_bg_all) & fg
                n_o, o_lbl, o_st, _ = cv2.connectedComponentsWithStats(m_all.astype(np.uint8), connectivity=8)
                for oid in range(1, n_o):
                    if int(o_st[oid, cv2.CC_STAT_AREA]) >= 64:
                        candidate_groups.append((None, o_lbl == oid, set(non_bg_all)))

        for aid, m_a, p_zs in candidate_groups:
            cnts_a, _ = cv2.findContours(m_a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts_a:
                continue
            pts_a = np.vstack(cnts_a)
            if len(pts_a) < 3:
                continue
            hull_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(hull_u8, [cv2.convexHull(pts_a)], 1)
            concavity_bg = (hull_u8 > 0) & bg_mask & (~m_a) & (~t_ap)
            if not concavity_bg.any():
                continue

            # Exterior background mask outside the convex hull
            ext_bg = (hull_u8 == 0) & bg_mask
            ext_dil = cv2.dilate(ext_bg.astype(np.uint8), _K3) > 0 if ext_bg.any() else np.zeros((h, w), dtype=bool)
            n_g, g_lbl, g_st, _ = cv2.connectedComponentsWithStats(concavity_bg.astype(np.uint8), connectivity=8)
            for gid in range(1, n_g):
                g_area = int(g_st[gid, cv2.CC_STAT_AREA])
                if g_area < min_gap_px:
                    continue
                gm = g_lbl == gid
                if _inscribed_width_mm(gm, eff_ppm) < min_gap_w_mm:
                    continue
                # Check contrast >= 24 dE against bordering assembly pixels
                ring_g = (cv2.dilate(gm.astype(np.uint8), _K5) > 0) & (~gm) & m_a
                if not ring_g.any():
                    continue
                if rgb_lab is not None:
                    de = float(np.linalg.norm(np.median(rgb_lab[gm], axis=0) - np.median(rgb_lab[ring_g], axis=0)))
                else:
                    g_vals, g_cnts = np.unique(z_map[gm], return_counts=True)
                    r_vals, r_cnts = np.unique(z_map[ring_g], return_counts=True)
                    gz = int(g_vals[int(np.argmax(g_cnts))])
                    rz_ring = int(r_vals[int(np.argmax(r_cnts))])
                    de = float(np.linalg.norm(pal_lab[gz] - pal_lab[rz_ring]))
                if de < 24.0:
                    continue

                # Exterior-connected or large non-upper-bounded bg_set gap
                touches_ext = bool((gm & ext_dil).any())
                # Measure fraction of gm's boundary bounded by upper parts (z > min_p) vs lower/base parts
                ring_all = (cv2.dilate(gm.astype(np.uint8), _K3) > 0) & (~gm)
                ext_share = float((ring_all & ext_bg).sum()) / float(max(1, int(ring_all.sum())))
                large_gap = g_area >= max(min_gap_px, int(round(0.06 * float(max(1, int(m_a.sum()))))))
                if touches_ext and ext_share >= 0.05:
                    vals, cnts = np.unique(z_map[gm], return_counts=True)
                    rz_g = int(vals[int(np.argmax(cnts))])
                    _add_aperture_region(gm, rz_g, "inter_object_gap", assembly_id=aid, min_area_px=min_gap_px)
                elif large_gap and not touches_ext:
                    # Enclosed large high-contrast bg_set gap not covered by upper parts
                    vals, cnts = np.unique(z_map[gm], return_counts=True)
                    rz_g = int(vals[int(np.argmax(cnts))])
                    _add_aperture_region(gm, rz_g, "inter_object_gap", assembly_id=aid, min_area_px=min_gap_px)

    # Sort deterministically top-left to bottom-right
    records.sort(key=lambda r: (r["reveals_z_idx"], r["bbox_px"][0], r["bbox_px"][1]))
    return {
        "true_aperture_mask": t_ap,
        "reveals_z_map": reveals_z_map,
        "true_aperture_bboxes_px": records,
    }


def _compute_descendants_and_siblings(
    k: int,
    assembly: Dict[str, Any],
) -> Tuple[Set[int], Set[int], str, Optional[int]]:
    """Return (descendants_k, non_descendant_upper_siblings_k, support_mode_k, parent_z_idx_k)."""
    parts = list(assembly.get("parts") or [])
    part_zs = [int(p["z_idx"]) for p in parts]
    part_by_z: Dict[int, Dict[str, Any]] = {int(p["z_idx"]): p for p in parts}
    info_k = part_by_z.get(int(k), {})
    support_mode = str(info_k.get("support_mode") or "overlay_detail")
    parent_z = info_k.get("parent_z_idx")
    parent_z_i = int(parent_z) if parent_z is not None else None

    has_explicit_parents = any(p.get("parent_z_idx") is not None for p in parts)
    children_map: Dict[int, List[int]] = {}
    for p in parts:
        pz = p.get("parent_z_idx")
        if pz is not None:
            children_map.setdefault(int(pz), []).append(int(p["z_idx"]))

    descendants: Set[int] = set()
    if has_explicit_parents:
        q = deque([int(k)])
        visited: Set[int] = {int(k)}
        while q:
            cur = q.popleft()
            for ch in children_map.get(cur, ()):
                if ch > int(k) and ch not in visited:
                    visited.add(ch)
                    descendants.add(ch)
                    q.append(ch)
    else:
        # Fallback if an assembly omitted parent_z_idx: amodal_base / occluded_subpart backs higher parts
        if support_mode in ("amodal_base", "occluded_subpart"):
            descendants = {z for z in part_zs if z > int(k)}

    siblings_upper = {z for z in part_zs if z > int(k) and z not in descendants}
    return descendants, siblings_upper, support_mode, parent_z_i


def _assembly_roi_and_envelope(
    k: int,
    assembly: Dict[str, Any],
    z_map: np.ndarray,
    fg_mask: np.ndarray,
    t_ap: np.ndarray,
    ppm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute assembly ROI mask and local silhouette envelope around part k."""
    h, w = z_map.shape
    part_zs = [int(p["z_idx"]) for p in (assembly.get("parts") or [])]
    if assembly.get("bbox_1000") is not None:
        y0, x0, y1, x1 = _bbox_1000_to_px(assembly["bbox_1000"], h, w)
        pad = max(2, int(round(1.0 * ppm)))
        roi = np.zeros((h, w), dtype=bool)
        roi[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)] = True
    else:
        roi = np.ones((h, w), dtype=bool)
    asm_union = np.isin(z_map, part_zs) & fg_mask & (~t_ap) & roi
    v_k = (z_map == int(k)) & fg_mask & roi
    if v_k.any() and asm_union.any():
        # Keep only connected components of the assembly silhouette intersecting V_k (or inside tight bbox)
        n_cc, lbls = cv2.connectedComponents(asm_union.astype(np.uint8), connectivity=8)
        hit = np.unique(lbls[v_k])
        hit = hit[hit > 0]
        if hit.size > 0:
            env = np.isin(lbls, hit)
            # If bbox_1000 was explicitly supplied, also allow explicit assembly parts inside roi
            if assembly.get("bbox_1000") is not None:
                env |= asm_union
            return roi, env
    return roi, asm_union


def classify_occlusion_and_apertures(
    z_map: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    object_assemblies: Sequence[Dict[str, Any]],
    true_aperture_mask: np.ndarray,
    *,
    adapted_rgb: Optional[np.ndarray] = None,
    bg_set: Optional[Sequence[int] | Set[int]] = None,
    fg_mask: Optional[np.ndarray] = None,
    reveals_z_map: Optional[np.ndarray] = None,
    ppm: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify every candidate occluded/enclosed region per layer as OCCLUDED_OBJECT_SUPPORT or TRUE_SEE_THROUGH_APERTURE."""
    h, w = z_map.shape
    n_planes = len(z_planes)
    eff_ppm = _estimate_ppm(h, w, ppm)
    fg = (fg_mask > 0) if (isinstance(fg_mask, np.ndarray) and fg_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
    t_ap = (
        (true_aperture_mask > 0)
        if (isinstance(true_aperture_mask, np.ndarray) and true_aperture_mask.shape == (h, w))
        else np.zeros((h, w), dtype=bool)
    )
    bg_ids = _resolve_bg_set(z_planes, bg_set=bg_set, is_framed=True)
    norm_assemblies = _normalize_assemblies(object_assemblies, n_planes=n_planes)

    by_layer: Dict[int, Dict[str, Any]] = {}
    n_support_regions = 0
    n_aperture_regions = 0

    for k in range(n_planes):
        if k in bg_ids:
            continue
        v_k = (z_map == k) & fg
        occ_support = np.zeros((h, w), dtype=bool)
        ap_relevant = np.zeros((h, w), dtype=bool)
        regions: List[Dict[str, Any]] = []
        aids: List[str] = []
        s_mode: Optional[str] = None
        p_z: Optional[int] = None

        matching_asms = [a for a in norm_assemblies if any(int(p["z_idx"]) == k for p in a["parts"])]
        for asm in matching_asms:
            aids.append(asm["assembly_id"])
            desc, sibs, sm, pz = _compute_descendants_and_siblings(k, asm)
            if s_mode is None:
                s_mode = sm
            if p_z is None and pz is not None:
                p_z = pz
            roi, env = _assembly_roi_and_envelope(k, asm, z_map, fg, t_ap, eff_ppm)
            sib_mask = (np.isin(z_map, list(sibs)) & fg & roi) if sibs else np.zeros((h, w), dtype=bool)
            if desc:
                u_k = np.isin(z_map, list(desc)) & fg & roi & (~t_ap) & (~sib_mask) & (env | roi)
                occ_support |= u_k
            if t_ap.any():
                ap_roi = t_ap & roi
                if isinstance(reveals_z_map, np.ndarray) and reveals_z_map.shape == (h, w):
                    ap_roi &= (reveals_z_map < k)
                ap_relevant |= ap_roi

        # Inspect enclosed voids inside V_k
        holes_k = binary_fill_holes(v_k) & (~v_k) & fg
        if holes_k.any():
            nh, hl, hs, _ = cv2.connectedComponentsWithStats(holes_k.astype(np.uint8), connectivity=8)
            for hid in range(1, nh):
                area_px = int(hs[hid, cv2.CC_STAT_AREA])
                if area_px < 4:
                    continue
                hm = hl == hid
                ap_relevant |= (hm & t_ap)
                y0 = int(hs[hid, cv2.CC_STAT_TOP])
                x0 = int(hs[hid, cv2.CC_STAT_LEFT])
                y1 = y0 + int(hs[hid, cv2.CC_STAT_HEIGHT])
                x1 = x0 + int(hs[hid, cv2.CC_STAT_WIDTH])
                if int((hm & t_ap).sum()) >= max(1, int(0.50 * area_px)):
                    rz = int(np.median(z_map[hm & t_ap])) if (hm & t_ap).any() else 0
                    regions.append({
                        "classification": TRUE_SEE_THROUGH_APERTURE,
                        "reason": "true_aperture_void",
                        "bbox_px": [y0, x0, y1, x1],
                        "area_px": area_px,
                        "reveals_z_idx": rz,
                    })
                    n_aperture_regions += 1
                elif int((hm & occ_support).sum()) >= max(1, int(0.50 * area_px)):
                    cov_zs = sorted({int(v) for v in np.unique(z_map[hm & occ_support]).tolist()})
                    regions.append({
                        "classification": OCCLUDED_OBJECT_SUPPORT,
                        "reason": "enclosed_descendant_occlusion",
                        "bbox_px": [y0, x0, y1, x1],
                        "area_px": area_px,
                        "covered_by_z": cov_zs,
                    })
                    n_support_regions += 1

        # Record non-enclosed OCCLUDED_OBJECT_SUPPORT regions
        if occ_support.any():
            non_hole_occ = occ_support & (~holes_k)
            if non_hole_occ.any():
                no, ol, os_, _ = cv2.connectedComponentsWithStats(non_hole_occ.astype(np.uint8), connectivity=8)
                for oid in range(1, no):
                    area_px = int(os_[oid, cv2.CC_STAT_AREA])
                    if area_px < 4:
                        continue
                    om = ol == oid
                    y0 = int(os_[oid, cv2.CC_STAT_TOP])
                    x0 = int(os_[oid, cv2.CC_STAT_LEFT])
                    y1 = y0 + int(os_[oid, cv2.CC_STAT_HEIGHT])
                    x1 = x0 + int(os_[oid, cv2.CC_STAT_WIDTH])
                    cov_zs = sorted({int(v) for v in np.unique(z_map[om]).tolist()})
                    regions.append({
                        "classification": OCCLUDED_OBJECT_SUPPORT,
                        "reason": "same_assembly_descendant",
                        "bbox_px": [y0, x0, y1, x1],
                        "area_px": area_px,
                        "covered_by_z": cov_zs,
                    })
                    n_support_regions += 1

        by_layer[k] = {
            "assembly_ids": aids,
            "support_mode": s_mode,
            "parent_z_idx": p_z,
            "occluded_support_mask": occ_support,
            "true_aperture_mask": ap_relevant,
            "regions": regions,
        }

    return {
        "by_layer": by_layer,
        "true_aperture_mask": t_ap,
        "n_occluded_support_regions": n_support_regions,
        "n_true_aperture_regions": n_aperture_regions,
    }


def _geodesic_shortest_path_mask(
    domain_mask: np.ndarray,
    seed_a: np.ndarray,
    seed_b: np.ndarray,
) -> np.ndarray:
    """Compute exact 8-connected shortest geodesic pixel path between seed_a and seed_b inside domain_mask."""
    h, w = domain_mask.shape
    out = np.zeros((h, w), dtype=bool)
    ys, xs = np.where(domain_mask)
    n = len(ys)
    if n == 0:
        return out
    idx_map = np.full((h, w), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n, dtype=np.int32)
    src_idx = idx_map[seed_a & domain_mask]
    dst_idx = idx_map[seed_b & domain_mask]
    src_idx = src_idx[src_idx >= 0]
    dst_idx = dst_idx[dst_idx >= 0]
    if src_idx.size == 0 or dst_idx.size == 0:
        return out

    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    data: List[np.ndarray] = []
    for dy, dx, wt in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.4142135), (1, -1, 1.4142135)):
        y0_s, y1_s = slice(0, h - dy), slice(dy, h)
        if dx == 0:
            x0_s, x1_s = slice(0, w), slice(0, w)
        elif dx > 0:
            x0_s, x1_s = slice(0, w - dx), slice(dx, w)
        else:
            x0_s, x1_s = slice(-dx, w), slice(0, w + dx)
        a = idx_map[y0_s, x0_s]
        b = idx_map[y1_s, x1_s]
        ok = (a >= 0) & (b >= 0)
        if ok.any():
            u, v = a[ok], b[ok]
            rows.extend([u, v])
            cols.extend([v, u])
            w_arr = np.full(len(u), wt, dtype=np.float32)
            data.extend([w_arr, w_arr])
    if not rows:
        return out
    graph = csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    d_res = dijkstra(graph, directed=False, indices=np.unique(src_idx), min_only=True, return_predecessors=True)
    dists, preds = d_res[0], d_res[1]
    d_dst = dists[dst_idx]
    if not np.isfinite(d_dst).any():
        return out
    best_pos = int(np.argmin(d_dst))
    cur = int(dst_idx[best_pos])
    while cur >= 0:
        out[ys[cur], xs[cur]] = True
        nxt = int(preds[cur])
        if nxt == cur or nxt < 0:
            break
        cur = nxt
    return out


def _bridge_split_lobes_mst(
    base_seed: np.ndarray,
    u_effective: np.ndarray,
    t_ap: np.ndarray,
    s_k: np.ndarray,
    ppm: float,
    min_part_width_mm: float = 3.0,
) -> np.ndarray:
    """Connect split lobes of base_seed via constrained MST geodesic bridges inside u_effective."""
    h, w = base_seed.shape
    domain = (base_seed | u_effective) & (~t_ap) & (~s_k)
    if not domain.any():
        return np.zeros((h, w), dtype=bool)
    n_l, lbl_l, st_l, cent_l = cv2.connectedComponentsWithStats(base_seed.astype(np.uint8), connectivity=8)
    if n_l <= 2:
        return np.zeros((h, w), dtype=bool)

    lobes: List[Tuple[int, int, Tuple[float, float]]] = []
    for lid in range(1, n_l):
        area = int(st_l[lid, cv2.CC_STAT_AREA])
        if area >= 2:
            lobes.append((area, lid, (float(cent_l[lid][0]), float(cent_l[lid][1]))))
    lobes.sort(reverse=True)
    lobes = lobes[:16]
    if len(lobes) < 2:
        return np.zeros((h, w), dtype=bool)

    # Group lobes by connected component of domain so we only bridge reachable lobes
    _, dom_lbl = cv2.connectedComponents(domain.astype(np.uint8), connectivity=8)
    by_dom: Dict[int, List[Tuple[int, Tuple[float, float]]]] = {}
    for _area, lid, cxy in lobes:
        lm = lbl_l == lid
        dvals = dom_lbl[lm]
        dvals = dvals[dvals > 0]
        if dvals.size > 0:
            by_dom.setdefault(int(dvals[0]), []).append((lid, cxy))

    bridge_paths = np.zeros((h, w), dtype=bool)
    for dom_id, grp in by_dom.items():
        if len(grp) < 2:
            continue
        m = len(grp)
        adj = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(i + 1, m):
                d = math.hypot(grp[i][1][0] - grp[j][1][0], grp[i][1][1] - grp[j][1][1])
                adj[i, j] = d
                adj[j, i] = d
        mst = minimum_spanning_tree(csr_matrix(adj)).tocoo()
        dom_sub = (dom_lbl == dom_id) & domain
        for i_e, j_e in zip(mst.row.tolist(), mst.col.tolist()):
            seed_a = lbl_l == grp[i_e][0]
            seed_b = lbl_l == grp[j_e][0]
            path_m = _geodesic_shortest_path_mask(dom_sub, seed_a, seed_b)
            bridge_paths |= path_m

    if not bridge_paths.any():
        return np.zeros((h, w), dtype=bool)
    r_br = max(1, int(round(0.5 * max(3.0, float(min_part_width_mm)) * float(ppm))))
    k_br = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_br + 1, 2 * r_br + 1))
    widened = (cv2.dilate(bridge_paths.astype(np.uint8), k_br) > 0) & u_effective
    return (widened | (bridge_paths & u_effective)) & (~t_ap) & (~s_k)


def _geodesic_reachable(domain: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Return subset of domain 8-connected-reachable from seeds."""
    seed_in = seeds & domain
    if not seed_in.any():
        return np.zeros_like(domain, dtype=bool)
    _, lbl = cv2.connectedComponents(domain.astype(np.uint8), connectivity=8)
    hit = np.unique(lbl[seed_in])
    hit = hit[hit > 0]
    if hit.size == 0:
        return np.zeros_like(domain, dtype=bool)
    return np.isin(lbl, hit) & domain


def complete_amodal_part_mask(
    k: int,
    z_map: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    object_assemblies: Sequence[Dict[str, Any]],
    true_aperture_mask: np.ndarray,
    *,
    fg_mask: Optional[np.ndarray] = None,
    bg_set: Optional[Sequence[int] | Set[int]] = None,
    ppm: float = 6.0,
    orig_masks: Optional[Dict[int, np.ndarray]] = None,
    adapted_rgb: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Complete layer k constructively underneath its transitive-descendant assembly parts with zero outside bleed."""
    h, w = z_map.shape
    n_planes = len(z_planes)
    eff_ppm = _estimate_ppm(h, w, ppm)
    fg = (fg_mask > 0) if (isinstance(fg_mask, np.ndarray) and fg_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
    t_ap = (
        (true_aperture_mask > 0)
        if (isinstance(true_aperture_mask, np.ndarray) and true_aperture_mask.shape == (h, w))
        else np.zeros((h, w), dtype=bool)
    )
    bg_ids = _resolve_bg_set(z_planes, bg_set=bg_set, is_framed=True)
    orig_k = (
        ((orig_masks[k] > 0) & fg)
        if (isinstance(orig_masks, dict) and k in orig_masks and isinstance(orig_masks[k], np.ndarray) and orig_masks[k].shape == (h, w))
        else ((z_map == k) & fg)
    )

    if k in bg_ids:
        return {
            "mask": orig_k.copy(),
            "U_k": np.zeros((h, w), dtype=bool),
            "U_k_core": np.zeros((h, w), dtype=bool),
            "S_k": np.zeros((h, w), dtype=bool),
            "outside_bleed_px": 0,
            "amodal_completed": False,
            "support_mode": None,
            "parent_z_idx": None,
            "assembly_ids": [],
            "part_role": None,
            "added_px": 0,
            "narrow_fallback_px": 0,
            "bridge_px": 0,
        }

    norm_assemblies = _normalize_assemblies(object_assemblies, n_planes=n_planes)
    matching_asms = [a for a in norm_assemblies if any(int(p["z_idx"]) == int(k) for p in a["parts"])]
    if not matching_asms:
        return {
            "mask": orig_k.copy(),
            "U_k": np.zeros((h, w), dtype=bool),
            "U_k_core": np.zeros((h, w), dtype=bool),
            "S_k": np.zeros((h, w), dtype=bool),
            "outside_bleed_px": 0,
            "amodal_completed": False,
            "support_mode": None,
            "parent_z_idx": None,
            "assembly_ids": [],
            "part_role": None,
            "added_px": 0,
            "narrow_fallback_px": 0,
            "bridge_px": 0,
        }

    setback_px = max(1, int(round(AMODAL_BG_SETBACK_MM * eff_ppm)))
    out_mask = orig_k.copy()
    u_k_total = np.zeros((h, w), dtype=bool)
    u_core_total = np.zeros((h, w), dtype=bool)
    s_k_total = np.zeros((h, w), dtype=bool)
    narrow_total_px = 0
    bridge_total_px = 0
    any_completed = False
    assembly_ids: List[str] = []
    chosen_mode: Optional[str] = None
    chosen_parent: Optional[int] = None
    chosen_role: Optional[str] = None

    for asm in matching_asms:
        assembly_ids.append(asm["assembly_id"])
        part_by_z = {int(p["z_idx"]): p for p in asm["parts"]}
        info_k = part_by_z.get(int(k), {})
        desc, sibs, s_mode, parent_z = _compute_descendants_and_siblings(k, asm)
        if chosen_mode is None:
            chosen_mode = s_mode
        if chosen_parent is None and parent_z is not None:
            chosen_parent = parent_z
        if chosen_role is None:
            chosen_role = str(info_k.get("part_role") or "") or None

        roi, env = _assembly_roi_and_envelope(k, asm, z_map, fg, t_ap, eff_ppm)
        v_k_a = orig_k & roi
        s_k = (np.isin(z_map, list(sibs)) & fg & roi & (~v_k_a)) if sibs else np.zeros((h, w), dtype=bool)
        # Also exclude non-assembly upper layers (> k) not in desc
        all_asm_zs = {int(p["z_idx"]) for p in asm["parts"]}
        other_upper = [z for z in range(int(k) + 1, n_planes) if z not in all_asm_zs and z not in bg_ids]
        if other_upper:
            s_k |= (np.isin(z_map, other_upper) & fg & roi & (~v_k_a))
        s_k_total |= s_k

        if not desc:
            continue

        raw_desc = np.isin(z_map, list(desc)) & fg & roi & (~t_ap) & (~s_k)
        # Clip U_k to assembly's local silhouette envelope (expanded only across directly touching descendant parts)
        if v_k_a.any():
            direct_children = {
                int(p["z_idx"])
                for p in asm["parts"]
                if p.get("parent_z_idx") is not None and int(p["parent_z_idx"]) == int(k)
            }
            seed_env = (cv2.dilate(v_k_a.astype(np.uint8), _K5) > 0) & raw_desc
            u_touch = _geodesic_reachable(raw_desc, seed_env)
            # Also include explicit direct-child components inside env (for 100%-occluded subparts like gloved hand)
            if direct_children:
                dc_m = np.isin(z_map, list(direct_children)) & raw_desc & (env | roi)
                if dc_m.any():
                    n_dc, dc_lbl, dc_st, _ = cv2.connectedComponentsWithStats(dc_m.astype(np.uint8), connectivity=8)
                    min_dc_px = max(9, int(round(1.5 * eff_ppm * eff_ppm)))
                    for did in range(1, n_dc):
                        if int(dc_st[did, cv2.CC_STAT_AREA]) >= min_dc_px:
                            u_touch |= _geodesic_reachable(raw_desc, dc_lbl == did)
            u_k = u_touch & (env | roi)
        else:
            u_k = raw_desc & (env | roi)

        if not u_k.any():
            continue
        u_k_total |= u_k

        # 1. Enclosed occlusion fill (>= 70% covered by U_k, independent of exterior touching via V_k | U_k)
        enc_fill = np.zeros((h, w), dtype=bool)
        if v_k_a.any():
            # Cavities inside V_k_a alone or enclosed by V_k_a | U_k
            holes_vk = binary_fill_holes(v_k_a) & (~v_k_a) & (~t_ap) & (~s_k) & fg
            holes_combo = binary_fill_holes(v_k_a | u_k) & (~(v_k_a | u_k)) & (~t_ap) & (~s_k) & fg
            cand_holes = holes_vk | holes_combo
            if cand_holes.any():
                nh, hl, hs, _ = cv2.connectedComponentsWithStats(cand_holes.astype(np.uint8), connectivity=8)
                for hid in range(1, nh):
                    ha = int(hs[hid, cv2.CC_STAT_AREA])
                    if ha <= 0:
                        continue
                    hm = hl == hid
                    if float((hm & u_k).sum()) >= 0.70 * float(ha):
                        enc_fill |= (hm & u_k)

        # 2. Unified 0.45 mm setback strictly along U_k-to-background boundaries
        #    (leaving internal V_k-adjacent and assembly-sibling borders un-eroded).
        asm_interior = v_k_a | u_k | (np.isin(z_map, list(all_asm_zs)) & fg & roi & (~t_ap))
        ext_bg = (~asm_interior) | t_ap
        setback_px_req = max(1.5, 1.0 + float(AMODAL_BG_SETBACK_MM) * eff_ppm)
        if ext_bg.any():
            padded_non_bg = np.pad(~ext_bg, 1, mode="constant", constant_values=False)
            edt_ext_px = distance_transform_edt(padded_non_bg)[1:-1, 1:-1]
            u_k_core = u_k & (edt_ext_px >= setback_px_req)
        else:
            edt_ext_px = np.full((h, w), float(max(h, w)), dtype=np.float32)
            u_k_core = u_k.copy()
        u_core_total |= u_k_core

        # 3. Narrow-part (< 1.10 mm) medial-spine / constrained geodesic bridging fallback
        r_collar = max(2, int(math.ceil(1.0 + (AMODAL_BG_SETBACK_MM + 0.25) * eff_ppm)))
        k_collar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_collar + 1, 2 * r_collar + 1))
        core_covered = (cv2.dilate(u_k_core.astype(np.uint8), k_collar) > 0) & u_k
        narrow_dropped = u_k & (~core_covered)
        narrow_fallback = np.zeros((h, w), dtype=bool)
        if narrow_dropped.any():
            r_link = max(2, int(math.ceil(0.65 * eff_ppm)))
            k_link = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_link + 1, 2 * r_link + 1))
            narrow_with_collar = (narrow_dropped | (cv2.dilate(narrow_dropped.astype(np.uint8), k_link) > 0)) & u_k
            # Keep 1-px inset inside U_k wherever local width >= 3 px, else medial skeleton
            narrow_inset = narrow_with_collar & (edt_ext_px > 1.0)
            spine = _zhang_suen_thinning(narrow_with_collar) & u_k
            # Keep narrow_inset on < 1.10 mm features + skeleton where 1-2 px thin
            narrow_cand = (narrow_inset | spine) & (~t_ap) & (~s_k) & fg
            # Restrict to components connected to V_k_a / U_k_core or explicit direct children
            anchor_seed = v_k_a | u_k_core
            if anchor_seed.any():
                narrow_conn = _geodesic_reachable(narrow_cand | anchor_seed, anchor_seed) & narrow_cand
                narrow_fallback |= narrow_conn
            # Also keep standalone narrow direct-child straps/cuffs not touching V_k_a
            n_nd, nd_lbl, nd_st, _ = cv2.connectedComponentsWithStats(narrow_cand.astype(np.uint8), connectivity=8)
            for nid in range(1, n_nd):
                if int(nd_st[nid, cv2.CC_STAT_AREA]) >= 4:
                    nc = nd_lbl == nid
                    if not (nc & narrow_fallback).any():
                        # Check if its U_k pixels come from a direct child or support a V_k_a lobe
                        if (cv2.dilate(nc.astype(np.uint8), _K5) & v_k_a).any() or not v_k_a.any():
                            narrow_fallback |= nc
                        else:
                            # Direct child (e.g. narrow strap/cuff)
                            dc_set = {
                                int(p["z_idx"])
                                for p in asm["parts"]
                                if p.get("parent_z_idx") is not None and int(p["parent_z_idx"]) == int(k)
                            }
                            if dc_set and (nc & np.isin(z_map, list(dc_set))).any():
                                narrow_fallback |= nc

        narrow_total_px += int((narrow_fallback & (~u_k_core)).sum())
        u_effective = (u_k_core | narrow_fallback | enc_fill) & u_k & (~t_ap) & (~s_k) & fg

        # 4. Split-lobe constrained geodesic / MST constructive bridging
        base_seed = v_k_a | enc_fill
        bridges = np.zeros((h, w), dtype=bool)
        if base_seed.any() and u_effective.any():
            n_lobes = int(cv2.connectedComponents(base_seed.astype(np.uint8), connectivity=8)[0] - 1)
            if n_lobes >= 2 or s_mode in ("amodal_base", "occluded_subpart"):
                bridges = _bridge_split_lobes_mst(base_seed, u_effective, t_ap, s_k, eff_ppm, min_part_width_mm=3.0)
                bridge_total_px += int(bridges.sum())

        # 5. Geodesic morphological propagation for amodal_base / occluded_subpart
        added_a = (enc_fill | bridges) & u_k & (~t_ap) & (~s_k) & fg
        if s_mode in ("amodal_base", "occluded_subpart"):
            prop_domain = (base_seed | u_effective) & (~t_ap) & (~s_k) & fg
            if base_seed.any():
                reached = _geodesic_reachable(prop_domain, base_seed) & u_effective
                added_a |= reached
            # Also retain explicit direct-child backing plateaus (e.g. 100%-occluded hand under glove)
            dc_zs = {
                int(p["z_idx"])
                for p in asm["parts"]
                if p.get("parent_z_idx") is not None and int(p["parent_z_idx"]) == int(k)
            }
            if dc_zs:
                dc_u = u_effective & np.isin(z_map, list(dc_zs))
                if dc_u.any():
                    added_a |= _geodesic_reachable(u_effective, dc_u)
                # Ensure >= 0.85 adhesive overlap on small direct-child parts while preserving >= 0.45 mm sky setback on large/landform children
                dc_all = u_k & np.isin(z_map, list(dc_zs))
                small_dc_max_px = max(64, int(round(35.0 * eff_ppm * eff_ppm)))
                if dc_all.any():
                    n_dcc, dcc_lbl, dcc_st, _ = cv2.connectedComponentsWithStats(dc_all.astype(np.uint8), connectivity=8)
                    for did in range(1, n_dcc):
                        d_area = int(dcc_st[did, cv2.CC_STAT_AREA])
                        if d_area < 4 or d_area >= small_dc_max_px:
                            continue
                        d_comp = dcc_lbl == did
                        cov_px = int((d_comp & (v_k_a | added_a)).sum())
                        if cov_px < int(math.ceil(0.85 * float(d_area))):
                            for thr_px in (max(1.5, 0.25 * eff_ppm), 1.01):
                                cand_d = d_comp & (edt_ext_px > float(thr_px)) & (~t_ap) & (~s_k) & fg
                                added_a |= cand_d
                                if int((d_comp & (v_k_a | added_a)).sum()) >= int(math.ceil(0.85 * float(d_area))):
                                    break
        elif s_mode == "enclosing_frame":
            # Enclosing frame: only fill under direct overlay children, never bridge across T_ap
            dc_zs = {
                int(p["z_idx"])
                for p in asm["parts"]
                if p.get("parent_z_idx") is not None and int(p["parent_z_idx"]) == int(k)
            }
            if dc_zs:
                dc_u = u_effective & np.isin(z_map, list(dc_zs))
                added_a |= dc_u

        # Reconnect tiny V_k_a boundary fragments severed by U_k_core setback along V_k/U_k seams
        if v_k_a.any() and (u_k & (edt_ext_px > 1.0)).any():
            cur_comb = (v_k_a | added_a) & (~t_ap) & (~s_k) & fg
            n_cur, cur_lbl, cur_st, _ = cv2.connectedComponentsWithStats(cur_comb.astype(np.uint8), connectivity=8)
            if n_cur > 2:
                main_cid = 1 + int(np.argmax(cur_st[1:, cv2.CC_STAT_AREA]))
                main_m = cur_lbl == main_cid
                reconn_dom = (cur_comb | (u_k & (edt_ext_px > 1.0))) & (~t_ap) & (~s_k) & fg
                frag_max_px = max(8, int(round(0.5 * eff_ppm * eff_ppm)))
                for cid in range(1, n_cur):
                    if cid == main_cid:
                        continue
                    c_area = int(cur_st[cid, cv2.CC_STAT_AREA])
                    if c_area <= frag_max_px or s_mode in ("amodal_base", "occluded_subpart"):
                        frag_m = (cur_lbl == cid) & v_k_a
                        if frag_m.any():
                            sp = _geodesic_shortest_path_mask(reconn_dom, frag_m, main_m)
                            if sp.any():
                                added_a |= (sp & u_k)

        # Prune any detached tiny added_a speckles (< min_part_px) not connected to V_k_a or a larger plateau
        if added_a.any():
            comb_chk = (v_k_a | added_a) & (~t_ap) & (~s_k) & fg
            n_chk, chk_lbl, chk_st, _ = cv2.connectedComponentsWithStats(comb_chk.astype(np.uint8), connectivity=8)
            min_add_cc_px = max(9, int(round(1.5 * eff_ppm * eff_ppm)))
            for cid in range(1, n_chk):
                if int(chk_st[cid, cv2.CC_STAT_AREA]) < min_add_cc_px:
                    cm = chk_lbl == cid
                    if not (cm & v_k_a).any():
                        added_a[cm] = False

        # Strictly clamp added_a inside U_k & (~T_ap) & (~S_k) & fg (zero outside bleed!)
        added_a &= u_k & (~t_ap) & (~s_k) & fg
        if added_a.any():
            out_mask |= added_a
            any_completed = True

    # Verify zero outside bleed invariant
    added_all = out_mask & (~orig_k)
    outside_bleed = added_all & ((~u_k_total) | t_ap | (~fg) | s_k_total)
    if outside_bleed.any():
        out_mask[outside_bleed] = False
        added_all = out_mask & (~orig_k)
    outside_bleed_px = int((added_all & ((~u_k_total) | t_ap | (~fg) | s_k_total)).sum())

    return {
        "mask": out_mask,
        "U_k": u_k_total,
        "U_k_core": u_core_total,
        "S_k": s_k_total,
        "outside_bleed_px": outside_bleed_px,
        "amodal_completed": bool(any_completed and added_all.any()),
        "support_mode": chosen_mode,
        "parent_z_idx": chosen_parent,
        "assembly_ids": assembly_ids,
        "part_role": chosen_role,
        "added_px": int(added_all.sum()),
        "narrow_fallback_px": int(narrow_total_px),
        "bridge_px": int(bridge_total_px),
    }


def simplify_occluded_seams(
    mask_k: np.ndarray,
    occ_above_k: np.ndarray,
    true_aperture_mask: Optional[np.ndarray] = None,
    *,
    fg_mask: Optional[np.ndarray] = None,
    orig_mask_k: Optional[np.ndarray] = None,
    ppm: float = 6.0,
    deep_inset_mm: float = 0.80,
    close_radius_mm: float = 0.60,
    simplify_tol_mm: float = 0.20,
) -> np.ndarray:
    """Apply 0.60 mm closing + polygon simplification ONLY >= 0.80 mm deep inside occ_above[k], clamped safely."""
    m_k = mask_k > 0
    if not m_k.any():
        return m_k.copy()
    h, w = m_k.shape
    eff_ppm = _estimate_ppm(h, w, ppm)
    occ = occ_above_k > 0
    if not occ.any():
        return m_k.copy()
    t_ap = (
        (true_aperture_mask > 0)
        if (isinstance(true_aperture_mask, np.ndarray) and true_aperture_mask.shape == (h, w))
        else np.zeros((h, w), dtype=bool)
    )
    fg = (fg_mask > 0) if (isinstance(fg_mask, np.ndarray) and fg_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
    orig_k = (orig_mask_k > 0) if (isinstance(orig_mask_k, np.ndarray) and orig_mask_k.shape == (h, w)) else m_k

    clamp_mask = (occ & (~t_ap) & fg) | orig_k
    padded_occ = np.pad(occ, 1, mode="constant", constant_values=False)
    edt_occ_mm = distance_transform_edt(padded_occ)[1:-1, 1:-1] / max(eff_ppm, 1e-6)
    deep_occ = edt_occ_mm >= float(deep_inset_mm)
    if not deep_occ.any():
        return m_k & clamp_mask

    r_close = max(1, int(round(float(close_radius_mm) * eff_ppm)))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_close + 1, 2 * r_close + 1))
    closed = cv2.morphologyEx(m_k.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0

    eps_px = max(0.5, float(simplify_tol_mm) * eff_ppm)
    cnts, hier = cv2.findContours(closed.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    simp_u8 = np.zeros((h, w), dtype=np.uint8)
    if cnts and hier is not None:
        h_arr = hier[0]
        for idx, cnt in enumerate(cnts):
            if int(h_arr[idx][3]) != -1 or len(cnt) < 3:
                continue
            approx_ext = cv2.approxPolyDP(cnt, eps_px, True)
            if len(approx_ext) >= 3:
                cv2.drawContours(simp_u8, [approx_ext], -1, 1, -1)
            ch = int(h_arr[idx][2])
            while ch != -1:
                if len(cnts[ch]) >= 3:
                    approx_hole = cv2.approxPolyDP(cnts[ch], eps_px, True)
                    if len(approx_hole) >= 3:
                        cv2.drawContours(simp_u8, [approx_hole], -1, 0, -1)
                ch = int(h_arr[ch][0])
    simp_m = simp_u8 > 0
    if not simp_m.any():
        simp_m = closed

    out = np.where(deep_occ, simp_m, m_k) & clamp_mask
    # Never lose visible/non-deep orig_k pixels
    out |= (orig_k & (~deep_occ) & (~t_ap))
    return out


def resolve_support_layer_indices(
    layer_metadata: Optional[Sequence[Any]],
    *,
    object_assemblies: Optional[Sequence[Dict[str, Any]]] = None,
    z_idx_to_layer_idx: Optional[Dict[int, int]] = None,
) -> Dict[int, int]:
    """Resolve child layer_idx -> supporting parent layer_idx from metadata and/or object_assemblies."""
    if not layer_metadata:
        return {}

    def _get(meta: Any, key: str) -> Any:
        if isinstance(meta, dict):
            return meta.get(key)
        return getattr(meta, key, None)

    n = len(layer_metadata)
    z_to_layer: Dict[int, int] = dict(z_idx_to_layer_idx or {})
    for idx, meta in enumerate(layer_metadata):
        zi = _get(meta, "z_idx")
        if zi is not None and not isinstance(zi, bool):
            try:
                z_to_layer.setdefault(int(zi), idx)
            except (TypeError, ValueError):
                pass
        else:
            z_to_layer.setdefault(idx, idx)

    asm_parent_by_z: Dict[int, int] = {}
    for asm in _normalize_assemblies(object_assemblies) if object_assemblies else ():
        base_z = int(asm["base_z_idx"])
        for pt in asm["parts"]:
            pz = int(pt["z_idx"])
            p_parent = pt.get("parent_z_idx")
            if p_parent is not None:
                asm_parent_by_z.setdefault(pz, int(p_parent))
            elif pz > base_z:
                asm_parent_by_z.setdefault(pz, base_z)

    out: Dict[int, int] = {}
    for child_i, meta in enumerate(layer_metadata):
        sup_li = _get(meta, "support_layer_idx")
        if sup_li is not None and not isinstance(sup_li, bool):
            try:
                si = int(sup_li)
                if 0 <= si < child_i:
                    out[child_i] = si
                    continue
            except (TypeError, ValueError):
                pass
        pzi = _get(meta, "parent_z_idx")
        if pzi is None:
            mzi = _get(meta, "z_idx")
            if mzi is not None and not isinstance(mzi, bool):
                try:
                    pzi = asm_parent_by_z.get(int(mzi))
                except (TypeError, ValueError):
                    pzi = None
            else:
                pzi = asm_parent_by_z.get(child_i)
        if pzi is not None and not isinstance(pzi, bool):
            try:
                pi = z_to_layer.get(int(pzi))
                if pi is not None and 0 <= int(pi) < child_i:
                    out[child_i] = int(pi)
            except (TypeError, ValueError):
                pass
    return out


def remap_support_layer_indices(
    support_layer_indices: Optional[Dict[int, int]],
    old_to_new: Dict[int, int],
    *,
    fallback_chain: Optional[Dict[int, int]] = None,
) -> Dict[int, int]:
    """Remap child -> parent layer indices 1:1 across stack compression or layer pruning."""
    if not support_layer_indices or not old_to_new:
        return {}
    chain = dict(support_layer_indices)
    if fallback_chain:
        for k, v in fallback_chain.items():
            chain.setdefault(int(k), int(v))

    out: Dict[int, int] = {}
    for old_child, old_parent in support_layer_indices.items():
        if int(old_child) not in old_to_new:
            continue
        new_child = int(old_to_new[int(old_child)])
        cur_p: Optional[int] = int(old_parent)
        seen: Set[int] = {int(old_child)}
        while cur_p is not None and cur_p not in seen:
            seen.add(cur_p)
            if cur_p in old_to_new:
                cand_new_p = int(old_to_new[cur_p])
                if 0 <= cand_new_p < new_child:
                    out[new_child] = cand_new_p
                    break
            cur_p = chain.get(cur_p)
    return out


def remap_layer_metadata_and_assemblies(
    layer_metadata: Sequence[Dict[str, Any]],
    object_assemblies: Sequence[Dict[str, Any]],
    old_to_new: Dict[int, int],
    *,
    support_layer_indices: Optional[Dict[int, int]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[int, int]]:
    """Remap layer_metadata, object_assemblies, and support_layer_indices 1:1 across compression/pruning."""
    new_to_olds: Dict[int, List[int]] = {}
    for ok, nv in sorted(old_to_new.items()):
        new_to_olds.setdefault(int(nv), []).append(int(ok))

    max_new = max(new_to_olds.keys()) if new_to_olds else -1
    base_sup = support_layer_indices if support_layer_indices is not None else resolve_support_layer_indices(layer_metadata)
    remapped_sup = remap_support_layer_indices(base_sup, old_to_new)

    new_meta: List[Dict[str, Any]] = []
    for ni in range(max_new + 1):
        olds = new_to_olds.get(ni, [])
        chosen: Dict[str, Any] = {}
        # Prefer metadata from the highest/most-protective kept old layer
        for ok in sorted(olds, reverse=True):
            if 0 <= ok < len(layer_metadata) and isinstance(layer_metadata[ok], dict):
                chosen = dict(layer_metadata[ok])
                break
        if ni in remapped_sup:
            chosen["support_layer_idx"] = int(remapped_sup[ni])
            chosen["parent_z_idx"] = int(remapped_sup[ni])
        else:
            chosen.pop("support_layer_idx", None)
            if chosen.get("parent_z_idx") is not None:
                p_old = int(chosen["parent_z_idx"])
                if p_old in old_to_new and 0 <= int(old_to_new[p_old]) < ni:
                    chosen["parent_z_idx"] = int(old_to_new[p_old])
                else:
                    chosen.pop("parent_z_idx", None)
        new_meta.append(chosen)

    remapped_asms: List[Dict[str, Any]] = []
    for asm in _normalize_assemblies(object_assemblies):
        new_parts: List[Dict[str, Any]] = []
        seen_pz: Set[int] = set()
        for pt in asm["parts"]:
            oz = int(pt["z_idx"])
            if oz not in old_to_new:
                continue
            nz = int(old_to_new[oz])
            if nz in seen_pz:
                continue
            seen_pz.add(nz)
            np_dict = dict(pt)
            np_dict["z_idx"] = nz
            if nz in remapped_sup:
                np_dict["parent_z_idx"] = int(remapped_sup[nz])
            elif pt.get("parent_z_idx") is not None:
                op = int(pt["parent_z_idx"])
                if op in old_to_new and 0 <= int(old_to_new[op]) < nz:
                    np_dict["parent_z_idx"] = int(old_to_new[op])
                else:
                    np_dict.pop("parent_z_idx", None)
            new_parts.append(np_dict)
        if not new_parts:
            continue
        ob = int(asm["base_z_idx"])
        nb = int(old_to_new[ob]) if ob in old_to_new else min(p["z_idx"] for p in new_parts)
        new_aps: List[Dict[str, Any]] = []
        for ap in asm.get("true_apertures") or []:
            ap_c = dict(ap)
            orz = int(ap_c.get("reveals_z_idx", 0))
            ap_c["reveals_z_idx"] = int(old_to_new[orz]) if orz in old_to_new else 0
            new_aps.append(ap_c)
        asm_c = dict(asm)
        asm_c["base_z_idx"] = nb
        asm_c["parts"] = new_parts
        asm_c["true_apertures"] = new_aps
        remapped_asms.append(asm_c)

    return new_meta, _normalize_assemblies(remapped_asms, n_planes=len(new_meta) if new_meta else None), remapped_sup


def verify_adhesive_overlap(
    masks: Sequence[np.ndarray],
    layer_metadata: Optional[Sequence[Any]] = None,
    support_layer_indices: Optional[Dict[int, int]] = None,
    bondings: Optional[Sequence[str]] = None,
    true_aperture_mask: Optional[np.ndarray] = None,
    *,
    ppm: float = 6.0,
    min_overlap_frac: float = 0.85,
    min_foam_plateau_mm: float = 4.5,
) -> Dict[str, Any]:
    """Verify >= 85% adhesive overlap and >= 4.5x4.5 mm foam landing plateaus for child/parent layer pairs."""
    if not masks:
        return {"passed": True, "min_overlap_frac": 1.0, "per_pair": [], "violations": []}
    h, w = masks[0].shape[:2]
    eff_ppm = _estimate_ppm(h, w, ppm)
    t_ap = (
        (true_aperture_mask > 0)
        if (isinstance(true_aperture_mask, np.ndarray) and true_aperture_mask.shape == (h, w))
        else np.zeros((h, w), dtype=bool)
    )
    sup_map = (
        dict(support_layer_indices)
        if support_layer_indices is not None
        else resolve_support_layer_indices(layer_metadata)
    )

    def _bonding_for(idx: int) -> str:
        if bondings is not None and 0 <= idx < len(bondings):
            return str(bondings[idx] or "FLAT_GLUE").strip().upper()
        if layer_metadata is not None and 0 <= idx < len(layer_metadata):
            m = layer_metadata[idx]
            raw = m.get("sub_stack_bonding") if isinstance(m, dict) else getattr(m, "sub_stack_bonding", None)
            if str(raw or "").strip().upper() == "FOAM_SPACER":
                return "FOAM_TAPE"
        return "FLAT_GLUE"

    per_pair: List[Dict[str, Any]] = []
    violations: List[Dict[str, Any]] = []
    min_seen = 1.0

    for child_i, parent_i in sorted(sup_map.items()):
        if not (0 <= int(parent_i) < int(child_i) < len(masks)):
            continue
        m_child = (masks[int(child_i)] > 0) & (~t_ap)
        m_parent = masks[int(parent_i)] > 0
        c_area = int(m_child.sum())
        if c_area == 0:
            ov_frac = 1.0
        else:
            ov_frac = float((m_child & m_parent).sum()) / float(c_area)
        min_seen = min(min_seen, ov_frac)
        ov_ok = ov_frac >= float(min_overlap_frac)

        bonding = _bonding_for(int(child_i))
        foam_ok = True
        plateau_w_mm = 0.0
        if bonding in ("FOAM_TAPE", "FOAM_SPACER"):
            landing = m_child & m_parent
            plateau_w_mm = _inscribed_width_mm(landing, eff_ppm) if landing.any() else 0.0
            foam_ok = plateau_w_mm >= float(min_foam_plateau_mm) - 1e-3

        pair_ok = ov_ok and foam_ok
        rec = {
            "child_layer_idx": int(child_i),
            "parent_layer_idx": int(parent_i),
            "bonding": bonding,
            "overlap_frac": round(ov_frac, 4),
            "overlap_ok": ov_ok,
            "foam_plateau_width_mm": round(plateau_w_mm, 3),
            "foam_plateau_ok": foam_ok,
            "passed": pair_ok,
        }
        per_pair.append(rec)
        if not pair_ok:
            violations.append(rec)

    return {
        "passed": len(violations) == 0,
        "min_overlap_frac": round(min_seen, 4),
        "per_pair": per_pair,
        "violations": violations,
    }


def apply_object_native_amodal(
    z_map: np.ndarray,
    z_planes: Sequence[Dict[str, Any]],
    *,
    object_assemblies: Optional[Sequence[Dict[str, Any]]] = None,
    focal_heroes: Optional[Any] = None,
    adapted_rgb: Optional[np.ndarray] = None,
    glow_z0_in: Optional[np.ndarray] = None,
    luminous_win_open: Optional[np.ndarray] = None,
    bg_set: Optional[Sequence[int] | Set[int]] = None,
    fg_mask: Optional[np.ndarray] = None,
    is_framed: bool = True,
    ppm: float = 6.0,
    style_profile: Optional[str] = None,
    diecut_cumulative_aperture_stack: bool = False,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full object-native assembly resolution, true-aperture protection, amodal completion, and seam smoothing."""
    h, w = z_map.shape
    n_planes = len(z_planes)
    if not is_object_native_mode_enabled(
        style_profile=style_profile,
        diecut_cumulative_aperture_stack=diecut_cumulative_aperture_stack,
        mode=mode,
    ):
        return {
            "enabled": False,
            "object_assemblies": [],
            "true_aperture_mask": np.zeros((h, w), dtype=bool),
            "true_aperture_bboxes_px": [],
            "completed_masks": {},
            "layer_metadata": [{} for _ in range(n_planes)],
            "support_layer_indices": {},
            "outside_bleed_px": 0,
        }

    eff_ppm = _estimate_ppm(h, w, ppm)
    fg = (fg_mask > 0) if (isinstance(fg_mask, np.ndarray) and fg_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
    eff_bg = _resolve_bg_set(z_planes, bg_set=bg_set, is_framed=is_framed)

    # First pass of true apertures (using explicit assemblies if supplied)
    ap_res = build_true_aperture_mask(
        z_map,
        z_planes,
        object_assemblies=object_assemblies,
        adapted_rgb=adapted_rgb,
        glow_z0_in=glow_z0_in,
        luminous_win_open=luminous_win_open,
        bg_set=eff_bg,
        fg_mask=fg,
        focal_heroes=focal_heroes,
        is_framed=is_framed,
        ppm=eff_ppm,
    )
    t_ap = ap_res["true_aperture_mask"]

    if object_assemblies:
        assemblies = _normalize_assemblies(object_assemblies, n_planes=n_planes)
    else:
        assemblies = infer_object_assemblies(
            z_map,
            z_planes,
            focal_heroes=focal_heroes,
            bg_set=eff_bg,
            fg_mask=fg,
            true_aperture_mask=t_ap,
            is_framed=is_framed,
            ppm=eff_ppm,
        )
        # Refine T_ap with inferred assemblies
        if assemblies:
            ap_res = build_true_aperture_mask(
                z_map,
                z_planes,
                object_assemblies=assemblies,
                adapted_rgb=adapted_rgb,
                glow_z0_in=glow_z0_in,
                luminous_win_open=luminous_win_open,
                bg_set=eff_bg,
                fg_mask=fg,
                focal_heroes=focal_heroes,
                is_framed=is_framed,
                ppm=eff_ppm,
            )
            t_ap = ap_res["true_aperture_mask"]

    classification = classify_occlusion_and_apertures(
        z_map,
        z_planes,
        assemblies,
        t_ap,
        adapted_rgb=adapted_rgb,
        bg_set=eff_bg,
        fg_mask=fg,
        reveals_z_map=ap_res["reveals_z_map"],
        ppm=eff_ppm,
    )

    completed_masks: Dict[int, np.ndarray] = {}
    layer_meta: List[Dict[str, Any]] = [{"z_idx": i} for i in range(n_planes)]
    total_bleed_px = 0
    occ_accum = np.zeros((h, w), dtype=bool)

    for k in range(n_planes - 1, -1, -1):
        orig_k = (z_map == k) & fg
        if k in eff_bg:
            completed_masks[k] = orig_k
            continue
        comp_res = complete_amodal_part_mask(
            k,
            z_map,
            z_planes,
            assemblies,
            t_ap,
            fg_mask=fg,
            bg_set=eff_bg,
            ppm=eff_ppm,
            adapted_rgb=adapted_rgb,
        )
        m_k = comp_res["mask"]
        if comp_res["amodal_completed"] and occ_accum.any():
            m_k = simplify_occluded_seams(
                m_k,
                occ_accum,
                t_ap,
                fg_mask=fg,
                orig_mask_k=orig_k,
                ppm=eff_ppm,
            )
        completed_masks[k] = m_k
        total_bleed_px += int(comp_res["outside_bleed_px"])
        if comp_res["assembly_ids"]:
            layer_meta[k].update({
                "amodal_completed": bool(comp_res["amodal_completed"]),
                "support_mode": comp_res["support_mode"],
                "parent_z_idx": comp_res["parent_z_idx"],
                "support_layer_idx": comp_res["parent_z_idx"],
                "assembly_ids": list(comp_res["assembly_ids"]),
                "part_role": comp_res["part_role"],
            })
        occ_accum |= (m_k & (~t_ap))

    sup_indices = resolve_support_layer_indices(layer_meta, object_assemblies=assemblies)
    return {
        "enabled": True,
        "object_assemblies": assemblies,
        "true_aperture_mask": t_ap,
        "reveals_z_map": ap_res["reveals_z_map"],
        "true_aperture_bboxes_px": ap_res["true_aperture_bboxes_px"],
        "classification": classification,
        "completed_masks": completed_masks,
        "layer_metadata": layer_meta,
        "support_layer_indices": sup_indices,
        "outside_bleed_px": total_bleed_px,
    }
