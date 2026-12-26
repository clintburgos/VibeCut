"""Own shadowbox and LED lightbox aperture framing, registration pinholes, and symmetrical corner filigree."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts import PACK_FRAME_HEXES, normalize_hex_color
from vendor.py.custom_frames_v2 import apply_shadowbox_frame_v2, build_frame_vector_layers
from vendor.py.ornate_frame_filigree import carve_safe_interior_motifs, inject_frame_filigree
from vendor.py.registration_and_export import add_registration_pinholes


def _hex_cie_lightness(hex_color: str) -> float:
    """Compute exact CIE L* (0..100) lightness for a '#RRGGBB' sRGB hex color."""
    hx = hex_color.lstrip("#")
    r, g, b = (int(hx[i:i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    y = 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)
    return (116.0 * (y ** (1.0 / 3.0)) - 16.0) if y > 0.008856 else (903.3 * y)


def resolve_frame_hexes(
    pack_theme: str,
    n_bevel_steps: int,
    filigree_style: str = "none",
    *,
    custom_palette: Optional[Sequence[str]] = None,
    palette_locked: bool = False,
) -> Tuple[str, ...]:
    """Return canonical bevel mat frame hex palette for a pack theme, filigree style, or locked custom palette."""
    pal: List[str] = []
    if custom_palette:
        seen = set()
        for raw_hx in custom_palette:
            if raw_hx is None or (isinstance(raw_hx, str) and not raw_hx.strip()):
                continue
            try:
                hx = normalize_hex_color(raw_hx)
            except ValueError:
                continue
            if hx not in seen:
                seen.add(hx)
                pal.append(hx)

    if palette_locked and not pal:
        raise ValueError("palette_locked=True requires custom_palette with at least one valid '#RRGGBB' color.")

    if pal:
        by_l_desc = sorted(pal, key=_hex_cie_lightness, reverse=True)
        has_filigree = filigree_style not in ("", "none", None)
        if len(by_l_desc) == 1:
            tri = (by_l_desc[0], by_l_desc[0], by_l_desc[0])
        elif has_filigree:
            # Light inner lip / dark contrast backing behind filigree / lightest front filigree sheet
            lightest = by_l_desc[0]
            darkest = by_l_desc[-1]
            inner_light = by_l_desc[1] if len(by_l_desc) >= 3 else lightest
            tri = (inner_light, darkest, lightest)
        else:
            # Clean bevels: lightest -> second-lightest -> alternating owned color (strictly inside custom_palette)
            c0 = by_l_desc[0]
            c1 = by_l_desc[1]
            c2 = by_l_desc[2] if len(by_l_desc) >= 3 else c0
            tri = (c0, c1, c2)
        if n_bevel_steps >= 2:
            return tri
        return tri[1:] if has_filigree else tri[:2]

    if pack_theme in PACK_FRAME_HEXES:
        tri = PACK_FRAME_HEXES[pack_theme]
    elif filigree_style not in ("", "none", None):
        tri = ("#DDD0B8", "#1B3644", "#EFE3C8")
    else:
        tri = ("#EFE3C8", "#DDD0B8", "#EDE4D3")
    return tri if n_bevel_steps >= 2 else tri[1:]


def apply_frame(
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    ppm: float,
    pad_px: int,
    shape: str = "arch",
    n_bevel_steps: int = 2,
    frame_swatch_hexes: Tuple[str, ...] = ("#EFE3C8", "#DDD0B8", "#EDE4D3"),
    text_boxes: Optional[List[Dict[str, Any]]] = None,
    text_margin_mm: float = 5.5,
    clamp_interior: bool = False,
    protect_tail: int = 0,
) -> Tuple[List[np.ndarray], List[str], List[str], List[Tuple[float, float]]]:
    """Append text-safe bevel mat frame sheets and punch registration pinholes."""
    return apply_shadowbox_frame_v2(
        masks,
        colors,
        bondings,
        ppm,
        pad_px,
        shape=shape,
        n_bevel_steps=n_bevel_steps,
        bevel_step_mm=2.2,
        frame_swatch_hexes=frame_swatch_hexes,
        text_boxes=text_boxes,
        text_margin_mm=text_margin_mm,
        clamp_interior=clamp_interior,
        protect_tail=int(protect_tail or 0),
    )


def apply_pinholes_only(
    masks: List[np.ndarray],
    pad_px: int,
    ppm: float,
    hole_d_mm: float = 1.8,
) -> Tuple[List[np.ndarray], List[Tuple[float, float]]]:
    """Punch hidden-margin registration pinholes on frameless shadowboxes or lightboxes."""
    return add_registration_pinholes(masks, pad_px, ppm, hole_d_mm=hole_d_mm)


def carve_filigree(
    frame_mask: np.ndarray,
    ppm: float,
    style: str = "botanical",
    pin_centers_mm: Optional[List[Tuple[float, float]]] = None,
    rim_margin_mm: float = 3.2,
    min_web_mm: float = 2.2,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Carve peel-safe, hairpin-free symmetrical corner filigree into a shadowbox frame sheet."""
    st = str(style or "none").strip().lower()
    # Calibrate inner aperture rim (>=3.0mm) and inter-cut cardstock ribs (>=2.0/2.2mm) so
    # compact arch/oval spandrels stay bold and foam-concealed rather than eroding to specks.
    eff_rim = max(3.0, min(float(rim_margin_mm), 3.2)) if float(rim_margin_mm) <= 5.0 else float(rim_margin_mm)
    eff_web = max(2.0 if st == "botanical" else 2.2, float(min_web_mm))
    return inject_frame_filigree(
        frame_mask,
        ppm,
        style=style,
        pin_centers_mm=pin_centers_mm,
        rim_margin_mm=eff_rim,
        min_web_mm=eff_web,
    )


def carve_interior_relief(
    masks: List[np.ndarray],
    img_rgb: Any,
    ppm: float,
    pad_px: int = 0,
    style: str = "none",
    text_boxes: Optional[List[Dict[str, Any]]] = None,
    frame_shape: Optional[str] = "arch",
    colors: Optional[List[str]] = None,
    n_bevel_steps: int = 2,
    text_margin_mm: float = 5.5,
) -> List[np.ndarray]:
    """Sculpt visible, peel-safe, foam-stable harmonious inner-aperture filigree strictly inside MatFrame."""
    if (
        len(masks) < 2
        or str(frame_shape or "").strip().lower() in ("", "none")
        or str(style or "").strip().lower() in ("", "none")
    ):
        return [m.copy() for m in masks]
    if colors is not None:
        uniq = {str(c).strip().upper() for c in colors if str(c).strip()}
        if len(uniq) <= 1:
            return [m.copy() for m in masks]
    return carve_safe_interior_motifs(
        masks,
        img_rgb,
        ppm,
        pad_px=pad_px,
        style=style,
        text_boxes=text_boxes,
        frame_shape=frame_shape,
        colors=colors,
        n_bevel_steps=n_bevel_steps,
        text_margin_mm=text_margin_mm,
    )


def build_frame_vectors(
    w_mm: float,
    h_mm: float,
    pad_mm: float = 5.0,
    shape: str = "arch",
    n_bevel_steps: int = 2,
    frame_swatch_hexes: Tuple[str, ...] = ("#EFE3C8", "#DDD0B8", "#EDE4D3"),
    ppm: float = 5.0,
    clamp_interior: bool = False,
) -> List[Dict[str, Any]]:
    """Return exact analytical cubic Bezier vector rings/paths for framed shadowbox bezel layers."""
    return build_frame_vector_layers(
        w_mm=w_mm,
        h_mm=h_mm,
        pad_mm=pad_mm,
        shape=shape,
        n_bevel_steps=n_bevel_steps,
        bevel_step_mm=2.2,
        frame_swatch_hexes=frame_swatch_hexes,
        ppm=ppm,
        clamp_interior=clamp_interior,
    )
