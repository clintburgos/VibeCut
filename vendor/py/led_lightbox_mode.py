import os
"""Compile monochrome translucent cardstock lightboxes and render Beer-Lambert LED-backlit previews."""
import sys

import cv2
import numpy as np


from .stack_painter_v8 import paint_stack_v8  # noqa: E402
from .assembly_guide_v2 import compute_human_foam_placements  # noqa: E402
from .registration_and_export import add_registration_pinholes  # noqa: E402
from .custom_frames_v2 import apply_shadowbox_frame_v2  # noqa: E402
from .exact_frame_fit import fit_image_to_interior  # noqa: E402


def render_led_backlight_preview(masks_b2f, ppm, led_rgb=(255, 205, 125),
                                 alpha_per_sheet=0.40, scatter_mm=1.15):
    """Simulate Beer-Lambert optical transmission and 3mm-gap scattering through monochrome ivory sheets."""
    H, W = masks_b2f[0].shape
    sigma = max(0.8, float(scatter_mm) * float(ppm))
    ksize = int(max(3, 2 * int(round(2.5 * sigma)) + 1))

    # Back-to-front LED light propagation (uniform rear LED diffuser panel = 1.0)
    light = np.ones((H, W, 3), dtype=np.float32) * np.array(led_rgb, dtype=np.float32)
    trans = float(np.exp(-alpha_per_sheet))

    for m in masks_b2f:
        mf = m.astype(np.float32)[..., None]
        # Paper attenuates light; hollow cutout transmits 100%
        light = light * ((1.0 - mf) + mf * trans)
        # Optical diffusion across the 3mm air gap
        light = cv2.GaussianBlur(light, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    # Subtle ambient front edge rim so frontmost die-cut edges read crisply
    front_m = masks_b2f[-1].astype(np.float32)
    edge = cv2.Canny((front_m * 255).astype(np.uint8), 50, 150).astype(np.float32) / 255.0
    light = np.clip(light + edge[..., None] * 18.0, 0, 255).astype(np.uint8)
    return light


def render_daytime_unlit_preview(masks_b2f, ppm, paper_rgb=(248, 244, 234)):
    """Render unlit monochrome ivory shadowbox with soft ambient-occlusion step shadows."""
    H, W = masks_b2f[0].shape
    canvas = np.full((H, W, 3), np.array(paper_rgb, dtype=np.float32), dtype=np.float32)
    dx = max(2, int(round(0.7 * ppm)))
    dy = max(2, int(round(0.9 * ppm)))
    sig = max(1.0, 0.8 * ppm)
    ksize = int(max(3, 2 * int(round(2.5 * sig)) + 1))

    for idx, m in enumerate(masks_b2f):
        mf = m.astype(np.float32)
        if idx > 0:
            # Cast soft shadow onto layers behind
            sh = np.roll(np.roll(mf, dy, axis=0), dx, axis=1)
            sh_blur = cv2.GaussianBlur(sh, (ksize, ksize), sigmaX=sig)
            canvas *= (1.0 - 0.30 * sh_blur[..., None])
        tint = np.array(paper_rgb, dtype=np.float32) * (0.96 + 0.04 * (idx / max(len(masks_b2f) - 1, 1)))
        canvas = canvas * (1.0 - mf[..., None]) + tint * mf[..., None]
    return np.clip(canvas, 0, 255).astype(np.uint8)


def build_led_lightbox_stack(img_rgb, outer_w_mm=203.2, outer_h_mm=203.2,
                             frame_shape="arch", n_layers=8, pad_mm=5.0,
                             ppm=5.0, paper_hex="#FAF7F0"):
    """Build an 8-10 layer monochrome translucent cardstock stack for LED backlighting."""
    in_w_mm = outer_w_mm - 2.0 * pad_mm
    in_h_mm = outer_h_mm - 2.0 * pad_mm
    fitted_rgb = fit_image_to_interior(img_rgb, in_w_mm, in_h_mm, ppm=ppm)

    # Extract clean structural silhouette layers (no ornate sub-kerf cutouts needed)
    res = paint_stack_v8(
        fitted_rgb,
        w_mm=in_w_mm,
        pad_mm=pad_mm,
        max_layers=max(6, n_layers - 2),
        keep_strokes=False,
        ornate=False,
        min_width_mm=0.90,
    )
    masks = res["masks"]
    colors = res["colors"]
    pad_px = int(res["pad_px"])
    ppm_eff = float(res["ppm"])

    # Order strictly from brightest/rear (least occluding) to darkest/front (highest silhouette contrast)
    def _luma(hx):
        hx = hx.lstrip("#")
        r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
        return 0.299 * r + 0.587 * g + 0.114 * b

    # Keep L00 full back diffuser sheet solid, sort interior layers by descending luminance
    interior = list(zip(masks[1:], colors[1:]))
    interior.sort(key=lambda mc: _luma(mc[1]), reverse=True)
    ordered_masks = [masks[0]] + [m for m, _ in interior]

    # Force a continuous 5mm perimeter rim on EVERY interior sheet so 0 light leaks out the sides!
    H, W = ordered_masks[0].shape
    rim = np.ones((H, W), dtype=bool)
    rim[pad_px:H - pad_px, pad_px:W - pad_px] = False
    sealed_masks = []
    for m in ordered_masks:
        sm = m | rim
        sealed_masks.append(sm)

    mono_colors = [paper_hex] * len(sealed_masks)
    bondings = ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(sealed_masks) - 1)

    if frame_shape:
        sealed_masks, mono_colors, bondings, pin_centers = apply_shadowbox_frame_v2(
            sealed_masks, mono_colors, bondings, ppm_eff, pad_px,
            shape=frame_shape, n_bevel_steps=1, bevel_step_mm=2.5,
            frame_swatch_hexes=(paper_hex, paper_hex),
        )
    else:
        sealed_masks, pin_centers = add_registration_pinholes(sealed_masks, pad_px, ppm_eff, hole_d_mm=1.8)

    placements, eff_bondings = compute_human_foam_placements(sealed_masks, bondings, ppm_eff, max_dots=20)
    layer_names = [f"L{i:02d}_{'Base' if i == 0 else 'LED'}_Warm_Ivory" for i in range(len(sealed_masks))]
    swatches = [
        {"layer_idx": i, "orig_hex": paper_hex, "swatch_name": "65lb_Warm_Ivory_LED", "swatch_hex": paper_hex, "swatch_dE": 0.0}
        for i in range(len(sealed_masks))
    ]

    warm_led = render_led_backlight_preview(sealed_masks, ppm_eff, led_rgb=(255, 205, 125))
    cool_led = render_led_backlight_preview(sealed_masks, ppm_eff, led_rgb=(135, 195, 255))
    day_unlit = render_daytime_unlit_preview(sealed_masks, ppm_eff)

    # Check perimeter light leak (any border pixel inside outer 3mm that is False in any layer)
    leak_px = sum(int((~m[0:pad_px // 2, :]).sum()) for m in sealed_masks)
    max_pcs = max(
        int(cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)[0] - 1)
        for m in sealed_masks
    )

    return {
        "masks": sealed_masks,
        "colors": mono_colors,
        "swatches": swatches,
        "bondings": eff_bondings,
        "placements": placements,
        "layer_names": layer_names,
        "pen_draw_paths": [],
        "pin_centers_mm": pin_centers,
        "ppm": ppm_eff,
        "pad_px": pad_px,
        "warm_led": warm_led,
        "cool_led": cool_led,
        "day_unlit": day_unlit,
        "leak_px": leak_px,
        "max_piece_count": max_pcs,
        "dyn_range_warm": int(warm_led.max() - warm_led.min()),
    }
