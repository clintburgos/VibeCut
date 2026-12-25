"""Transform textured, shaded photographs into vivid edge-preserving flat color planes for multi-layer cardstock."""
import cv2
import numpy as np

from .cardstock_swatches_v2 import CARDSTOCK_72
from .layer_budget_optimizer import compute_saliency_weights, saliency_prequantize_rgb
from .semantic_detail_triage import detect_class_b_water_basin, simplify_aperture_interiors

_SWATCH_72_LAB = cv2.cvtColor(
    np.array(
        [[[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)] for _, h in CARDSTOCK_72]],
        dtype=np.float32,
    )
    / 255.0,
    cv2.COLOR_RGB2Lab,
)[0]
_SWATCH_72_NORM2 = np.sum(_SWATCH_72_LAB * _SWATCH_72_LAB, axis=1)


def _is_flat_monochrome_input(work_rgb: np.ndarray) -> bool:
    """Return True when the input is solid or a low-variance single-hue gradient with no cohesive focal subject."""
    h, w = work_rgb.shape[:2]
    if h == 0 or w == 0:
        return True
    step = max(1, min(h, w) // 96)
    samp = work_rgb[::step, ::step].reshape(-1, 3).astype(np.float32) / 255.0
    if len(samp) == 0:
        return True
    lab = cv2.cvtColor(samp.reshape(1, -1, 3), cv2.COLOR_RGB2Lab)[0]
    p02 = np.percentile(lab, 2, axis=0)
    p98 = np.percentile(lab, 98, axis=0)
    span_de = float(np.linalg.norm(p98 - p02))
    looks_flat = span_de < 6.0
    if not looks_flat:
        # Check if >=98.5% of sampled pixels map to a single real cardstock swatch (prevents 8 fake stacked copies!)
        d2 = np.sum(lab * lab, axis=1, keepdims=True) + _SWATCH_72_NORM2[None, :] - 2.0 * (lab @ _SWATCH_72_LAB.T)
        nearest = np.argmin(d2, axis=1)
        _, cnts = np.unique(nearest, return_counts=True)
        looks_flat = (float(cnts.max()) / float(len(nearest)) >= 0.985) and (span_de < 20.0)
    if not looks_flat:
        return False

    # Preserve valid minimalist artwork with a crisp <2% focal subject (e.g., small circle/square on solid canvas):
    # only declare flat monochrome when there is NO cohesive high-contrast connected region (dE >= 12 from median).
    med_lab = np.median(lab, axis=0).astype(np.float32)
    lab_full = cv2.cvtColor(work_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    de_med = np.linalg.norm(lab_full - med_lab[None, None, :], axis=2)
    hi_mask = (de_med >= 12.0).astype(np.uint8)
    if np.any(hi_mask):
        min_area = max(64, int(round(0.0015 * float(h * w))))
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(hi_mask, connectivity=8)
        for ci in range(1, n_cc):
            if (
                int(stats[ci, cv2.CC_STAT_AREA]) >= min_area
                and int(stats[ci, cv2.CC_STAT_WIDTH]) >= 8
                and int(stats[ci, cv2.CC_STAT_HEIGHT]) >= 8
            ):
                return False
    return True


def stylize_photo_for_cardstock(
    photo_rgb,
    target_colors=8,
    tmp_prefix=None,
    chroma_scale=1.08,
    ppm=None,
    precomputed_triage=None,
):
    """Flatten photographic texture while preserving crisp alpine peaks, sunset sky, warm cabin/dock, and dark lake."""
    del tmp_prefix
    H0, W0 = photo_rgb.shape[:2]
    scale = min(1.0, 720.0 / float(max(H0, W0)))
    work = cv2.resize(photo_rgb, (max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))), interpolation=cv2.INTER_AREA)
    h_w0, w_w0 = work.shape[:2]
    eff_ppm = (
        float(ppm) * scale
        if (ppm is not None and float(ppm) > 0.0)
        else (float(max(h_w0, w_w0)) / 203.2)
    )

    tv_before = float(
        np.abs(np.diff(work.astype(np.float32), axis=0)).mean()
        + np.abs(np.diff(work.astype(np.float32), axis=1)).mean()
    ) if min(work.shape[:2]) >= 2 else 0.0

    # Guard against flat solid colors or subtle single-hue gradients: NEVER artificially synthesize fake layers!
    if _is_flat_monochrome_input(work):
        med_rgb = np.median(work.reshape(-1, 3), axis=0).round().astype(np.uint8)
        out_flat = np.broadcast_to(med_rgb[None, None, :], (H0, W0, 3)).copy()
        empty_m = np.zeros((h_w0, w_w0), dtype=bool)
        return out_flat, {
            "tv_before": round(tv_before, 2),
            "tv_after": 0.0,
            "tv_reduction_pct": 100.0,
            "target_colors": 1,
            "is_monochrome_flat": True,
            "eff_ppm": float(eff_ppm),
            "class_a_apertures": 0,
            "class_b_water": False,
            "triage": {
                "water_info": {"is_water": False, "water_mask": empty_m},
                "ap_info": {
                    "aperture_mask": empty_m,
                    "pane_mask": empty_m,
                    "mullion_mask": empty_m,
                    "apertures": [],
                    "count": 0,
                },
                "eff_ppm": float(eff_ppm),
                "work_hw": (int(h_w0), int(w_w0)),
            },
        }

    # Stage 0: Source-gated, smoothly feathered tone & hue conditioning:
    # - Strictly gate twilight-sky and dark-lake conditioning on pixels that are ALREADY cool/neutral sky or
    #   dark low-chroma water in the source photograph (NEVER bleaching green canopies/meadows or vivid colors!)
    # - Lift warm wooden architectural timber cleanly out of dark pine silhouettes without clamping vivid reds
    yy_w = np.linspace(0.0, 1.0, h_w0, dtype=np.float32)[:, None]
    lab0 = cv2.cvtColor(work, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_norm0 = np.clip(lab0[:, :, 0] / 255.0, 0.0, 1.0)
    a0 = lab0[:, :, 1] - 128.0
    b0 = lab0[:, :, 2] - 128.0
    chroma0 = np.hypot(a0, b0)

    # Apply shadow-recovery gamma lift ONLY when the photograph actually contains substantial dark shadows
    # (low-key / shadowed photos with dark_frac >= 0.17 receive full gamma=0.84; already well-lit sunlit scenes
    # with dark_frac <= 0.05 stay at gamma=1.0 so bright greens, reds, and midtones never wash out!).
    dark_frac = float((l_norm0 < 0.30).mean())
    shadow_lift_w = float(np.clip((dark_frac - 0.05) / 0.12, 0.0, 1.0))
    l_gamma = 1.0 - 0.16 * shadow_lift_w
    toe = np.clip((l_norm0 - 0.09) / 0.14, 0.0, 1.0)
    l_lift = np.clip(l_norm0 ** l_gamma, 0.0, 1.0)
    l_base_rec = l_norm0 * (1.0 - toe) + l_lift * toe

    # Semantic detail triage (generalizable Class-B reflective water basin & Class-A backlit apertures):
    # - Run Class-B water detection on work so reflections inside the basin are excluded from Class-A windows
    #   and preserved as horizontal streaks instead of being aggressively erased into flat dark water.
    # - Run Class-A aperture simplification on shadow-recovered work_rec so dimly lit multi-pane interior glass
    #   closes cleanly into crisp uniform glowing panes + peel-safe dark wall-to-wall mullions (>= 1.45 mm).
    if isinstance(precomputed_triage, dict) and precomputed_triage.get("water_info") is not None:
        water_info = precomputed_triage["water_info"]
    else:
        water_info = detect_class_b_water_basin(work, ppm=eff_ppm)
    has_water_basin = bool(water_info.get("is_water", False))
    if has_water_basin:
        water_mask = np.asarray(water_info["water_mask"], dtype=bool)
        warm_refl_raw = np.asarray(water_info["warm_reflection_mask"], dtype=bool) & water_mask
        cool_refl_raw = np.asarray(water_info["cool_reflection_mask"], dtype=bool) & water_mask & (~warm_refl_raw)
        # Keep clean horizontal reflection ribbons (suppressing 1-px vertical static teeth & outer-edge pinch slivers)
        # WITHOUT vertical smearing!
        k_h_close = np.ones((1, max(3, int(round(1.4 * eff_ppm)))), dtype=np.uint8)
        k_h_open = np.ones(
            (max(2, int(round(0.75 * eff_ppm))), max(3, int(round(1.5 * eff_ppm)))),
            dtype=np.uint8,
        )
        warm_refl_mask = (
            cv2.morphologyEx(
                cv2.morphologyEx(warm_refl_raw.astype(np.uint8), cv2.MORPH_CLOSE, k_h_close),
                cv2.MORPH_OPEN,
                k_h_open,
            )
            > 0
        ) & water_mask
        cool_refl_mask = (
            (
                cv2.morphologyEx(
                    cv2.morphologyEx(cool_refl_raw.astype(np.uint8), cv2.MORPH_CLOSE, k_h_close),
                    cv2.MORPH_OPEN,
                    k_h_open,
                )
                > 0
            )
            & water_mask
            & (~warm_refl_mask)
        )
        # Keep reflections inset >= 3.5 mm from outer canvas border so bottom-edge cutouts never pinch sheet edges
        rim_pad = max(2, int(round(3.5 * eff_ppm)))
        if h_w0 > 2 * rim_pad and w_w0 > 2 * rim_pad:
            warm_refl_mask[:rim_pad, :] = False
            warm_refl_mask[-rim_pad:, :] = False
            warm_refl_mask[:, :rim_pad] = False
            warm_refl_mask[:, -rim_pad:] = False
            cool_refl_mask[:rim_pad, :] = False
            cool_refl_mask[-rim_pad:, :] = False
            cool_refl_mask[:, :rim_pad] = False
            cool_refl_mask[:, -rim_pad:] = False
        refl_mask = warm_refl_mask | cool_refl_mask
    else:
        water_mask = np.zeros((h_w0, w_w0), dtype=bool)
        warm_refl_mask = np.zeros((h_w0, w_w0), dtype=bool)
        cool_refl_mask = np.zeros((h_w0, w_w0), dtype=bool)
        refl_mask = np.zeros((h_w0, w_w0), dtype=bool)

    if shadow_lift_w > 0.0:
        work_rec = cv2.cvtColor(
            np.stack([np.clip(255.0 * l_base_rec, 0, 255), lab0[:, :, 1], lab0[:, :, 2]], axis=2).astype(np.uint8),
            cv2.COLOR_LAB2RGB,
        )
    else:
        work_rec = work
    if isinstance(precomputed_triage, dict) and precomputed_triage.get("ap_info") is not None:
        ap_info = precomputed_triage["ap_info"]
    else:
        _work_ap_rgb, ap_info = simplify_aperture_interiors(
            work_rec,
            ppm=eff_ppm,
            exclude_mask=(water_mask if has_water_basin else None),
        )
    has_ap = int(ap_info.get("count", 0)) > 0
    if has_ap:
        ap_mask = np.asarray(ap_info["aperture_mask"], dtype=bool)
        ap_pane_mask = np.asarray(ap_info["pane_mask"], dtype=bool)
        ap_mullion_mask = np.asarray(ap_info["mullion_mask"], dtype=bool)
    else:
        ap_mask = np.zeros((h_w0, w_w0), dtype=bool)
        ap_pane_mask = np.zeros((h_w0, w_w0), dtype=bool)
        ap_mullion_mask = np.zeros((h_w0, w_w0), dtype=bool)

    # Precompute source gradients & multi-scale texture once so Stage 0/1/2/3 cleanly separate
    # smooth sky clouds from jagged rocky peaks and calm water from rectilinear foreground structures.
    gx0 = cv2.Sobel(l_norm0, cv2.CV_32F, 1, 0, ksize=3)
    gy0 = cv2.Sobel(l_norm0, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag0 = np.hypot(gx0, gy0)
    peak_tex0 = cv2.GaussianBlur(edge_mag0, (0, 0), sigmaX=max(4.0, 0.008 * min(h_w0, w_w0)))
    gx_loc0 = cv2.GaussianBlur(np.abs(gx0), (0, 0), sigmaX=max(2.5, 0.004 * min(h_w0, w_w0)))
    gy_loc0 = cv2.GaussianBlur(np.abs(gy0), (0, 0), sigmaX=max(2.5, 0.004 * min(h_w0, w_w0)))
    horiz_aniso0 = np.clip((gy_loc0 / np.maximum(gx_loc0, 0.04) - 1.05) / 0.45, 0.0, 1.0)
    smooth_sky_w = np.clip((0.19 - peak_tex0) / 0.08, 0.0, 1.0)

    y_sky_w = np.clip((0.42 - yy_w) / 0.08, 0.0, 1.0)
    l_sky_w = np.clip((l_norm0 - 0.18) / 0.06, 0.0, 1.0)
    # Strictly natural warm sunset sky/horizon glow (never clamping vivid primary reds a0>=38 or yellows b0>=52!)
    warm_sky_w = (
        y_sky_w
        * l_sky_w
        * np.clip((a0 - 4.5) / 3.0, 0.0, 1.0)
        * np.clip((38.0 - a0) / 6.0, 0.0, 1.0)
        * np.clip((b0 - 8.5) / 3.0, 0.0, 1.0)
        * np.clip((52.0 - b0) / 6.0, 0.0, 1.0)
    ).astype(np.float32)
    # Strictly source-verified SMOOTH cool/neutral/dusky twilight sky (smooth_sky_w excludes high-texture rocky peaks
    # so mountain granite slopes never collapse into the exact same slate plane as smooth sunset clouds!)
    cool_sky_w = (
        y_sky_w
        * l_sky_w
        * smooth_sky_w
        * np.clip((0.96 - l_norm0) / 0.04, 0.0, 1.0)
        * (1.0 - warm_sky_w)
        * np.clip((a0 + 8.0) / 4.0, 0.0, 1.0)
        * np.clip((24.0 - a0) / 6.0, 0.0, 1.0)
        * np.clip((12.0 - b0) / 4.5, 0.0, 1.0)
        * np.clip((28.0 - chroma0) / 6.0, 0.0, 1.0)
    ).astype(np.float32)
    # High-texture neutral/cool alpine rock slopes below a cool/dusky twilight sky:
    # - Lower luminance gate (l_norm0 >= 0.19) and foliage exclusion (a0 > 1.0) strictly preserve dark conical
    #   evergreen conifer spires & V-notches so treetops NEVER get lifted into the mountain rock layer!
    # - Upper reach to 0.48 closes the mid-grey dead zone between dark charcoal rock and bright snow facets.
    if float(cool_sky_w.mean()) >= 0.015:
        mtn_rock_w = (
            np.clip((yy_w - 0.18) / 0.08, 0.0, 1.0)
            * np.clip((0.58 - yy_w) / 0.10, 0.0, 1.0)
            * np.clip((peak_tex0 - 0.16) / 0.10, 0.0, 1.0)
            * np.clip((l_norm0 - 0.19) / 0.06, 0.0, 1.0)
            * np.clip((0.49 - l_norm0) / 0.07, 0.0, 1.0)
            * np.clip((18.0 - chroma0) / 6.0, 0.0, 1.0)
            * np.clip((11.0 - b0) / 5.0, 0.0, 1.0)
            * np.clip((a0 - 1.0) / 3.0, 0.0, 1.0)
        ).astype(np.float32)
    else:
        mtn_rock_w = np.zeros((h_w0, w_w0), dtype=np.float32)
    # Genuine warm foreground architectural timber & moored wooden hulls in twilight/waterfront scenes
    # (yy_w >= 0.43 keeps distant mountain scree out; extended upper L to 0.50 on high-gradient lower vessels
    # preserves bright curved gunwales & upturned canoe bow/stern tips cleanly over dark water!)
    is_twilight_or_water = bool(
        float(cool_sky_w.mean()) >= 0.015
        or float(mtn_rock_w.mean()) >= 0.015
    )
    if is_twilight_or_water:
        warm_hull0 = (
            (l_norm0 > 0.12)
            & (l_norm0 < 0.46)
            & (a0 > 6.0)
            & (a0 < 34.0)
            & (b0 > 10.0)
            & (b0 < 44.0)
            & (yy_w >= 0.64)
            & (yy_w <= 0.73)
            & (edge_mag0 >= 0.10)
        )
        warm_wood0 = (
            (l_norm0 > 0.10)
            & (l_norm0 < 0.44)
            & (a0 > 5.0)
            & (a0 < 32.0)
            & (b0 > 8.5)
            & (b0 < 44.0)
            & (yy_w >= 0.43)
            & (yy_w <= 0.73)
        ) | warm_hull0
        # Dark high-gradient evergreen conifer spires rising against brighter sky/snow (NEVER blurred or flattened,
        # and strictly excluded from detected Class-B water basins so shoreline water reflections stay smooth!)
        conifer_spire0 = (
            (yy_w >= 0.10)
            & (yy_w <= 0.68)
            & (l_norm0 < 0.22)
            & (a0 < 2.5)
            & (chroma0 < 18.0)
            & (edge_mag0 >= 0.11)
            & (~water_mask)
        )
    else:
        warm_hull0 = np.zeros((h_w0, w_w0), dtype=bool)
        warm_wood0 = np.zeros((h_w0, w_w0), dtype=bool)
        conifer_spire0 = np.zeros((h_w0, w_w0), dtype=bool)
    warm_wood_w = warm_wood0.astype(np.float32)
    # High-gradient anisotropic horizontal rectilinear foreground structures over dark water/shore
    # (weathered wooden docks, piers, steps — horiz_aniso0 excludes isotropic shoreline boulders!)
    # PLUS adjacent vertical support pilings (vert_aniso0) anchored directly to the horizontal deck!
    rect_plank_w = (
        np.clip((yy_w - 0.54) / 0.06, 0.0, 1.0)
        * np.clip((0.76 - yy_w) / 0.06, 0.0, 1.0)
        * np.clip((l_norm0 - 0.34) / 0.10, 0.0, 1.0)
        * np.clip((16.0 - chroma0) / 5.0, 0.0, 1.0)
        * np.clip((gy_loc0 - 0.20) / 0.14, 0.0, 1.0)
        * horiz_aniso0
        * (~warm_hull0).astype(np.float32)
    ).astype(np.float32)
    if is_twilight_or_water and float(rect_plank_w.max()) > 0.25:
        # Consolidate narrow adjacent horizontal plank fascia edges cleanly without expanding onto curved hulls
        plank_horiz_cl = cv2.morphologyEx((rect_plank_w > 0.25).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        plank_horiz_boost = (plank_horiz_cl & (~warm_hull0) & (l_norm0 > 0.22) & (chroma0 < 18.0)).astype(np.float32) * 0.85
        rect_plank_w = np.maximum(rect_plank_w, plank_horiz_boost)
        vert_aniso0 = np.clip((gx_loc0 / np.maximum(gy_loc0, 0.04) - 1.05) / 0.45, 0.0, 1.0)
        plank_prox = cv2.dilate((rect_plank_w > 0.25).astype(np.uint8), np.ones((27, 13), np.uint8)) > 0
        vert_post_w = (
            plank_prox.astype(np.float32)
            * np.clip((l_norm0 - 0.24) / 0.10, 0.0, 1.0)
            * np.clip((16.0 - chroma0) / 5.0, 0.0, 1.0)
            * np.clip((gx_loc0 - 0.18) / 0.14, 0.0, 1.0)
            * vert_aniso0
            * (~warm_hull0).astype(np.float32)
        ).astype(np.float32)
        rect_plank_w = np.maximum(rect_plank_w, vert_post_w)
    if is_twilight_or_water:
        if has_ap:
            # Keep genuinely luminous warm lamp accents outside ap_mask (porch lights/secondary windows) while
            # excluding dull sunlit distant foliage specks (L<48 or b<30) and water!
            glow_win0 = (l_norm0 >= 0.48) & (b0 >= 30.0) & (a0 >= 10.0) & (a0 < 42.0) & (yy_w >= 0.44) & (yy_w <= 0.70) & (~ap_mask) & (~water_mask)
        else:
            glow_win0 = (l_norm0 >= 0.44) & (b0 > 26.0) & (a0 > 8.0) & (a0 < 42.0) & (yy_w >= 0.44) & (yy_w <= 0.70)
    else:
        glow_win0 = np.zeros((h_w0, w_w0), dtype=bool)
    if has_ap:
        glow_win0 = glow_win0 | ap_pane_mask
    if has_water_basin:
        # Preserve Class-B water reflections (warm window/sunset reflections & cool twilight sky reflections)
        # inside water_mask while keeping non-reflection calm water cleanly grounded in Charcoal Slate.
        glow_refl0 = warm_refl_mask.copy()
        open_lake_y = np.clip((yy_w - 0.71) / 0.04, 0.0, 1.0)
        lake_l_cap = 0.46 + 0.26 * open_lake_y
        lake_a_cap = 18.0 + 18.0 * open_lake_y
        lake_b_cap = 24.0 + 28.0 * open_lake_y
        lake_c_cap = 26.0 + 26.0 * open_lake_y
        dark_lake_w = (
            np.clip((yy_w - 0.65) / 0.06, 0.0, 1.0)
            * np.clip((lake_l_cap - l_norm0) / 0.06, 0.0, 1.0)
            * np.clip((a0 + 10.0) / 4.0, 0.0, 1.0)
            * np.clip((lake_a_cap - a0) / 5.0, 0.0, 1.0)
            * np.clip((lake_b_cap - b0) / 6.0, 0.0, 1.0)
            * np.clip((lake_c_cap - chroma0) / 6.0, 0.0, 1.0)
            * ((~warm_wood0) & (~refl_mask) & (rect_plank_w < 0.20)).astype(np.float32)
        ).astype(np.float32)
        # Ensure calm non-reflection pixels inside detected water_mask stay smoothly in dark water tone
        calm_water_m = water_mask & (~refl_mask) & (~warm_wood0) & (rect_plank_w < 0.20) & (l_norm0 < 0.36)
        dark_lake_w = np.where(calm_water_m, np.maximum(dark_lake_w, 0.85), dark_lake_w)
    elif is_twilight_or_water:
        # Non-water twilight fallback: keep lower-basin shadows grounded without fragmenting the floor
        glow_refl0 = np.zeros((h_w0, w_w0), dtype=bool)
        open_lake_y = np.clip((yy_w - 0.71) / 0.04, 0.0, 1.0)
        lake_l_cap = 0.46 + 0.26 * open_lake_y
        lake_a_cap = 18.0 + 18.0 * open_lake_y
        lake_b_cap = 24.0 + 28.0 * open_lake_y
        lake_c_cap = 26.0 + 26.0 * open_lake_y
        dark_lake_w = (
            np.clip((yy_w - 0.65) / 0.06, 0.0, 1.0)
            * np.clip((lake_l_cap - l_norm0) / 0.06, 0.0, 1.0)
            * np.clip((a0 + 10.0) / 4.0, 0.0, 1.0)
            * np.clip((lake_a_cap - a0) / 5.0, 0.0, 1.0)
            * np.clip((lake_b_cap - b0) / 6.0, 0.0, 1.0)
            * np.clip((lake_c_cap - chroma0) / 6.0, 0.0, 1.0)
            * ((~warm_wood0) & (rect_plank_w < 0.20)).astype(np.float32)
        ).astype(np.float32)
    else:
        glow_refl0 = (l_norm0 > 0.28) & (b0 > 14.0) & (b0 < 52.0) & (a0 > 4.0) & (a0 < 38.0) & (yy_w > 0.68)
        dark_lake_w = (
            np.clip((yy_w - 0.62) / 0.08, 0.0, 1.0)
            * np.clip((0.46 - l_norm0) / 0.06, 0.0, 1.0)
            * np.clip((a0 + 8.0) / 4.0, 0.0, 1.0)
            * np.clip((10.0 - a0) / 4.0, 0.0, 1.0)
            * np.clip((10.0 - b0) / 5.0, 0.0, 1.0)
            * np.clip((18.0 - chroma0) / 5.0, 0.0, 1.0)
            * ((~warm_wood0) & (~glow_refl0) & (rect_plank_w < 0.25)).astype(np.float32)
        ).astype(np.float32)

    l_base = l_base_rec.copy()
    # Keep smooth dusk sky clouds cohesive around L* ~ 46-50 (#6F7882 Slate Grey) so K=8 never splits sky into a
    # mid-grey phantom cluster that steals alpine snow or duplicates Dove Grey, while staying >20 L* above mountain rock!
    if is_twilight_or_water:
        l_cool_sky = np.clip(0.45 + 0.055 * np.clip((l_norm0 - 0.25) / 0.35, 0.0, 1.0), 0.44, 0.51)
    else:
        l_cool_sky = np.clip(l_base + 0.055, 0.43, 0.60)
    l_base = l_base * (1.0 - cool_sky_w) + l_cool_sky * cool_sky_w
    l_mtn_rock = np.clip(l_norm0 * 0.78, 0.23, 0.31)
    l_base = l_base * (1.0 - mtn_rock_w) + l_mtn_rock * mtn_rock_w
    # Ground source-verified twilight foreground water reflections smoothly into recessed Charcoal Slate (L* ~ 24-30),
    # NEVER dropping into raised Obsidian black cutouts!
    if is_twilight_or_water:
        l_lake = np.clip(0.24 + 0.16 * l_norm0, 0.24, 0.31)
    else:
        l_lake = np.minimum(l_norm0 * 0.92, 0.34)
    l_base = l_base * (1.0 - dark_lake_w) + l_lake * dark_lake_w
    # Keep dark evergreen conifer silhouettes crisp and grounded in rich dark Obsidian so spires never merge into rock
    if conifer_spire0.any():
        l_base = np.where(conifer_spire0, np.minimum(l_base, 0.13), l_base)
    # Separate upper-sky pastel sunset clouds (bright apricot L*~78) from warm cabin/canoe timber (cohesive chestnut L*~36)
    # and glowing lamplit interior windows (rich golden-amber L*~57, b*~57 -> dE>30 from BOTH sky and brown timber!)
    if is_twilight_or_water:
        l_wood_t = np.clip(0.32 + 0.14 * l_base, 0.32, 0.42)
    else:
        l_wood_t = np.minimum(0.46, l_base + 0.06)
    l_enh_norm = l_base * (1.0 - warm_wood_w) + l_wood_t * warm_wood_w
    # Keep glowing lamplit interior cabin windows bright golden-amber (#D4962A / #F2A922, L*~72, a*~+16, b*~+68):
    # - Matches converters.py k_glow (L>=46, a>=10, b>=30, ch>=36) AND keeps high chroma separation from upper-sky clouds
    #   so sky-cloud AA transitions never merge into the window glow sheet!
    if has_ap:
        l_enh_norm = np.where(glow_win0, np.clip(0.71 + 0.03 * np.clip((l_norm0 - 0.44) / 0.36, 0.0, 1.0), 0.71, 0.74), l_enh_norm)
    else:
        l_enh_norm = np.where(glow_win0, np.clip(0.52 + 0.08 * np.clip((l_norm0 - 0.44) / 0.36, 0.0, 1.0), 0.52, 0.60), l_enh_norm)
    # Keep warm twilight sunset clouds cohesive in bright pastel golden-apricot (#F6B885, L*~78, b*~34)
    if is_twilight_or_water:
        warm_sky_l = np.clip(0.75 + 0.08 * np.clip((l_norm0 - 0.22) / 0.45, 0.0, 1.0), 0.74, 0.84)
    else:
        warm_sky_l = np.clip(np.maximum(l_enh_norm + 0.10, 0.58 + 0.22 * np.clip((l_norm0 - 0.20) / 0.45, 0.0, 1.0)), 0.0, 0.88)
    l_enh_norm = l_enh_norm * (1.0 - warm_sky_w) + warm_sky_l * warm_sky_w
    l_enh = np.clip(255.0 * l_enh_norm, 0, 255)

    # Desaturate ONLY low-chroma dark shadows (never bleaching vivid dark reds/greens/blues!); enrich warm timber
    ch_gate = np.clip((l_norm0 - 0.16) / 0.22, 0.0, 1.0)
    low_ch_shadow = np.clip((26.0 - chroma0) / 10.0, 0.0, 1.0)
    dark_desat = 1.0 - (1.0 - (0.52 + 0.48 * ch_gate)) * low_ch_shadow
    a_base_m = dark_desat + 0.10 * ch_gate * low_ch_shadow
    b_base_m = dark_desat + 0.14 * ch_gate * low_ch_shadow
    a_mult = a_base_m * (1.0 - warm_wood_w) + 1.26 * warm_wood_w
    b_mult = b_base_m * (1.0 - warm_wood_w) + 1.30 * warm_wood_w
    a_enh = a0 * a_mult
    b_enh = b0 * b_mult
    if is_twilight_or_water and warm_wood0.any():
        # Keep warm cabin/canoe timber cohesive around rich Mocha Clay so K=7 never splits brown into two shades
        a_wood_t = np.clip(a0 * 1.12, 9.0, 19.0)
        b_wood_t = np.clip(b0 * 1.15, 13.0, 25.0)
        a_enh = a_enh * (1.0 - warm_wood_w) + a_wood_t * warm_wood_w
        b_enh = b_enh * (1.0 - warm_wood_w) + b_wood_t * warm_wood_w
    if glow_win0.any():
        if has_ap:
            a_enh = np.where(glow_win0, np.clip(a0 * 0.72, 14.0, 20.0), a_enh)
            b_enh = np.where(glow_win0, np.clip(np.maximum(b0 * 1.35, 68.0), 66.0, 74.0), b_enh)
        else:
            a_enh = np.where(glow_win0, np.clip(a0 * 0.85, 16.0, 24.0), a_enh)
            b_enh = np.where(glow_win0, np.clip(np.maximum(b0 * 1.35, 50.0), 50.0, 64.0), b_enh)
    # Smoothly condition source-verified sunset clouds, cool dusk sky, and dark lake water without hard spatial cliffs.
    # Preserve golden-amber sunset chromaticity (+b* > +a*) so warm sunsets snap to golden apricot/amber rather than pink.
    if is_twilight_or_water:
        a_warm_t = np.clip(a0 * 0.72, 12.0, 18.0)
        b_warm_t = np.clip(np.maximum(b0 * 1.15, 28.0), 28.0, 38.0)
    else:
        a_warm_t = np.clip(a0 * 0.82, 4.0, 21.0)
        b_warm_t = np.clip(np.maximum(b0 * 1.30, 18.0), 14.0, 50.0)
    a_enh = a_enh * (1.0 - warm_sky_w) + a_warm_t * warm_sky_w
    b_enh = b_enh * (1.0 - warm_sky_w) + b_warm_t * warm_sky_w

    if is_twilight_or_water:
        a_cool_t = np.clip(a0 * 0.20, -2.5, 1.5)
        b_cool_t = np.clip(b0 * 0.25 - 6.5, -10.5, -5.5)
    else:
        a_cool_t = np.clip(a0 * 0.35, -4.0, 3.0)
        b_cool_t = np.clip(np.minimum(b0 * 0.50 - 5.0, -3.5), -18.0, -2.5)
    a_enh = a_enh * (1.0 - cool_sky_w) + a_cool_t * cool_sky_w
    b_enh = b_enh * (1.0 - cool_sky_w) + b_cool_t * cool_sky_w

    a_rock_t = np.clip(a0 * 0.30, -3.0, 2.0)
    b_rock_t = np.clip(b0 * 0.30 - 2.0, -10.0, 1.0)
    a_enh = a_enh * (1.0 - mtn_rock_w) + a_rock_t * mtn_rock_w
    b_enh = b_enh * (1.0 - mtn_rock_w) + b_rock_t * mtn_rock_w

    a_lake_t = np.clip(a0 * 0.25, -3.0, 1.5)
    b_lake_t = np.clip(b0 * 0.20 - 3.5, -14.0, -1.5)
    a_enh = a_enh * (1.0 - dark_lake_w) + a_lake_t * dark_lake_w
    b_enh = b_enh * (1.0 - dark_lake_w) + b_lake_t * dark_lake_w

    # Class-B reflective water conditioning: align preserved water reflections cleanly with the exact median tone
    # of existing upper-scene sky/glow planes so reflections add ZERO intra-cluster variance to K-means (never
    # splitting sky into duplicate centroids or starving foreground wood/snow!) while staying physically recessed.
    if has_water_basin and refl_mask.any():
        warm_sky_core = warm_sky_w > 0.55
        cool_sky_core = cool_sky_w > 0.55
        if warm_refl_mask.any():
            if int(warm_sky_core.sum()) >= 32:
                l_wref = float(np.median(l_enh[warm_sky_core]))
                a_wref = float(np.median(a_enh[warm_sky_core]))
                b_wref = float(np.median(b_enh[warm_sky_core]))
            else:
                l_wref = float(np.clip(255.0 * 0.58, 0.0, 255.0))
                a_wref = 18.0
                b_wref = 56.0
            l_enh = np.where(warm_refl_mask, l_wref, l_enh)
            a_enh = np.where(warm_refl_mask, a_wref, a_enh)
            b_enh = np.where(warm_refl_mask, b_wref, b_enh)
        if cool_refl_mask.any():
            if int(cool_sky_core.sum()) >= 32:
                l_cref = float(np.median(l_enh[cool_sky_core]))
                a_cref = float(np.median(a_enh[cool_sky_core]))
                b_cref = float(np.median(b_enh[cool_sky_core]))
            else:
                l_cref = float(np.clip(255.0 * 0.47, 0.0, 255.0))
                a_cref = -0.5
                b_cref = -7.5
            l_enh = np.where(cool_refl_mask, l_cref, l_enh)
            a_enh = np.where(cool_refl_mask, a_cref, a_enh)
            b_enh = np.where(cool_refl_mask, b_cref, b_enh)

    # Class-A backlit aperture simplification: composite uniformly glowing geometric window panes + crisp
    # peel-safe wall-to-wall mullions (>= 1.45 mm) matched directly to the enclosing architectural facade layer
    # so mullions stay 100% physically welded wall-to-wall without becoming disconnected floating islands!
    if has_ap:
        k_ap_ring = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * max(2, int(round(1.8 * eff_ppm))) + 1, 2 * max(2, int(round(1.8 * eff_ppm))) + 1),
        )
        for ap in ap_info["apertures"]:
            am = np.asarray(ap["mask"], dtype=bool)
            pm = np.asarray(ap["pane_mask"], dtype=bool)
            mm = np.asarray(ap["mullion_mask"], dtype=bool)
            pane_lab = np.asarray(ap["pane_lab"], dtype=np.float32)
            # Sample enclosing facade wall ring BEFORE overwriting pane/mullion pixels
            wall_ring = (cv2.dilate(am.astype(np.uint8), k_ap_ring) > 0) & (~am) & (~ap_mask)
            if pm.any():
                if float(pane_lab[2]) >= 16.0 and float(pane_lab[1]) >= 4.0:
                    # Bright luminous golden-marigold backlit glass (#F2A922, L*~72.5, a*~+16.5, b*~+70 -> matches
                    # k_glow a*>=10, keeps high b* separation from muted sky-cloud AA, +32.9 L* brighter than Mocha Clay!)
                    l_p = float(np.clip(max(float(pane_lab[0]) + 13.0, 72.5) / 100.0, 0.71, 0.75))
                    a_p = float(np.clip(float(pane_lab[1]) * 0.72, 15.0, 19.0))
                    b_p = float(np.clip(max(float(pane_lab[2]) * 1.35, 68.0), 66.0, 74.0))
                else:
                    l_p = float(np.clip(max(float(pane_lab[0]), 70.0) / 100.0, 0.68, 0.92))
                    a_p = float(np.clip(float(pane_lab[1]), -40.0, 40.0))
                    b_p = float(np.clip(float(pane_lab[2]), -40.0, 40.0))
                l_enh[pm] = float(np.clip(255.0 * l_p, 0.0, 255.0))
                a_enh[pm] = a_p
                b_enh[pm] = b_p
            if mm.any():
                # Match enclosing architectural wall facade color so mullions physically weld onto the wall sheet!
                if wall_ring.any():
                    # Filter out sky/glow outliers in the ring so mullions match the structural wall body
                    ring_l = l_enh[wall_ring]
                    dark_ring = wall_ring & (l_enh <= float(np.percentile(ring_l, 65)) + 1.0)
                    use_ring = dark_ring if int(dark_ring.sum()) >= 8 else wall_ring
                    l_m_255 = float(np.median(l_enh[use_ring]))
                    a_m = float(np.median(a_enh[use_ring]))
                    b_m = float(np.median(b_enh[use_ring]))
                else:
                    fr_rgb = np.array([[ap["frame_rgb"]]], dtype=np.uint8)
                    fr_lab = cv2.cvtColor(fr_rgb, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
                    l_m_255 = float(fr_lab[0])
                    a_m = float(fr_lab[1]) - 128.0
                    b_m = float(fr_lab[2]) - 128.0
                # Ensure >= 26 L* contrast below glowing pane so mullions always read crisply against backlit glass
                pane_l_255 = float(np.median(l_enh[pm])) if pm.any() else 185.0
                l_m_255 = min(l_m_255, max(25.0, pane_l_255 - 26.0 * 2.55))
                l_enh[mm] = float(np.clip(l_m_255, 0.0, 255.0))
                a_enh[mm] = a_m
                b_enh[mm] = b_m

    a_enh = np.clip(a_enh + 128.0, 0, 255)
    b_enh = np.clip(b_enh + 128.0, 0, 255)
    work_vivid = cv2.cvtColor(np.stack([l_enh, a_enh, b_enh], axis=2).astype(np.uint8), cv2.COLOR_LAB2RGB)

    # Stage 1: Crisp edge-preserving vector-poster flattening — smooths pine-needle static & water ripples
    # while preserving sharp gabled shingle roof, chimney/porch, serrated conifers, angular snow peaks, and dock/canoe!
    bgr_vivid = cv2.cvtColor(work_vivid, cv2.COLOR_RGB2BGR)
    bgr = bgr_vivid.copy()
    bgr_crisp = cv2.bilateralFilter(bgr, d=5, sigmaColor=14, sigmaSpace=5)
    bgr = cv2.bilateralFilter(bgr, d=7, sigmaColor=22, sigmaSpace=8)
    if min(bgr.shape[:2]) >= 16:
        bgr = cv2.pyrMeanShiftFiltering(bgr, sp=6, sr=14)
    # Retain crisp contrast boundaries (roof eaves, chimney, serrated conifer spires, angular snow ridges, dock/canoe)
    edge_keep = np.clip((edge_mag0 - 0.13) / 0.20, 0.0, 0.86).astype(np.float32)
    edge_keep = np.maximum(edge_keep, np.clip(rect_plank_w * (0.94 if is_twilight_or_water else 0.92), 0.0, 0.94))
    if conifer_spire0.any():
        edge_keep = np.where(conifer_spire0, np.maximum(edge_keep, 0.92), edge_keep)
    crisp_f = bgr_crisp.astype(np.float32)
    bgr = np.clip(bgr.astype(np.float32) * (1.0 - edge_keep[:, :, None]) + crisp_f * edge_keep[:, :, None], 0, 255).astype(np.uint8)
    # Preserve compact un-clustered glowing accents outside Class-A apertures (NEVER copy raw noisy clutter into ap_mask!)
    if is_twilight_or_water:
        if has_ap:
            ap_excl_glow = cv2.dilate(ap_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
            glow_win = (l_norm0 >= 0.48) & (b0 >= 30.0) & (a0 >= 10.0) & (yy_w >= 0.44) & (yy_w <= 0.70) & (~ap_excl_glow) & (~water_mask)
        else:
            glow_win = (l_norm0 > 0.46) & (b0 > 18.0) & (a0 > 6.0) & (yy_w >= 0.40) & (yy_w <= 0.71)
    else:
        glow_win = np.zeros((h_w0, w_w0), dtype=bool)
    if glow_win.any():
        bgr = np.where(glow_win[:, :, None], bgr_crisp, bgr)
    # Blend crisp edges onto warm architectural timber & foreground vessels outside Class-A apertures
    warm_wood_apply = warm_wood0 & (~ap_mask)
    if warm_wood_apply.any():
        bgr_blend = np.clip(0.84 * crisp_f + 0.16 * bgr.astype(np.float32), 0, 255).astype(np.uint8)
        bgr = np.where(warm_wood_apply[:, :, None], bgr_blend, bgr)
    # Composite horizontal-only smoothed water reflections cleanly inside Class-B water basin (zero vertical smearing!)
    if has_water_basin and refl_mask.any():
        k_hx = max(3, int(round(1.4 * eff_ppm)) | 1)
        bgr_refl_h = cv2.GaussianBlur(bgr_vivid, (k_hx, 1), sigmaX=max(1.0, 0.35 * eff_ppm), sigmaY=0.0)
        bgr = np.where(refl_mask[:, :, None], bgr_refl_h, bgr)
    # Composite razor-crisp simplified Class-A window panes + wall-to-wall mullions (zero bilateral/mean-shift bleed!)
    if has_ap:
        bgr = np.where(ap_mask[:, :, None], bgr_vivid, bgr)
    flat_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Stage 2: Saliency + clean alpine-snow + warm-cabin-wood + rectilinear-dock + sunset-chroma weighted CIELAB posterization
    weights = compute_saliency_weights(work)
    lab_f = cv2.cvtColor(flat_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_norm = lab_f[:, :, 0] / 255.0
    a_c = lab_f[:, :, 1] - 128.0
    b_c = lab_f[:, :, 2] - 128.0
    chroma_n = np.hypot(a_c, b_c) / 128.0
    # Smooth, hue/luminance/texture-feathered weight strictly for genuine low-chroma alpine snow/granite peaks
    # (NEVER applying a binary y=0.18 step across smooth dusky clouds!)
    snow_y_w = np.clip((yy_w - 0.16) / 0.12, 0.0, 1.0) * np.clip((0.58 - yy_w) / 0.10, 0.0, 1.0)
    snow_l_w = np.clip((l_norm0 - 0.40) / 0.10, 0.0, 1.0) * np.clip((l_norm - 0.42) / 0.08, 0.0, 1.0)
    snow_c_w = (
        np.clip((18.0 - chroma0) / 8.0, 0.0, 1.0)
        * np.clip((11.0 - a0) / 4.0, 0.0, 1.0)
        * np.clip((8.5 - b_c) / 5.0, 0.0, 1.0)
        * np.clip((0.16 - chroma_n) / 0.05, 0.0, 1.0)
    )
    snow_tex_w = np.clip((peak_tex0 - 0.12) / 0.11, 0.0, 1.0)
    snow_w = (snow_y_w * snow_l_w * snow_c_w * snow_tex_w).astype(np.float32)
    if has_ap:
        snow_w = np.where(ap_mask, 0.0, snow_w)
    light_struct_w = np.maximum(snow_w, rect_plank_w)
    if has_ap:
        light_struct_w = np.where(ap_mask, 0.0, light_struct_w)
    snow_boost = (14.5 if is_twilight_or_water else 9.5) * light_struct_w
    # Dedicated smoothly feathered warm wooden cabin / porch / canoe timber boost (excludes dull low-a* gravel/dirt
    # and stays off on non-twilight sunlit portraits/meadows so zero y-band seam can ever appear on golden fur!)
    if is_twilight_or_water:
        wood_mask = (l_norm > 0.15) & (l_norm < 0.50) & (a_c > 5.2) & (a_c < 34.0) & (b_c > 9.5) & (yy_w >= 0.43) & (yy_w <= 0.74) & (~ap_pane_mask) & (~refl_mask)
        wood_boost = np.where(wood_mask, 9.5 if has_water_basin else 6.2, 0.0)
    else:
        wood_mask = (l_norm > 0.22) & (l_norm < 0.72) & (a_c > 5.0) & (b_c > 16.0) & (~ap_pane_mask) & (~refl_mask)
        wood_boost = np.where(wood_mask, 3.8, 0.0)
    if float(light_struct_w.max()) > 0.05:
        lab_q = lab_f.copy()
        if is_twilight_or_water:
            # Converge alpine snow & weathered-wood dock/pilings cleanly toward cohesive Dove Grey (L*~74)
            # instead of unbounded +offset lifting that splits snow/dock into two separate grey clusters!
            pull = np.clip(0.78 * light_struct_w + 0.14 * rect_plank_w, 0.0, 0.90)
            lab_q[:, :, 0] = lab_q[:, :, 0] * (1.0 - pull) + (0.74 * 255.0) * pull
        else:
            lab_q[:, :, 0] = np.clip(lab_q[:, :, 0] + (0.135 * 255.0) * light_struct_w, 0.0, 255.0)
        c_scale = 1.0 - 0.70 * light_struct_w
        lab_q[:, :, 1] = 128.0 + a_c * c_scale
        lab_q[:, :, 2] = 128.0 + b_c * c_scale
        quant_in = cv2.cvtColor(lab_q.astype(np.uint8), cv2.COLOR_LAB2RGB)
    else:
        quant_in = flat_rgb
    cool_blue_boost = 2.2 * np.clip((-b_c - 1.0) / 14.0, 0.0, 1.0) + (2.6 * cool_sky_w if is_twilight_or_water else 0.0)
    deep_shadow_boost = np.where(l_norm < 0.16, 1.6, 0.0)
    mid_dark_boost = np.where((l_norm > 0.16) & (l_norm < 0.42) & (chroma_n < 0.14) & (~wood_mask), 2.4, np.where((l_norm > 0.18) & (l_norm < 0.40) & (~wood_mask), 1.6, 0.0))
    win_boost = np.where(glow_win0 | ap_pane_mask, 44.0 if is_twilight_or_water else 28.0, np.where(glow_win, 6.0, 0.0))
    vivid_w = weights * (
        1.0
        + 1.15 * chroma_n
        + 1.35 * np.clip((l_norm - 0.58) / 0.42, 0.0, 1.0)
        + snow_boost
        + wood_boost
        + cool_blue_boost
        + deep_shadow_boost
        + mid_dark_boost
        + win_boost
    )
    eff_cs = min(1.12, max(0.95, float(chroma_scale)))
    poster_rgb = saliency_prequantize_rgb(quant_in, K=int(target_colors), weights=vivid_w, chroma_scale=eff_cs)

    # Stage 3: Planar landscape region cleanup — merge fragmented Swiss-cheese blotches & micro-islands into their
    # dominant adjacent neighbor (NEVER growing distant peach clouds across black lakes or left pine treetops!)
    p_flat = poster_rgb.reshape(-1, 3)
    uniq_cols, inv_lbl = np.unique(p_flat, axis=0, return_inverse=True)
    lbl_map = inv_lbl.reshape(poster_rgb.shape[:2]).astype(np.int32)
    h_w, w_w = lbl_map.shape
    scale_area = (min(h_w, w_w) / 720.0) ** 2
    min_island_px = max(28, int(round(52.0 * scale_area)))
    k3 = np.ones((3, 3), np.uint8)
    lum_arr = (
        uniq_cols[:, 0].astype(np.float32) * 0.299
        + uniq_cols[:, 1].astype(np.float32) * 0.587
        + uniq_cols[:, 2].astype(np.float32) * 0.114
    )
    warm_glow_cid = set()
    sky_pink_cid = set()
    sky_cool_cid = set()
    snow_bright_cid = set()
    for cid in range(len(uniq_cols)):
        r_c, g_c, b_cv = float(uniq_cols[cid, 0]), float(uniq_cols[cid, 1]), float(uniq_cols[cid, 2])
        if lum_arr[cid] > 140.0 and (r_c - b_cv) > 24.0:
            warm_glow_cid.add(cid)
            # Identify sky-dominant coral/peach cloud hues so small isolated flecks never bleed onto foreground pines/lake!
            cm_cid = lbl_map == cid
            if cm_cid.any() and float((cm_cid & (yy_w < 0.42)).sum()) / float(cm_cid.sum()) >= 0.55:
                sky_pink_cid.add(cid)
        elif 85.0 <= lum_arr[cid] <= 155.0 and abs(r_c - g_c) <= 18.0 and (b_cv - r_c) >= -4.0:
            cm_cid = lbl_map == cid
            if cm_cid.any() and float((cm_cid & (yy_w < 0.36)).sum()) / float(cm_cid.sum()) >= 0.55:
                sky_cool_cid.add(cid)
        elif lum_arr[cid] >= 165.0 and abs(r_c - b_cv) <= 22.0:
            snow_bright_cid.add(cid)

    # Consolidate lacy alpine snow specks on mountain faces into bold continuous angular chevron snow facets!
    if is_twilight_or_water and snow_bright_cid:
        mtn_band_m = (yy_w >= 0.18) & (yy_w <= 0.54) & (peak_tex0 >= 0.12)
        for s_cid in snow_bright_cid:
            sm_mtn = (lbl_map == s_cid) & mtn_band_m
            if int(sm_mtn.sum()) >= 120:
                sm_cl = cv2.morphologyEx(sm_mtn.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
                # Fill only 1-2px rock crevices strictly inside snow facets without crossing into bright sunset sky or dark conifers
                fill_m = sm_cl & (~sm_mtn) & mtn_band_m & (~conifer_spire0) & (warm_sky_w < 0.25)
                if fill_m.any():
                    lbl_map[fill_m] = s_cid

    # Enforce discrete cluster uniformity inside every detected Class-A aperture (0 interior specks, solid mullions!)
    if has_ap:
        for ap in ap_info["apertures"]:
            pm = np.asarray(ap["pane_mask"], dtype=bool)
            mm = np.asarray(ap["mullion_mask"], dtype=bool)
            if pm.any():
                dom_p = int(np.bincount(lbl_map[pm]).argmax())
                lbl_map[pm] = dom_p
            if mm.any():
                dom_m = int(np.bincount(lbl_map[mm]).argmax())
                lbl_map[mm] = dom_m

    # High-gradient rectilinear, conifer spire, & angular ridge protection mask: protects crisp docks, pilings,
    # moored hulls, serrated conical evergreen treetops, and angular snow crests from destructive smoothing!
    rect_struct_mask = (
        (rect_plank_w > 0.25)
        | (warm_wood0 & (yy_w >= 0.60) & (edge_mag0 >= 0.12))
        | conifer_spire0
        | ((snow_w > 0.35) & (edge_mag0 >= 0.16))
    )
    rect_struct_dil = cv2.dilate(rect_struct_mask.astype(np.uint8), k3) > 0

    # Two adjacency-majority merge passes eliminate nested concentric camouflage blotches & lake Swiss-cheese holes
    for _pass in range(2):
        changed = False
        for cid in range(len(uniq_cols)):
            cm = (lbl_map == cid).astype(np.uint8)
            nc_c, cc_c, st_c, _ = cv2.connectedComponentsWithStats(cm, connectivity=8)
            if nc_c <= 1:
                continue
            for idx_cc in range(1, nc_c):
                a_cc = int(st_c[idx_cc, cv2.CC_STAT_AREA])
                x0, y0, cw, ch = int(st_c[idx_cc, 0]), int(st_c[idx_cc, 1]), int(st_c[idx_cc, 2]), int(st_c[idx_cc, 3])
                cy_frac = (y0 + 0.5 * ch) / max(float(h_w), 1.0)
                sub_box = cc_c[y0:y0 + ch, x0:x0 + cw] == idx_cc
                # Never merge or strip simplified Class-A window panes or wall-to-wall mullions!
                if has_ap and float((sub_box & ap_mask[y0:y0 + ch, x0:x0 + cw]).mean()) >= 0.20:
                    continue
                in_water_refl = has_water_basin and (
                    float((sub_box & refl_mask[y0:y0 + ch, x0:x0 + cw]).mean()) >= 0.25
                )
                # Strip small sky-cloud pink/peach specks leaking into dark lower pines/shoreline
                # (ONLY erase lower-basin reflections when NOT a verified Class-B reflective water basin!)
                is_sky_bleed = False
                if cid in sky_pink_cid and cy_frac >= 0.36 and (not in_water_refl):
                    if cy_frac >= 0.78 and not has_water_basin:
                        max_bleed = max(420, int(round(650.0 * scale_area)))
                    else:
                        max_bleed = max(220, int(round(320.0 * scale_area)))
                    if a_cc < max_bleed:
                        if float((sub_box & glow_win[y0:y0 + ch, x0:x0 + cw]).mean()) < 0.25:
                            if not (has_water_basin and float((sub_box & water_mask[y0:y0 + ch, x0:x0 + cw]).mean()) >= 0.40):
                                is_sky_bleed = True
                # Strip isolated sky-grey blotches in non-reflective lower basins AND tiny sky-grey holes in mountain rock!
                is_lake_or_rock_speck = False
                if is_twilight_or_water and cid in sky_cool_cid:
                    if (not has_water_basin) and cy_frac >= 0.73 and a_cc < max(1600, int(round(2200.0 * scale_area))):
                        if float((sub_box & (rect_plank_w[y0:y0 + ch, x0:x0 + cw] > 0.20)).mean()) < 0.15:
                            is_lake_or_rock_speck = True
                    elif 0.24 <= cy_frac <= 0.58 and a_cc < max(260, int(round(360.0 * scale_area))):
                        if float((sub_box & (peak_tex0[y0:y0 + ch, x0:x0 + cw] >= 0.15)).mean()) >= 0.50:
                            is_lake_or_rock_speck = True
                # Also strip tiny neutral-grey antialiasing fringes on smooth upper-sky cloud borders (never rocky peaks!)
                if is_twilight_or_water and cid in snow_bright_cid and cy_frac < 0.34 and a_cc < max(600, int(round(900.0 * scale_area))):
                    if float((sub_box & (smooth_sky_w[y0:y0 + ch, x0:x0 + cw] > 0.60)).mean()) >= 0.60:
                        is_lake_or_rock_speck = True
                # Strip stray small dark/brown specks floating isolated in calm dark water (never touching reflections!)
                if is_twilight_or_water and (not in_water_refl) and cy_frac >= 0.76 and a_cc < max(420, int(round(600.0 * scale_area))):
                    if float((sub_box & (dark_lake_w[y0:y0 + ch, x0:x0 + cw] > 0.35)).mean()) >= 0.45:
                        is_lake_or_rock_speck = True
                # Preserve glowing warm cabin windows down to 10 px, horizontal water reflections down to 16 px,
                # and crisp high-contrast rectilinear/conifer/ridge structures down to 16 px!
                if is_sky_bleed or is_lake_or_rock_speck:
                    thr = a_cc + 1
                elif in_water_refl:
                    thr = max(16, min_island_px // 3)
                elif cid in warm_glow_cid and 0.36 <= cy_frac <= 0.78:
                    thr = max(10, min_island_px // 8)
                elif (
                    a_cc >= (16 if is_twilight_or_water else 18)
                    and float((sub_box & rect_struct_dil[y0:y0 + ch, x0:x0 + cw]).mean()) >= (0.28 if is_twilight_or_water else 0.30)
                ):
                    thr = max(16 if is_twilight_or_water else 18, min_island_px // 3)
                else:
                    thr = min_island_px
                if a_cc >= thr:
                    continue
                y1, y2 = max(0, y0 - 2), min(h_w, y0 + ch + 2)
                x1, x2 = max(0, x0 - 2), min(w_w, x0 + cw + 2)
                sub = cc_c[y1:y2, x1:x2] == idx_cc
                ring = (cv2.dilate(sub.astype(np.uint8), k3) > 0) & (~sub)
                nb = lbl_map[y1:y2, x1:x2][ring]
                nb = nb[nb != cid]
                if nb.size > 0:
                    dom_nb = int(np.bincount(nb).argmax())
                    lbl_map[y1:y2, x1:x2][sub] = dom_nb
                    changed = True
        if not changed:
            break

    de_speck = uniq_cols[lbl_map]
    # Crisp 3px median keeps gabled roof eaves, serrated conifer spires, snow ridges, and dock/canoe sharp
    # while eliminating 1-px static; 5px smoothing applies ONLY to genuinely low-gradient flat dark water
    # (NEVER eroding rectilinear docks, pilings, moored canoes, Class-A windows, or Class-B water reflections!).
    clean_rgb = cv2.medianBlur(de_speck, 3)
    if rect_struct_dil.any():
        clean_rgb = np.where(rect_struct_dil[:, :, None], de_speck, clean_rgb)
    y_water = int(round(0.74 * h_w))
    if h_w - y_water >= 16 and float(dark_lake_w.mean()) >= 0.04:
        med5_water = cv2.medianBlur(de_speck[y_water:, :], 5)
        flat_water_m = (
            (dark_lake_w[y_water:, :] > 0.30)
            & (~rect_struct_dil[y_water:, :])
            & (~refl_mask[y_water:, :])
            & (edge_mag0[y_water:, :] < 0.22)
        )
        clean_rgb[y_water:, :] = np.where(flat_water_m[:, :, None], med5_water, clean_rgb[y_water:, :])
    if has_water_basin and refl_mask.any():
        # Preserve thin horizontal reflection bands strictly without vertical smearing from medianBlur(3)!
        clean_rgb = np.where(refl_mask[:, :, None], de_speck, clean_rgb)
    if glow_win.any():
        # Restore crisp small warm accents outside Class-A apertures if medianBlur trimmed them
        win_lbl_mask = np.isin(lbl_map, list(warm_glow_cid)) & (yy_w >= 0.40) & (yy_w <= 0.71) & (~ap_mask)
        clean_rgb = np.where(win_lbl_mask[:, :, None], de_speck, clean_rgb)
    if has_ap:
        # Restore exact simplified Class-A window panes & peel-safe wall-to-wall mullions!
        clean_rgb = np.where(ap_mask[:, :, None], de_speck, clean_rgb)
    # Snap any channel-wise medianBlur triple-junction RGB blends strictly back onto the discrete K palette!
    if len(uniq_cols) > 0:
        c_flat = clean_rgb.reshape(-1, 3).astype(np.int32)
        u_i = uniq_cols.astype(np.int32)
        d2_pal = np.sum((c_flat[:, None, :] - u_i[None, :, :]) ** 2, axis=2)
        clean_rgb = uniq_cols[np.argmin(d2_pal, axis=1)].reshape(clean_rgb.shape)
    tv_after = float(
        np.abs(np.diff(clean_rgb.astype(np.float32), axis=0)).mean()
        + np.abs(np.diff(clean_rgb.astype(np.float32), axis=1)).mean()
    ) if min(clean_rgb.shape[:2]) >= 2 else 0.0

    out_rgb = cv2.resize(clean_rgb, (W0, H0), interpolation=cv2.INTER_NEAREST)
    stats = {
        "tv_before": round(tv_before, 2),
        "tv_after": round(tv_after, 2),
        "tv_reduction_pct": round(100.0 * (1.0 - tv_after / max(tv_before, 1e-6)), 1),
        "target_colors": int(target_colors),
        "eff_ppm": float(eff_ppm),
        "class_a_apertures": int(ap_info.get("count", 0)),
        "class_b_water": bool(has_water_basin),
        "triage": {
            "water_info": water_info,
            "ap_info": ap_info,
            "eff_ppm": float(eff_ppm),
            "work_hw": (int(h_w0), int(w_w0)),
        },
    }
    return out_rgb, stats
