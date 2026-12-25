"""Strip rectangular shadowbox borders and extract pure organic hero silhouettes for freestanding die-cut crafts."""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from .geom_ops import _keep_largest_cc, _smooth_dilate


_SCATTERED_DIECUT_ERR = (
    "Die-cut mode requires a single connected subject (or closely grouped elements). "
    "Use Shadowbox Framed mode for scattered multi-element artwork."
)


def _flood_from_border(lab_img, seed_mask, lab_thresh=15.0):
    """Flood-fill pixels connected to seed_mask whose CIELAB distance to seed median is <= lab_thresh."""
    H, W = lab_img.shape[:2]
    seed_cols = lab_img[seed_mask]
    ref = np.median(seed_cols, axis=0)
    dist = np.linalg.norm(lab_img.astype(np.float32) - ref.astype(np.float32), axis=2)
    cand = (dist <= lab_thresh).astype(np.uint8)
    n_cc, cc = cv2.connectedComponents(cand, connectivity=8)
    hit_labels = np.unique(cc[seed_mask])
    hit_labels = hit_labels[hit_labels > 0]
    if len(hit_labels) == 0:
        return np.zeros((H, W), dtype=bool)
    return np.isin(cc, hit_labels)


def extract_organic_hero_mask(img_rgb, lab_thresh=15.0, frame_strip_pct=0.08):
    """Strip rectangular shadowbox borders if present and return (hero_sil_bool, rectangularity, had_frame)."""
    H, W = img_rgb.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Step A: outer background flood-fill from image perimeter
    outer_seed = np.zeros((H, W), dtype=bool)
    outer_seed[0, :] = True
    outer_seed[-1, :] = True
    outer_seed[:, 0] = True
    outer_seed[:, -1] = True
    bg_outer = _flood_from_border(lab, outer_seed, lab_thresh=lab_thresh)
    fg = ~bg_outer

    # Step B: rectangular shadowbox frame detector & stripper
    ys, xs = np.where(fg)
    had_frame = False
    if len(ys) > 0:
        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())
        bh, bw = max(1, y2 - y1 + 1), max(1, x2 - x1 + 1)
        band = max(4, int(round(min(bh, bw) * frame_strip_pct)))
        top_occ = fg[y1:min(H, y1 + band), x1:x2 + 1].any(axis=0).mean()
        bot_occ = fg[max(0, y2 - band + 1):y2 + 1, x1:x2 + 1].any(axis=0).mean()
        lft_occ = fg[y1:y2 + 1, x1:min(W, x1 + band)].any(axis=1).mean()
        rgt_occ = fg[y1:y2 + 1, max(0, x2 - band + 1):x2 + 1].any(axis=1).mean()
        if min(top_occ, bot_occ, lft_occ, rgt_occ) > 0.75:
            had_frame = True
            # Erase outer rectangular frame band and flood-fill newly exposed interior backdrop
            inner = fg.copy()
            inner[:y1 + band, :] = False
            inner[y2 - band + 1:, :] = False
            inner[:, :x1 + band] = False
            inner[:, x2 - band + 1:] = False

            ry1, ry2 = y1 + band, y2 - band
            rx1, rx2 = x1 + band, x2 - band
            if ry2 > ry1 + 4 and rx2 > rx1 + 4:
                rim_seed = np.zeros((H, W), dtype=bool)
                rim_seed[ry1, rx1:rx2] = True
                rim_seed[ry2, rx1:rx2] = True
                rim_seed[ry1:ry2, rx1] = True
                rim_seed[ry1:ry2, rx2] = True
                bg_inner = _flood_from_border(lab, rim_seed, lab_thresh=lab_thresh)
                fg = inner & (~bg_inner)

    # Step C: polish organic hero mask (fill internal holes, mild 1mm close, keep largest CC)
    fg = binary_fill_holes(fg)
    r_close = max(2, int(round(min(H, W) * 0.006)))
    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_close + 1, 2 * r_close + 1))
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, k_cl) > 0
    fg = _keep_largest_cc(binary_fill_holes(fg))

    ys_f, xs_f = np.where(fg)
    if len(ys_f) == 0:
        return fg, 1.0, had_frame
    rect_area = float((ys_f.max() - ys_f.min() + 1) * (xs_f.max() - xs_f.min() + 1))
    rectangularity = float(fg.sum()) / max(rect_area, 1.0)
    return fg, round(rectangularity, 3), had_frame


def _closest_contour_pair_balanced(
    comp_a: np.ndarray,
    comp_b: np.ndarray,
    tie_tol_px: float = 1.5,
) -> tuple[float, tuple[int, int], tuple[int, int]]:
    """Return (dist_px, (xa, ya), (xb, yb)) between comp_a and comp_b, breaking flat-edge ties toward their centroid midpoint."""
    dist_b, idx_b = distance_transform_edt(~comp_b, return_indices=True)
    k3 = np.ones((3, 3), dtype=np.uint8)
    edge_a = comp_a & (~(cv2.erode(comp_a.astype(np.uint8), k3) > 0))
    ya, xa = np.where(edge_a)
    if len(ya) == 0:
        ya, xa = np.where(comp_a)
    d_vals = dist_b[ya, xa]
    d_min = float(d_vals.min())
    near = d_vals <= (d_min + max(1.0, float(tie_tol_px)))
    ny, nx = ya[near], xa[near]
    ay_all, ax_all = np.where(comp_a)
    by_all, bx_all = np.where(comp_b)
    mid_y = 0.5 * (float(ay_all.mean()) + float(by_all.mean()))
    mid_x = 0.5 * (float(ax_all.mean()) + float(bx_all.mean()))
    best_i = int(np.argmin((ny - mid_y) ** 2 + (nx - mid_x) ** 2))
    y1, x1 = int(ny[best_i]), int(nx[best_i])
    y2, x2 = int(idx_b[0, y1, x1]), int(idx_b[1, y1, x1])
    return d_min, (x1, y1), (x2, y2)


def _compute_component_mst(comps: list[np.ndarray], tie_tol_px: float = 1.5):
    """Build exact Prim MST over disjoint foreground components with balanced closest-point endpoints."""
    m = len(comps)
    pair_edges = {}
    for i in range(m):
        for j in range(i + 1, m):
            d_ij, pi, pj = _closest_contour_pair_balanced(comps[i], comps[j], tie_tol_px=tie_tol_px)
            pair_edges[(i, j)] = (d_ij, pi, pj)
            pair_edges[(j, i)] = (d_ij, pj, pi)
    in_tree = {0}
    mst = []
    while len(in_tree) < m:
        best = None
        for u in in_tree:
            for v in range(m):
                if v in in_tree:
                    continue
                d_uv, pu, pv = pair_edges[(u, v)]
                if best is None or d_uv < best[0]:
                    best = (d_uv, u, v, pu, pv)
        if best is None:
            break
        mst.append(best)
        in_tree.add(best[2])
    return mst


def _select_diecut_foreground_components(fg: np.ndarray, H: int, W: int) -> tuple[np.ndarray, int]:
    """Keep single subject unchanged, keep 2..6 grouped significant components, or reject extreme scattered confetti."""
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return fg, 0
    if n_cc == 2:
        return cc == 1, 1

    total_fg = int(fg.sum())
    img_area = float(max(1, H * W))
    areas = [(int(st[lbl, cv2.CC_STAT_AREA]), lbl) for lbl in range(1, n_cc)]
    largest_area, largest_lbl = max(areas)

    sig_lbls = [
        lbl
        for area, lbl in sorted(areas, reverse=True)
        if area >= 0.05 * total_fg and area >= 0.015 * img_area
    ]
    if len(sig_lbls) > 6:
        raise ValueError(_SCATTERED_DIECUT_ERR)
    if len(sig_lbls) == 0:
        if largest_area < 0.75 * total_fg:
            raise ValueError(_SCATTERED_DIECUT_ERR)
        return cc == largest_lbl, 1
    if len(sig_lbls) == 1:
        sig_area = int(st[sig_lbls[0], cv2.CC_STAT_AREA])
        if sig_area < 0.70 * total_fg:
            raise ValueError(_SCATTERED_DIECUT_ERR)
        return cc == sig_lbls[0], 1

    sig_area_sum = sum(int(st[lbl, cv2.CC_STAT_AREA]) for lbl in sig_lbls)
    if sig_area_sum < 0.70 * total_fg:
        raise ValueError(_SCATTERED_DIECUT_ERR)

    comps = [cc == lbl for lbl in sig_lbls]
    sig_fg = np.isin(cc, sig_lbls)
    ys_s, xs_s = np.where(sig_fg)
    bw = int(xs_s.max()) - int(xs_s.min()) + 1
    bh = int(ys_s.max()) - int(ys_s.min()) + 1
    bbox_span = float(max(bw, bh, 1))
    bbox_fill = float(sig_fg.sum()) / float(max(1, bw * bh))
    mst = _compute_component_mst(comps, tie_tol_px=max(1.0, 0.005 * bbox_span))
    if not mst or max(e[0] for e in mst) > 0.65 * bbox_span or bbox_fill < 0.08:
        raise ValueError(_SCATTERED_DIECUT_ERR)
    return sig_fg, len(sig_lbls)


def extract_organic_hero_mask_v2(img_rgb, lab_thresh=15.0, frame_strip_pct=0.08,
                                 max_fill_hole_mm2=40.0, target_max_mm=106.7):
    """Extract organic hero mask while preserving large (>40 mm^2) open air pockets."""
    H, W = img_rgb.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    outer_seed = np.zeros((H, W), dtype=bool)
    outer_seed[0, :] = True
    outer_seed[-1, :] = True
    outer_seed[:, 0] = True
    outer_seed[:, -1] = True
    bg_outer = _flood_from_border(lab, outer_seed, lab_thresh=lab_thresh)
    fg = ~bg_outer

    ys, xs = np.where(fg)
    had_frame = False
    if len(ys) > 0:
        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())
        bh, bw = max(1, y2 - y1 + 1), max(1, x2 - x1 + 1)
        band = max(4, int(round(min(bh, bw) * frame_strip_pct)))
        top_occ = fg[y1:min(H, y1 + band), x1:x2 + 1].any(axis=0).mean()
        bot_occ = fg[max(0, y2 - band + 1):y2 + 1, x1:x2 + 1].any(axis=0).mean()
        lft_occ = fg[y1:y2 + 1, x1:min(W, x1 + band)].any(axis=1).mean()
        rgt_occ = fg[y1:y2 + 1, max(0, x2 - band + 1):x2 + 1].any(axis=1).mean()
        if min(top_occ, bot_occ, lft_occ, rgt_occ) > 0.75:
            inner = fg.copy()
            inner[:y1 + band, :] = False
            inner[y2 - band + 1:, :] = False
            inner[:, :x1 + band] = False
            inner[:, x2 - band + 1:] = False
            ry1, ry2 = y1 + band, y2 - band
            rx1, rx2 = x1 + band, x2 - band
            if ry2 > ry1 + 4 and rx2 > rx1 + 4:
                band_mask = fg & (~inner)
                rim_seed = np.zeros((H, W), dtype=bool)
                rim_seed[ry1, rx1:rx2] = True
                rim_seed[ry2, rx1:rx2] = True
                rim_seed[ry1:ry2, rx1] = True
                rim_seed[ry1:ry2, rx2] = True
                rim_lab = lab[rim_seed]
                band_lab = lab[band_mask]
                outer_lab = lab[outer_seed]
                rim_med = np.median(rim_lab, axis=0)
                band_med = np.median(band_lab, axis=0)
                outer_med = np.median(outer_lab, axis=0)
                rim_l_true = float(rim_med[0]) * (100.0 / 255.0)
                rim_chroma = float(np.hypot(float(rim_med[1]) - 128.0, float(rim_med[2]) - 128.0))
                # True CIELAB distances (scale L* to 0..100)
                def _true_lab(v):
                    return np.array([float(v[0]) * (100.0 / 255.0), float(v[1]) - 128.0, float(v[2]) - 128.0], dtype=np.float32)
                rim_t, band_t, outer_t = _true_lab(rim_med), _true_lab(band_med), _true_lab(outer_med)
                rim_vs_band_de = float(np.linalg.norm(rim_t - band_t))
                rim_vs_outer_de = float(np.linalg.norm(rim_t - outer_t))
                rim_pts_t = np.column_stack([
                    rim_lab[:, 0] * (100.0 / 255.0),
                    rim_lab[:, 1] - 128.0,
                    rim_lab[:, 2] - 128.0,
                ])
                rim_uniform = float(np.linalg.norm(rim_pts_t - rim_t[None, :], axis=1).mean()) <= 18.0
                rim_is_paper_bg = (rim_vs_outer_de <= 22.0) or (rim_l_true >= 75.0 and rim_chroma <= 18.0)
                # Only treat as a printed border frame when the outer band actually differs from a uniform light/paper inner rim
                if rim_vs_band_de >= 14.0 and rim_uniform and rim_is_paper_bg:
                    bg_inner = _flood_from_border(lab, rim_seed, lab_thresh=lab_thresh)
                    cand_fg = inner & (~bg_inner)
                    if int(cand_fg.sum()) >= max(16, int(0.08 * int(fg.sum()))):
                        had_frame = True
                        fg = cand_fg

    r_close = 1 if min(H, W) < 32 else max(2, int(round(min(H, W) * 0.005)))
    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_close + 1, 2 * r_close + 1))
    fg = cv2.morphologyEx(
        fg.astype(np.uint8), cv2.MORPH_CLOSE, k_cl,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 0
    fg, _n_sig = _select_diecut_foreground_components(fg, H, W)

    # Guard against blank/solid/transparent/1x1 images with zero detectable foreground
    ys_f, xs_f = np.where(fg)
    if len(ys_f) < 16 or len(xs_f) < 16 or (int(ys_f.max()) - int(ys_f.min()) < 2) or (int(xs_f.max()) - int(xs_f.min()) < 2):
        raise ValueError("Could not detect a distinct foreground subject for die-cut extraction (image appears blank, transparent, or uniform).")
    ppm_est = max(ys_f.max() - ys_f.min() + 1, xs_f.max() - xs_f.min() + 1) / float(target_max_mm)
    min_hole_px2 = max_fill_hole_mm2 * (ppm_est ** 2)
    filled = binary_fill_holes(fg)
    holes = filled & (~fg)
    n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    fg_sel = filled.copy()
    n_open_cavities = 0
    for lbl in range(1, n_h):
        if st_h[lbl, cv2.CC_STAT_AREA] >= min_hole_px2:
            fg_sel[cc_h == lbl] = False
            n_open_cavities += 1

    rect_area = float((ys_f.max() - ys_f.min() + 1) * (xs_f.max() - xs_f.min() + 1))
    rectangularity = float(fg_sel.sum()) / max(rect_area, 1.0)
    return fg_sel, round(rectangularity, 3), had_frame, n_open_cavities


def build_organic_diecut_craft(img_rgb, target_max_mm=130.0, craft_type="plaque",
                               n_halos=2, halo_step_mm=2.2,
                               halo_hexes=("#D8B878", "#2B5B6C", "#1B3644"),
                               max_interior_layers=9, ppm=5.0):
    """Build a freestanding organic die-cut layered craft with zero square-frame bleed and maxP=1."""
    from .assembly_guide_v2 import compute_human_foam_placements
    from .cardstock_swatches_v2 import match_real_cardstock_72
    from .r19_certifier_v8 import render_25d_cardstock_v8
    from .registration_and_export import format_cricut_layer_names
    from .stack_painter_v5 import composite_flat_v5
    from .stack_painter_v8 import paint_stack_v8

    hero_orig, rectangularity, had_frame = extract_organic_hero_mask(img_rgb)
    ys0, xs0 = np.where(hero_orig)
    y1_o, y2_o = int(ys0.min()), int(ys0.max()) + 1
    x1_o, x2_o = int(xs0.min()), int(xs0.max()) + 1

    # Composite isolated hero over crisp pure white so paint_stack_v8 never sees the stripped square frame
    crop_rgb = img_rgb[y1_o:y2_o, x1_o:x2_o].copy()
    crop_hero = hero_orig[y1_o:y2_o, x1_o:x2_o]
    clean_rgb = np.full_like(crop_rgb, 255)
    clean_rgb[crop_hero] = crop_rgb[crop_hero]

    res = paint_stack_v8(
        clean_rgb,
        w_mm=target_max_mm * 0.86,
        pad_mm=0.0,
        max_layers=max_interior_layers,
        keep_strokes=True,
        ornate=False,
    )
    raw_masks = res["masks"]
    raw_colors = res["colors"]
    ppm_eff = float(res["ppm"])
    H0, W0 = raw_masks[0].shape

    hero_resized = cv2.resize(crop_hero.astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST) > 0
    fg_layers = []
    for m, c in zip(raw_masks[1:], raw_colors[1:]):
        border_frac = (m[0, :].mean() + m[-1, :].mean() + m[:, 0].mean() + m[:, -1].mean()) * 0.25
        m_clean = m & hero_resized
        if border_frac < 0.40 and m_clean.sum() > 25:
            fg_layers.append((m_clean, c))
    if not fg_layers:
        fg_layers = [(m & hero_resized, c) for m, c in zip(raw_masks[1:], raw_colors[1:]) if (m & hero_resized).sum() > 25]

    extra_top_mm = 11.0 if craft_type == "ornament" else 4.0
    pad_side_px = int(round((n_halos * halo_step_mm + 4.0) * ppm_eff))
    pad_top_px = int(round((n_halos * halo_step_mm + extra_top_mm) * ppm_eff))

    H = H0 + pad_top_px + pad_side_px
    W = W0 + 2 * pad_side_px

    def _place(m_sub):
        out = np.zeros((H, W), dtype=bool)
        out[pad_top_px:pad_top_px + H0, pad_side_px:pad_side_px + W0] = m_sub
        return out

    hero_p = _keep_largest_cc(_place(hero_resized))
    fg_masks_p = [_keep_largest_cc(_place(m)) for m, _ in fg_layers]
    fg_cols_p = [c for _, c in fg_layers]

    halo_masks = []
    halo_cols = []
    for k in range(n_halos, 0, -1):
        hm = _keep_largest_cc(_smooth_dilate(hero_p, k * halo_step_mm * ppm_eff))
        halo_masks.append(hm)
        halo_cols.append(halo_hexes[min(n_halos - k, len(halo_hexes) - 1)])

    if craft_type == "ornament":
        hy, hx = np.where(halo_masks[0])
        top_y = int(hy.min())
        top_xs = hx[hy <= top_y + int(round(6.0 * ppm_eff))]
        cx = int(round(np.median(top_xs)))
        cy = max(int(round(4.5 * ppm_eff)), top_y - int(round(1.5 * ppm_eff)))
        yy, xx = np.mgrid[0:H, 0:W]
        dist = np.hypot(xx - cx, yy - cy)
        r_out = 4.2 * ppm_eff
        r_in = 1.6 * ppm_eff
        neck = (np.abs(xx - cx) <= 2.8 * ppm_eff) & (yy >= cy) & (yy <= top_y + int(round(4.0 * ppm_eff)))
        eyelet_solid = (dist <= r_out) | neck
        eyelet_hole = dist <= r_in
        for li in range(min(2, len(halo_masks))):
            halo_masks[li] = _keep_largest_cc((halo_masks[li] | eyelet_solid) & (~eyelet_hole))

    all_masks = halo_masks + fg_masks_p
    all_cols = halo_cols + fg_cols_p

    ppm_final = max(W, H) / float(target_max_mm)
    outer_w_mm = W / ppm_final
    outer_h_mm = H / ppm_final

    swatches = match_real_cardstock_72(all_cols)
    colors_72 = [s["swatch_hex"] for s in swatches]
    bondings = ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(all_masks) - 1)
    placements, eff_bondings = compute_human_foam_placements(all_masks, bondings, ppm_final, max_dots=20)

    if craft_type == "cake_topper" and len(placements) > 1:
        ys_b, xs_b = np.where(all_masks[0])
        cx_b = 0.5 * (xs_b.min() + xs_b.max())
        y_chan_top = ys_b.min() + 0.60 * (ys_b.max() - ys_b.min())
        half_w = 3.0 * ppm_final
        for p in placements[1:2]:
            kept_dots = [(dx, dy) for (dx, dy) in p.get("dots", []) if not (abs(dx - cx_b) <= half_w and dy >= y_chan_top)]
            p["dots"] = kept_dots
            p["total_pieces"] = len(p.get("strips", [])) + len(kept_dots)

    layer_names = format_cricut_layer_names(swatches, eff_bondings)
    r25_img = render_25d_cardstock_v8(all_masks, colors_72, eff_bondings, ppm_final)
    flat_img = composite_flat_v5(all_masks, colors_72, pad_px=0)
    max_pcs = max(int(cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)[0] - 1) for m in all_masks)

    return {
        "masks": all_masks,
        "colors": colors_72,
        "swatches": swatches,
        "bondings": eff_bondings,
        "placements": placements,
        "layer_names": layer_names,
        "pen_draw_paths": [],
        "ppm": ppm_final,
        "target_w_mm": round(outer_w_mm, 2),
        "target_h_mm": round(outer_h_mm, 2),
        "craft_type": craft_type,
        "rectangularity": rectangularity,
        "had_frame_stripped": had_frame,
        "max_piece_count": max_pcs,
        "r25_img": r25_img,
        "flat_img": flat_img,
    }
