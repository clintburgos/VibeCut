"""Universal Apple Vision text protection and continuous multi-word banner welding for cardstock crafts."""
import cv2
import numpy as np

from scipy.ndimage import binary_fill_holes, distance_transform_edt

from contracts import JOY_XTRA_MAX_H_MM, JOY_XTRA_MAX_W_MM
from .cardstock_swatches_v2 import match_real_cardstock_72
from .geom_ops import _keep_largest_cc, _smooth_dilate
from .layered_text_welder_v2 import (
    _render_clean_text_mask,
    extract_placement_guide_polylines,
    reinforce_glyph_pinches,
    validate_cuttable_glyph_mask,
)
from .vision_cli import run_vision_saliency_and_ocr


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def detect_all_vision_text_boxes(img_rgb, existing_boxes=None, min_conf=0.25, raw_vision_items=None):
    """Detect all typography bounding boxes via Apple Vision OCR (or precomputed items) and merge."""
    H, W = img_rgb.shape[:2]
    merged = list(existing_boxes or [])
    if raw_vision_items is None:
        _, items = run_vision_saliency_and_ocr(img_rgb)
    else:
        items = list(raw_vision_items)

    for item in items:
        conf = float(item.get("confidence", 1.0))
        if conf < min_conf:
            continue
        nx1, ny1, nx2, ny2 = [float(v) for v in item["bbox"]]
        px_box = (
            max(0, int(round(nx1 * W))),
            max(0, int(round(ny1 * H))),
            min(W, int(round(nx2 * W))),
            min(H, int(round(ny2 * H))),
        )
        if px_box[2] <= px_box[0] or px_box[3] <= px_box[1]:
            continue
        if any(_iou(px_box, eb["bbox_px"]) > 0.35 for eb in merged if "bbox_px" in eb):
            continue
        merged.append({
            "text": item.get("text", ""),
            "bbox_px": px_box,
            "confidence": conf,
            "source": "apple_vision_ocr",
        })
    return merged


def weld_unified_banner_onto_craft(craft_res, text, text_w_frac=0.76,
                                   top_hex="#1B3644", back_hex="#FAF7F0",
                                   ribbon_height_frac=0.45, halo_mm=2.4,
                                   include_preview=False,
                                   enable_pen_accents=False,
                                   stencil_mode=False):
    """Weld a multi-word cut-out banner onto a die-cut craft over one continuous maxP=1 cloud plaque."""
    masks = [m.copy() for m in craft_res["masks"]]
    cols = list(craft_res["colors"])
    ppm = float(craft_res["ppm"])
    H, W = masks[0].shape
    val_kw = (
        {"min_neck_mm": 0.80, "min_max_w_mm": 1.35, "min_area_mm2": 8.0, "min_comp_area_mm2": 1.05}
        if stencil_mode
        else {"min_neck_mm": 1.02}
    )

    frac_cands = [float(text_w_frac)]
    if float(text_w_frac) < 0.90:
        frac_cands.append(0.90)
    txt_mask = None
    last_txt_err = None
    for f_w in frac_cands:
        tw_mm = craft_res["target_w_mm"] * f_w
        try:
            cand_txt = _render_clean_text_mask(
                [text],
                target_w_mm=tw_mm,
                ppm=ppm,
                halo_step_mm=halo_mm,
                n_halos=1,
                styles=["rounded"],
                stencil_mode=bool(stencil_mode),
            )
        except ValueError as exc:
            last_txt_err = exc
            continue
        if validate_cuttable_glyph_mask(cand_txt, ppm, **val_kw):
            txt_mask = cand_txt
            break
        reinf_cand = reinforce_glyph_pinches(cand_txt, ppm, min_neck_mm=(0.85 if stencil_mode else 1.08))
        if validate_cuttable_glyph_mask(reinf_cand, ppm, **val_kw):
            txt_mask = reinf_cand
            break
        if txt_mask is None:
            txt_mask = cand_txt
    if txt_mask is None:
        raise last_txt_err or ValueError(
            "Custom text contains delicate diacritics or strokes too thin to cut cleanly at this size; "
            "try a larger size or simpler characters."
        )
    ty, tx = np.where(txt_mask)
    txt_crop = txt_mask[ty.min():ty.max() + 1, tx.min():tx.max() + 1]
    th, tw = txt_crop.shape

    # Extend bottom canvas cleanly so the welded banner tab sits below character boots/flame
    # (zero overlap over multi-layer foreground Z-stacks -> drops L10 from 8x to 1x standard foam!)
    ys_c, _ = np.where(masks[0])
    art_bot = int(ys_c.max())
    halo_px = max(4, int(round((halo_mm + 2.2) * ppm)))
    # Place text top just inside the bottom outer halo edge so plaque clears interior L02..L0N cleanly
    target_y_top = max(4, art_bot - int(round(0.8 * ppm)))
    target_y_bot = target_y_top + th
    extra_bot = max(0, target_y_bot + halo_px - (H - 1))
    # Cap extra extension so total height stays strictly inside canonical Joy Xtra mat height with rounding margin
    safe_h_mm = JOY_XTRA_MAX_H_MM - 3.5
    max_h_px = int(round(safe_h_mm * ppm))
    if H + extra_bot > max_h_px:
        extra_bot = max(0, max_h_px - H)
    if extra_bot > 0:
        H_new = H + extra_bot
        padded_masks = []
        for m in masks:
            c = np.zeros((H_new, W), dtype=bool)
            c[:H, :] = m
            padded_masks.append(c)
        masks = padded_masks
        H = H_new

    y_bot = min(H - halo_px, target_y_bot)
    y_top = max(4, y_bot - th)
    x_lft = max(4, (W - tw) // 2)
    x_rgt = min(W - 4, x_lft + tw)

    front_txt = np.zeros((H, W), dtype=bool)
    front_txt[y_top:y_top + (y_bot - y_top), x_lft:x_rgt] = txt_crop[:y_bot - y_top, :x_rgt - x_lft]

    # Union a centered horizontal ribbon bridge across all words BEFORE dilating so no word drops
    ribbon_bridge = np.zeros((H, W), dtype=bool)
    rib_h = max(3, int(round((y_bot - y_top) * ribbon_height_frac)))
    ry1 = y_top + ((y_bot - y_top) - rib_h) // 2
    ry2 = min(H - 4, ry1 + rib_h)
    ribbon_bridge[ry1:ry2, x_lft:x_rgt] = True

    back_plaque = _keep_largest_cc(_smooth_dilate(front_txt | ribbon_bridge, halo_mm * ppm))
    # Connect back_plaque organically into the ACTUAL lowest contact silhouette columns of masks[0] (flame/boots),
    # NEVER stamping a blunt flat-topped rectangular bar into empty air above the banner!
    plaque_outer = _smooth_dilate(back_plaque, 1.8 * ppm)
    cand_m0 = masks[0] | plaque_outer
    if cv2.connectedComponents(cand_m0.astype(np.uint8), connectivity=8)[0] > 2:
        # Bridge only along the shortest Euclidean paths from the actual lowest hero tips into plaque_outer
        dist_p, idx_p = distance_transform_edt(~plaque_outer, return_indices=True)
        ys_0, xs_0 = np.where(masks[0])
        # Find up to 2 lowest contact points (left half & right half of silhouette) for natural dual-foot welding
        bridge_u8 = np.zeros((H, W), dtype=np.uint8)
        mid_x = int(round(0.5 * (int(xs_0.min()) + int(xs_0.max()))))
        bw = max(6, int(round(4.5 * ppm)))
        for side_mask in (xs_0 <= mid_x, xs_0 > mid_x):
            if not np.any(side_mask):
                continue
            ys_s, xs_s = ys_0[side_mask], xs_0[side_mask]
            k_best = int(np.argmin(dist_p[ys_s, xs_s]))
            y1, x1 = int(ys_s[k_best]), int(xs_s[k_best])
            y2, x2 = int(idx_p[0, y1, x1]), int(idx_p[1, y1, x1])
            cv2.line(bridge_u8, (x1, y1), (x2, y2), 1, thickness=bw)
        cand_m0 = cand_m0 | (bridge_u8 > 0)
    # Pad all 4 sides cleanly before morphological closing so outer silhouette NEVER flat-clips canvas edges,
    # while preserving any pre-existing intentional interior holes (such as an ornament hanging eyelet) in L00!
    pre_holes_m0 = binary_fill_holes(masks[0] > 0) & (~(masks[0] > 0))
    r_fil = max(2, int(round(2.0 * ppm)))
    k_fil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_fil + 1, 2 * r_fil + 1))
    bpad = r_fil + max(4, int(round(2.0 * ppm)))
    cand_pad = np.pad(cand_m0.astype(np.uint8), bpad, mode="constant", constant_values=0)
    m0_pad = cv2.morphologyEx(cand_pad, cv2.MORPH_CLOSE, k_fil, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if pre_holes_m0.any():
        ph_pad = np.zeros_like(m0_pad, dtype=bool)
        ph_pad[bpad:bpad + H, bpad:bpad + W] = pre_holes_m0
        m0_pad &= ~ph_pad
    # Keep full padded canvas so banner/silhouette retains smooth curves on all 4 sides
    H_p, W_p = m0_pad.shape
    padded_all = []
    for idx_m, m in enumerate(masks):
        if idx_m == 0:
            padded_all.append(_keep_largest_cc(m0_pad))
        else:
            c = np.zeros((H_p, W_p), dtype=bool)
            c[bpad:bpad + H, bpad:bpad + W] = m
            padded_all.append(c)
    masks = padded_all
    bp_pad = np.zeros((H_p, W_p), dtype=bool)
    bp_pad[bpad:bpad + H, bpad:bpad + W] = back_plaque
    back_plaque = bp_pad
    ft_pad = np.zeros((H_p, W_p), dtype=bool)
    ft_pad[bpad:bpad + H, bpad:bpad + W] = front_txt
    front_txt = ft_pad
    H, W = H_p, W_p
    # Extend the hidden welded back_plaque tab cleanly onto interior single-piece structural layers that
    # contact back_plaque (preserving 1-CC and leaving tiny banner-buried scraps untouched for pruning)
    # so plaque_idx mounts directly on the highest continuous structural sheet with spacer_layers <= 2!
    r_neck_bp = max(2, int(round(0.55 * ppm)))
    k_neck_bp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_neck_bp + 1, 2 * r_neck_bp + 1))
    min_ov_bp_px = max(8, int(round(1.0 * ppm * ppm)))
    bp_core = cv2.erode(back_plaque.astype(np.uint8), k_neck_bp) > 0
    for idx_m in range(1, len(masks)):
        m_cur = masks[idx_m]
        orig_area = int(m_cur.sum())
        if orig_area <= 0:
            continue
        if cv2.connectedComponents(m_cur.astype(np.uint8), connectivity=8)[0] > 2:
            continue
        ov_bp = m_cur & back_plaque
        ov_px = int(ov_bp.sum())
        buried_frac = float(ov_px) / float(orig_area)
        if buried_frac >= 0.70:
            continue
        cand_mk = m_cur | back_plaque
        if cv2.connectedComponents(cand_mk.astype(np.uint8), connectivity=8)[0] > 2:
            continue
        if idx_m > 1:
            if ov_px < min_ov_bp_px:
                continue
            # Ensure the weld seam between m_cur and back_plaque stays peel-safe (no 1px corner pinch)
            cand_er = cv2.erode(cand_mk.astype(np.uint8), k_neck_bp) > 0
            m_core = cv2.erode(m_cur.astype(np.uint8), k_neck_bp) > 0
            if m_core.any() and bp_core.any():
                _, cc_er = cv2.connectedComponents(cand_er.astype(np.uint8), connectivity=8)
                m_lbls = set(np.unique(cc_er[m_core])) - {0}
                bp_lbls = set(np.unique(cc_er[bp_core])) - {0}
                if not (m_lbls & bp_lbls):
                    continue
        masks[idx_m] = _keep_largest_cc(cand_mk)

    # Tight-crop cleanly to actual silhouette bbox (preserving exact 0-clip rounded outer curves on all 4 sides!)
    union_b = np.zeros((H, W), dtype=bool)
    for m in masks:
        union_b |= m
    union_b |= back_plaque
    ys_u, xs_u = np.where(union_b)
    if len(ys_u) > 0:
        y0_u, y1_u = int(ys_u.min()), int(ys_u.max()) + 1
        x0_u, x1_u = int(xs_u.min()), int(xs_u.max()) + 1
        masks = [m[y0_u:y1_u, x0_u:x1_u].copy() for m in masks]
        back_plaque = back_plaque[y0_u:y1_u, x0_u:x1_u].copy()
        front_txt = front_txt[y0_u:y1_u, x0_u:x1_u].copy()
        H, W = y1_u - y0_u, x1_u - x0_u
    new_target_w_mm = round(float(W) / float(ppm), 2)
    new_target_h_mm = round(float(H) / float(ppm), 2)
    safe_w_mm = JOY_XTRA_MAX_W_MM - 1.0
    safe_h_mm = JOY_XTRA_MAX_H_MM - 3.5
    if new_target_w_mm > safe_w_mm or new_target_h_mm > safe_h_mm:
        sc_cap = min(safe_w_mm / max(new_target_w_mm, 1e-6), safe_h_mm / max(new_target_h_mm, 1e-6))
        ppm = float(ppm) / sc_cap
        new_target_w_mm = round(float(W) / float(ppm), 2)
        new_target_h_mm = round(float(H) / float(ppm), 2)

    if not validate_cuttable_glyph_mask(front_txt, ppm, **val_kw):
        reinf_txt = reinforce_glyph_pinches(
            front_txt, ppm, min_neck_mm=(0.85 if stencil_mode else 1.08), clip_mask=back_plaque
        )
        if validate_cuttable_glyph_mask(reinf_txt, ppm, **val_kw):
            front_txt = reinf_txt
        else:
            raise ValueError(
                "Custom text contains delicate diacritics or strokes too thin to cut cleanly at this size; "
                "try a larger size or simpler characters."
            )

    plaque_idx = len(masks)
    masks.extend([back_plaque, front_txt])
    cols.extend([back_hex, top_hex])

    swatches = match_real_cardstock_72(cols)
    colors_72 = [s["swatch_hex"] for s in swatches]
    n_in = len(masks) - 2
    in_bondings = list(craft_res.get("bondings") or [])
    if len(in_bondings) == n_in:
        base_bondings = in_bondings
    else:
        base_bondings = ["BASE_SHEET"] + ["FOAM_TAPE"] * max(0, n_in - 1)
    if base_bondings:
        base_bondings[0] = "BASE_SHEET"
    bondings = base_bondings + ["FOAM_TAPE", "FLAT_GLUE"]
    pen_draw_paths = (
        extract_placement_guide_polylines(front_txt, ppm, host_layer_idx=plaque_idx)
        if enable_pen_accents
        else []
    )
    backer_maxp = max(int(cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)[0] - 1) for m in masks[:-1])

    _ = include_preview
    return {
        "masks": masks,
        "colors": colors_72,
        "swatches": swatches,
        "bondings": bondings,
        "pen_draw_paths": pen_draw_paths,
        "ppm": ppm,
        "target_w_mm": new_target_w_mm,
        "target_h_mm": new_target_h_mm,
        "max_piece_count": backer_maxp,
        "banner_layers_pinned": 2,
    }
