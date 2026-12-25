import os
"""
Stacked-Window Painter v8 (Round 24): enclosed-pocket promotion and sub-cuttable pinhole filling for faster Joy Xtra cuts.

Modules (one sentence each):
  promote_enclosed_pockets - move window-revealed pockets up to shallower same-color sheets without changing 2D output.
  fill_micro_pinholes      - fill sub-cuttable interior pinholes (<2.8mm^2 or <0.85mm) and propagate to deeper sheets.
  paint_stack_v8           - end-to-end Round 24 extractor with Ornate v4 option.
"""

import sys

import cv2
import numpy as np
from scipy import ndimage


from .cardstock_r13_core import rgb_to_true_lab, true_lab_to_rgb_hex  # noqa: E402
from .stack_painter import build_sheets, detect_carrier, flatten_and_quantize, merge_thin_layers  # noqa: E402
from .stack_painter_v5 import detect_subkerf_text  # noqa: E402
from .stack_painter_v6 import attach_pen_text_to_host_v6  # noqa: E402
from .stack_painter_v7 import (  # noqa: E402
    clean_labels_v7,
    compute_depth_spearman_r,
    grow_layers_v7,
    select_auto_bondings_v7,
)


def promote_enclosed_pockets(layers, rmap, centers, seed, carrier):
    """Move recessed pockets enclosed by shallower regions up to the shallowest same-color sheet (dE<=6.0)."""
    R = int(rmap.max()) + 1
    if R <= 0:
        return layers
    reg_depth = np.full(R, -1, dtype=np.int32)
    for d, (_, ids) in enumerate(layers):
        for r in ids:
            reg_depth[r] = d

    # Fast 4-neighbor adjacency in O(H*W)
    adj = [set() for _ in range(R)]
    for a, b in ((rmap[:, :-1], rmap[:, 1:]), (rmap[:-1, :], rmap[1:, :])):
        m = (a != b) & (a >= 0) & (b >= 0)
        if m.any():
            for u, v in np.unique(np.stack([a[m], b[m]], axis=1), axis=0):
                adj[int(u)].add(int(v))
                adj[int(v)].add(int(u))

    seed_touch = set(np.unique(rmap[cv2.dilate(seed.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)])) - {-1}
    layers_mut = [[c, list(ids)] for c, ids in layers]
    for d in range(1, len(layers_mut) - 1):
        c_d = layers_mut[d][0]
        keep = []
        for r in layers_mut[d][1]:
            if r in seed_touch or not adj[r]:
                keep.append(r)
                continue
            nbr_d = [int(reg_depth[nb]) for nb in adj[r] if reg_depth[nb] != d]
            if not nbr_d or max(nbr_d) >= d:
                keep.append(r)
                continue
            j_enc = max(nbr_d)
            moved = False
            for j in range(j_enc + 1, d):
                if float(np.linalg.norm(centers[layers_mut[j][0]] - centers[c_d])) <= 6.0:
                    layers_mut[j][1].append(r)
                    reg_depth[r] = j
                    moved = True
                    break
            if not moved:
                keep.append(r)
        layers_mut[d][1] = keep
    layers_mut = [[c, ids] for c, ids in layers_mut if ids]

    # Stage 2: Lift bright/rosy recessed enclosed pockets (e.g., cheeks sitting >=3 layers behind a face)
    # directly to j_enc + 1 (1 layer behind their enclosing surface) with 0 2D pixel change and 100% 1-piece safety.
    reg_depth = np.full(R, -1, dtype=np.int32)
    for d, (_, ids) in enumerate(layers_mut):
        for r in ids:
            reg_depth[r] = d
    reg_area = np.bincount(rmap[rmap >= 0], minlength=R)
    carrier_px = max(1, int(carrier.sum()))
    d = 2
    while d < len(layers_mut) - 1:
        c_d, ids_d = layers_mut[d]
        cd_lab = centers[c_d]
        # Strictly rosy/pink cheeks (moderate b < 26, NEVER golden-brown Amber Ochre wood b=45.9!)
        is_rosy_pocket = float(cd_lab[0]) > 62.0 and float(cd_lab[1]) > 14.0 and float(cd_lab[2]) < 26.0
        # Collect regions strictly enclosed by layers <= d - 3
        enc_by_j = {}
        rem_ids = []
        for r in ids_d:
            if r in seed_touch or not adj[r]:
                rem_ids.append(r)
                continue
            nbr_d = [int(reg_depth[nb]) for nb in adj[r] if reg_depth[nb] != d]
            if nbr_d and max(nbr_d) <= d - 3:
                enc_by_j.setdefault(max(nbr_d), []).append(r)
            else:
                rem_ids.append(r)
        if not enc_by_j:
            d += 1
            continue
        # Promote full layer if 100% enclosed, or promote distinct bright rosy cheek pockets even if tiny scraps remain.
        # NEVER leapfrog a dark/mid wood pocket (L < 74) ahead of a much brighter contrasting plaque/sheet (L >= 82, dE > 30)
        # — otherwise cumulative sheet building stamps those enclosed counter panels into the bright white sign sheet
        # and creates harsh white piano-key stripes whenever the duplicate wood layer is compressed!
        if not rem_ids:
            target_pos = max(enc_by_j.keys()) + 1
            if float(cd_lab[0]) < 74.0:
                bright_between = [
                    k for k in range(target_pos, d)
                    if float(centers[layers_mut[k][0]][0]) >= 82.0
                    and float(np.linalg.norm(centers[layers_mut[k][0]] - cd_lab)) > 30.0
                ]
                if bright_between:
                    target_pos = max(bright_between) + 1
            if target_pos < d:
                moved_layer = layers_mut.pop(d)
                layers_mut.insert(target_pos, moved_layer)
                for idx_u, (_, u_ids) in enumerate(layers_mut):
                    for r in u_ids:
                        reg_depth[r] = idx_u
            d += 1
            continue
        if is_rosy_pocket and len(layers_mut) < 22:
            best_j = min(enc_by_j.keys())
            # Only split-promote rosy cheeks out of a light face sheet (L > 58), NEVER out of dark brown counter slats!
            if float(centers[layers_mut[best_j][0]][0]) > 58.0:
                enc_ids = enc_by_j[best_j]
                enc_px = int(sum(int(reg_area[r]) for r in enc_ids))
                if enc_px >= 100 and enc_px <= int(0.05 * carrier_px):
                    other_enc = [r for j_k, rs in enc_by_j.items() if j_k != best_j for r in rs]
                    layers_mut[d][1] = rem_ids + other_enc
                    layers_mut.insert(best_j + 1, [c_d, enc_ids])
                    for idx_u, (_, u_ids) in enumerate(layers_mut):
                        for r in u_ids:
                            reg_depth[r] = idx_u
                    d += 2
                    continue
        d += 1
    return [(c, ids) for c, ids in layers_mut if ids]


def fill_micro_pinholes(sheets_f2b, carrier, ppm, min_hole_area_mm2=2.8, min_hole_diam_mm=0.85, preserve_mask=None):
    """Fill sub-cuttable interior pinholes on sheets 0..n-2 and propagate to deeper sheets."""
    H, W = carrier.shape
    ext_ring = cv2.dilate((~carrier).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ext_ring[0, :], ext_ring[-1, :], ext_ring[:, 0], ext_ring[:, -1] = True, True, True, True
    ppm2 = float(ppm * ppm)

    for d in range(len(sheets_f2b) - 1):
        holes = (~sheets_f2b[d]) & carrier
        if not holes.any():
            continue
        n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
        ext_ids = set(np.unique(cc_h[ext_ring])) - {0}
        fill_mask = np.zeros((H, W), dtype=bool)
        for hid in range(1, n_h):
            if hid in ext_ids:
                continue
            area_mm2 = float(st_h[hid, cv2.CC_STAT_AREA]) / ppm2
            hm = cc_h == hid
            # Preserve intentional high-contrast facial eye dots (>= 0.45 mm^2, >= 0.70 mm diam)
            if preserve_mask is not None and area_mm2 >= 0.45 and (hm & preserve_mask).any():
                x0, y0, w0, h0 = st_h[hid, :4]
                sub = np.pad(hm[y0:y0 + h0, x0:x0 + w0], 1, constant_values=False)
                diam_mm = 2.0 * float(ndimage.distance_transform_edt(sub)[1:-1, 1:-1].max()) / float(ppm)
                if diam_mm >= min(min_hole_diam_mm, 0.70):
                    continue
            if area_mm2 < min_hole_area_mm2:
                fill_mask |= hm
            elif area_mm2 < 12.0:
                x0, y0, w0, h0 = st_h[hid, :4]
                sub = np.pad(hm[y0:y0 + h0, x0:x0 + w0], 1, constant_values=False)
                diam_mm = 2.0 * float(ndimage.distance_transform_edt(sub)[1:-1, 1:-1].max()) / float(ppm)
                if diam_mm < min_hole_diam_mm:
                    fill_mask |= hm
        if fill_mask.any():
            for k in range(d, len(sheets_f2b) - 1):
                sheets_f2b[k] |= fill_mask
    return sheets_f2b


def _subkerf_text_boxes_from_raw_ocr(img_rgb, ppm, raw_vision_items, max_box_h_mm=14.0, min_conf=0.75):
    """Build sub-kerf text box descriptors from precomputed Vision OCR items without spawning a duplicate CLI call."""
    import re
    if not raw_vision_items:
        return []
    H, W = img_rgb.shape[:2]
    lab_full = rgb_to_true_lab(img_rgb)
    out = []
    for row in raw_vision_items:
        txt = str(row.get("text", "")).strip()
        conf = float(row.get("confidence", 0.0))
        box = row.get("bbox", [0, 0, 0, 0])
        alnum = re.sub(r"[^A-Za-z0-9]", "", txt)
        bh = abs(float(box[3]) - float(box[1])) if len(box) == 4 else 0.0
        if conf < min_conf or len(txt) < 2 or (len(alnum) < 2 and bh <= 0.15):
            continue
        bx1, by1, bx2, by2 = [float(v) for v in box]
        h_mm = (by2 - by1) * H / float(ppm)
        if h_mm >= max_box_h_mm or h_mm < 1.5:
            continue
        x1 = max(0, int(np.floor(bx1 * W)) - 2)
        y1 = max(0, int(np.floor(by1 * H)) - 2)
        x2 = min(W, int(np.ceil(bx2 * W)) + 2)
        y2 = min(H, int(np.ceil(by2 * H)) + 2)
        if x2 - x1 < 6 or y2 - y1 < 4:
            continue
        l_box = lab_full[y1:y2, x1:x2, 0]
        med_l = float(np.median(l_box))
        fg_box = (l_box < med_l - 12.0) if med_l > 55.0 else (l_box > med_l + 12.0)
        if int(fg_box.sum()) < 6:
            fg_box = (l_box < med_l - 6.0) if med_l > 55.0 else (l_box > med_l + 6.0)
        if int(fg_box.sum()) < 4:
            continue
        rgb_fg = img_rgb[y1:y2, x1:x2][fg_box]
        med_rgb = np.median(rgb_fg, axis=0).astype(int)
        ink_hex = f"#{med_rgb[0]:02X}{med_rgb[1]:02X}{med_rgb[2]:02X}"
        ys_fg, xs_fg = np.where(fg_box)
        tx1, tx2 = x1 + int(xs_fg.min()), x1 + int(xs_fg.max()) + 1
        ty1, ty2 = y1 + int(ys_fg.min()), y1 + int(ys_fg.max()) + 1
        fg_mask = np.zeros((H, W), dtype=bool)
        fg_mask[y1:y2, x1:x2] = fg_box
        arc_coeffs = None
        if (tx2 - tx1) / float(ppm) > 20.0:
            us, dys = [], []
            y_mid = 0.5 * (ty1 + ty2)
            for si in range(5):
                sx1 = tx1 + int(round(si * (tx2 - tx1) / 5.0))
                sx2 = tx1 + int(round((si + 1) * (tx2 - tx1) / 5.0))
                sub = fg_mask[ty1:ty2, sx1:sx2]
                if sub.any():
                    sy_vals = np.where(sub)[0] + ty1
                    us.append((si + 0.5) / 5.0)
                    dys.append((float(np.median(sy_vals)) - y_mid) / float(ppm))
            if len(us) == 5 and (max(dys) - min(dys)) > 1.0:
                a, b, c = np.polyfit(us, dys, 2)
                arc_coeffs = (float(a), float(b), float(c))
        out.append({
            "text": txt, "conf": conf, "ink_hex": ink_hex,
            "bbox_px": (tx1, ty1, tx2, ty2), "fg_mask": fg_mask, "arc_coeffs": arc_coeffs,
        })
    return out


def paint_stack_v8(img_rgb, w_mm, K=None, min_area_mm2=1.5, min_width_mm=0.80, pad_mm=5.0,
                   depth=None, max_layers=14, keep_strokes=True, ornate=False,
                   carrier_mask=None, k_min=6, raw_vision_items=None):
    """End-to-end Round 24 extractor with pocket promotion and pinhole filling."""
    from .depth_helper import compute_depth_anything_v2

    H, W = img_rgb.shape[:2]
    ppm = W / float(w_mm)
    labels, centers, q_err = flatten_and_quantize(
        img_rgb, ppm, K=K, k_min=k_min, carrier_mask=carrier_mask
    )
    if raw_vision_items is not None:
        text_boxes = _subkerf_text_boxes_from_raw_ocr(img_rgb, ppm, raw_vision_items)
    else:
        text_boxes = detect_subkerf_text(img_rgb, ppm)
    labels, keyline_cols = clean_labels_v7(
        labels, ppm, centers=centers if keep_strokes else None, text_boxes=text_boxes,
        min_area_mm2=min_area_mm2, min_width_mm=min_width_mm,
    )
    # Explicit die-cut carrier bypasses detect_carrier so light-gray subjects never shatter on white backgrounds
    if carrier_mask is not None:
        cm = (carrier_mask > 0).astype(bool)
        if cm.shape != (H, W):
            cm = cv2.resize(cm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        is_diecut, diecut_carrier = True, cm
    elif float(pad_mm) > 0.0:
        # Framed/frameless shadowbox modes (pad_mm > 0) MUST keep a full-bleed rectangular L00 carrier even on white-bg images!
        is_diecut, diecut_carrier = False, None
    else:
        is_diecut, _, diecut_carrier = detect_carrier(img_rgb, labels, centers)
    if depth is None:
        depth = compute_depth_anything_v2(img_rgb)
    depth = (depth - depth.min()) / max(float(depth.max() - depth.min()), 1e-6)

    pad = 0 if is_diecut else max(2, int(round(pad_mm * ppm)))
    if is_diecut:
        carrier = diecut_carrier
        lab_p = np.where(carrier, labels, -1)
        dep_p = depth
        seed = np.zeros_like(carrier)
    else:
        lab_p = np.pad(labels, pad, mode="constant", constant_values=-1)
        dep_p = np.pad(depth, pad, mode="constant", constant_values=1.0)
        carrier = np.ones(lab_p.shape, dtype=bool)
        seed = lab_p < 0

    is_photo_landscape = (not is_diecut) and float(min_area_mm2) >= 5.0
    layers, rmap = grow_layers_v7(lab_p, dep_p, seed, pad=pad, centers=centers, is_photo=is_photo_landscape)
    layers = merge_thin_layers(layers, rmap, centers, seed, carrier, ppm, min_visible_mm2=40.0, max_dE=13.0, max_layers=None, hard_max_layers=20, block_sky_fg_merge=is_photo_landscape)
    layers = merge_thin_layers(layers, rmap, centers, seed, carrier, ppm, min_visible_mm2=20.0, max_dE=17.0, max_layers=max_layers, hard_max_layers=20, block_sky_fg_merge=is_photo_landscape)
    layers = promote_enclosed_pockets(layers, rmap, centers, seed, carrier)
    sheets = build_sheets(rmap, layers, seed, carrier, ppm, min_strut_mm=1.0 if is_diecut else 1.32)
    # Build focal dark-eye preservation mask (small dark components surrounded by bright/warm face/head)
    preserve_eyes = None
    bright_c = [idx for idx, ctr in enumerate(centers) if float(ctr[0]) > 42.0]
    dark_c = [idx for idx, ctr in enumerate(centers) if float(ctr[0]) < 34.0]
    if bright_c and dark_c:
        dm_p = np.isin(lab_p, dark_c)
        bm_p = np.isin(lab_p, bright_c)
        if dm_p.any() and bm_p.any():
            nh_e, cch_e, sth_e, _ = cv2.connectedComponentsWithStats(dm_p.astype(np.uint8), connectivity=8)
            k3_e = np.ones((3, 3), np.uint8)
            pm = np.zeros_like(carrier, dtype=bool)
            ppm2 = float(ppm * ppm)
            for lbl_e in range(1, nh_e):
                am = float(sth_e[lbl_e, cv2.CC_STAT_AREA]) / ppm2
                if 0.45 <= am <= 2.8:
                    x0e, y0e, w0e, h0e = sth_e[lbl_e, :4]
                    y1e, y2e = max(0, y0e - 2), min(lab_p.shape[0], y0e + h0e + 2)
                    x1e, x2e = max(0, x0e - 2), min(lab_p.shape[1], x0e + w0e + 2)
                    sub_e = cch_e[y1e:y2e, x1e:x2e] == lbl_e
                    ring_e = (cv2.dilate(sub_e.astype(np.uint8), k3_e) > 0) & (~sub_e)
                    if ring_e.any() and float(bm_p[y1e:y2e, x1e:x2e][ring_e].mean()) >= 0.52:
                        pm[y1e:y2e, x1e:x2e] |= sub_e
            if pm.any():
                preserve_eyes = pm
    # Also protect cool-slate architectural roof/masonry tile pockets (area >= 2.0 mm^2) from pinhole closure
    slate_c = [idx for idx, ctr in enumerate(centers) if 32.0 <= float(ctr[0]) <= 66.0 and float(ctr[2]) <= -5.0]
    if slate_c:
        sm_p = np.isin(lab_p, slate_c) & carrier
        if int(sm_p.sum()) >= int(round(100.0 * float(ppm * ppm))):
            ns_t, ccs_t, sts_t, _ = cv2.connectedComponentsWithStats(sm_p.astype(np.uint8), connectivity=8)
            tile_pm = np.zeros_like(carrier, dtype=bool)
            ppm2_s = float(ppm * ppm)
            for lbl_s in range(1, ns_t):
                am_s = float(sts_t[lbl_s, cv2.CC_STAT_AREA]) / ppm2_s
                if 2.0 <= am_s <= 45.0:
                    tile_pm |= (ccs_t == lbl_s)
            if tile_pm.any():
                preserve_eyes = tile_pm if preserve_eyes is None else (preserve_eyes | tile_pm)
    sheets = fill_micro_pinholes(sheets, carrier, ppm, preserve_mask=preserve_eyes)

    # Keep preserved high-contrast dark facial eyes open cleanly down to their dark backing sheet
    # (preventing intermediate bright/warm sheets or repair_interior_necks dilation from painting yellow/orange over eyes!)
    if preserve_eyes is not None and len(sheets) >= 3:
        n_pe, cc_pe = cv2.connectedComponents(preserve_eyes.astype(np.uint8), connectivity=8)
        for lbl_pe in range(1, n_pe):
            em = cc_pe == lbl_pe
            # Find the deepest (backmost in f2b) dark layer owning this eye dot
            d_dark = None
            for d_i, (c_i, ids_i) in enumerate(layers):
                if float(centers[c_i][0]) < 34.0 and (em & np.isin(rmap, ids_i)).any():
                    d_dark = d_i
                    break
            if d_dark is None or d_dark == 0:
                continue
            # Punch the eye dot cleanly through any bright/warm sheets sitting in front of d_dark (keeping every sheet 1-piece!)
            cand_ok = True
            for k_i in range(d_dark):
                if (sheets[k_i] & em).any():
                    trial = sheets[k_i] & (~em)
                    if not trial.any() or cv2.connectedComponents(trial.astype(np.uint8), connectivity=8)[0] > 2:
                        cand_ok = False
                        break
            if cand_ok:
                for k_i in range(d_dark):
                    sheets[k_i] = sheets[k_i] & (~em)

    # Seal jagged interior shadow-cavities inside vivid red/orange lantern sheets (a* > 30, chroma > 38)
    # AND compact vivid warm yellow/gold lantern components (b* > 32, L* > 68, component area < 120 mm^2 scaled)
    # where a small enclosed hole punches through a glowing lantern onto dark recessed backing.
    k3_lan = np.ones((3, 3), np.uint8)
    ppm2_lan = float(ppm * ppm)
    carrier_mm2_lan = float(carrier.sum()) / max(ppm2_lan, 1e-6)
    max_red_hole_mm2 = max(42.0, 0.0022 * carrier_mm2_lan)
    max_yel_comp_mm2 = max(120.0, 0.0065 * carrier_mm2_lan)
    max_yel_hole_mm2 = max(38.0, 0.0020 * carrier_mm2_lan)
    occ_lan = np.zeros_like(carrier, dtype=bool)
    for d_l, (c_l, _) in enumerate(layers[:-1]):
        vis_l = sheets[d_l] & (~occ_lan)
        occ_lan |= sheets[d_l]
        if not vis_l.any():
            continue
        clab = centers[c_l]
        is_red_lan = float(clab[1]) > 30.0 and float(np.hypot(clab[1], clab[2])) > 38.0
        is_yel_lan = (not is_red_lan) and float(clab[2]) > 32.0 and float(clab[0]) > 68.0
        if not (is_red_lan or is_yel_lan):
            continue
        if is_yel_lan:
            # Restrict yellow/gold cavity sealing strictly to compact isolated lantern components
            # (never sealing intentional shadow details inside large >200 mm^2 glowing shop windows!)
            n_vl, cc_vl, st_vl, _ = cv2.connectedComponentsWithStats(vis_l.astype(np.uint8), connectivity=8)
            vis_target = np.zeros_like(carrier, dtype=bool)
            for v_id in range(1, n_vl):
                va_mm2 = float(st_vl[v_id, cv2.CC_STAT_AREA]) / ppm2_lan
                if 15.0 <= va_mm2 < max_yel_comp_mm2:
                    vis_target |= (cc_vl == v_id)
            if not vis_target.any():
                continue
            max_h_mm2 = max_yel_hole_mm2
        else:
            vis_target = vis_l
            max_h_mm2 = max_red_hole_mm2
        holes_l = (~sheets[d_l]) & carrier
        if not holes_l.any():
            continue
        nh_l, cch_l, sth_l, _ = cv2.connectedComponentsWithStats(holes_l.astype(np.uint8), connectivity=4)
        seal_l = np.zeros_like(carrier, dtype=bool)
        for hid in range(1, nh_l):
            ha_mm2 = float(sth_l[hid, cv2.CC_STAT_AREA]) / ppm2_lan
            if ha_mm2 > max_h_mm2:
                continue
            x0l, y0l, w0l, h0l = sth_l[hid, :4]
            y1l, y2l = max(0, y0l - 2), min(carrier.shape[0], y0l + h0l + 2)
            x1l, x2l = max(0, x0l - 2), min(carrier.shape[1], x0l + w0l + 2)
            sub_h = cch_l[y1l:y2l, x1l:x2l] == hid
            ring_h = (cv2.dilate(sub_h.astype(np.uint8), k3_lan) > 0) & (~sub_h)
            if ring_h.any() and float(vis_target[y1l:y2l, x1l:x2l][ring_h].mean()) >= 0.72:
                seal_l[y1l:y2l, x1l:x2l] |= sub_h
        if seal_l.any():
            for k_l in range(d_l, len(sheets) - 1):
                sheets[k_l] |= seal_l
    hexes = [true_lab_to_rgb_hex(centers[c])[1] for c, _ in layers]

    masks = sheets[::-1]
    colors = hexes[::-1]
    ornate_chunks = 0
    if ornate:
        from .ornate_cutwork_v4 import carve_ornate_filigree_v4
        masks, ornate_chunks = carve_ornate_filigree_v4(masks, colors, img_rgb, ppm, text_boxes=text_boxes, pad_px=pad)

    pen_draw_paths = attach_pen_text_to_host_v6(masks, pad, ppm, text_boxes)
    bondings = select_auto_bondings_v7(masks, ppm)
    depth_r = compute_depth_spearman_r(masks, depth, pad_px=pad)
    n = len(masks)
    pieces = [cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1 for m in masks]
    return {
        "masks": masks, "colors": colors,
        "names": [f"L{i:02d}_{'Back' if i == 0 else 'Sheet'}_{colors[i].lstrip('#')}" for i in range(n)],
        "forced_modes": bondings, "pen_draw_paths": pen_draw_paths,
        "text_boxes": text_boxes, "keyline_colors_absorbed": len(keyline_cols),
        "ornate_chunks_carved": ornate_chunks, "depth_spearman_r": depth_r,
        "ppm": ppm, "pad_px": pad, "is_diecut": is_diecut, "carrier": carrier,
        "quant_mean_dE": round(q_err, 2), "pieces_back_to_front": pieces,
        "w_mm": w_mm + 2 * (0 if is_diecut else pad_mm),
    }
