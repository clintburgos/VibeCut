"""Preserve disjoint interior color islands in organic die-cut crafts via occluded hidden-corridor bridges and open air cavities."""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from .cardstock_swatches_v2 import match_real_cardstock_72
from .geom_ops import _keep_largest_cc
from .organic_silhouette_extractor import (
    _SCATTERED_DIECUT_ERR,
    _closest_contour_pair_balanced,
    _compute_component_mst,
    _flood_from_border,
    _select_diecut_foreground_components,
    extract_organic_hero_mask_v2,
)
from .stack_painter_v8 import paint_stack_v8


def _unify_multielement_halo_core(
    hero_fg: np.ndarray,
    ppm: float,
    min_bridge_w_mm: float = 6.0,
) -> np.ndarray:
    """Unify 2..6 grouped foreground shapes into one peel-safe filleted die-cut silhouette for L00/L01 halos."""
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(hero_fg.astype(np.uint8), connectivity=8)
    comps = [
        cc == lbl
        for lbl in range(1, n_cc)
        if int(st[lbl, cv2.CC_STAT_AREA]) >= 16
    ]
    if len(comps) <= 1:
        return _keep_largest_cc(hero_fg)
    if len(comps) > 6:
        raise ValueError(_SCATTERED_DIECUT_ERR)

    ys_all, xs_all = np.where(hero_fg)
    bw_all = int(xs_all.max()) - int(xs_all.min()) + 1
    bh_all = int(ys_all.max()) - int(ys_all.min()) + 1
    bbox_span = float(max(bw_all, bh_all, 1))
    bbox_fill = float(hero_fg.sum()) / float(max(1, bw_all * bh_all))
    mst = _compute_component_mst(comps, tie_tol_px=max(1.0, 0.30 * float(ppm)))
    if not mst or max(e[0] for e in mst) > 0.65 * bbox_span or bbox_fill < 0.08:
        raise ValueError(_SCATTERED_DIECUT_ERR)

    H, W = hero_fg.shape
    comp_dims = []
    for cm in comps:
        cy, cx = np.where(cm)
        comp_dims.append((int(cy.max()) - int(cy.min()) + 1, int(cx.max()) - int(cx.min()) + 1))

    min_bw_px = max(4, int(np.ceil(float(min_bridge_w_mm) * float(ppm))))
    unified = hero_fg.copy()
    for d_gap, u, v, p_u, p_v in mst:
        hu, wu = comp_dims[u]
        hv, wv = comp_dims[v]
        dx_e = abs(p_v[0] - p_u[0])
        dy_e = abs(p_v[1] - p_u[1])
        nat_span = min(hu, hv) if dx_e >= dy_e else min(wu, wv)
        prop_bw_px = int(round(0.35 * nat_span))
        bw_px = max(min_bw_px, min(prop_bw_px, max(min_bw_px, int(round(0.65 * nat_span)))))

        bridge_u8 = np.zeros((H, W), dtype=np.uint8)
        cv2.line(bridge_u8, p_u, p_v, 1, thickness=bw_px)
        pair_m = comps[u] | comps[v] | (bridge_u8 > 0)

        # Smooth rounded circular-arc fillets where the bridge meets each shape contour (zero sharp re-entrant corners)
        ys_p, xs_p = np.where(pair_m)
        y0p, y1p = int(ys_p.min()), int(ys_p.max()) + 1
        x0p, x1p = int(xs_p.min()), int(xs_p.max()) + 1
        r_fil = max(
            int(round(4.0 * float(ppm))),
            min(int(round(0.55 * float(d_gap))), int(round(12.0 * float(ppm)))),
        )
        r_pad = r_fil + 2
        sub = pair_m[y0p:y1p, x0p:x1p]
        sub_pad = np.pad(sub, r_pad, mode="constant", constant_values=False)
        dil_pad = distance_transform_edt(~sub_pad) <= float(r_fil)
        closed_pad = ~(distance_transform_edt(dil_pad) <= float(r_fil))
        closed_sub = closed_pad[r_pad:r_pad + (y1p - y0p), r_pad:r_pad + (x1p - x0p)]
        unified[y0p:y1p, x0p:x1p] |= (closed_sub | sub)

    if cv2.connectedComponents(unified.astype(np.uint8), connectivity=8)[0] != 2:
        raise ValueError(_SCATTERED_DIECUT_ERR)
    if (hero_fg & (~unified)).any():
        raise ValueError(_SCATTERED_DIECUT_ERR)
    return unified


def _smooth_dilate_preserve_cavities(mask_bool, radius_px, min_cavity_px2):
    """Dilate silhouette outward while shrinking only large open air cavities inward (stepped windows)."""
    if radius_px <= 0:
        return mask_bool.copy()
    r = max(1, int(round(radius_px)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dil = cv2.dilate(mask_bool.astype(np.uint8) * 255, k)
    sig = max(1.0, 0.35 * r)
    ks = int(max(3, 2 * int(round(2.0 * sig)) + 1))
    sm = cv2.GaussianBlur(dil.astype(np.float32), (ks, ks), sigmaX=sig) >= 127.5
    filled = binary_fill_holes(sm)
    holes = filled & (~sm)
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    out = filled.copy()
    for lbl in range(1, n_cc):
        if st[lbl, cv2.CC_STAT_AREA] >= min_cavity_px2:
            out[cc == lbl] = False
    return out


def _route_occluded_bridge(gm: np.ndarray, cm: np.ndarray, occ_mask: np.ndarray, bw_px: int):
    """Connect disjoint components gm and cm strictly inside occluded upper-layer pixels (0 exposed bridge px)."""
    H, W = gm.shape
    allowed = gm | cm | occ_mask
    # Fast direct line check (trimmed strictly to allowed = gm | cm | occ_mask so 0 alien px ever poke out!)
    cy, cx = np.where(cm)
    gy, gx = np.where(gm)
    step_c = max(1, len(cy) // 48)
    step_g = max(1, len(gy) // 64)
    pts_c = np.column_stack([cx[::step_c], cy[::step_c]])
    pts_g = np.column_stack([gx[::step_g], gy[::step_g]])

    d2 = ((pts_c[:, None, :] - pts_g[None, :, :]) ** 2).sum(axis=2)
    ic, ig = np.unravel_index(np.argmin(d2), d2.shape)
    p1 = (int(pts_c[ic, 0]), int(pts_c[ic, 1]))
    p2 = (int(pts_g[ig, 0]), int(pts_g[ig, 1]))

    line_m = np.zeros((H, W), dtype=np.uint8)
    cv2.line(line_m, p1, p2, 1, thickness=bw_px)
    line_occ = (line_m > 0) & allowed
    cand = gm | cm | line_occ
    if cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] == 2:
        # Ensure trimmed bridge still has adequate peel-safe thickness along the hidden corridor
        min_neck = max(1, int(round(0.65 * bw_px)))
        k_chk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min_neck | 1, min_neck | 1))
        opened = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, k_chk) > 0
        if (opened & gm).any() and (opened & cm).any():
            n_o, cc_o = cv2.connectedComponents(opened.astype(np.uint8), connectivity=8)
            g_lbls = set(np.unique(cc_o[gm])) - {0}
            c_lbls = set(np.unique(cc_o[cm])) - {0}
            if n_o >= 2 and (g_lbls & c_lbls):
                return _keep_largest_cc(cand)

    # Fallback: check if gm and cm share a connected hidden corridor inside allowed = gm | cm | occ_mask,
    # and if so route along the medial shortest corridor strictly inside occ_mask (zero visible alien leak!).
    n_al, cc_al = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=8)
    g_al = set(np.unique(cc_al[gm])) - {0}
    c_al = set(np.unique(cc_al[cm])) - {0}
    shared = g_al & c_al
    if not shared:
        return None
    corridor = (cc_al == next(iter(shared))) & occ_mask
    if not corridor.any():
        return None
    # Restrict search to the combined bounding box expanded by bw_px for fast exact shortest-path corridor
    r_pad = max(bw_px * 2, 16)
    y_lo = max(0, min(int(cy.min()), int(gy.min())) - r_pad)
    y_hi = min(H, max(int(cy.max()), int(gy.max())) + r_pad + 1)
    x_lo = max(0, min(int(cx.min()), int(gx.min())) - r_pad)
    x_hi = min(W, max(int(cx.max()), int(gx.max())) + r_pad + 1)
    sub_allow = allowed[y_lo:y_hi, x_lo:x_hi]
    sub_g = gm[y_lo:y_hi, x_lo:x_hi]
    sub_c = cm[y_lo:y_hi, x_lo:x_hi]
    # Fast multi-source BFS from sub_g inside sub_allow until reaching sub_c
    sh, sw = sub_allow.shape
    parent = np.full((sh, sw), -1, dtype=np.int32)
    visited = sub_g.copy()
    q_y, q_x = np.where(sub_g)
    # Use boundary of sub_g as BFS frontier
    k3 = np.ones((3, 3), dtype=np.uint8)
    g_front = sub_g & (~(cv2.erode(sub_g.astype(np.uint8), k3) > 0))
    fy, fx = np.where(g_front)
    if len(fy) == 0:
        fy, fx = q_y, q_x
    from collections import deque
    dq = deque()
    for y0, x0 in zip(fy.tolist(), fx.tolist()):
        dq.append((y0, x0))
    hit = None
    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while dq:
        uy, ux = dq.popleft()
        if sub_c[uy, ux]:
            hit = (uy, ux)
            break
        u_idx = uy * sw + ux
        for dy, dx in nbrs:
            vy, vx = uy + dy, ux + dx
            if 0 <= vy < sh and 0 <= vx < sw and not visited[vy, vx] and sub_allow[vy, vx]:
                visited[vy, vx] = True
                parent[vy, vx] = u_idx
                dq.append((vy, vx))
    if hit is None:
        return None
    path_m = np.zeros((sh, sw), dtype=np.uint8)
    cur_y, cur_x = hit
    while True:
        path_m[cur_y, cur_x] = 1
        p_idx = int(parent[cur_y, cur_x])
        if p_idx < 0:
            break
        cur_y, cur_x = divmod(p_idx, sw)
    k_br = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bw_px | 1, bw_px | 1))
    path_thick = (cv2.dilate(path_m, k_br) > 0) & sub_allow
    out_m = (gm | cm).copy()
    out_m[y_lo:y_hi, x_lo:x_hi] |= path_thick
    if cv2.connectedComponents(out_m.astype(np.uint8), connectivity=8)[0] == 2:
        return _keep_largest_cc(out_m)
    return None


def _bridge_or_split_layer(mask_bool, occ_mask, ppm, min_island_mm2=3.5, bridge_w_mm=1.4, max_splits=3):
    """Connect disjoint islands strictly inside occluded upper-layer corridors (0 exposed bridge px) or split into maxP=1 sub-layers."""
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    min_px = min_island_mm2 * (ppm ** 2)
    comps = [
        (cc == lbl, int(st[lbl, cv2.CC_STAT_AREA]))
        for lbl in range(1, n_cc)
        if st[lbl, cv2.CC_STAT_AREA] >= min_px
    ]
    if not comps:
        return [_keep_largest_cc(mask_bool)] if mask_bool.any() else []
    comps.sort(key=lambda x: x[1], reverse=True)
    if len(comps) == 1:
        return [comps[0][0]]

    # Group components that can be connected strictly through occluded corridors (0 exposed bridge pixels!)
    bw_px = max(2, int(round(bridge_w_mm * ppm)))
    groups = [comps[0][0].copy()]
    group_areas = [comps[0][1]]

    for cm, carea in comps[1:]:
        bridged = False
        for g_idx, gm in enumerate(groups):
            merged = _route_occluded_bridge(gm, cm, occ_mask, bw_px)
            if merged is not None:
                groups[g_idx] = merged
                group_areas[g_idx] += carea
                bridged = True
                break

        if not bridged and len(groups) < max_splits:
            groups.append(cm.copy())
            group_areas.append(carea)

    return [_keep_largest_cc(g) for g in groups if g.any()]


def weld_cleft_safe_eyelet(
    masks,
    ppm,
    pen_draw_paths=None,
    allow_expand=True,
    tight_crop_top=True,
    return_shift=False,
):
    """Weld a cleft-safe 8.4mm outer / 3.2mm inner hanging eyelet onto L00 & L01 without floating in top gaps."""
    if not masks:
        empty_pens = [dict(p) for p in (pen_draw_paths or [])]
        return ([], empty_pens, (0.0, 0.0)) if return_shift else ([], empty_pens)
    H0, W0 = masks[0].shape
    hy0, hx0 = np.where(masks[0] > 0)
    if len(hy0) == 0:
        copy_m = [m.copy() for m in masks]
        copy_p = [dict(p) for p in (pen_draw_paths or [])]
        return (copy_m, copy_p, (0.0, 0.0)) if return_shift else (copy_m, copy_p)

    ppm_f = max(float(ppm), 1e-6)
    r_out_px = 4.2 * ppm_f
    r_hole_px = 1.6 * ppm_f
    neck_half_px = 2.8 * ppm_f  # 5.6 mm wide (>= 3.6 mm)
    margin_px = int(np.ceil(4.5 * ppm_f))
    shift_x = 0.0
    shift_y = 0.0

    out = [(m > 0).copy() for m in masks]
    shifted_pens = []
    for p in (pen_draw_paths or []):
        pc = dict(p)
        if "polylines_px" in pc:
            pc["polylines_px"] = [[(float(px), float(py)) for px, py in poly] for poly in pc["polylines_px"]]
        shifted_pens.append(pc)

    if allow_expand:
        top_y0 = int(hy0.min())
        needed_top = int(round(11.5 * ppm_f))
        extra_top = max(0, needed_top - top_y0)
        if extra_top > 0:
            H_pad = H0 + extra_top
            padded = []
            for m in out:
                c = np.zeros((H_pad, W0), dtype=bool)
                c[extra_top:extra_top + H0, :] = m
                padded.append(c)
            out = padded
            shift_y += float(extra_top)
            for pc in shifted_pens:
                if "polylines_px" in pc:
                    pc["polylines_px"] = [
                        [(px, py + extra_top) for px, py in poly] for poly in pc["polylines_px"]
                    ]

    H, W = out[0].shape
    base_mask = out[0]
    has_l1 = len(out) >= 2 and bool(out[1].any())
    support_mask = (base_mask & out[1]) if (has_l1 and bool((base_mask & out[1]).any())) else base_mask

    hy, hx = np.where(base_mask)
    y_min, y_max = int(hy.min()), int(hy.max())
    bbox_h = max(1, y_max - y_min + 1)
    # Match Gate #10's top-zone ornament eyelet rule (<= max(18mm, 35% of height)) so clefts never sink the loop too low
    upper_half_y = y_min + int(round(max(16.0 * ppm_f, 0.32 * bbox_h)))
    com_x = float(hx.mean())
    cx_com = max(0, min(W - 1, int(round(com_x))))
    probe_half = max(1, int(round(neck_half_px)))

    # Prefer horizontal center of mass when it connects directly to L00 & L01 in the upper half
    bx0 = max(0, cx_com - probe_half)
    bx1 = min(W, cx_com + probe_half + 1)
    upper_band = support_mask[:min(H, upper_half_y + 1), bx0:bx1]
    ys_u, xs_u = np.where(upper_band)
    if len(ys_u) > 0:
        if support_mask[:min(H, upper_half_y + 1), cx_com].any():
            cx = cx_com
        else:
            cand_cols = bx0 + xs_u
            cx = int(cand_cols[int(np.argmin(np.abs(cand_cols - com_x)))])
    else:
        # Open top gap (e.g. hollow U-shape or tall twin peaks): snap onto highest solid peak closest to com_x
        sy, sx = np.where(support_mask)
        s_ymin, s_ymax = int(sy.min()), int(sy.max())
        top_band_h = max(1, int(round(0.10 * (s_ymax - s_ymin + 1))))
        top_cap = np.zeros((H, W), dtype=bool)
        top_cap[:min(H, s_ymin + top_band_h + 1), :] = support_mask[:min(H, s_ymin + top_band_h + 1), :]
        n_cc, cc, _, _ = cv2.connectedComponentsWithStats(top_cap.astype(np.uint8), connectivity=8)
        best_key = None
        cx = int(sx[int(np.argmin(np.abs(sx - com_x)))])
        for lbl in range(1, n_cc):
            cy_c, cx_c = np.where(cc == lbl)
            if len(cx_c) == 0:
                continue
            min_dx = float(np.abs(cx_c - com_x).min())
            mean_x = float(cx_c.mean())
            key = (min_dx, int(cy_c.min()), abs(mean_x - com_x), mean_x)
            if best_key is None or key < best_key:
                best_key = key
                cx_mean = max(0, min(W - 1, int(round(mean_x))))
                if top_cap[:, cx_mean].any():
                    cx = cx_mean
                else:
                    cx = int(cx_c[int(np.argmin(np.abs(cx_c - mean_x)))])

    # Ensure outer eyelet boss never clips left/right canvas borders
    extra_left = 0
    extra_right = 0
    if allow_expand:
        extra_left = max(0, margin_px - cx)
        extra_right = max(0, (cx + margin_px) - (W - 1))
        if extra_left > 0 or extra_right > 0:
            W_pad = W + extra_left + extra_right
            padded = []
            for m in out:
                c = np.zeros((H, W_pad), dtype=bool)
                c[:, extra_left:extra_left + W] = m
                padded.append(c)
            out = padded
            shift_x += float(extra_left)
            cx += extra_left
            W = W_pad
            base_mask = out[0]
            support_mask = (base_mask & out[1]) if (has_l1 and bool((base_mask & out[1]).any())) else base_mask
            for pc in shifted_pens:
                if "polylines_px" in pc:
                    pc["polylines_px"] = [
                        [(px + extra_left, py) for px, py in poly] for poly in pc["polylines_px"]
                    ]
    else:
        cx = max(margin_px, min(W - 1 - margin_px, cx))

    ys_l0 = np.where(base_mask[:, cx])[0]
    ys_sup = np.where(support_mask[:, cx])[0]
    y0_col = int(ys_l0.min()) if len(ys_l0) > 0 else y_min
    y1_col = int(ys_sup.min()) if len(ys_sup) > 0 else y0_col

    y_run_end = y1_col
    while y_run_end < H and support_mask[y_run_end, cx]:
        y_run_end += 1
    bar_thick = y_run_end - y1_col
    overlap_px = int(round(3.0 * ppm_f))
    if bar_thick >= int(round(2.0 * ppm_f)):
        overlap_px = min(overlap_px, max(1, bar_thick - 1))
    neck_bottom_y = min(H - 1, max(y0_col, y1_col) + overlap_px)

    # Seat eyelet cleanly above y0_col; nudge upward only if foreground layers (L02+) encroach on the hole
    cy = max(margin_px, y0_col - int(round(2.4 * ppm_f)))
    upper_fg = np.zeros((H, W), dtype=bool)
    for um in out[2:]:
        upper_fg |= um
    if upper_fg.any():
        r_clear_px = 2.0 * ppm_f
        r_clear_i = int(np.ceil(r_clear_px))
        y_clear_floor = max(margin_px, min(y_min, int(np.where(upper_fg)[0].min())) - int(round(2.4 * ppm_f)))
        while cy > y_clear_floor:
            y_lo = max(0, cy - r_clear_i)
            y_hi = min(H, cy + r_clear_i + 1)
            x_lo = max(0, cx - r_clear_i)
            x_hi = min(W, cx + r_clear_i + 1)
            sub = upper_fg[y_lo:y_hi, x_lo:x_hi]
            if not sub.any():
                break
            sy_sub, sx_sub = np.mgrid[y_lo:y_hi, x_lo:x_hi]
            if not (((sx_sub - cx) ** 2 + (sy_sub - cy) ** 2 <= r_clear_px ** 2) & sub).any():
                break
            cy -= 1

    if allow_expand and cy < margin_px:
        add_top = margin_px - cy
        H_pad = H + add_top
        padded = []
        for m in out:
            c = np.zeros((H_pad, W), dtype=bool)
            c[add_top:add_top + H, :] = m
            padded.append(c)
        out = padded
        shift_y += float(add_top)
        cy += add_top
        neck_bottom_y += add_top
        H = H_pad
        for pc in shifted_pens:
            if "polylines_px" in pc:
                pc["polylines_px"] = [
                    [(px, py + add_top) for px, py in poly] for poly in pc["polylines_px"]
                ]

    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.hypot(xx - cx, yy - cy)
    neck = (np.abs(xx - cx) <= neck_half_px) & (yy >= cy) & (yy <= neck_bottom_y)
    eyelet_solid = (dist <= r_out_px) | neck
    eyelet_hole = dist <= r_hole_px

    max_pocket_px = int(round(25.0 * ppm_f * ppm_f))
    for k in range(min(2, len(out))):
        orig_k = out[k]
        merged = orig_k | eyelet_solid
        # Seal any tiny micro-pockets accidentally trapped between neck and steep cleft walls
        orig_holes = binary_fill_holes(orig_k) & (~orig_k)
        new_holes = (binary_fill_holes(merged) & (~merged)) & (~orig_holes)
        if new_holes.any():
            nh, cch, sth, _ = cv2.connectedComponentsWithStats(new_holes.astype(np.uint8), connectivity=8)
            for lbl in range(1, nh):
                if int(sth[lbl, cv2.CC_STAT_AREA]) <= max_pocket_px:
                    pocket = cch == lbl
                    if k > 0:
                        pocket = pocket & out[0]
                    merged = merged | pocket
        out[k] = _keep_largest_cc(merged & (~eyelet_hole))

    if tight_crop_top:
        union_after = np.zeros((H, W), dtype=bool)
        for m in out:
            union_after |= m
        ys_a, xs_a = np.where(union_after)
        if len(ys_a) > 0:
            y_trim = int(ys_a.min())
            x_lo_trim = int(xs_a.min()) if (extra_left > 0 or extra_right > 0) else 0
            x_hi_trim = (int(xs_a.max()) + 1) if (extra_left > 0 or extra_right > 0) else W
            if y_trim > 0 or x_lo_trim > 0 or x_hi_trim < W:
                out = [m[y_trim:, x_lo_trim:x_hi_trim].copy() for m in out]
                shift_x -= float(x_lo_trim)
                shift_y -= float(y_trim)
                for pc in shifted_pens:
                    if "polylines_px" in pc:
                        pc["polylines_px"] = [
                            [(px - x_lo_trim, py - y_trim) for px, py in poly]
                            for poly in pc["polylines_px"]
                        ]

    if return_shift:
        return out, shifted_pens, (float(shift_x), float(shift_y))
    return out, shifted_pens


def _estimate_flat_interior_colors(
    rgb_in: np.ndarray,
    hero_mask: np.ndarray,
    ppm_est: float,
    max_k: int = 9,
) -> tuple[int | None, int]:
    """Detect minimalist flat-color hero graphics (1..4 interior colors) without hallucinating AA transition layers."""
    hero_b = hero_mask > 0
    hero_area = int(hero_b.sum())
    if hero_area < 64:
        return None, int(max_k)
    r_e = max(2, int(round(0.55 * float(ppm_est))))
    k_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_e + 1, 2 * r_e + 1))
    inner = cv2.erode(hero_b.astype(np.uint8), k_e) > 0
    if int(inner.sum()) < max(36, int(0.20 * hero_area)):
        inner = cv2.erode(hero_b.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    if int(inner.sum()) < 36:
        inner = hero_b

    lab_f = cv2.cvtColor(rgb_in.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    k3 = np.ones((3, 3), dtype=np.uint8)
    d_l = cv2.dilate(lab_f[..., 0], k3) - cv2.erode(lab_f[..., 0], k3)
    d_a = cv2.dilate(lab_f[..., 1], k3) - cv2.erode(lab_f[..., 1], k3)
    d_b = cv2.dilate(lab_f[..., 2], k3) - cv2.erode(lab_f[..., 2], k3)
    grad = np.sqrt(d_l * d_l + d_a * d_a + d_b * d_b)
    plateau = inner & (grad <= 10.0)
    plat_px = int(plateau.sum())
    if plat_px < 48 or float(plat_px) / float(max(1, int(inner.sum()))) < 0.60:
        return None, int(max_k)

    pts = lab_f[plateau]
    bins, cnts = np.unique(np.round(pts / 4.0).astype(np.int32), axis=0, return_counts=True)
    order = np.argsort(-cnts)
    clusters_lab: list[np.ndarray] = []
    clusters_cnt: list[int] = []
    for bi in order:
        c_lab = bins[bi].astype(np.float32) * 4.0
        c_n = int(cnts[bi])
        best_j = -1
        best_d = 14.0
        for j, cl in enumerate(clusters_lab):
            dj = float(np.linalg.norm(c_lab - cl))
            if dj < best_d:
                best_d = dj
                best_j = j
        if best_j >= 0:
            tot = clusters_cnt[best_j] + c_n
            clusters_lab[best_j] = (clusters_lab[best_j] * clusters_cnt[best_j] + c_lab * c_n) / float(tot)
            clusters_cnt[best_j] = tot
        else:
            clusters_lab.append(c_lab)
            clusters_cnt.append(c_n)
            if len(clusters_lab) > 12:
                return None, int(max_k)

    min_c_px = max(24, int(round(0.002 * float(plat_px))))
    kept = [cl for cl, cn in zip(clusters_lab, clusters_cnt) if cn >= min_c_px]
    if not (1 <= len(kept) <= 4):
        return None, int(max_k)
    kept_arr = np.stack(kept, axis=0)
    step = max(1, len(pts) // 25000)
    pts_s = pts[::step]
    min_d = np.linalg.norm(pts_s[:, None, :] - kept_arr[None, :, :], axis=2).min(axis=1)
    if float((min_d <= 14.0).mean()) < 0.992:
        return None, int(max_k)
    n_flat = len(kept)
    return n_flat, max(1, min(int(max_k), n_flat))


def build_organic_diecut_craft_v2(img_rgb, target_max_mm=106.7, craft_type="ornament",
                                  n_halos=2, halo_step_mm=2.2,
                                  halo_hexes=("#1B3644", "#FAF7F0"),
                                  max_interior_layers=9,
                                  include_preview=True):
    """Build organic die-cut craft preserving open air pockets and disjoint islands via hidden bridges/sub-layers."""
    img_h, img_w = img_rgb.shape[:2]
    if img_h < 1 or img_w < 1:
        raise ValueError(f"Invalid image dimensions ({img_w}x{img_h} px).")
    img_aspect = float(max(img_w, img_h)) / float(max(1, min(img_w, img_h)))
    if img_aspect > 20.0:
        raise ValueError(
            f"Artwork aspect ratio ({img_w}x{img_h} px, {img_aspect:.1f}:1) is too extreme to cut safely as a die-cut craft "
            "(maximum supported aspect ratio is 20:1)."
        )

    hero_orig, rectangularity, had_frame, n_open_cavities = extract_organic_hero_mask_v2(
        img_rgb, target_max_mm=target_max_mm
    )
    ys0, xs0 = np.where(hero_orig)
    if len(ys0) == 0:
        raise ValueError("No cuttable foreground subject detected for die-cut craft.")
    y1_o, y2_o = int(ys0.min()), int(ys0.max()) + 1
    x1_o, x2_o = int(xs0.min()), int(xs0.max()) + 1
    uh = y2_o - y1_o
    uw = x2_o - x1_o
    hero_aspect = float(max(uw, uh)) / float(max(1, min(uw, uh)))
    target_long = max(320, min(900, int(round(float(target_max_mm) * 5.0))))
    unpadded_sc = target_long / float(max(uw, uh))
    unpadded_nw = float(uw) * unpadded_sc
    unpadded_nh = float(uh) * unpadded_sc
    min_hero_mm = float(min(uw, uh)) * (float(target_max_mm) / float(max(uw, uh)))
    if hero_aspect > 20.0 or min(unpadded_nw, unpadded_nh) < 12.0 or min_hero_mm < 2.4:
        raise ValueError(
            f"Die-cut subject aspect ratio ({uw}x{uh} px, {hero_aspect:.1f}:1) is too thin to cut safely on cardstock "
            "(minimum subject width >= 2.4 mm and aspect ratio <= 20:1)."
        )

    orig_bg_rgb = (
        np.median(img_rgb[~hero_orig], axis=0).astype(np.uint8)
        if (~hero_orig).any()
        else np.array([255, 255, 255], dtype=np.uint8)
    )

    # Add a small clean margin around the hero bbox before resizing so edge pixels never suffer border distortion
    pad_m = 6
    crop_rgb_raw = np.pad(img_rgb[y1_o:y2_o, x1_o:x2_o], ((pad_m, pad_m), (pad_m, pad_m), (0, 0)), mode="constant", constant_values=255)
    crop_hero_orig = np.pad(hero_orig[y1_o:y2_o, x1_o:x2_o], ((pad_m, pad_m), (pad_m, pad_m)), mode="constant", constant_values=False)

    # Preserve genuine enclosed pure-background air pockets inside single-piece die-cut heroes (e.g., white background
    # pocket between a rocket body and astronaut helmet/earpiece) WITHOUT cutting out tinted foreground windows
    # (like cool-grey glass portholes whose RGB differs strongly from orig_bg_rgb)! Keep halo_core filled so L00/L01 stay sturdy.
    crop_hero = crop_hero_orig.copy()
    ch_o, cw_o = crop_hero_orig.shape
    ppm_o = float(max(ch_o, cw_o)) / max(10.0, float(target_max_mm) * 0.86)
    bg_dist_o = np.linalg.norm(
        crop_rgb_raw.astype(np.float32) - orig_bg_rgb.astype(np.float32)[None, None, :],
        axis=2,
    )
    pure_bg_in = crop_hero_orig & (bg_dist_o <= 12.0)
    if pure_bg_in.any():
        r_pk_bg = max(2, int(round(0.55 * ppm_o)))
        k_pk_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pk_bg + 1, 2 * r_pk_bg + 1))
        bg_pockets = cv2.morphologyEx(pure_bg_in.astype(np.uint8), cv2.MORPH_OPEN, k_pk_bg) > 0
        nbp, ccbp, stbp, _ = cv2.connectedComponentsWithStats(bg_pockets.astype(np.uint8), connectivity=8)
        ppm2_o = max(ppm_o * ppm_o, 1e-6)
        for lbp in range(1, nbp):
            abp_mm2 = float(stbp[lbp, cv2.CC_STAT_AREA]) / ppm2_o
            if not (20.0 <= abp_mm2 <= 240.0):
                continue
            pm_bp = ccbp == lbp
            dt_bp = cv2.distanceTransform(pm_bp.astype(np.uint8), cv2.DIST_L2, 5)
            if (2.0 * float(dt_bp.max()) / max(ppm_o, 1e-6)) < 2.2:
                continue
            # Dilate slightly (1px) strictly within pure_bg_in so AA fringes around the background pocket clear cleanly
            pm_bp_c = (cv2.dilate(pm_bp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & pure_bg_in
            cand_ch = crop_hero & (~pm_bp_c)
            if cand_ch.any() and cv2.connectedComponents(cand_ch.astype(np.uint8), connectivity=8)[0] <= 2:
                crop_hero = cand_ch

    # Normalize working resolution to ~5 px/mm (320..900 px long side) so small uploads never collapse halos
    ch, cw = crop_rgb_raw.shape[:2]
    sc_norm = target_long / float(max(ch, cw))
    nw_n = max(1, int(round(cw * sc_norm)))
    nh_n = max(1, int(round(ch * sc_norm)))
    # Voronoi-extend foreground colors into ~crop_hero BEFORE resizing so INTER_LINEAR/INTER_AREA never smears
    # exterior background colors (magenta, white, dark) across hero silhouette boundaries!
    _, (iy_fg, ix_fg) = distance_transform_edt(~crop_hero, return_indices=True)
    crop_rgb_ext = crop_rgb_raw[iy_fg, ix_fg]
    interp_rgb = cv2.INTER_AREA if sc_norm < 1.0 else cv2.INTER_LINEAR
    crop_rgb = cv2.resize(crop_rgb_ext, (nw_n, nh_n), interpolation=interp_rgb)
    crop_hero = cv2.resize(crop_hero.astype(np.uint8), (nw_n, nh_n), interpolation=cv2.INTER_NEAREST) > 0
    crop_halo_orig = cv2.resize(crop_hero_orig.astype(np.uint8), (nw_n, nh_n), interpolation=cv2.INTER_NEAREST) > 0

    n_hcc, cc_h_crop, st_h_crop, _ = cv2.connectedComponentsWithStats(crop_hero.astype(np.uint8), connectivity=8)
    hero_comp_lbls = [
        lbl
        for lbl in range(1, n_hcc)
        if int(st_h_crop[lbl, cv2.CC_STAT_AREA]) >= 25
    ]
    is_multielement = len(hero_comp_lbls) >= 2

    if not is_multielement:
        clean_rgb = np.empty_like(crop_rgb)
        clean_rgb[:, :] = orig_bg_rgb
        clean_rgb[crop_hero] = crop_rgb[crop_hero]

        ppm_est = float(max(crop_rgb.shape[0], crop_rgb.shape[1])) / max(1.0, float(target_max_mm) * 0.86)
        flat_k, eff_k_min = _estimate_flat_interior_colors(crop_rgb, crop_hero, ppm_est=ppm_est, max_k=9)
        w_mm_work = float(crop_rgb.shape[1]) / max(ppm_est, 1e-6)
        res = paint_stack_v8(
            clean_rgb, w_mm=w_mm_work, pad_mm=0.0,
            K=flat_k,
            max_layers=max(10, int(max_interior_layers) + 3), keep_strokes=True, ornate=False,
            carrier_mask=crop_hero, k_min=eff_k_min,
        )
        raw_masks = res["masks"]
        raw_colors = res["colors"]
        ppm_eff = float(res["ppm"])
        H0, W0 = raw_masks[0].shape

        hero_resized = cv2.resize(crop_hero.astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST) > 0
        hero_area = max(1.0, float(hero_resized.sum()))
        # When paint_stack_v8 runs in true die-cut mode (carrier=crop_hero), raw_masks[0] is the backmost
        # FOREGROUND color sheet (NOT a rectangular background) and must never be dropped!
        raw_iter = zip(raw_masks, raw_colors) if res.get("is_diecut") else zip(raw_masks[1:], raw_colors[1:])
        fg_raw = []
        for idx_r, (m, c) in enumerate(raw_iter):
            mc = m & hero_resized
            if mc.sum() <= 25:
                continue
            hx = c.lstrip("#")
            rgb_1 = np.uint8([[[int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]]])
            lab_1 = cv2.cvtColor(rgb_1, cv2.COLOR_RGB2LAB)[0, 0]
            l_star = lab_1[0] * (100.0 / 255.0)
            chroma = float(np.hypot(float(lab_1[1]) - 128.0, float(lab_1[2]) - 128.0))
            # Skip only a pure-white background-colored full carrier when NOT in explicit die-cut mode
            if (not res.get("is_diecut")) and l_star > 93.0 and chroma < 12.0 and (mc.sum() / hero_area) > 0.85:
                continue
            fg_raw.append((mc, c))
        if not fg_raw:
            fg_raw = [(m & hero_resized, c) for m, c in zip(raw_masks, raw_colors) if (m & hero_resized).sum() > 25]
    else:
        # Multi-element grouped die-cut: decompose each significant foreground shape independently at uniform ppm
        # so every shape keeps its own distinct, 1-piece color layers while L00/L01 form one bridged sturdy base.
        H0, W0 = crop_hero.shape
        ppm_eff = float(max(H0, W0)) / max(1.0, float(target_max_mm) * 0.86)
        bg_fill = orig_bg_rgb
        hero_comp_lbls.sort(key=lambda lbl: int(st_h_crop[lbl, cv2.CC_STAT_AREA]), reverse=True)
        comp_max_layers = max(3, int(max_interior_layers) - (len(hero_comp_lbls) - 1) + 2)
        comp_k_min = min(6, max(2, comp_max_layers))
        fg_raw = []
        hero_resized = np.zeros((H0, W0), dtype=bool)
        for lbl_c in hero_comp_lbls:
            comp_m = cc_h_crop == lbl_c
            hero_resized |= comp_m
            cy_c, cx_c = np.where(comp_m)
            y0c, y1c = int(cy_c.min()), int(cy_c.max()) + 1
            x0c, x1c = int(cx_c.min()), int(cx_c.max()) + 1
            ch_c, cw_c = y1c - y0c, x1c - x0c
            pad_c = 4
            sub_rgb = np.empty((ch_c + 2 * pad_c, cw_c + 2 * pad_c, 3), dtype=np.uint8)
            sub_rgb[:, :] = bg_fill
            sub_mask = np.zeros((ch_c + 2 * pad_c, cw_c + 2 * pad_c), dtype=bool)
            sub_comp = comp_m[y0c:y1c, x0c:x1c]
            sub_mask[pad_c:pad_c + ch_c, pad_c:pad_c + cw_c] = sub_comp
            sub_rgb[pad_c:pad_c + ch_c, pad_c:pad_c + cw_c][sub_comp] = crop_rgb[y0c:y1c, x0c:x1c][sub_comp]
            w_mm_c = float(sub_mask.shape[1]) / max(ppm_eff, 1e-6)
            sub_flat_k, sub_k_min = _estimate_flat_interior_colors(
                sub_rgb, sub_mask, ppm_est=ppm_eff, max_k=comp_k_min
            )
            res_c = paint_stack_v8(
                sub_rgb, w_mm=w_mm_c, pad_mm=0.0,
                K=sub_flat_k,
                max_layers=comp_max_layers, keep_strokes=True, ornate=False,
                carrier_mask=sub_mask, k_min=sub_k_min,
            )
            for m_sub, c_sub in zip(res_c["masks"], res_c["colors"]):
                mc_sub = (m_sub[pad_c:pad_c + ch_c, pad_c:pad_c + cw_c] > 0) & sub_comp
                if int(mc_sub.sum()) <= 25:
                    continue
                full_m = np.zeros((H0, W0), dtype=bool)
                full_m[y0c:y1c, x0c:x1c] = mc_sub
                fg_raw.append((full_m, c_sub))
        if not fg_raw:
            raise ValueError(_SCATTERED_DIECUT_ERR)

    extra_top_mm = 11.0 if craft_type == "ornament" else 4.5
    pad_side_px = int(round((n_halos * halo_step_mm + 4.5) * ppm_eff))
    pad_top_px = int(round((n_halos * halo_step_mm + extra_top_mm) * ppm_eff))
    H = H0 + pad_top_px + pad_side_px
    W = W0 + 2 * pad_side_px

    def _place(m_sub):
        out = np.zeros((H, W), dtype=bool)
        out[pad_top_px:pad_top_px + H0, pad_side_px:pad_side_px + W0] = m_sub
        return out

    if is_multielement:
        hero_p = _place(hero_resized)
        ppm_bridge = max(
            ppm_eff,
            float(max(W0, H0)) / max(10.0, float(target_max_mm) - 2.0 * float(n_halos) * float(halo_step_mm)),
        )
        halo_core_p = _unify_multielement_halo_core(hero_p, ppm_bridge, min_bridge_w_mm=6.0)
    else:
        hero_p = _keep_largest_cc(_place(hero_resized))
        halo_orig_res = cv2.resize(crop_halo_orig.astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST) > 0
        halo_core_p = _keep_largest_cc(_place(halo_orig_res))
    fg_placed = [(_place(m), c) for m, c in fg_raw]

    # Hidden-corridor MST bridging or same-color sub-layer split (prune 100%-occluded redundant sub-layers!)
    preserved_masks = []
    preserved_cols = []
    min_vis_sub_px = max(16.0, 14.0 * (ppm_eff ** 2))
    for k, (mk, ck) in enumerate(fg_placed):
        occ_k = np.zeros((H, W), dtype=bool)
        for mj, _ in fg_placed[k + 1:]:
            occ_k |= mj
        sub_list = _bridge_or_split_layer(mk, occ_k, ppm_eff, min_island_mm2=3.5, bridge_w_mm=1.4, max_splits=2)
        kept_subs = [sm for sm in sub_list if float((sm & (~occ_k)).sum()) >= min_vis_sub_px]
        if not kept_subs and sub_list:
            kept_subs = [sub_list[0]]
        for sm in kept_subs:
            preserved_masks.append(sm)
            preserved_cols.append(ck)

    # Place resized source RGB in canvas coordinates for principled LAB tunnel/seam/facial-feature healing
    src_rs = cv2.resize(crop_rgb, (W0, H0), interpolation=cv2.INTER_AREA)
    src_placed = np.full((H, W, 3), 255, dtype=np.uint8)
    src_placed[pad_top_px:pad_top_px + H0, pad_side_px:pad_side_px + W0] = src_rs
    src_lab = cv2.cvtColor(src_placed, cv2.COLOR_RGB2LAB).astype(np.float32)
    src_lab[..., 0] *= 100.0 / 255.0

    def _hex_lab(hx_str):
        hh = hx_str.lstrip("#")
        arr = np.uint8([[[int(hh[0:2], 16), int(hh[2:4], 16), int(hh[4:6], 16)]]])
        lv = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
        lv[0] *= 100.0 / 255.0
        return lv

    # Sub-layer seam seal: tuck occluded sub-layer seams under upper layers AND close narrow non-dark seam slits
    if len(preserved_masks) >= 2:
        r_seal = max(1, int(round(1.45 * ppm_eff)))
        k_seal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_seal + 1, 2 * r_seal + 1))
        for k in range(len(preserved_masks) - 1):
            above = np.zeros((H, W), dtype=bool)
            for j in range(k + 1, len(preserved_masks)):
                above |= preserved_masks[j]
            dil = cv2.dilate(preserved_masks[k].astype(np.uint8), k_seal) > 0
            # Tuck pixels strictly covered by upper layers and inside hero_p (exact outer silhouette preserved!)
            tuck = dil & above & hero_p
            if tuck.any():
                preserved_masks[k] = _keep_largest_cc(preserved_masks[k] | tuck)
            # Fill tiny narrow interior seam slits (<= 16 mm^2, width <= 2.4 mm) that are NOT dark contrast features
            mk = preserved_masks[k]
            h_in = (binary_fill_holes(mk) & (~mk)) & hero_p
            if h_in.any():
                nh, cch, sth, _ = cv2.connectedComponentsWithStats(h_in.astype(np.uint8), connectivity=8)
                slit_fill = np.zeros((H, W), dtype=bool)
                for lbl in range(1, nh):
                    area_mm2 = float(sth[lbl, cv2.CC_STAT_AREA]) / max(ppm_eff * ppm_eff, 1e-6)
                    if area_mm2 > 16.0:
                        continue
                    hm = cch == lbl
                    med_l = float(np.median(src_lab[hm, 0]))
                    # Keep intentional dark facial cutouts (eyes/smile: L* < 44) open; close accidental light/mid seam slits!
                    if med_l < 44.0:
                        continue
                    x0h, y0h, w0h, h0h = sth[lbl, :4]
                    sub = np.pad(hm[y0h:y0h + h0h, x0h:x0h + w0h], 1, constant_values=False)
                    max_w_mm = 2.0 * float(cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(ppm_eff, 1e-6)
                    if max_w_mm <= 2.4:
                        slit_fill |= hm
                if slit_fill.any():
                    preserved_masks[k] = _keep_largest_cc(mk | slit_fill)

    # Anti-aliasing seam-sliver layer absorption: absorb tiny narrow (<12 mm^2, <=2.2 mm wide, non-dark) AA rim layers
    # into their best LAB-matching visibly-touching neighbor BEFORE downstream tiny-scrap pruning can pop them and
    # expose an unrelated cumulative base color (e.g. alien Sky Blue sliver along a Terracotta-to-Silver fuselage seam)!
    if len(preserved_masks) > 2:
        k3_aa = np.ones((3, 3), dtype=np.uint8)
        p_labs_aa = [_hex_lab(c) for c in preserved_cols]
        aa_dead = set()
        for k in range(len(preserved_masks)):
            if len(preserved_masks) - len(aa_dead) <= 2:
                break
            occ_above = np.zeros((H, W), dtype=bool)
            for j in range(k + 1, len(preserved_masks)):
                if j not in aa_dead:
                    occ_above |= preserved_masks[j]
            vis_k = preserved_masks[k] & (~occ_above)
            vis_px = int(vis_k.sum())
            if vis_px == 0:
                aa_dead.add(k)
                continue
            vis_mm2 = float(vis_px) / max(ppm_eff * ppm_eff, 1e-6)
            if vis_mm2 >= 12.0:
                continue
            med_l_k = float(np.median(src_lab[vis_k, 0]))
            if med_l_k < 42.0:
                continue
            dt_k = cv2.distanceTransform(vis_k.astype(np.uint8), cv2.DIST_L2, 5)
            max_w_k_mm = 2.0 * float(dt_k.max()) / max(ppm_eff, 1e-6)
            if max_w_k_mm > 2.2:
                continue
            # Compute current visible maps for all surviving layers so we only pick true visibly-touching neighbors
            occ_cur = np.zeros((H, W), dtype=bool)
            vis_all = [None] * len(preserved_masks)
            for j in range(len(preserved_masks) - 1, -1, -1):
                if j in aa_dead:
                    continue
                vis_all[j] = preserved_masks[j] & (~occ_cur)
                occ_cur |= preserved_masks[j]
            n_vc, cc_v, st_v, _ = cv2.connectedComponentsWithStats(vis_k.astype(np.uint8), connectivity=8)
            all_absorbed = True
            for lbl_v in range(1, n_vc):
                cm_v = cc_v == lbl_v
                ring_v = (cv2.dilate(cm_v.astype(np.uint8), k3_aa) > 0) & (~cm_v)
                med_lab_v = np.median(src_lab[cm_v], axis=0)
                cands = []
                for j in range(len(preserved_masks)):
                    if j == k or j in aa_dead or vis_all[j] is None:
                        continue
                    touch_n = int((ring_v & vis_all[j]).sum())
                    if touch_n > 0:
                        de_j = float(np.linalg.norm(p_labs_aa[j] - med_lab_v))
                        cands.append((de_j, -touch_n, j))
                if not cands:
                    all_absorbed = False
                    continue
                cands.sort()
                absorbed_c = False
                for _, _, dst_j in cands:
                    if dst_j > k:
                        cand_dst = preserved_masks[dst_j] | cm_v
                        if cv2.connectedComponents(cand_dst.astype(np.uint8), connectivity=8)[0] <= 2:
                            preserved_masks[dst_j] = cand_dst
                            absorbed_c = True
                            break
                    else:
                        # Expose lower touching layer dst_j cleanly by carving cm_v from intermediate non-touching layers
                        carve_idxs = [m_i for m_i in range(dst_j + 1, k + 1) if m_i not in aa_dead]
                        if all(
                            cv2.connectedComponents((preserved_masks[m_i] & (~cm_v)).astype(np.uint8), connectivity=8)[0] <= 2
                            for m_i in carve_idxs
                        ):
                            for m_i in carve_idxs:
                                preserved_masks[m_i] = preserved_masks[m_i] & (~cm_v)
                            absorbed_c = True
                            break
                if not absorbed_c:
                    all_absorbed = False
            if all_absorbed:
                aa_dead.add(k)
        if aa_dead:
            preserved_masks = [m for i, m in enumerate(preserved_masks) if i not in aa_dead]
            preserved_cols = [c for i, c in enumerate(preserved_cols) if i not in aa_dead]

    min_cav_px2 = 35.0 * (ppm_eff ** 2)
    halo_masks = []
    halo_cols = []
    for k in range(n_halos, 0, -1):
        hm = _smooth_dilate_preserve_cavities(halo_core_p, k * halo_step_mm * ppm_eff, min_cav_px2)
        hm = _keep_largest_cc(hm)
        if halo_masks:
            # Seal narrow open V-cleft notches where outer halo L00 bridged across closely adjacent elements
            # while keeping a clean >=1.8mm inset from L00's perimeter so the dark outer halo rim stays crisp & even!
            r_cl_px = max(2, int(round(2.7 * ppm_eff)))
            k_cl_cleft = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl_px + 1, 2 * r_cl_px + 1))
            inset_mm = max(1.8, float(n_halos - k) * float(halo_step_mm) - 0.30)
            r_in_px = max(2, int(round(inset_mm * ppm_eff)))
            k_in_l0 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in_px + 1, 2 * r_in_px + 1))
            l0_safe_inner = cv2.erode(
                halo_masks[0].astype(np.uint8), k_in_l0,
                borderType=cv2.BORDER_CONSTANT, borderValue=0,
            ) > 0
            hm_closed = cv2.morphologyEx(
                hm.astype(np.uint8), cv2.MORPH_CLOSE, k_cl_cleft,
                borderType=cv2.BORDER_CONSTANT, borderValue=0,
            ) > 0
            hm = hm | (hm_closed & l0_safe_inner)
            # Close any inner-halo cavity where the outermost base halo L00 is solid (prevents trapped dark backing puddles!)
            outer_open = ~halo_masks[0]
            hm_holes = binary_fill_holes(hm) & (~hm)
            if hm_holes.any():
                nh_c, cch_c, _, _ = cv2.connectedComponentsWithStats(hm_holes.astype(np.uint8), connectivity=8)
                for lbl_c in range(1, nh_c):
                    cm_c = cch_c == lbl_c
                    if not (cm_c & outer_open).any():
                        hm[cm_c] = True
            hm = _keep_largest_cc(hm)
        halo_masks.append(hm)
        halo_cols.append(halo_hexes[min(n_halos - k, len(halo_hexes) - 1)])

    # Unbacked interior tunnel healer: fix dropped background-color islands (e.g. porthole glass) & punch dark eyes through light halos
    if preserved_masks:
        union_pres = np.zeros((H, W), dtype=bool)
        for pm in preserved_masks:
            union_pres |= pm
        unbacked = hero_p & (~union_pres)
        if unbacked.any():
            nu, ccu, stu, _ = cv2.connectedComponentsWithStats(unbacked.astype(np.uint8), connectivity=8)
            k_touch = np.ones((5, 5), np.uint8)
            p_labs = [_hex_lab(c) for c in preserved_cols]
            for lbl in range(1, nu):
                if int(stu[lbl, cv2.CC_STAT_AREA]) < 8:
                    continue
                hm = ccu == lbl
                area_mm2 = float(stu[lbl, cv2.CC_STAT_AREA]) / max(ppm_eff * ppm_eff, 1e-6)
                med_lab = np.median(src_lab[hm], axis=0)
                med_l = float(med_lab[0])
                if med_l < 45.0 and area_mm2 <= 35.0:
                    # Intentional dark facial feature (eyes/smile): punch through intermediate bright halo so dark base L00 shows!
                    for hi in range(1, len(halo_masks)):
                        halo_masks[hi] = _keep_largest_cc(halo_masks[hi] & (~hm))
                elif med_l >= 80.0 and area_mm2 >= 18.0 and area_mm2 <= 320.0:
                    # Bright white/glass enclosed window (e.g. white rocket porthole center inside Sky Blue ring):
                    # seat cleanly onto the frontmost bright/white layer touching or occluded-bridgeable to avoid a deep 6-layer crater!
                    h_ring = (cv2.dilate(hm.astype(np.uint8), k_touch) > 0) & (~hm)
                    seated = False
                    for j in range(len(preserved_masks) - 1, -1, -1):
                        jl = p_labs[j]
                        j_ch = float(np.hypot(jl[1] - 128.0, jl[2] - 128.0))
                        if jl[0] < 76.0 or j_ch > 24.0:
                            continue
                        if (preserved_masks[j] & h_ring).any():
                            preserved_masks[j] = _keep_largest_cc(preserved_masks[j] | hm)
                            seated = True
                            break
                        # Try hidden bridge through layers sitting above j
                        occ_j = np.zeros((H, W), dtype=bool)
                        for u in range(j + 1, len(preserved_masks)):
                            occ_j |= preserved_masks[u]
                        merged_subs = _bridge_or_split_layer(
                            preserved_masks[j] | hm, occ_j, ppm_eff,
                            min_island_mm2=3.0, bridge_w_mm=1.5, max_splits=1,
                        )
                        if len(merged_subs) == 1 and (merged_subs[0] & hm).any():
                            preserved_masks[j] = merged_subs[0]
                            seated = True
                            break
                    if not seated:
                        # Fallback: seat 1 step down into the frontmost touching layer with highest lightness (L*>=64)
                        occ_ring = np.zeros((H, W), dtype=bool)
                        for j in range(len(preserved_masks) - 1, -1, -1):
                            vis_r = preserved_masks[j] & h_ring & (~occ_ring)
                            occ_ring |= preserved_masks[j]
                            if int(vis_r.sum()) >= 8 and p_labs[j][0] >= 64.0:
                                preserved_masks[j] = _keep_largest_cc(preserved_masks[j] | hm)
                                break
                elif med_l >= 45.0 and area_mm2 <= 280.0:
                    # Mid-tone unbacked seam gap: fill into the frontmost VISIBLY touching layer
                    h_ring = (cv2.dilate(hm.astype(np.uint8), k_touch) > 0) & (~hm)
                    occ_ring = np.zeros((H, W), dtype=bool)
                    vis_touching = []
                    for j in range(len(preserved_masks) - 1, -1, -1):
                        vis_r = preserved_masks[j] & h_ring & (~occ_ring)
                        occ_ring |= preserved_masks[j]
                        if int(vis_r.sum()) >= 8:
                            vis_touching.append((j, int(vis_r.sum()), float(np.linalg.norm(p_labs[j] - med_lab))))
                    if vis_touching:
                        vis_touching.sort(key=lambda x: (-x[1], x[2]))
                        best_j = vis_touching[0][0]
                        preserved_masks[best_j] = _keep_largest_cc(preserved_masks[best_j] | hm)

    # Recess chromatic lower-layer concealed backing 0.95mm strictly INSIDE overlying silhouettes wherever source RGB
    # does not match that lower layer's chromatic color (eliminates stray coral/color edge bleed along silver silhouettes!).
    if len(preserved_masks) >= 2:
        p_labs_b = [_hex_lab(c) for c in preserved_cols]
        r_rec = max(3, int(round(0.95 * ppm_eff)))
        k_rec = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rec + 1, 2 * r_rec + 1))
        for k_b in range(len(preserved_masks) - 1):
            lb_k = p_labs_b[k_b]
            ch_k = float(np.hypot(float(lb_k[1]) - 128.0, float(lb_k[2]) - 128.0))
            if ch_k < 20.0:
                continue
            above_b = np.zeros((H, W), dtype=bool)
            for j_b in range(k_b + 1, len(preserved_masks)):
                above_b |= preserved_masks[j_b]
            if not above_b.any():
                continue
            above_er = cv2.erode(above_b.astype(np.uint8), k_rec) > 0
            # Edge band along outer boundary of above_b (both just inside 0.80mm and peeking <= 0.80mm outside)
            above_rim = (cv2.dilate(above_b.astype(np.uint8), k_rec) > 0) & (~above_er)
            de_src_k = np.linalg.norm(src_lab - lb_k[None, None, :], axis=2)
            # Only recess pixels where source color clearly disagrees with layer k_b (dE > 26) so genuine nose/fins stay 100% crisp!
            bleed_k = preserved_masks[k_b] & above_rim & (de_src_k > 26.0)
            if bleed_k.any():
                cand_bk = preserved_masks[k_b] & (~bleed_k)
                if cand_bk.any() and cv2.connectedComponents(cand_bk.astype(np.uint8), connectivity=8)[0] <= 2:
                    preserved_masks[k_b] = cand_bk

    ppm_final = max(W, H) / float(target_max_mm)
    if craft_type == "ornament":
        welded_all, _ = weld_cleft_safe_eyelet(
            halo_masks + preserved_masks, ppm_final, allow_expand=False, tight_crop_top=False
        )
        halo_masks = welded_all[:len(halo_masks)]

    all_masks = halo_masks + preserved_masks
    all_cols = halo_cols + preserved_cols

    outer_w_mm = W / ppm_final
    outer_h_mm = H / ppm_final

    swatches = match_real_cardstock_72(all_cols)
    colors_72 = [s["swatch_hex"] for s in swatches]
    bondings = ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(all_masks) - 1)
    max_pcs = max(int(cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)[0] - 1) for m in all_masks)

    if not include_preview:
        return {
            "masks": all_masks,
            "colors": colors_72,
            "swatches": swatches,
            "bondings": bondings,
            "pen_draw_paths": [],
            "ppm": ppm_final,
            "target_w_mm": round(outer_w_mm, 2),
            "target_h_mm": round(outer_h_mm, 2),
            "craft_type": craft_type,
            "rectangularity": rectangularity,
            "n_open_cavities": n_open_cavities,
            "max_piece_count": max_pcs,
        }

    from .assembly_guide_v2 import compute_human_foam_placements
    from .r19_certifier_v8 import render_25d_cardstock_v8
    from .registration_and_export import format_cricut_layer_names
    from .stack_painter_v5 import composite_flat_v5

    placements, eff_bondings = compute_human_foam_placements(all_masks, bondings, ppm_final, max_dots=20)
    layer_names = format_cricut_layer_names(swatches, eff_bondings)

    r25_img = render_25d_cardstock_v8(all_masks, colors_72, eff_bondings, ppm_final)
    flat_img = composite_flat_v5(all_masks, colors_72, pad_px=0)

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
        "n_open_cavities": n_open_cavities,
        "max_piece_count": max_pcs,
        "r25_img": r25_img,
        "flat_img": flat_img,
    }
