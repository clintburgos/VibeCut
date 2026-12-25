import os
"""
Stacked-Window Painter v2 (Round 20): the grammar real commercial layered SVGs use.

Rule: depth is assigned per connected REGION (not per color). Each layer is one
cardstock color; sheet_d = carrier seed + every region with depth <= d. A layer
only takes regions that touch what is already in front, so every sheet is one
connected piece by construction. Colors may repeat at several depths (as real
designers do). The back sheet is the full carrier (frame rectangle or die-cut
silhouette), so the outer silhouette is preserved exactly.

Modules (one sentence each):
  flatten_and_quantize - edge-preserving flatten + Lab k-means into K flat colors.
  clean_labels         - reassign sub-kerf specks/slivers to their nearest neighbor color.
  detect_carrier       - framed (full canvas + hidden margin) vs die-cut (white-background silhouette).
  grow_layers          - front->back region growth choosing the nearest/largest reachable color.
  build_sheets         - cumulative sheets, neck repair, monotone containment.
  paint_stack          - end-to-end extractor.
"""

import sys

import cv2
import numpy as np
from scipy import ndimage


from .cardstock_r13_core import rgb_to_true_lab, true_lab_to_rgb_hex  # noqa: E402
from .geom_ops import kmeans_deterministic  # noqa: E402
from .r19_core import repair_interior_necks_v8  # noqa: E402


def _disk(r):
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def flatten_and_quantize(
    img_rgb, ppm, K=None, k_min=6, k_max=14, target_dE=4.6, target_p98_dE=13.5, carrier_mask=None
):
    """Edge-preserving flatten, then chroma-aware Lab k-means so vivid red/warm accents win dedicated centroids."""
    H, W = img_rgb.shape[:2]
    cm = None
    work_rgb = img_rgb
    if carrier_mask is not None:
        cm = (carrier_mask > 0).astype(bool)
        if cm.shape != (H, W):
            cm = cv2.resize(cm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        if cm.any() and not cm.all():
            # Defringe exterior anti-aliasing & tiny MORPH_CLOSE background pockets inside carrier_mask
            # so white background blends never turn into Silver Mist wedges/hooks on gloves, collars, or flames!
            work_rgb = img_rgb.copy()
            bg_rgb = np.median(img_rgb[~cm], axis=0).astype(np.float32)
            r_aa = max(2, int(round(0.65 * ppm)))
            core = cv2.erode(cm.astype(np.uint8), _disk(r_aa)) > 0
            # Exclude tiny enclosed pure-background pockets AND exterior-touching MORPH_CLOSE background
            # bridge wedges (e.g. white canvas trapped between two close disjoint shapes inside cm) from core
            # so they snap cleanly to adjacent foreground colors instead of spawning a spurious grey AA layer!
            dist_bg_all = np.linalg.norm(img_rgb.astype(np.float32) - bg_rgb[None, None, :], axis=2)
            pure_bg_in = cm & (dist_bg_all < 18.0)
            if pure_bg_in.any():
                max_pkt_px = max(24, int(round(25.0 * ppm * ppm)))
                min_ext_wedge_px = max(24, int(round(5.0 * ppm * ppm)))
                max_ext_wedge_px = max(max_pkt_px, int(round(160.0 * ppm * ppm)), int(round(0.04 * float(cm.sum()))))
                ext_cm_ring = cv2.dilate((~cm).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                n_pb, cc_pb, st_pb, _ = cv2.connectedComponentsWithStats(pure_bg_in.astype(np.uint8), connectivity=8)
                small_bg_pkts = np.zeros((H, W), dtype=bool)
                ext_wedge_pkts = np.zeros((H, W), dtype=bool)
                for lbl_p in range(1, n_pb):
                    a_pb = int(st_pb[lbl_p, cv2.CC_STAT_AREA])
                    if a_pb <= max_pkt_px:
                        pk_m = cc_pb == lbl_p
                        small_bg_pkts |= pk_m
                        if a_pb >= min_ext_wedge_px and (pk_m & ext_cm_ring).any():
                            ext_wedge_pkts |= pk_m
                    elif a_pb <= max_ext_wedge_px:
                        pk_m = cc_pb == lbl_p
                        if (pk_m & ext_cm_ring).any():
                            ext_wedge_pkts |= pk_m
                if small_bg_pkts.any() or ext_wedge_pkts.any():
                    excl_bg = small_bg_pkts.copy()
                    if ext_wedge_pkts.any():
                        # Dilate ONLY substantial exterior-touching MORPH_CLOSE bridge wedges (>=5mm^2) by r_aa so
                        # EDT snaps across their blurred INTER_CUBIC AA ring to pure interior foreground colors
                        # without altering tiny natural silhouette concavities (<5mm^2).
                        excl_bg |= (cv2.dilate(ext_wedge_pkts.astype(np.uint8), _disk(r_aa)) > 0)
                    core_clean = core & (~excl_bg)
                    if core_clean.any():
                        core = core_clean
            if core.any():
                _, (iy_c, ix_c) = ndimage.distance_transform_edt(~core, return_indices=True)
                aa_band = cm & (~core)
                if aa_band.any():
                    p_rgb = img_rgb[aa_band].astype(np.float32)
                    q_rgb = img_rgb[iy_c[aa_band], ix_c[aa_band]].astype(np.float32)
                    v = bg_rgb[None, :] - q_rgb
                    v2 = np.sum(v * v, axis=1)
                    t = np.sum((p_rgb - q_rgb) * v, axis=1) / np.maximum(v2, 1.0)
                    proj = q_rgb + np.clip(t, 0.0, 1.0)[:, None] * v
                    res = np.linalg.norm(p_rgb - proj, axis=1)
                    is_aa = ((v2 > 400.0) & (t >= 0.10) & (res <= 30.0)) | (dist_bg_all[aa_band] < 22.0)
                    if is_aa.any():
                        ys_a, xs_a = np.where(aa_band)
                        ys_r, xs_r = ys_a[is_aa], xs_a[is_aa]
                        work_rgb[ys_r, xs_r] = img_rgb[iy_c[ys_r, xs_r], ix_c[ys_r, xs_r]]
            # Extend cleaned foreground colors outward before mean-shift so white background never bleeds into edges
            _, (iy, ix) = ndimage.distance_transform_edt(~cm, return_indices=True)
            work_rgb = work_rgb[iy, ix]
        elif not cm.any():
            cm = None

    flat = cv2.pyrMeanShiftFiltering(work_rgb, sp=max(2, int(round(0.8 * ppm))), sr=16)
    lab = rgb_to_true_lab(flat).reshape(-1, 3).astype(np.float32)
    if cm is not None:
        cm_flat = cm.reshape(-1)
        lab_eval = lab[cm_flat]
    else:
        cm_flat = None
        lab_eval = lab

    # Weight sample draws gently by chroma, rosy-cheek accents, and (on photo k_min>=8) bright-neutral alpine snow
    chroma_eval = np.hypot(lab_eval[:, 1], lab_eval[:, 2]).astype(np.float64)
    rosy_eval = (
        (lab_eval[:, 1] > 16.0)
        & (lab_eval[:, 1] < 36.0)
        & (lab_eval[:, 2] < 30.0)
        & (lab_eval[:, 0] > 68.0)
        & (lab_eval[:, 0] < 84.0)
    )
    rosy_w = 4.5 if cm is not None else 2.0
    w_p = 1.0 + 0.035 * chroma_eval + rosy_w * rosy_eval.astype(np.float64)
    if int(k_min) >= 8:
        bright_neutral_eval = (lab_eval[:, 0] >= 68.0) & (chroma_eval <= 14.0)
        w_p = w_p + 1.5 * bright_neutral_eval.astype(np.float64)
    probs = w_p / w_p.sum()
    rng = np.random.default_rng(7)
    samp = lab_eval[rng.choice(len(lab_eval), size=min(40000, len(lab_eval)), replace=False, p=probs)]
    n_unique = len(np.unique(np.round(samp, 1), axis=0))
    # Never artificially slice a flat solid / near-monochrome image (span_de < 6.0) into 6-8 fake duplicate sheets,
    # EXCEPT when a cohesive high-contrast focal subject (>= 0.15% canvas, >= 64 px, bbox >= 8x8 px, LAB dE >= 12) exists!
    p02_l = np.percentile(samp, 2, axis=0)
    p98_l = np.percentile(samp, 98, axis=0)
    span_de = float(np.linalg.norm(p98_l - p02_l))
    stride_u = max(1, len(lab_eval) // 25000)
    lab_u = lab_eval[::stride_u]
    unweighted_span = float(np.linalg.norm(np.percentile(lab_u, 98, axis=0) - np.percentile(lab_u, 2, axis=0)))
    k_lo_override = None
    if span_de < 6.0 or unweighted_span < 6.0:
        lab_2d = lab.reshape(H, W, 3)
        med_lab = np.median(lab_u, axis=0)
        de_med = np.linalg.norm(lab_2d - med_lab[None, None, :], axis=2)
        focal_cand = (de_med >= 12.0) & cm if cm is not None else (de_med >= 12.0)
        total_eval_px = int(cm.sum()) if cm is not None else int(H * W)
        min_focal_px = max(64, int(round(0.0015 * float(total_eval_px))))
        focal_mask = np.zeros((H, W), dtype=bool)
        if int(focal_cand.sum()) >= min_focal_px:
            n_fc, cc_fc, st_fc, _ = cv2.connectedComponentsWithStats(focal_cand.astype(np.uint8), connectivity=8)
            for lbl_f in range(1, n_fc):
                af = int(st_fc[lbl_f, cv2.CC_STAT_AREA])
                wf = int(st_fc[lbl_f, cv2.CC_STAT_WIDTH])
                hf = int(st_fc[lbl_f, cv2.CC_STAT_HEIGHT])
                if af >= min_focal_px and wf >= 8 and hf >= 8:
                    focal_mask |= (cc_fc == lbl_f)
        if focal_mask.any():
            # Boost focal pixels so 99% uniform background never drowns out a valid small subject in k-means seeding
            focal_eval = focal_mask.reshape(-1)[cm_flat] if cm_flat is not None else focal_mask.reshape(-1)
            f_sum = float(w_p[focal_eval].sum())
            bg_sum = float(w_p[~focal_eval].sum())
            if f_sum > 0.0 and bg_sum > 0.0 and f_sum < 0.35 * (f_sum + bg_sum):
                boost = (0.35 * bg_sum) / (0.65 * f_sum)
                w_p_boost = w_p.copy()
                w_p_boost[focal_eval] *= boost
                probs_b = w_p_boost / w_p_boost.sum()
                samp = lab_eval[
                    np.random.default_rng(7).choice(len(lab_eval), size=min(40000, len(lab_eval)), replace=False, p=probs_b)
                ]
                n_unique = max(2, len(np.unique(np.round(samp, 1), axis=0)))
            # Estimate distinct focal colors so minimalist 2-color scenes don't split white/AA rims into 6-8 bogus sheets
            f_pts = lab_2d[focal_mask]
            f_bins, f_cnts = np.unique(np.round(f_pts / 6.0).astype(np.int32), axis=0, return_counts=True)
            ord_f = np.argsort(-f_cnts)
            f_ctrs = []
            for bi in ord_f:
                cand_c = f_bins[bi].astype(np.float32) * 6.0
                if not any(float(np.linalg.norm(cand_c - fc)) < 14.0 for fc in f_ctrs):
                    f_ctrs.append(cand_c)
                if len(f_ctrs) >= max(2, int(k_min)):
                    break
            k_lo_override = max(2, min(int(k_min), len(f_ctrs) + 1))
        elif span_de < 6.0:
            n_unique = 1
    best = None
    hi_c_mask = chroma_eval > 24.0
    k_lo = max(2, int(k_lo_override if k_lo_override is not None else k_min))
    k_hi = max(k_lo, int(k_max))
    for k in ([K] if K else range(k_lo, k_hi + 1)):
        k_eff = max(1, min(int(k), len(samp), max(1, n_unique)))
        ctr = kmeans_deterministic(samp, k_eff, seed=7, max_iter=40, eps=0.2)
        d = np.linalg.norm(lab[:, None, :] - ctr[None, :, :], axis=2)
        lbl = np.argmin(d, axis=1)
        d_min = d[np.arange(len(lab)), lbl]
        d_eval = d_min[cm_flat] if cm_flat is not None else d_min
        err = float(d_eval.mean())
        p98 = float(np.percentile(d_eval, 98))
        # Guard vivid local character details (rosy cheeks on die-cuts, red lanterns) from early K stop
        hi_c_ok = True
        if int(hi_c_mask.sum()) >= 300:
            hi_c_ok = float(np.percentile(d_eval[hi_c_mask], 95)) <= 11.5
        if cm is not None and hi_c_ok and int(rosy_eval.sum()) >= 150:
            hi_c_ok = float(np.percentile(d_eval[rosy_eval], 90)) <= 9.0
        best = (lbl.reshape(H, W).astype(np.int32), ctr, err)
        if (err <= target_dE and p98 <= target_p98_dE and hi_c_ok) or k_eff < int(k):
            break
    return best


def clean_labels(labels, ppm, min_area_mm2=1.5, min_width_mm=0.80, iters=1, centers=None,
                 stroke_min_len_mm=2.0, stroke_min_dE=18.0):
    """Reassign specks/slivers to neighbors, but THICKEN long high-contrast strokes (whiskers, rims, letters) to cut width."""
    from .cardstock_r13_core import _zhang_suen_thinning as _thin

    def skeletonize(m):
        return _thin(m, max_iters=max(8, int(np.ceil(1.2 * ppm)) + 2))

    lab = labels.copy()
    a_px = min_area_mm2 * ppm * ppm
    r_s = max(1, int(np.ceil(0.5 * min_width_mm * ppm)))
    k_w = _disk(round(0.5 * min_width_mm * ppm))
    strokes = []  # (label, mask)
    H, W = lab.shape
    for it in range(iters):
        unknown = np.zeros(lab.shape, dtype=bool)
        for c in np.unique(lab):
            m = lab == c
            opened = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k_w).astype(bool)
            sliver = m & ~opened
            if it == 0 and centers is not None and sliver.any():
                sk_all = skeletonize(sliver)
                n_s, cc_s, st_s, _ = cv2.connectedComponentsWithStats(sliver.astype(np.uint8), connectivity=8)
                ring_src = cv2.dilate(sliver.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~m
                for i in range(1, n_s):
                    if st_s[i, cv2.CC_STAT_AREA] < 0.6 * ppm:
                        continue
                    x0, y0, w0, h0 = st_s[i, :4]
                    y1, y2 = max(0, y0 - 3), min(H, y0 + h0 + 3)
                    x1, x2 = max(0, x0 - 3), min(W, x0 + w0 + 3)
                    comp_c = cc_s[y1:y2, x1:x2] == i
                    sk_c = sk_all[y1:y2, x1:x2] & comp_c
                    if sk_c.sum() / ppm < stroke_min_len_mm:
                        continue
                    nb = lab[y1:y2, x1:x2][ring_src[y1:y2, x1:x2]]
                    if nb.size == 0:
                        continue
                    nbc = int(np.bincount(nb[nb >= 0]).argmax()) if (nb >= 0).any() else c
                    if np.linalg.norm(centers[c] - centers[nbc]) >= stroke_min_dE:
                        sm_full = np.zeros_like(sliver)
                        sm_full[y1:y2, x1:x2] = cv2.dilate(sk_c.astype(np.uint8), _disk(r_s)).astype(bool)
                        strokes.append((int(c), sm_full))
                        sliver[y1:y2, x1:x2] &= ~comp_c
            unknown |= sliver
            n, cc, st, _ = cv2.connectedComponentsWithStats(opened.astype(np.uint8), connectivity=8)
            small = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < a_px]
            if small:
                unknown |= np.isin(cc, small)
        if unknown.any() and not unknown.all():
            _, (iy, ix) = ndimage.distance_transform_edt(unknown, return_indices=True)
            lab = lab[iy, ix]
        for c, sm in strokes:
            lab[sm] = c
    return lab


def detect_carrier(img_rgb, labels, centers):
    """Die-cut only if exterior white-connected background encloses a single foreground carrier (>=98.5%)."""
    H, W = labels.shape
    b = max(2, int(0.01 * min(H, W)))
    ring = np.zeros((H, W), dtype=bool)
    ring[:b], ring[-b:], ring[:, :b], ring[:, -b:] = True, True, True, True
    vals, cnt = np.unique(labels[ring], return_counts=True)
    top = int(vals[np.argmax(cnt)])
    frac = float(cnt.max()) / float(ring.sum())
    L, a, bb = centers[top]
    is_white = L > 88.0 and np.hypot(a, bb) < 10.0
    if not (frac > 0.85 and is_white):
        return (False, None, None)

    n_bg, cc_bg = cv2.connectedComponents((labels == top).astype(np.uint8), connectivity=4)
    border_ids = set(np.unique(cc_bg[0, :])) | set(np.unique(cc_bg[-1, :])) | set(np.unique(cc_bg[:, 0])) | set(np.unique(cc_bg[:, -1]))
    border_ids.discard(0)
    if not border_ids:
        return (False, None, None)
    ext_bg = np.isin(cc_bg, list(border_ids))
    fg = ~ext_bg
    fg_area = int(fg.sum())
    if fg_area == 0:
        return (False, None, None)
    n_fg, cc_fg, st_fg, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if n_fg <= 1:
        return (False, None, None)
    areas_fg = st_fg[1:, cv2.CC_STAT_AREA]
    max_idx = int(np.argmax(areas_fg)) + 1
    largest_cc_frac = float(areas_fg[max_idx - 1]) / float(fg_area)
    if largest_cc_frac >= 0.985:
        return (True, ext_bg, (cc_fg == max_idx))
    return (False, None, None)


def _regions(labels):
    """Global connected-region map (-1 = air) plus per-region color id."""
    rmap = np.full(labels.shape, -1, dtype=np.int32)
    rcol = []
    nxt = 0
    for c in np.unique(labels):
        if c < 0:
            continue
        n, cc = cv2.connectedComponents((labels == c).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            rmap[cc == i] = nxt
            rcol.append(int(c))
            nxt += 1
    return rmap, np.array(rcol, dtype=np.int32)


def grow_layers(labels, depth, seed, max_layers=16):
    """Front->back: each step adds all reachable regions of the color with best (nearness, area) score."""
    rmap, rcol = _regions(labels)
    R = len(rcol)
    area = np.bincount(rmap[rmap >= 0], minlength=R).astype(np.float64)
    dsum = np.bincount(rmap[rmap >= 0], weights=depth[rmap >= 0], minlength=R)
    rdep = dsum / np.maximum(area, 1)
    assigned = np.full(R, -1, dtype=np.int32)
    union = seed.copy()
    k3 = np.ones((3, 3), np.uint8)
    layers = []  # list of (color, region ids)
    while (assigned < 0).any():
        ring = cv2.dilate(union.astype(np.uint8), k3).astype(bool) & ~union
        touch = np.unique(rmap[ring])
        touch = [int(t) for t in touch if t >= 0 and assigned[t] < 0]
        if not touch:  # disconnected part: seed with prominent foreground region
            seed_scores = np.where(assigned < 0, np.sqrt(area) * (0.35 + rdep), -1.0)
            touch = [int(np.argmax(seed_scores))]
        by_col = {}
        for t in touch:
            by_col.setdefault(int(rcol[t]), []).append(t)
        best = None
        for c, ids in by_col.items():
            a = area[ids].sum()
            near = float((rdep[ids] * area[ids]).sum() / max(a, 1))
            score = np.sqrt(a) * (0.35 + near)
            if best is None or score > best[0]:
                best = (score, c, ids)
        _, c, ids = best
        assigned[ids] = len(layers)
        union |= np.isin(rmap, ids)
        layers.append((c, ids))
    return layers, rmap


def _build_region_graph(rmap, seed, carrier):
    """Build exact 8-neighbor region adjacency graph (isomorphic to pixel 8-connected components inside carrier)."""
    rm_c = np.where(carrier, rmap, -1)
    R = int(rm_c.max()) + 1
    if R <= 0:
        return [], 0, [], np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    seed_c = seed & carrier
    n_seed_cc, cc_seed = cv2.connectedComponents(seed_c.astype(np.uint8), connectivity=8)
    n_seed_nodes = max(0, int(n_seed_cc) - 1)
    total_nodes = R + n_seed_nodes
    adj = [set() for _ in range(total_nodes)]

    # Exact 8-neighbor adjacency via 4 vectorized directional slice pairs in O(H*W)
    pairs_4 = (
        (rm_c[:, :-1], rm_c[:, 1:]),
        (rm_c[:-1, :], rm_c[1:, :]),
        (rm_c[:-1, :-1], rm_c[1:, 1:]),
        (rm_c[:-1, 1:], rm_c[1:, :-1]),
    )
    r64 = np.int64(R)
    for a, b in pairs_4:
        m = (a != b) & (a >= 0) & (b >= 0)
        if m.any():
            codes = np.unique(a[m].astype(np.int64) * r64 + b[m].astype(np.int64))
            us = (codes // r64).tolist()
            vs = (codes % r64).tolist()
            for u, v in zip(us, vs):
                adj[u].add(v)
                adj[v].add(u)

    seed_nodes = list(range(R, R + n_seed_nodes))
    if n_seed_nodes > 0:
        k3 = np.ones((3, 3), np.uint8)
        for sid in range(1, n_seed_nodes + 1):
            s_node = R + (sid - 1)
            dil = cv2.dilate((cc_seed == sid).astype(np.uint8), k3) > 0
            touch = np.unique(rm_c[dil])
            for t in touch:
                ti = int(t)
                if ti >= 0:
                    adj[s_node].add(ti)
                    adj[ti].add(s_node)

    # Precompute per-region pixel area and y-coordinate sum once in O(H*W)
    valid = rm_c >= 0
    rm_v = rm_c[valid]
    reg_area_px = np.bincount(rm_v, minlength=R).astype(np.int64)
    ys_grid = np.broadcast_to(np.arange(rmap.shape[0], dtype=np.float64)[:, None], rmap.shape)
    reg_ysum = np.bincount(rm_v, weights=ys_grid[valid], minlength=R).astype(np.float64)
    return adj, R, seed_nodes, reg_area_px, reg_ysum


def _is_graph_1piece(adj, nodes):
    """Return True iff the induced subgraph on node set `nodes` has <= 1 connected component."""
    n = len(nodes)
    if n <= 1:
        return True
    start = next(iter(nodes))
    visited = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in nodes and v not in visited:
                visited.add(v)
                stack.append(v)
    return len(visited) == n


def merge_thin_layers(layers, rmap, rcol_hex_lab, seed, carrier, ppm, min_visible_mm2=60.0, max_dE=22.0, max_layers=14, hard_max_layers=16, block_sky_fg_merge=False):
    """Fold small (or over-budget) layers into another layer by minimum perceptual cost if every sheet stays one piece."""
    layers = [(c, list(ids)) for c, ids in layers]
    if len(layers) <= 2:
        return layers

    adj, R, seed_nodes, reg_area_px, reg_ysum = _build_region_graph(rmap, seed, carrier)
    if R <= 0:
        return layers

    seed_set = set(seed_nodes)
    H_m = float(max(1, rmap.shape[0]))
    ppm2 = float(ppm * ppm)
    carrier_mm2 = float(carrier.sum()) / max(ppm2, 1e-6)
    warm_timber_min_mm2 = max(120.0, min(200.0, 0.007 * carrier_mm2))

    def _build_layer_sets(cur_layers):
        return [set(r for r in ids if 0 <= r < R) for _, ids in cur_layers]

    def _build_prefixes(lsets):
        prefs = []
        acc = set(seed_set)
        for s in lsets:
            acc = acc | s
            prefs.append(acc)
        return prefs

    def _can_merge_1piece(lsets, prefs, all_ok, d, j):
        """Exact O(affected-range) 1-piece connectivity check on the 8-neighbor region graph."""
        if all_ok:
            if j == d + 1:
                # Removing U_old[d] leaves U_old[0..d-1] and U_old[d+1..n-1] bit-identical -> always 1-piece!
                return True
            rd = lsets[d]
            if not rd:
                return True
            if j < d:
                # U_new[j] = prefs[j] | rd; since prefs[j] is 1-piece and prefs[j] <= prefs[k] for j <= k < d,
                # U_new[j..d-1] are all 1-piece iff every node in rd reaches prefs[j] inside rd.
                pj = prefs[j]
                if not pj:
                    return _is_graph_1piece(adj, rd)
                reached = set()
                stack = []
                for r in rd:
                    if not adj[r].isdisjoint(pj):
                        reached.add(r)
                        stack.append(r)
                if not stack:
                    return False
                while stack:
                    u = stack.pop()
                    for v in adj[u]:
                        if v in rd and v not in reached:
                            reached.add(v)
                            stack.append(v)
                return len(reached) == len(rd)
            # j > d + 1: check intermediate sheets k in d..j-2 where U_new[k] = prefs[k+1] - rd.
            # On pathological micro-fragmented graphs (R > 4000, e.g. 2px checkerboards), skip O(R * gap) BFS
            # so O(1) adjacent folds (j == d + 1) and O(|rd|) forward merges (j < d) complete in milliseconds!
            if R > 4000:
                return False
            for k in range(d, j - 1):
                sub_nodes = prefs[k + 1] - rd
                if not _is_graph_1piece(adj, sub_nodes):
                    return False
            return True

        # Fallback when initial input already had a disconnected prefix: check full tail from min(d, new_j)
        new_j = j if j < d else j - 1
        start_idx = min(d, new_j)
        acc = set(seed_set) if start_idx == 0 else set(prefs[start_idx - 1])
        rd = lsets[d]
        for k in range(start_idx, len(lsets) - 1):
            orig_idx = k if k < d else k + 1
            acc = acc | lsets[orig_idx]
            if k == new_j:
                acc = acc | rd
            if not _is_graph_1piece(adj, acc):
                return False
        return True

    def _layer_stats(cur_layers):
        areas = []
        cys = []
        for _, ids in cur_layers:
            apx = 0
            ys = 0.0
            for r in ids:
                if 0 <= r < R:
                    apx += int(reg_area_px[r])
                    ys += float(reg_ysum[r])
            areas.append(float(apx) / ppm2)
            cys.append((ys / float(apx)) / H_m if apx > 0 else 0.5)
        return areas, cys

    lsets = _build_layer_sets(layers)
    prefs = _build_prefixes(lsets)
    all_ok = all(_is_graph_1piece(adj, p) for p in prefs)

    # Fast O(N) adjacent-fold pre-collapse for pathological ultra-fragmented inputs (R > 2500, e.g. sub-kerf checkerboards)
    # where j = d + 1 is guaranteed 1-piece in O(1) time without running O(R) graph BFS per candidate pair.
    if R > 2500 and len(layers) > 24:
        target_pre = max(24, int(max_layers or 16))
        while len(layers) > target_pre:
            n_l = len(layers)
            area_mm2, _ = _layer_stats(layers)
            best_d = min(
                range(n_l - 1),
                key=lambda d: area_mm2[d] * max(0.5, float(np.linalg.norm(rcol_hex_lab[layers[d][0]] - rcol_hex_lab[layers[d + 1][0]]))),
            )
            c_nxt, ids_nxt = layers[best_d + 1]
            _, ids_d = layers[best_d]
            layers = [x for k, x in enumerate(layers) if k != best_d]
            layers[best_d] = (c_nxt, ids_nxt + ids_d)
        lsets = _build_layer_sets(layers)
        prefs = _build_prefixes(lsets)
        all_ok = all(_is_graph_1piece(adj, p) for p in prefs)

    # Fast O(N log N) pre-absorption of tiny dither micro-fragments ONLY when input is massively fragmented (>55 layers,
    # e.g. Floyd-Steinberg indexed PNG spawning 60-90+ micro-layers) so normal 30-50 layer artwork keeps exact pair ranking!
    if len(layers) > 55:
        while len(layers) > 45:
            n_l = len(layers)
            area_mm2, _ = _layer_stats(layers)
            # Only pre-absorb tiny micro-fragments (< 5.0 mm^2) that are NOT bright white or vivid red/rosy
            micro_d = [
                i for i in range(n_l - 1)
                if area_mm2[i] < 5.0
                and not (float(rcol_hex_lab[layers[i][0]][0]) > 80.0 and float(np.hypot(rcol_hex_lab[layers[i][0]][1], rcol_hex_lab[layers[i][0]][2])) < 24.0)
                and not (float(rcol_hex_lab[layers[i][0]][1]) > 24.0 and float(np.hypot(rcol_hex_lab[layers[i][0]][1], rcol_hex_lab[layers[i][0]][2])) > 34.0)
            ]
            if not micro_d:
                break
            micro_d.sort(key=lambda i: area_mm2[i])
            pre_merged = False
            for d in micro_d:
                cd = rcol_hex_lab[layers[d][0]]
                # Check top-6 Lab-closest targets plus immediate neighbors d-1, d+1
                cand_js = sorted(
                    (j for j in range(n_l) if j != d),
                    key=lambda j: float(np.linalg.norm(rcol_hex_lab[layers[j][0]] - cd)) + 0.15 * abs(j - d),
                )[:6]
                for nb_j in (d - 1, d + 1):
                    if 0 <= nb_j < n_l and nb_j not in cand_js:
                        cand_js.append(nb_j)
                best_j = None
                for j in cand_js:
                    cj = rcol_hex_lab[layers[j][0]]
                    de = float(np.linalg.norm(cj - cd))
                    if de > 22.0:
                        continue
                    if (
                        (cd[1] > 18.0 and cj[1] < -4.0)
                        or (cd[1] < -8.0 and cj[1] > 18.0)
                        or (cd[1] > -3.0 and cj[1] < -8.0)
                    ):
                        continue
                    if _can_merge_1piece(lsets, prefs, all_ok, d, j):
                        best_j = j
                        break
                if best_j is not None:
                    new_j = best_j if best_j < d else best_j - 1
                    c_j, ids_j = layers[best_j]
                    _, ids_d = layers[d]
                    layers = [x for k, x in enumerate(layers) if k != d]
                    layers[new_j] = (c_j, ids_j + ids_d)
                    lsets = _build_layer_sets(layers)
                    prefs = _build_prefixes(lsets)
                    if not all_ok:
                        all_ok = all(_is_graph_1piece(adj, p) for p in prefs)
                    pre_merged = True
                    break
            if not pre_merged:
                break

    while len(layers) > 2:
        n_l = len(layers)
        over = max_layers is not None and n_l > max_layers
        area_mm2, cy_fracs = _layer_stats(layers)
        d_cands = [i for i in range(n_l - 1) if over or area_mm2[i] < min_visible_mm2]
        if not d_cands:
            break
        # Progressive dE relaxation prevents dE_lim=999 from swallowing contrasting features (white cat, roof tile grooves)
        # before same-color fragments (dE <= 9) and close-color layers (dE <= 16..24) have been consolidated!
        if over and n_l > hard_max_layers:
            lim_tiers = (9.0, 16.0, 26.0, 45.0, 999.0)
        elif over:
            lim_tiers = (9.0, 16.0, 24.0)
        else:
            lim_tiers = (max_dE,)

        merged = False
        # Precompute Lab vector array for O(N) distance lookups
        lab_arr = np.array([rcol_hex_lab[c] for c, _ in layers], dtype=np.float32)
        for dE_lim in lim_tiers:
            pairs = []
            # Count how many sheets share each approximate color family (dE <= 9.0) so we prefer
            # folding duplicate layers before erasing the last unique accent/architectural hue!
            for d in d_cands:
                cd = lab_arr[d]
                chroma_d = float(np.hypot(cd[1], cd[2]))
                is_bright_white = (cd[0] > 80.0 and chroma_d < 24.0)
                is_bright_cream = (cd[0] >= 83.0 and chroma_d < 46.0)
                is_vivid_red = (cd[1] > 24.0 and chroma_d > 34.0)
                is_rosy_blush = (cd[1] > 14.0 and cd[0] > 62.0 and 12.0 <= area_mm2[d] < 160.0)
                is_dark_ink = (cd[0] < 34.0)
                is_cool_blue = (cd[2] < -5.0)
                is_green_fol = (cd[1] < -8.0)
                des = np.linalg.norm(lab_arr - cd[None, :], axis=1)
                same_family = sum(
                    1 for k in range(n_l)
                    if k != d
                    and area_mm2[k] >= min(25.0, 0.5 * area_mm2[d])
                    and float(des[k]) <= 10.0
                )
                is_unique_color = (same_family == 0)
                eff_lim = min(dE_lim, 12.0) if (chroma_d > 30.0 and not over) else dE_lim
                if is_rosy_blush and dE_lim < 999.0:
                    eff_lim = min(eff_lim, 10.0)
                chroma_mult = 1.0 + 0.045 * max(0.0, chroma_d - 16.0)
                # When N is very large (>48, e.g. heavy dither), restrict candidate targets per thin layer to top-K Lab-closest + neighbors
                if n_l > 48:
                    order_j = np.argsort(des)
                    j_pool = [int(j) for j in order_j if int(j) != d and float(des[j]) <= eff_lim][:8]
                    for nb_j in (d - 1, d + 1):
                        if 0 <= nb_j < n_l and float(des[nb_j]) <= eff_lim and nb_j not in j_pool:
                            j_pool.append(nb_j)
                else:
                    j_pool = range(n_l)
                for j in j_pool:
                    if j == d:
                        continue
                    de = float(des[j])
                    if de > eff_lim:
                        continue
                    cj = lab_arr[j]
                    # Symmetric semantic hue/lightness barriers: never color-invert white/cream (cat/bowl/steam/snow),
                    # swallow vivid red lanterns or rosy cheeks into pale skin/brown wood OR turn golden-amber wood
                    # garish terracotta-red/yellow, erase dark architectural grooves (L<34), or mix cool blue with warm/green.
                    hue_clash = False
                    cj_chroma = float(np.hypot(cj[1], cj[2]))
                    if is_bright_white and (cj[0] < 72.0 or cj_chroma > 32.0):
                        hue_clash = True
                    elif (cd[2] > 28.0 and chroma_d > 34.0 and cd[0] > 70.0) and (cj_chroma < 24.0 and cj[0] > 80.0) and area_mm2[d] >= 25.0:
                        hue_clash = True
                    elif (cd[0] > 76.0 and cd[2] > 32.0) and cj[0] < 68.0 and area_mm2[d] >= 120.0:
                        hue_clash = True
                    elif is_bright_cream and cj[0] < 79.0 and area_mm2[d] >= 25.0:
                        hue_clash = True
                    elif cd[0] < 72.0 and cj[0] >= 83.0 and area_mm2[d] >= 25.0:
                        hue_clash = True
                    elif is_vivid_red and cj[1] < (cd[1] - 12.0) and area_mm2[d] >= 3.0:
                        hue_clash = True
                    elif (cd[1] > 18.0 and cj[1] < -4.0) or (cd[1] < -8.0 and cj[1] > 18.0):
                        # Hard red-vs-green barrier: vivid red roof end-caps / lanterns NEVER merge into Moss Green!
                        hue_clash = True
                    elif is_rosy_blush and (cj[1] < (cd[1] - 9.0) or cj[1] < 14.0 or cj[0] < 55.0):
                        hue_clash = True
                    elif (cd[2] > 20.0 and cd[1] < 32.0) and cj[1] > 36.0 and area_mm2[d] >= 40.0:
                        hue_clash = True
                    elif (cd[0] < 68.0 and cd[1] > 14.0) and (cj[0] > 72.0 and cj[2] > 40.0) and area_mm2[d] >= 40.0:
                        hue_clash = True
                    elif is_dark_ink and cj[0] > 42.0:
                        hue_clash = True
                    elif (
                        (
                            (24.0 <= cd[0] <= 62.0 and cd[1] >= 3.0 and cd[2] >= 6.0)
                            and ((cj[0] <= 20.0) or (cj[0] <= 26.0 and abs(cj[1]) < 3.5 and cj[2] < 4.5))
                        )
                        or (
                            (24.0 <= cj[0] <= 62.0 and cj[1] >= 3.0 and cj[2] >= 6.0)
                            and ((cd[0] <= 20.0) or (cd[0] <= 26.0 and abs(cd[1]) < 3.5 and cd[2] < 4.5))
                        )
                    ) and area_mm2[d] >= warm_timber_min_mm2:
                        # Protect warm architectural timber/wood (e.g. A-frame cabin, porch, dock, canoe) from collapsing into dark neutral lake/black pines
                        hue_clash = True
                    elif ((cd[0] >= 20.0 and cj[0] <= 15.0) or (cd[0] <= 15.0 and cj[0] >= 20.0)) and area_mm2[d] >= 600.0:
                        hue_clash = True
                    elif ((cd[0] >= 40.0 and cj[0] <= 28.0) or (cd[0] <= 28.0 and cj[0] >= 40.0)) and area_mm2[d] >= 120.0:
                        # Protect mid-lightness architectural roofs (e.g. Slate Pewter L*=45.5) from collapsing into dark night sky (Midnight Navy L*=23.5)
                        hue_clash = True
                    elif is_cool_blue and cj[2] > 2.0:
                        hue_clash = True
                    elif is_green_fol and (cj[2] < -5.0 or cj[1] > 4.0):
                        hue_clash = True
                    elif cd[1] > -3.0 and cj[1] < -8.0:
                        # Symmetric foliage barrier: non-green roof ridges / neutral-warm surfaces NEVER merge into green foliage!
                        hue_clash = True
                    is_red_green_clash = (
                        (cd[1] > 18.0 and cj[1] < -4.0)
                        or (cd[1] < -8.0 and cj[1] > 18.0)
                        or (cd[1] > -3.0 and cj[1] < -8.0)
                    )
                    # Protect bright white foreground hero pockets (e.g. white ramen bowl on wooden counter >= 6 mm^2)
                    # from ever being swallowed by dark/brown/orange wood even when dE_lim reaches 999.0!
                    is_white_hero_clash = is_bright_white and area_mm2[d] >= 6.0 and (cj[0] < 72.0 or cj_chroma > 32.0)
                    if hue_clash and (dE_lim < 999.0 or area_mm2[d] >= 120.0 or is_red_green_clash or is_white_hero_clash):
                        continue
                    # Never fold a distinct rosy/pink/coral cheek region across a multi-layer depth gap (prevents shadow craters!)
                    if is_rosy_blush and abs(j - d) > 2 and dE_lim < 999.0:
                        continue
                    # Never sink a larger/shallower same-color hero layer backward into a smaller rear scrap (e.g. calico cat!)
                    if j > d and de <= 10.0 and area_mm2[d] > area_mm2[j] and (dE_lim < 999.0 or is_bright_white):
                        continue
                    # Never punch a >=3-layer-deep shadow tunnel for a small front feature (<120 mm^2, e.g. cheeks/eyes)
                    if j > d and (j - d) >= 3 and area_mm2[d] < 120.0 and dE_lim < 999.0:
                        continue
                    # On photo landscapes, never merge distant upper-sky clouds (cy < 0.34, rear) across alpine peaks
                    # into lower-half foreground wood/cabin layers (cy > 0.44, front) — prevents inverted 3D cloud shadows!
                    if (
                        block_sky_fg_merge
                        and abs(j - d) >= 2
                        and area_mm2[d] >= 40.0
                        and ((cy_fracs[d] < 0.34 and cy_fracs[j] > 0.44 and d > j)
                             or (cy_fracs[j] < 0.34 and cy_fracs[d] > 0.44 and j > d))
                        and dE_lim < 999.0
                    ):
                        continue
                    uniq_mult = (8.0 if chroma_d > 28.0 else 4.5) if (is_unique_color and de > 9.0) else 1.0
                    clash_mult = (250.0 if area_mm2[d] >= 250.0 else 40.0) if hue_clash else 1.0
                    dup_disc = 0.45 if (not is_unique_color and de <= 10.0) else 1.0
                    # Strongly prefer folding forward/depth-adjacent to avoid punching deep multi-layer shadow tunnels
                    depth_mult = 1.0 + (1.20 * (j - d) if j > d else 0.12 * (d - j))
                    pairs.append((area_mm2[d] * max(de, 0.1) * chroma_mult * uniq_mult * clash_mult * dup_disc * depth_mult, d, j))
            pairs.sort(key=lambda x: x[0])
            for _, d, j in pairs:
                if _can_merge_1piece(lsets, prefs, all_ok, d, j):
                    new_j = j if j < d else j - 1
                    c_j, ids_j = layers[j]
                    c_d, ids_d = layers[d]
                    # When folding a shallower, brighter/more vivid warm layer into a duller/darker sibling
                    # (e.g. golden Amber Ochre wood merging with dark Copper Bronze), keep the brighter vivid color!
                    keep_c = c_j
                    if d < j and area_mm2[d] >= 0.45 * area_mm2[j]:
                        cd_v, cj_v = rcol_hex_lab[c_d], rcol_hex_lab[c_j]
                        if (
                            float(np.linalg.norm(cd_v - cj_v)) <= 24.0
                            and float(cd_v[0]) > float(cj_v[0]) + 8.0
                            and float(np.hypot(cd_v[1], cd_v[2])) > float(np.hypot(cj_v[1], cj_v[2])) + 5.0
                        ):
                            keep_c = c_d
                    trial_l = [x for k, x in enumerate(layers) if k != d]
                    trial_l[new_j] = (keep_c, ids_j + ids_d)
                    layers = trial_l
                    lsets = _build_layer_sets(layers)
                    prefs = _build_prefixes(lsets)
                    if not all_ok:
                        all_ok = all(_is_graph_1piece(adj, p) for p in prefs)
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break
    return layers


def build_sheets(rmap, layers, seed, carrier, ppm, min_strut_mm=1.0):
    """Cumulative sheets front->back, repaired and forced monotone; back sheet = carrier."""
    sheets = []
    union = seed.copy()
    for _, ids in layers:
        union = union | np.isin(rmap, ids)
        sheets.append(union & carrier)
    sheets[-1] = carrier.copy()
    for d in range(len(sheets) - 1):
        sheets[d] = repair_interior_necks_v8(sheets[d], ppm, target_min_mm=min_strut_mm, clip_mask=carrier)
        n_cc, cc_m, st_m, _ = cv2.connectedComponentsWithStats(sheets[d].astype(np.uint8), connectivity=8)
        if n_cc > 2:
            sheets[d] = (cc_m == (1 + int(np.argmax(st_m[1:, cv2.CC_STAT_AREA]))))
        sheets[d + 1] |= sheets[d]
    return sheets


def paint_stack(img_rgb, w_mm, K=None, min_area_mm2=1.5, min_width_mm=0.80, pad_mm=5.0, depth=None, max_layers=14, keep_strokes=True):
    """End-to-end: returns back->front masks/colors/bondings with diagnostics."""
    from .depth_helper import compute_depth_anything_v2

    H, W = img_rgb.shape[:2]
    ppm = W / float(w_mm)
    labels, centers, q_err = flatten_and_quantize(img_rgb, ppm, K=K)
    labels = clean_labels(labels, ppm, min_area_mm2=min_area_mm2, min_width_mm=min_width_mm, centers=centers if keep_strokes else None)
    is_diecut, ext_bg, diecut_carrier = detect_carrier(img_rgb, labels, centers)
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
        seed = lab_p < 0  # hidden frame margin
    layers, rmap = grow_layers(lab_p, dep_p, seed)
    layers = merge_thin_layers(layers, rmap, centers, seed, carrier, ppm, min_visible_mm2=120.0, max_dE=18.0, max_layers=None, hard_max_layers=16)
    layers = merge_thin_layers(layers, rmap, centers, seed, carrier, ppm, min_visible_mm2=45.0, max_dE=22.0, max_layers=max_layers, hard_max_layers=16)
    sheets = build_sheets(rmap, layers, seed, carrier, ppm, min_strut_mm=1.0)
    hexes = [true_lab_to_rgb_hex(centers[c])[1] for c, _ in layers]

    masks = sheets[::-1]
    colors = hexes[::-1]
    n = len(masks)
    pieces = [cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1 for m in masks]
    return {
        "masks": masks, "colors": colors,
        "names": [f"L{i:02d}_{'Back' if i == 0 else 'Sheet'}_{colors[i].lstrip('#')}" for i in range(n)],
        "forced_modes": ["BASE"] + ["FOAM_TAPE"] * (n - 1),
        "ppm": ppm, "pad_px": pad, "is_diecut": is_diecut, "carrier": carrier,
        "quant_mean_dE": round(q_err, 2), "pieces_back_to_front": pieces,
        "w_mm": w_mm + 2 * (0 if is_diecut else pad_mm),
    }


def composite_flat(masks_b2f, colors_b2f, pad_px=0, bg=(255, 255, 255)):
    """Paint sheets back->front on white; crop any hidden frame margin."""
    H, W = masks_b2f[0].shape
    out = np.full((H, W, 3), bg, dtype=np.uint8)
    for m, c in zip(masks_b2f, colors_b2f):
        h = c.lstrip("#")
        out[m] = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return out[pad_px:-pad_px, pad_px:-pad_px] if pad_px else out
