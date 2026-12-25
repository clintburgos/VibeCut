"""Compile monochrome LED lightboxes with strictly distinct luminance strata and volumetric 3D depth."""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from .exact_frame_fit import fit_image_to_interior


def _keep_rim_connected(mask: np.ndarray) -> np.ndarray:
    """Keep only 4-connected components anchored to the outer border rim (no zero-width diagonal pixel kisses)."""
    n_cc, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    if n_cc <= 2:
        return mask
    rim_lbl = int(labels[0, 0])
    if rim_lbl > 0:
        return labels == rim_lbl
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == int(np.argmax(counts))


def _heal_ring_pinches(mask: np.ndarray, prev_m: np.ndarray, ppm: float) -> np.ndarray:
    """Thicken or cleanly open sub-1.44mm paper webs separating >=1.0mm^2 voids so ring-pinch peel audits pass."""
    cur = mask.astype(bool).copy()
    H, W = cur.shape
    ppm_f = max(float(ppm), 1e-6)
    min_void_px = max(4, int(round(1.0 * ppm_f * ppm_f)))
    r_th = max(2, int(round(0.95 * ppm_f)))
    k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_th + 1, 2 * r_th + 1))
    k3 = np.ones((3, 3), dtype=np.uint8)
    pad = 2
    for _ in range(3):
        pad_b = np.pad(cur.astype(np.uint8), pad, mode="constant", constant_values=0)
        n_vb, cc_b, st_b, _ = cv2.connectedComponentsWithStats((pad_b == 0).astype(np.uint8), connectivity=4)
        ext_lbl = int(cc_b[0, 0])
        sig_b = [ext_lbl] + [
            lb for lb in range(1, n_vb)
            if lb != ext_lbl and int(st_b[lb, cv2.CC_STAT_AREA]) >= min_void_px
        ]
        if len(sig_b) <= 1:
            break
        edt_mm = distance_transform_edt(np.pad(cur, 1, constant_values=False))[1:-1, 1:-1] / ppm_f
        core = (edt_mm >= 0.78).astype(np.uint8)
        pad_a = np.pad(core, pad, mode="constant", constant_values=0)
        _, cc_a = cv2.connectedComponents((pad_a == 0).astype(np.uint8), connectivity=4)
        b_to_a = np.zeros(n_vb, dtype=np.int32)
        b_to_a[cc_b.ravel()] = cc_a.ravel()
        groups: dict[int, list[int]] = {}
        for lb in sig_b:
            groups.setdefault(int(b_to_a[lb]), []).append(lb)
        merges = [lbs for lbs in groups.values() if len(lbs) >= 2]
        if not merges:
            break
        changed = False
        cc_b_crop = cc_b[pad:-pad, pad:-pad]
        for lbs in merges:
            lbs_sorted = sorted(lbs, key=lambda l: (1 if l == ext_lbl else 0, int(st_b[l, cv2.CC_STAT_AREA])))
            for lb_s in lbs_sorted[:-1]:
                if lb_s == ext_lbl:
                    continue
                x0 = max(0, int(st_b[lb_s, cv2.CC_STAT_LEFT]) - pad)
                y0 = max(0, int(st_b[lb_s, cv2.CC_STAT_TOP]) - pad)
                x1 = min(W, x0 + int(st_b[lb_s, cv2.CC_STAT_WIDTH]))
                y1 = min(H, y0 + int(st_b[lb_s, cv2.CC_STAT_HEIGHT]))
                margin = max(10, int(round(3.0 * ppm_f)))
                bx0, by0 = max(0, x0 - margin), max(0, y0 - margin)
                bx1, by1 = min(W, x1 + margin), min(H, y1 + margin)
                cur_s = cur[by0:by1, bx0:bx1]
                prev_s = prev_m[by0:by1, bx0:bx1]
                ccb_s = cc_b_crop[by0:by1, bx0:bx1]
                vs = ccb_s == lb_s
                if not vs.any():
                    continue
                vo = (ccb_s > 0) & (~vs)
                if not vo.any():
                    continue
                ds = distance_transform_edt(~vs)
                do = distance_transform_edt(~vo)
                web = cur_s & (ds <= 1.65 * ppm_f) & (do <= 1.65 * ppm_f) & ((ds + do) <= 1.90 * ppm_f)
                if not web.any():
                    continue
                dil_w = (cv2.dilate(web.astype(np.uint8), k_th) > 0) & prev_s
                cand_s = cur_s | dil_w
                edt_c = distance_transform_edt(np.pad(cand_s, 1, constant_values=True))[1:-1, 1:-1] / ppm_f
                core_c = edt_c >= 0.78
                vs_open = vs & (~cand_s)
                vo_open = vo & (~cand_s)
                healed_ok = False
                if not vs_open.any():
                    healed_ok = True
                elif vo_open.any():
                    _, cc_chk = cv2.connectedComponents((~core_c).astype(np.uint8), connectivity=4)
                    s_lbls = set(np.unique(cc_chk[vs_open])) - {0}
                    o_lbls = set(np.unique(cc_chk[vo_open])) - {0}
                    healed_ok = len(s_lbls & o_lbls) == 0
                if healed_ok:
                    cur[by0:by1, bx0:bx1] = cand_s
                    changed = True
                else:
                    a_mm2 = float(vs.sum()) / (ppm_f * ppm_f)
                    if a_mm2 <= 8.0 and int((vs & (~prev_s)).sum()) == 0:
                        cur[by0:by1, bx0:bx1] = cur_s | vs
                        changed = True
                    else:
                        snip = cv2.dilate(web.astype(np.uint8), k3) > 0
                        test_cur = cur.copy()
                        test_cur[by0:by1, bx0:bx1] = cur_s & (~snip)
                        test_conn = _keep_rim_connected(test_cur)
                        lost_px = int((cur & (~test_conn)).sum())
                        if lost_px <= max(int(0.02 * int(cur.sum())), int(25.0 * ppm_f * ppm_f)):
                            cur = test_conn
                            changed = True
                        else:
                            cur[by0:by1, bx0:bx1] = cand_s
                            changed = True
        if not changed:
            break
        cur = _keep_rim_connected(cur & prev_m)
    return cur


def _heal_pinched_tips(mask: np.ndarray, prev_m: np.ndarray, ppm: float) -> np.ndarray:
    """Fillet or gently reinforce pinched branch/kelp waists (<1.44mm) without welding fronds or blunting tapered tips."""
    cur = mask.astype(bool)
    ppm_f = max(float(ppm), 1e-6)
    r_zone = max(2, int(round(0.95 * ppm_f)))
    k_zone = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_zone + 1, 2 * r_zone + 1))
    r_close = max(2, int(round(0.58 * ppm_f)))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_close + 1, 2 * r_close + 1))
    r_dil = max(1, int(round(0.42 * ppm_f)))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
    # Pass 0 heals pinched tips; ring-pinch pass heals sub-1.44mm void webs; Pass 1 cleans any post-snip nubs.
    for p_idx in range(2):
        if p_idx == 1:
            cur = _heal_ring_pinches(cur, prev_m, ppm_f)
        edt_mm = distance_transform_edt(np.pad(cur, 1, constant_values=True))[1:-1, 1:-1] / ppm_f
        det_union = np.zeros_like(cur, dtype=bool)
        for rad_mm in (0.44, 0.52, 0.62, 0.72):
            core = edt_mm >= rad_mm
            if not core.any():
                continue
            main_core = _keep_rim_connected(core)
            det = core & (~main_core)
            if det.any():
                det_union |= det
        if not det_union.any():
            if p_idx == 0:
                continue
            break
        # Locally fillet only the pinched waist around each detached bulb strictly inside prev_m
        # (tight 0.58mm close avoids bridging across 1.4-2.0mm gaps between neighboring kelp/coral fronds!)
        zone = cv2.dilate(det_union.astype(np.uint8), k_zone) > 0
        closed = cv2.morphologyEx(
            cur.astype(np.uint8), cv2.MORPH_CLOSE, k_close,
            borderType=cv2.BORDER_CONSTANT, borderValue=1,
        ) > 0
        cand = (cur | (closed & zone)) & prev_m
        # Re-check whether any pinched lobe still detaches; reinforce tapered branch/kelp necks cleanly to ~1.6mm
        # instead of chopping them flat into blunt stubs, trimming only unrecoverable micro-warts.
        edt2 = distance_transform_edt(np.pad(cand, 1, constant_values=True))[1:-1, 1:-1] / ppm_f
        still_det = np.zeros_like(cand, dtype=bool)
        for rad_mm in (0.44, 0.52, 0.62, 0.72):
            c2 = edt2 >= rad_mm
            if c2.any():
                still_det |= (c2 & (~_keep_rim_connected(c2)))
        if still_det.any():
            n_cc, cc, st, _ = cv2.connectedComponentsWithStats(still_det.astype(np.uint8), connectivity=8)
            trim_px = np.zeros_like(cand, dtype=bool)
            main_anchor = _keep_rim_connected(edt2 >= 0.72)
            if not main_anchor.any():
                main_anchor = _keep_rim_connected(edt2 >= 0.62)
            dist_anc = None
            idx_anc = None
            neck_w = max(5, int(round(1.62 * ppm_f)))
            neck_add = np.zeros_like(cand, dtype=np.uint8)
            for lbl in range(1, n_cc):
                c_area = float(st[lbl, cv2.CC_STAT_AREA])
                cm_d = (cc == lbl)
                if c_area <= 3.5 * ppm_f * ppm_f:
                    trim_px |= (cv2.dilate(cm_d.astype(np.uint8), k_dil) > 0)
                elif main_anchor.any():
                    if dist_anc is None:
                        dist_anc, idx_anc = distance_transform_edt(~main_anchor, return_indices=True)
                    ys_d, xs_d = np.where(cm_d)
                    bi = int(np.argmin(dist_anc[ys_d, xs_d]))
                    if float(dist_anc[ys_d[bi], xs_d[bi]]) <= max(16.0, 8.0 * ppm_f):
                        y1, x1 = int(ys_d[bi]), int(xs_d[bi])
                        y2, x2 = int(idx_anc[0, y1, x1]), int(idx_anc[1, y1, x1])
                        cv2.line(neck_add, (x1, y1), (x2, y2), 1, thickness=neck_w)
                        cv2.circle(neck_add, (x1, y1), max(2, (neck_w - 1) // 2), 1, -1)
                        cv2.circle(neck_add, (x2, y2), max(2, (neck_w - 1) // 2), 1, -1)
            if neck_add.any():
                cand = _keep_rim_connected(cand | ((neck_add > 0) & prev_m))
            if trim_px.any():
                cand = _keep_rim_connected(cand & (~trim_px))
        # Final guard: prune any still-pinched small nub (<= 8.5 mm^2) whose waist prev_m blocked from thickening,
        # strictly verifying each trim never severs a larger connected subject (> 18 mm^2 lost)!
        edt3 = distance_transform_edt(np.pad(cand, 1, constant_values=True))[1:-1, 1:-1] / ppm_f
        det3 = np.zeros_like(cand, dtype=bool)
        for rad3 in (0.28, 0.40, 0.52, 0.64, 0.72):
            c3 = edt3 >= rad3
            if c3.any():
                det3 |= (c3 & (~_keep_rim_connected(c3)))
        if det3.any():
            n_d3, cc_d3, st_d3, _ = cv2.connectedComponentsWithStats(det3.astype(np.uint8), connectivity=8)
            max_trim_loss = max(80, int(round(18.0 * ppm_f * ppm_f)))
            for lb3 in range(1, n_d3):
                if float(st_d3[lb3, cv2.CC_STAT_AREA]) <= 8.5 * ppm_f * ppm_f:
                    tr_one = cv2.dilate((cc_d3 == lb3).astype(np.uint8), k_dil) > 0
                    test_c = _keep_rim_connected(cand & (~tr_one))
                    if int((cand & (~test_c)).sum()) <= max_trim_loss:
                        cand = test_c
        cur = _keep_rim_connected(cand)
    return cur


def _fit_highlight_disk(open_u8: np.ndarray, score: np.ndarray, ppm: float):
    """Fit a crisp circular aperture to the upper arc of a luminous disk (e.g. full moon) without clipping dark foreground silhouettes."""
    Hi, Wi = open_u8.shape
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(open_u8, connectivity=8)
    if n_cc <= 1:
        return None, None, None
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_lbl = int(np.argmax(areas)) + 1
    if int(areas[best_lbl - 1]) < max(80, int(round(45.0 * ppm * ppm))):
        return None, None, None
    blob = (labels == best_lbl)
    cnts, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, None, None
    pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    if y_max - y_min < max(10.0, 6.0 * ppm):
        return None, None, None
    # Fit Kåsa circle on the upper 55% arc where clouds below the moon cannot warp the circular rim
    arc = pts[pts[:, 1] <= y_min + 0.55 * (y_max - y_min)]
    if len(arc) < 20:
        return None, None, None
    A = np.column_stack([2.0 * arc[:, 0], 2.0 * arc[:, 1], np.ones(len(arc), dtype=np.float64)])
    b = arc[:, 0] ** 2 + arc[:, 1] ** 2
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None, None, None
    cx, cy, c_val = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = cx * cx + cy * cy + c_val
    if r2 <= 0.0:
        return None, None, None
    rad = float(np.sqrt(r2))
    if rad < 8.0 * ppm or rad > 0.42 * min(Hi, Wi):
        return None, None, None
    resid = np.abs(np.hypot(arc[:, 0] - cx, arc[:, 1] - cy) - rad)
    if float(np.sqrt(np.mean(resid ** 2))) / rad >= 0.045:
        return None, None, None
    yy, xx = np.mgrid[0:Hi, 0:Wi]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad * rad)
    disk_area = int(disk.sum())
    if disk_area < 1 or float((disk & blob).sum()) / float(disk_area) < 0.65:
        return None, None, None
    # Protect narrow or broad dark foreground silhouettes (e.g. wolf snout, spire, conifer tip) encroaching
    # into the lower/side rim of the highlight disk: first recede the pure circular disk minimally upward
    # with balanced radius trim so the moon remains <1px mathematically circular with generous luminous sky
    # standoff (terminating cleanly above lower-rim protrusion tips so foreground AO shadows never merge!).
    rim_pad = max(6, int(round(4.5 * ppm)))
    clear_px = max(8.0, 2.4 * float(ppm))
    vert_clear_px = max(4.0, 1.5 * float(ppm))
    dark_below = (score >= 0.70) & (yy > cy)
    if Hi > 2 * rim_pad and Wi > 2 * rim_pad:
        dark_below[:rim_pad, :] = False
        dark_below[Hi - rim_pad:, :] = False
        dark_below[:, :rim_pad] = False
        dark_below[:, Wi - rim_pad:] = False
    enc_raw = dark_below & disk
    if enc_raw.any():
        # Only react to exterior-connected dark foreground protrusions (ignore isolated interior dots/craters)
        n_en, cc_en, st_en, _ = cv2.connectedComponentsWithStats(enc_raw.astype(np.uint8), connectivity=8)
        outer_d = ~disk
        k3_en = np.ones((3, 3), dtype=np.uint8)
        ext_enc = np.zeros_like(disk, dtype=bool)
        for lbl_e in range(1, n_en):
            cm_e = cc_en == lbl_e
            if ((cv2.dilate(cm_e.astype(np.uint8), k3_en) > 0) & outer_d).any():
                ext_enc |= cm_e
        encroach_px = int(ext_enc.sum())
        if encroach_px > 0:
            ey, ex = np.where(ext_enc)
            max_pen = float(rad - np.min(np.hypot(ex - cx, ey - cy)))
            y_tip = float(ey.min())
            is_lower_tip = y_tip >= (cy + 0.72 * rad)
            min_enc_px = max(20, int(round(1.0 * float(ppm) * float(ppm))))
            if encroach_px >= min_enc_px or (encroach_px >= 12 and max_pen >= max(3.0, 0.6 * float(ppm))):
                near_dark = dark_below & (yy <= cy + 1.35 * rad)
                dy_b, dx_b = np.where(near_dark)
                if len(dy_b) > 0:
                    up_frac = 0.65
                    top_room = max(0.0, cy - rad - float(rim_pad))
                    max_t = min(0.28 * rad, top_room / up_frac) if top_room > 0.0 else 0.0
                    # Fall back to fixed-y_top shrink if the moon already sits tight against rim_pad
                    eff_up = up_frac if max_t >= max_pen * 0.5 else 0.0
                    max_t = min(0.28 * rad, top_room / eff_up) if eff_up > 0.0 else 0.28 * rad

                    def _clears(tv: float) -> bool:
                        cy_t = cy - tv
                        r_t = max(0.80 * rad, rad - (1.0 - eff_up) * tv)
                        rad_gap = float(np.min(np.hypot(dx_b - cx, dy_b - cy_t))) - r_t
                        if rad_gap < clear_px:
                            return False
                        if is_lower_tip and (cy_t + r_t) > (y_tip - vert_clear_px):
                            return False
                        return True

                    if not _clears(0.0):
                        lo_t, hi_t = 0.0, max_t
                        for _ in range(24):
                            mid_t = 0.5 * (lo_t + hi_t)
                            if _clears(mid_t):
                                hi_t = mid_t
                            else:
                                lo_t = mid_t
                        cy = cy - hi_t
                        rad = max(0.80 * rad, rad - (1.0 - eff_up) * hi_t)
                        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad * rad)
                        disk_area = int(disk.sum())

    # Fallback occluder preservation ONLY if a massive dark opaque foreground silhouette (>= 1.2% of disk area,
    # score >= 0.52) still overlaps the adjusted circular disk — NEVER melt the circular arc into soft bright clouds!
    clean_disk = disk.copy()
    occ_lower = disk & (yy > cy) & (~blob) & (score >= 0.52)
    if occ_lower.any():
        n_oc, cc_oc, st_oc, _ = cv2.connectedComponentsWithStats(occ_lower.astype(np.uint8), connectivity=8)
        outer_disk = ~disk
        min_occ_px = max(30, int(round(0.012 * float(disk_area))))
        ext_occ = np.zeros_like(disk, dtype=bool)
        k3_oc = np.ones((3, 3), dtype=np.uint8)
        for lbl_o in range(1, n_oc):
            if int(st_oc[lbl_o, cv2.CC_STAT_AREA]) < min_occ_px:
                continue
            cm_o = cc_oc == lbl_o
            if ((cv2.dilate(cm_o.astype(np.uint8), k3_oc) > 0) & outer_disk).any():
                ext_occ |= cm_o
        if ext_occ.any():
            r_sm = max(2, int(round(1.0 * float(ppm))))
            k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sm + 1, 2 * r_sm + 1))
            cand_disk = disk & (~ext_occ)
            cand_disk = cv2.morphologyEx(cand_disk.astype(np.uint8), cv2.MORPH_OPEN, k_sm) > 0
            cand_disk = cv2.morphologyEx(cand_disk.astype(np.uint8), cv2.MORPH_CLOSE, k_sm) > 0
            cand_disk &= disk
            if cand_disk.any():
                n_cd, cc_cd, st_cd, _ = cv2.connectedComponentsWithStats(cand_disk.astype(np.uint8), connectivity=8)
                if n_cd > 1:
                    best_cd = 1 + int(np.argmax(st_cd[1:, cv2.CC_STAT_AREA]))
                    cand_disk = (cc_cd == best_cd)
            if int(cand_disk.sum()) >= max(80, int(0.55 * disk_area)):
                clean_disk = cand_disk

    if int(clean_disk.sum()) < max(80, int(0.55 * disk_area)):
        return None, None, None
    return blob, clean_disk, (cx, cy, rad)


def _detect_dark_printed_borders(gray: np.ndarray, max_frac: float = 0.08) -> tuple[int, int, int, int]:
    """Detect uniform dark printed rectangular borders (top, bot, left, right) on fitted interior grayscale."""
    Hi, Wi = gray.shape
    out = []
    for axis, from_start in ((0, True), (0, False), (1, True), (1, False)):
        n = gray.shape[axis]
        m = gray.shape[1 - axis]
        max_b = min(int(round(max_frac * n)), max(1, n // 8))
        lo, hi = max(0, int(round(0.08 * m))), min(m, int(round(0.92 * m)))
        if max_b < 2 or hi <= lo:
            out.append(0)
            continue

        def _line(idx: int) -> np.ndarray:
            return gray[idx, lo:hi].astype(np.float32) if axis == 0 else gray[lo:hi, idx].astype(np.float32)

        ref_line = _line(0 if from_start else n - 1)
        ref_med = float(np.median(ref_line))
        if ref_med >= 42.0 or float(np.percentile(ref_line, 90)) >= 58.0:
            out.append(0)
            continue
        b = 0
        for k in range(max_b):
            ln = _line(k if from_start else (n - 1 - k))
            if (
                float(ln.std()) < 8.0
                and abs(float(np.median(ln)) - ref_med) < 12.0
                and float(np.percentile(ln, 90)) < 58.0
            ):
                b = k + 1
            else:
                break
        if b <= 1 or b >= max_b:
            out.append(0)
            continue
        chk_lines = [_line((b + j) if from_start else (n - 1 - b - j)) for j in range(min(12, n - b))]
        if not chk_lines:
            out.append(0)
            continue
        chk = np.concatenate(chk_lines, axis=0)
        if float(chk.std()) >= 10.0 or float(np.median(chk)) >= ref_med + 18.0:
            out.append(b)
        else:
            out.append(0)
    if sum(1 for b in out if b > 0) < 2:
        return 0, 0, 0, 0
    return int(out[0]), int(out[1]), int(out[2]), int(out[3])


def _precondition_led_luminance(gray: np.ndarray, ppm_eff: float) -> np.ndarray:
    """Apply two-pass edge-preserving bilateral smoothing and interior speckle clamping without rounding crisp silhouettes."""
    g1 = cv2.bilateralFilter(gray, 9, 28, max(10.0, 2.2 * float(ppm_eff)))
    g2 = cv2.bilateralFilter(g1, 7, 22, max(8.0, 1.6 * float(ppm_eff)))
    k_med = 5 if float(ppm_eff) >= 3.5 else 3
    g_med = cv2.medianBlur(g2, k_med)
    k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_med, k_med))
    g_dil = cv2.dilate(g2, k_el)
    diff = np.abs(g2.astype(np.int16) - g_med.astype(np.int16))
    # Suppress interior bark-dash/reef-grain speckles strictly inside dark/mid planes (never touching bright sky/highlights)
    speck = (g_med < 185) & (g_dil < 185) & (diff >= 10) & (diff <= 95)
    g_out = np.where(speck, g_med, g2)
    return g_out.astype(np.float32) / 255.0


def _smooth_led_mask_sdf(
    mask_bool: np.ndarray,
    prev_m: np.ndarray,
    rim_mask_full: np.ndarray,
    ppm_eff: float,
) -> np.ndarray:
    """Apply feature-width adaptive SDF smoothing: silky paper-cut broad curves with crisp tapered branch/kelp tips."""
    ppm_f = max(float(ppm_eff), 1e-6)
    edt_in = distance_transform_edt(mask_bool).astype(np.float32)
    edt_out = distance_transform_edt(~mask_bool).astype(np.float32)
    sdf = edt_in - edt_out
    sig_broad = max(0.85, 0.34 * ppm_f)
    sig_fine = max(0.50, 0.18 * ppm_f)
    sdf_broad = cv2.GaussianBlur(sdf, (0, 0), sigmaX=sig_broad, borderType=cv2.BORDER_REPLICATE)
    sdf_fine = cv2.GaussianBlur(sdf, (0, 0), sigmaX=sig_fine, borderType=cv2.BORDER_REPLICATE)
    r_loc = max(2, int(round(1.35 * ppm_f)))
    k_loc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_loc + 1, 2 * r_loc + 1))
    local_r_mm = cv2.dilate(edt_in / ppm_f, k_loc)
    # Slender tapered features (<=2.3mm wide: birch twigs, kelp tips, fox ears) keep crisp sig_fine;
    # broad contours (>=4.0mm wide: hills, clouds, trunks, carapace) get full silky sig_broad smoothing.
    w_broad = np.clip((local_r_mm - 1.15) / 0.85, 0.0, 1.0).astype(np.float32)
    sdf_s = (1.0 - w_broad) * sdf_fine + w_broad * sdf_broad
    sm = ((sdf_s >= 0.0) | rim_mask_full) & prev_m
    # Fill tiny (<10mm^2) interior pinholes shrunk by SDF smoothing strictly inside prev_m
    holes_sm = binary_fill_holes(sm) & (~sm) & prev_m
    if holes_sm.any():
        tiny_px = max(12, int(round(10.0 * ppm_f * ppm_f)))
        nh, cch, sth, _ = cv2.connectedComponentsWithStats(holes_sm.astype(np.uint8), connectivity=8)
        max_h = int(sth[1:, cv2.CC_STAT_AREA].max()) if nh > 1 else 0
        if max_h >= tiny_px:
            for lb in range(1, nh):
                if int(sth[lb, cv2.CC_STAT_AREA]) < tiny_px:
                    sm[cch == lb] = True
    return _keep_rim_connected(sm)


def _prune_highlight_sky_slivers(
    full_m: np.ndarray,
    pad_px: int,
    Hi: int,
    Wi: int,
    ppm_eff: float,
) -> np.ndarray:
    """Remove tiny detached sky-floating sliver cutouts on L01 while keeping the primary focal highlight and horizon bands."""
    holes_m = binary_fill_holes(full_m) & (~full_m)
    if not holes_m.any():
        return full_m
    nh, cch, sth, cent = cv2.connectedComponentsWithStats(holes_m.astype(np.uint8), connectivity=8)
    if nh <= 2:
        return full_m
    areas = sth[1:, cv2.CC_STAT_AREA]
    max_lbl = 1 + int(np.argmax(areas))
    ppm_f = max(float(ppm_eff), 1e-6)
    ppm2 = ppm_f * ppm_f
    out = full_m.copy()
    for lbl in range(1, nh):
        if lbl == max_lbl:
            continue
        cm_h = cch == lbl
        a_mm2 = float(sth[lbl, cv2.CC_STAT_AREA]) / ppm2
        if a_mm2 < 12.0:
            out[cm_h] = True
            continue
        bw_mm = float(sth[lbl, cv2.CC_STAT_WIDTH]) / ppm_f
        bh_mm = float(sth[lbl, cv2.CC_STAT_HEIGHT]) / ppm_f
        max_thick_mm = 2.0 * float(distance_transform_edt(cm_h).max()) / ppm_f
        asp = max(bw_mm, bh_mm) / max(min(bw_mm, bh_mm), 0.1)
        elong = a_mm2 / max(max_thick_mm * max_thick_mm, 0.1)
        cx_frac = (float(cent[lbl][0]) - float(pad_px)) / max(1.0, float(Wi))
        cy_frac = (float(cent[lbl][1]) - float(pad_px)) / max(1.0, float(Hi))
        is_thin_slit = (max_thick_mm < 2.20 and a_mm2 < 55.0 and cy_frac <= 0.80)
        is_sky_sliver = (
            a_mm2 < 45.0
            and cy_frac <= 0.72
            and (
                (max_thick_mm < 2.65 and (asp >= 2.6 or elong >= 2.6))
                or (a_mm2 < 35.0 and 0.22 <= cx_frac <= 0.78 and cy_frac <= 0.68 and max_thick_mm < 3.2)
            )
        )
        if is_thin_slit or is_sky_sliver:
            out[cm_h] = True
    return out


def _clean_perimeter_moats_and_specks(
    full_m: np.ndarray,
    ppm_eff: float,
    min_hole_px2_tiny: int,
    min_rim_slit_px2: int,
    rim_slit_zone: np.ndarray,
    bot_moat_zone: np.ndarray,
) -> np.ndarray:
    """Fill micro-pinholes, sub-1.85mm sliver slits, and elongated bottom/perimeter snow moats using exact EDT thickness."""
    holes_m = binary_fill_holes(full_m) & (~full_m)
    if not holes_m.any():
        return full_m
    out = full_m.copy()
    nh, cch, sth, _ = cv2.connectedComponentsWithStats(holes_m.astype(np.uint8), connectivity=8)
    max_hole_a = int(sth[1:, cv2.CC_STAT_AREA].max()) if nh > 1 else 0
    tiny_floor = max(12, int(round(8.0 * float(ppm_eff) * float(ppm_eff))))
    ppm2 = max(float(ppm_eff) * float(ppm_eff), 1e-6)
    for lbl in range(1, nh):
        h_area = int(sth[lbl, cv2.CC_STAT_AREA])
        cm_h = cch == lbl
        if h_area < tiny_floor or (h_area < min_hole_px2_tiny and max_hole_a >= min_hole_px2_tiny):
            out[cm_h] = True
            continue
        if max_hole_a >= max(4 * min_rim_slit_px2, 5 * h_area):
            diam_mm = 2.0 * float(distance_transform_edt(cm_h).max()) / max(float(ppm_eff), 1e-6)
            h_area_mm2 = float(h_area) / ppm2
            elong = h_area_mm2 / max(diam_mm * diam_mm, 1e-3)
            if diam_mm < 1.85:
                out[cm_h] = True
            elif (cm_h & (rim_slit_zone | bot_moat_zone)).any():
                if (h_area < min_rim_slit_px2) or (diam_mm < 5.2 and elong >= 2.6):
                    out[cm_h] = True
    return out


def _heal_thin_outlined_interior_pockets(
    m_in: np.ndarray,
    prev_in: np.ndarray,
    ppm: float,
    rim_bounds: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> np.ndarray:
    """Fill compact bright anatomical pockets (<=120mm^2) inside prev_in whose <=1.85mm dark outline would rupture on peel."""
    cur = (m_in > 0).copy()
    Hi, Wi = cur.shape
    rt, rb, rl, rr = rim_bounds
    if rt > 0:
        cur[:rt, :] = True
    if rb > 0:
        cur[Hi - rb:, :] = True
    if rl > 0:
        cur[:, :rl] = True
    if rr > 0:
        cur[:, Wi - rr:] = True
    cur &= (prev_in > 0)
    holes = binary_fill_holes(cur) & (~cur)
    if not holes.any():
        return m_in
    ppm_f = max(float(ppm), 1e-6)
    ppm2 = ppm_f * ppm_f
    nh, cch, sth, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    if nh <= 2:
        return m_in
    max_hole_mm2 = float(sth[1:, cv2.CC_STAT_AREA].max()) / ppm2
    if max_hole_mm2 < 250.0:
        return m_in
    ext_open = (~binary_fill_holes(cur)) | (~(prev_in > 0))
    dist_ext_mm = distance_transform_edt(~ext_open) / ppm_f
    out = m_in.copy()
    max_pocket_mm2 = min(120.0, 0.05 * max_hole_mm2)
    for c in range(1, nh):
        a_mm2 = float(sth[c, cv2.CC_STAT_AREA]) / ppm2
        if a_mm2 > max_pocket_mm2:
            continue
        cm = cch == c
        min_wall = float(dist_ext_mm[cm].min())
        if 0.0 < min_wall <= 1.85:
            out[cm] = 1
    return out


def _ground_or_prune_hanging_vertical_stalks(
    mask: np.ndarray,
    ppm: float,
    pad_px: int = 0,
) -> np.ndarray:
    """Ground narrow vertical downward-hanging stalks (1.5-9.0mm wide) into lower terrain or cleanly prune mid-air ceiling drips."""
    cur = (mask > 0).copy()
    H, W = cur.shape
    ppm_f = max(float(ppm), 1e-6)
    rim = max(0, int(pad_px)) + max(6, int(round(4.5 * ppm_f)))
    if H <= 2 * rim + 20 or W <= 2 * rim + 20:
        return cur
    ih = H - 2 * rim

    def _compute_supported(m_bool: np.ndarray) -> np.ndarray:
        """Upward-monotonic reachability from solid bottom rim (dx in {-2..+2}, slopes >= 27 deg)."""
        sup = np.zeros((H, W), dtype=bool)
        sup[H - rim:, :] = m_bool[H - rim:, :]
        for y in range(H - rim - 1, -1, -1):
            prev = sup[y + 1]
            if not prev.any():
                break
            reach = prev.copy()
            reach[:-1] |= prev[1:]
            reach[1:] |= prev[:-1]
            reach[:-2] |= prev[2:]
            reach[2:] |= prev[:-2]
            sup[y] = m_bool[y] & reach
        return sup

    def _is_ceiling_attached(m_bool: np.ndarray, y0: int, top_xs: np.ndarray) -> bool:
        """Verify pixels above y0 connect strictly inside m_bool[:y0] to top rim y <= rim (protects swimming heroes)."""
        if y0 <= rim + 3:
            return True
        sub = m_bool[:y0, :]
        _, lbl_sub = cv2.connectedComponents(sub.astype(np.uint8), connectivity=4)
        x_lo = max(0, int(top_xs.min()) - 1)
        x_hi = min(W, int(top_xs.max()) + 2)
        touch = set(np.unique(lbl_sub[max(0, y0 - 2):y0, x_lo:x_hi])) - {0}
        if not touch:
            return False
        top_lbls = set(np.unique(lbl_sub[:rim + 1, :])) - {0}
        return bool(touch & top_lbls)

    out = cur.copy()
    any_changed = False

    # Pass 0: whole-component unsupported stalks (standalone top-border hanging trunks).
    # Pass 1: horizontal-run-filtered narrow stalks (<=9.5mm wide) hanging below any dark-sky/canopy mass in upper 65%.
    for pass_idx in (0, 1):
        supported = _compute_supported(out)
        unsup = out & (~supported)
        unsup[:rim, :] = False
        unsup[H - rim:, :] = False
        unsup[:, :rim] = False
        unsup[:, W - rim:] = False
        if not unsup.any():
            break

        if pass_idx == 0:
            cand_mask = unsup
        else:
            max_run_px = int(round(9.5 * ppm_f))
            narrow = np.zeros((H, W), dtype=bool)
            for y in range(rim, H - rim):
                row = out[y]
                if not row.any():
                    continue
                padded = np.concatenate(([False], row, [False]))
                diffs = np.diff(padded.astype(np.int8))
                for s, e in zip(np.where(diffs == 1)[0], np.where(diffs == -1)[0]):
                    if (e - s) <= max_run_px:
                        narrow[y, s:e] = True
            cand_mask = unsup & narrow
            if not cand_mask.any():
                break

        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(cand_mask.astype(np.uint8), connectivity=8)
        min_h_mm = 8.0 if pass_idx == 0 else 3.5
        min_h_px = max(8, int(round(min_h_mm * ppm_f)))
        pass_changed = False

        for c in range(1, n_cc):
            y0 = int(st[c, cv2.CC_STAT_TOP])
            bh = int(st[c, cv2.CC_STAT_HEIGHT])
            if bh < min_h_px:
                continue
            y1 = y0 + bh - 1
            y0_frac = float(y0 - rim) / float(ih)
            y1_frac = float(y1 - rim) / float(ih)
            if y0_frac > 0.65:
                continue

            cm = lbl == c
            row_ws = cm[y0:y1 + 1].sum(axis=1)
            nz_ws = row_ws[row_ws > 0]
            if nz_ws.size == 0:
                continue
            med_w_mm = float(np.median(nz_ws)) / ppm_f
            p85_w_mm = float(np.percentile(nz_ws, 85)) / ppm_f
            min_w_mm = 1.5 if pass_idx == 0 else 0.7
            if not (min_w_mm <= med_w_mm <= 9.0) or p85_w_mm > 10.5:
                continue
            bh_mm = float(bh) / ppm_f
            aspect_min = 2.0 if pass_idx == 0 else 1.8
            if bh_mm < max(min_h_mm, aspect_min * med_w_mm):
                continue

            band = max(4, bh // 5)
            top_xs = np.where(cm[y0:min(H, y0 + band)])[1]
            bot_xs = np.where(cm[max(y0, y1 - band + 1):y1 + 1])[1]
            if top_xs.size == 0 or bot_xs.size == 0:
                continue
            tx = float(np.mean(top_xs))
            bx = float(np.mean(bot_xs))
            if abs(bx - tx) > 0.50 * float(bh):
                continue

            # Must hang downward from solid ceiling/canopy mass above (pass 1 also enforces top-rim ceiling connectivity)
            tx_lo, tx_hi = max(0, int(top_xs.min()) - 1), min(W, int(top_xs.max()) + 2)
            if y0 > rim + 3 and not out[max(0, y0 - 3):y0, tx_lo:tx_hi].any():
                continue
            if pass_idx == 1 and not _is_ceiling_attached(out, y0, top_xs):
                continue

            # Measure open vertical gap from bottom tip straight down to substantial SUPPORTED lower terrain
            # (ignoring dangling unsupported wedges and requiring >= 3.0 mm vertical landing thickness).
            cx_bot = int(round(bx))
            strip = supported[y1 + 1:, max(0, cx_bot - 2):min(W, cx_bot + 3)].any(axis=1)
            min_land_px = max(8, int(round(3.0 * ppm_f)))
            y_land = -1
            run_len = 0
            for dy_i, hit in enumerate(strip):
                if hit:
                    run_len += 1
                    if run_len >= min_land_px or (y1 + 1 + dy_i) >= (H - rim):
                        y_land = y1 + 1 + dy_i - run_len + 1
                        break
                else:
                    run_len = 0
            if y_land < 0:
                continue
            gap_px = y_land - (y1 + 1)
            gap_mm = float(gap_px) / ppm_f
            if gap_mm < 1.5:
                continue
            h_frac = float(bh) / float(ih)

            # Ground substantial lower-reaching vertical trunks cleanly down to lower terrain;
            # prune short mid-air dripping tabs and ceiling stalactites so zero trunks terminate in mid-air.
            should_ground = bool(
                (bh_mm >= 10.0 and y1_frac >= 0.45 and med_w_mm >= 2.2 and gap_mm <= 16.0)
                or (gap_mm <= 32.0 and h_frac >= 0.25 and med_w_mm >= 3.0 and y1_frac >= 0.58)
            )
            if should_ground:
                bot_ws = cm[max(y0, y1 - band + 1):y1 + 1].sum(axis=1)
                w_bot_px = float(np.median(bot_ws[bot_ws > 0])) if (bot_ws > 0).any() else med_w_mm * ppm_f
                w_top_ext = max(1.8 * ppm_f, min(9.0 * ppm_f, max(w_bot_px, 0.85 * med_w_mm * ppm_f)))
                w_bot_ext = min(9.5 * ppm_f, w_top_ext * 1.10)
                slope = float(np.clip((bx - tx) / max(float(bh), 1.0), -0.10, 0.10))
                y_start = max(y0, y1 - max(3, int(round(1.0 * ppm_f))))
                y_end = min(H - 1, y_land + max(4, int(round(2.0 * ppm_f))))
                cx_end = float(np.clip(bx + slope * float(y_end - y_start), float(rim + 2), float(W - rim - 3)))
                ht = 0.5 * w_top_ext
                hb = 0.5 * w_bot_ext
                poly = np.array(
                    [
                        [int(round(bx - ht)), y_start],
                        [int(round(bx + ht)), y_start],
                        [int(round(cx_end + hb)), y_end],
                        [int(round(cx_end - hb)), y_end],
                    ],
                    dtype=np.int32,
                )
                ext = np.zeros((H, W), dtype=np.uint8)
                cv2.fillConvexPoly(ext, poly, 1)
                out |= (ext > 0)
            else:
                out[cm] = False
            pass_changed = True
            any_changed = True

        if pass_changed:
            out = _keep_rim_connected(out)

    return out if any_changed else cur


def _draw_curved_organic_bridge(
    shape: tuple[int, int],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width_mm: float,
    ppm: float,
) -> np.ndarray:
    """Render a graceful 3.5-4.5 mm curved organic quadratic Bezier attachment between hero and reef/wall."""
    H, W = shape
    ppm_f = max(float(ppm), 1e-6)
    dx, dy = float(x2 - x1), float(y2 - y1)
    dist = float(np.hypot(dx, dy))
    tab = np.zeros((H, W), dtype=np.uint8)
    r_mid = max(2.0, 0.5 * float(np.clip(width_mm, 3.5, 4.5)) * ppm_f)
    if dist < 1.0:
        cv2.circle(tab, (int(round(x1)), int(round(y1))), int(round(r_mid)), 1, -1)
        return tab > 0
    nx, ny = -dy / dist, dx / dist
    if ny < 0.0:
        nx, ny = -nx, -ny
    bend = min(2.0 * ppm_f, 0.22 * dist)
    mx = 0.5 * (x1 + x2) + bend * nx
    my = 0.5 * (y1 + y2) + bend * ny
    n_steps = max(16, int(round(dist * 1.5)))
    for t in np.linspace(0.0, 1.0, n_steps):
        om = 1.0 - float(t)
        tf = float(t)
        px = om * om * x1 + 2.0 * om * tf * mx + tf * tf * x2
        py = om * om * y1 + 2.0 * om * tf * my + tf * tf * y2
        flare = 1.0 + 0.08 * ((2.0 * tf - 1.0) ** 2)
        rad = max(2, int(round(r_mid * flare)))
        cv2.circle(tab, (int(round(px)), int(round(py))), rad, 1, -1)
    return tab > 0


def _slim_chunky_hero_bridge(
    conn_m: np.ndarray,
    prev_m: np.ndarray,
    center_roi: np.ndarray,
    roi_px: int,
    ppm_eff: float,
) -> np.ndarray:
    """Slim an excessively chunky (>7 mm) tether between a central swimming hero and reef wall to a 3.5-4.5 mm curved touch."""
    ppm_f = max(float(ppm_eff), 1e-6)
    H, W = conn_m.shape
    min_hero_px = max(int(round(85.0 * ppm_f * ppm_f)), int(round(0.025 * float(roi_px))))
    max_hero_px = int(round(0.35 * float(roi_px)))
    edt_mm = distance_transform_edt(conn_m) / ppm_f
    rim_touch = np.zeros((H, W), dtype=bool)
    rim_touch[0, :] = rim_touch[-1, :] = rim_touch[:, 0] = rim_touch[:, -1] = True
    outer_border = conn_m & (~center_roi)
    if not outer_border.any():
        return conn_m
    k3 = np.ones((3, 3), dtype=np.uint8)
    r_ring = max(3, int(round(3.5 * ppm_f)))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ring + 1, 2 * r_ring + 1))

    # Probe erosion radii corresponding to chunky bridge widths 7.2..13.5 mm (r in 6.8..3.6 mm)
    for r_cut_mm in (6.8, 5.4, 4.4, 3.6):
        core = edt_mm >= r_cut_mm
        if not core.any():
            continue
        n_c, cc_c, st_c, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
        if n_c <= 2:
            continue
        # Any core component touching the outer frame/reef perimeter (~center_roi) belongs to the anchor wall
        bg_lbls = set(np.unique(cc_c[core & outer_border])) - {0}
        if not bg_lbls:
            continue
        main_core = np.isin(cc_c, list(bg_lbls))
        main_ext = main_core | outer_border
        d_main = distance_transform_edt(~main_ext)
        for lb in range(1, n_c):
            if lb in bg_lbls or int(st_c[lb, cv2.CC_STAT_AREA]) < max(36, int(round(12.0 * ppm_f * ppm_f))):
                continue
            hc = cc_c == lb
            d_hero = distance_transform_edt(~hc)
            raw_lobe = conn_m & (d_hero <= d_main)
            # Restrict hero_lobe strictly to the connected component containing hc (never steal outer rim across void)
            _, cc_rl = cv2.connectedComponents(raw_lobe.astype(np.uint8), connectivity=8)
            h_lbls = set(np.unique(cc_rl[hc & raw_lobe])) - {0}
            if not h_lbls:
                continue
            hero_lobe = np.isin(cc_rl, list(h_lbls))
            a_hl = int(hero_lobe.sum())
            if not (min_hero_px <= a_hl <= max_hero_px):
                continue
            if (hero_lobe & rim_touch).any():
                continue
            if float((hero_lobe & center_roi).sum()) / float(a_hl) < 0.65:
                continue
            # Require swimming-hero isolation: >= 80% of outer 3.5 mm halo must be open water/void
            halo = (cv2.dilate(hero_lobe.astype(np.uint8), k_ring) > 0) & (~hero_lobe)
            if not halo.any() or float((halo & (~conn_m)).sum()) / float(int(halo.sum())) < 0.80:
                continue
            anchor_lobe = conn_m & (~hero_lobe)
            seam_h = hero_lobe & (cv2.dilate(anchor_lobe.astype(np.uint8), k3) > 0)
            seam_a = anchor_lobe & (cv2.dilate(hero_lobe.astype(np.uint8), k3) > 0)
            if not (seam_h.any() and seam_a.any()):
                continue
            # Ensure seam sits in a single localized bridge corridor (1 connected seam strip)
            if int(cv2.connectedComponents(seam_h.astype(np.uint8), connectivity=8)[0] - 1) != 1:
                continue
            ys_s, xs_s = np.where(seam_h)
            seam_span_mm = float(np.hypot(float(xs_s.max() - xs_s.min()), float(ys_s.max() - ys_s.min()))) / ppm_f
            seam_diam_mm = 2.0 * float(edt_mm[seam_h].max())
            neck_w_mm = max(seam_span_mm, seam_diam_mm)
            if not (7.0 < neck_w_mm <= 14.5):
                continue
            # Isolate the full chunky tether corridor (sub-r_cut_mm neck joining hero body to anchor wall)
            r_rec = max(3, int(round(max(r_cut_mm - 0.6, 2.0) * ppm_f)))
            k_rec = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rec + 1, 2 * r_rec + 1))
            hero_body = (cv2.dilate(hc.astype(np.uint8), k_rec) > 0) & hero_lobe
            anchor_body = (cv2.dilate(main_ext.astype(np.uint8), k_rec) > 0) & anchor_lobe
            tether_raw = conn_m & (~hero_body) & (~anchor_body)
            # Keep only the tether component directly touching the seam (leaves unrelated hero flippers untouched!)
            _, cc_tr = cv2.connectedComponents((tether_raw | seam_h | seam_a).astype(np.uint8), connectivity=8)
            t_lbls = set(np.unique(cc_tr[seam_h | seam_a])) - {0}
            if not t_lbls:
                continue
            corridor = np.isin(cc_tr, list(t_lbls)) & conn_m
            r_pad = max(2, int(round(1.5 * ppm_f)))
            k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pad + 1, 2 * r_pad + 1))
            corridor = (cv2.dilate(corridor.astype(np.uint8), k_pad) > 0) & conn_m & (~hc) & (~main_ext)
            hero_trim = hero_lobe & (~corridor)
            anchor_trim = anchor_lobe & (~corridor)
            if not (hero_trim.any() and anchor_trim.any()):
                continue
            _, idx_ht = distance_transform_edt(~hero_trim, return_indices=True)
            _, idx_at = distance_transform_edt(~anchor_trim, return_indices=True)
            bi_s = int(np.argmax(edt_mm[ys_s, xs_s]))
            sy, sx = int(ys_s[bi_s]), int(xs_s[bi_s])
            y1, x1 = int(idx_ht[0, sy, sx]), int(idx_ht[1, sy, sx])
            y2, x2 = int(idx_at[0, sy, sx]), int(idx_at[1, sy, sx])
            slim_tab = _draw_curved_organic_bridge((H, W), float(x1), float(y1), float(x2), float(y2), 3.9, ppm_f)
            cand = _keep_rim_connected((conn_m & (~corridor)) | (slim_tab & conn_m & prev_m))
            if int((cand & hero_trim).sum()) >= int(0.90 * int(hero_trim.sum())):
                return cand
    return conn_m


def _step_rescued_hero_relief(
    cm_h: np.ndarray,
    prev_m: np.ndarray,
    prev_hero: np.ndarray | None,
    score_full: np.ndarray | None,
    ppm_eff: float,
) -> np.ndarray:
    """Keep rescued central hero core + attached limbs/neck unified; carve backlit scute/tail relief strictly inset >= 2.5 mm."""
    ppm_f = max(float(ppm_eff), 1e-6)
    already_shown = False
    if prev_hero is not None and prev_hero.any():
        inter = int((cm_h & prev_hero).sum())
        union = int((cm_h | prev_hero).sum())
        if union > 0 and (float(inter) / float(union)) >= 0.85:
            already_shown = True
    if not already_shown:
        # Also detect when prev_m ALREADY showed this hero silhouette (e.g. connected on L01 before detaching on L02)
        r_ring = max(3, int(round(2.5 * ppm_f)))
        k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ring + 1, 2 * r_ring + 1))
        outer_ring = (cv2.dilate(cm_h.astype(np.uint8), k_ring) > 0) & (~cm_h)
        if outer_ring.any() and float((outer_ring & (~prev_m)).sum()) / float(int(outer_ring.sum())) >= 0.55:
            already_shown = True
    if not already_shown:
        return cm_h

    # Strictly preserve the entire outer >= 2.5 mm hero silhouette shell + ALL attached limbs, flippers, head, and neck!
    # Only allow clean backlit shell-scute / tail detail cutouts strictly inside edt_mm >= 2.5 mm (zero neck/flipper breaks).
    edt_mm = distance_transform_edt(cm_h) / ppm_f
    safe_core = edt_mm >= 2.5
    if score_full is None or not safe_core.any():
        return cm_h

    hero_px = max(1, int(cm_h.sum()))
    body_med = float(np.median(score_full[cm_h]))
    vals = score_full[safe_core]

    # Path A: Structured shell-scute / internal-vein pattern — dilate bright internal lines into >= 2.2 mm dark paper ribs
    # and carve ONLY enclosed sub-plates genuinely bordered by ribs (keeps solid head, neck, and flippers 100% intact!).
    scute_lines = safe_core & (score_full < min(body_med - 0.10, 0.45))
    if int(scute_lines.sum()) >= max(30, int(round(0.025 * float(safe_core.sum())))):
        r_rib = max(2, int(round(1.10 * ppm_f)))
        k_rib = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rib + 1, 2 * r_rib + 1))
        ribs = cv2.dilate(scute_lines.astype(np.uint8), k_rib) > 0
        plates_raw = safe_core & (~ribs)
        r_op = max(2, int(round(1.10 * ppm_f)))
        k_op = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op + 1, 2 * r_op + 1))
        plates = cv2.morphologyEx(plates_raw.astype(np.uint8), cv2.MORPH_OPEN, k_op) > 0
        plates = (cv2.morphologyEx(plates.astype(np.uint8), cv2.MORPH_CLOSE, k_op) > 0) & safe_core & (~ribs)
        min_plate_px = max(40, int(round(14.0 * ppm_f * ppm_f)))
        n_p, cc_p, st_p, _ = cv2.connectedComponentsWithStats(plates.astype(np.uint8), connectivity=8)
        r_adj = max(2, int(round(0.80 * ppm_f)))
        k_adj = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_adj + 1, 2 * r_adj + 1))
        cut_keep = np.zeros_like(cm_h, dtype=bool)
        kept_cnt = 0
        for lb_p in range(1, n_p):
            if int(st_p[lb_p, cv2.CC_STAT_AREA]) < min_plate_px:
                continue
            cp = cc_p == lb_p
            perim = (cv2.dilate(cp.astype(np.uint8), k_adj) > 0) & (~cp)
            if perim.any() and float((perim & ribs).sum()) / float(int(perim.sum())) >= 0.40:
                cut_keep |= cp
                kept_cnt += 1
        cut_px = int(cut_keep.sum())
        if kept_cnt >= 2 and (0.025 * hero_px) <= cut_px <= (0.30 * hero_px):
            cand = cm_h & (~cut_keep)
            if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)[0] - 1) == 1:
                return cand

    # Path B: General backlit tonal highlight relief strictly inside edt_mm >= 2.5 mm
    if vals.size >= 100 and (float(np.quantile(vals, 0.85)) - float(np.quantile(vals, 0.15))) >= 0.055:
        t_in = float(np.quantile(vals, 0.28))
        cut_raw = safe_core & (score_full < t_in)
        r_op = max(2, int(round(1.15 * ppm_f)))
        k_op = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op + 1, 2 * r_op + 1))
        r_cl = max(1, int(round(0.60 * ppm_f)))
        k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl + 1, 2 * r_cl + 1))
        cut_clean = cv2.morphologyEx(cut_raw.astype(np.uint8), cv2.MORPH_OPEN, k_op) > 0
        cut_clean = (cv2.morphologyEx(cut_clean.astype(np.uint8), cv2.MORPH_CLOSE, k_cl) > 0) & safe_core
        if cut_clean.any():
            min_cut_px = max(48, int(round(18.0 * ppm_f * ppm_f)))
            n_k, cc_k, st_k, _ = cv2.connectedComponentsWithStats(cut_clean.astype(np.uint8), connectivity=8)
            cut_keep = np.zeros_like(cm_h, dtype=bool)
            for lb_k in range(1, n_k):
                if int(st_k[lb_k, cv2.CC_STAT_AREA]) >= min_cut_px:
                    cut_keep |= (cc_k == lb_k)
            cut_px = int(cut_keep.sum())
            if cut_px >= min_cut_px and (0.03 * hero_px) <= cut_px <= (0.28 * hero_px):
                cand = cm_h & (~cut_keep)
                if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)[0] - 1) == 1:
                    return cand
    return cm_h


def _rescue_central_hero_silhouette(
    conn_m: np.ndarray,
    lost_cut: np.ndarray,
    prev_m: np.ndarray,
    center_roi: np.ndarray,
    roi_px: int,
    ppm_eff: float,
    score_full: np.ndarray | None = None,
    prev_hero_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, np.ndarray | None]:
    """Anchor a detached central hero (>=85mm^2) via a graceful 3.5-4.5mm curved organic bridge or slim any >7mm tether."""
    ppm_f = max(float(ppm_eff), 1e-6)
    H, W = conn_m.shape
    if not lost_cut.any():
        slimmed = _slim_chunky_hero_bridge(conn_m, prev_m, center_roi, roi_px, ppm_f)
        return slimmed, False, None

    # Unify closely-spaced internal hero fragments (e.g. carapace scutes split by <=2.0mm bright lines) strictly inside prev_m & (~conn_m)
    r_uni = max(2, int(round(2.1 * ppm_f)))
    k_uni = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_uni + 1, 2 * r_uni + 1))
    lost_uni = (cv2.morphologyEx(lost_cut.astype(np.uint8), cv2.MORPH_CLOSE, k_uni) > 0) & prev_m & (~conn_m)
    lost_uni = binary_fill_holes(lost_uni) & prev_m & (~conn_m)
    n_lc, cc_lc, st_lc, _ = cv2.connectedComponentsWithStats(lost_uni.astype(np.uint8), connectivity=8)
    if n_lc <= 1:
        slimmed = _slim_chunky_hero_bridge(conn_m, prev_m, center_roi, roi_px, ppm_f)
        return slimmed, False, None
    min_hero_px = max(int(round(85.0 * ppm_f * ppm_f)), int(round(0.025 * float(roi_px))))
    dist_c, idx_c = distance_transform_edt(~conn_m, return_indices=True)
    dist_mm = dist_c / ppm_f
    out = conn_m.copy()
    rescued = False
    hero_union = np.zeros((H, W), dtype=bool)
    for lb_h in range(1, n_lc):
        a_h = int(st_lc[lb_h, cv2.CC_STAT_AREA])
        if a_h < min_hero_px:
            continue
        cm_h = cc_lc == lb_h
        if float((cm_h & center_roi).sum()) / float(a_h) < 0.65:
            continue
        # If prev_hero_mask already captured this full unified hero silhouette on the layer behind, preserve its
        # unbroken outer contour strictly inside prev_m before carving >=2.5 mm inset backlit shell-scute relief!
        cm_base = cm_h
        if prev_hero_mask is not None and prev_hero_mask.any():
            prev_h_in = prev_hero_mask & prev_m & (~conn_m)
            inter_h = int((cm_h & prev_h_in).sum())
            if (
                prev_h_in.any()
                and float(inter_h) / float(max(1, a_h)) >= 0.85
                and float(inter_h) / float(int(prev_h_in.sum())) >= 0.65
            ):
                cm_base = prev_h_in
        # Guard against rescuing a decapitated/limb-severed partial torso on top of a complete hero already
        # cleanly rendered on prev_m (e.g. turtle carapace on L03 after its head/flipper dropped off at t_cur)
        r_chk = max(4, int(round(4.0 * ppm_f)))
        k_chk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_chk + 1, 2 * r_chk + 1))
        prev_halo = (cv2.dilate(cm_base.astype(np.uint8), k_chk) > 0) & (~cm_base)
        prev_open_frac = (
            float((prev_halo & (~prev_m)).sum()) / float(max(1, int(prev_halo.sum())))
            if prev_halo.any()
            else 0.0
        )
        if prev_open_frac >= 0.40:
            r_reach = max(12, int(round(18.0 * ppm_f)))
            k_reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_reach + 1, 2 * r_reach + 1))
            local_prev = (cv2.dilate(cm_base.astype(np.uint8), k_reach) > 0) & prev_m & (~conn_m) & center_roi
            _, cc_lp = cv2.connectedComponents(local_prev.astype(np.uint8), connectivity=8)
            touch_lbls = set(np.unique(cc_lp[cm_base & local_prev])) - {0}
            if touch_lbls:
                attached_prev = np.isin(cc_lp, list(touch_lbls))
                miss_mask = attached_prev & (~cm_base)
                if score_full is not None and cm_base.any():
                    body_med_chk = float(np.median(score_full[cm_base]))
                    # Only count missing same-tier dark hero limbs/head (ignore brighter receding midground reef!)
                    miss_mask &= (score_full >= body_med_chk - 0.10)
                missing_limbs_px = int(miss_mask.sum())
                if missing_limbs_px >= max(int(0.14 * float(int(cm_base.sum()))), int(round(24.0 * ppm_f * ppm_f))):
                    continue
        cm_eff = _step_rescued_hero_relief(cm_base, prev_m, prev_hero_mask, score_full, ppm_f) & prev_m
        if not cm_eff.any():
            cm_eff = cm_base
        ys_h, xs_h = np.where(cm_eff)
        dv = dist_mm[ys_h, xs_h]
        bi = int(np.argmin(dv))
        if float(dv[bi]) > 9.5:
            continue
        y1, x1 = int(ys_h[bi]), int(xs_h[bi])
        y2, x2 = int(idx_c[0, y1, x1]), int(idx_c[1, y1, x1])
        tab_b = _draw_curved_organic_bridge((H, W), float(x1), float(y1), float(x2), float(y2), 3.9, ppm_f)
        cand_h = _keep_rim_connected(out | cm_eff | (tab_b & prev_m))
        if int((cand_h & cm_eff).sum()) >= int(0.8 * int(cm_eff.sum())):
            out = _keep_rim_connected(cand_h & prev_m)
            rescued = True
            hero_union |= cm_base
    if not rescued:
        out = _slim_chunky_hero_bridge(out, prev_m, center_roi, roi_px, ppm_f)
    return out, rescued, (hero_union if rescued else None)


def _suppress_radial_sky_glow(
    score: np.ndarray,
    hl_circle: tuple[float, float, float],
    clean_disk: np.ndarray,
    border_y: int,
    blob_hl: np.ndarray | None = None,
    ppm: float = 5.0,
) -> np.ndarray:
    """Compensate smooth radial glow around an upper-sky highlight disk so mid-sky layers follow sweeping clouds cleanly."""
    Hi, Wi = score.shape
    cx, cy, rad = hl_circle
    if cy >= 0.44 * Hi or rad <= 4.0:
        return score

    # Compute the raw highlight disk mask (including any snout-clearance crescent between blob_hl and clean_disk)
    # and its true outer center/radius so radial glow restoration never leaves moon-flanking horn slivers!
    raw_hl = (blob_hl | clean_disk) if blob_hl is not None else clean_disk
    ys_hl, xs_hl = np.where(raw_hl)
    if len(ys_hl) >= 64:
        cy_raw = 0.5 * (float(ys_hl.min()) + float(ys_hl.max()))
        cx_raw = 0.5 * (float(xs_hl.min()) + float(xs_hl.max()))
        rad_raw = max(rad, 0.5 * max(float(ys_hl.max() - ys_hl.min()), float(xs_hl.max() - xs_hl.min())))
    else:
        cx_raw, cy_raw, rad_raw = cx, cy, rad

    yy, xx = np.mgrid[0:Hi, 0:Wi]
    rr = np.hypot(xx - cx_raw, yy - cy_raw)
    ang = np.degrees(np.arctan2(yy - cy_raw, xx - cx_raw))
    upper_sec = (ang >= -145.0) & (ang <= -35.0) & (yy >= border_y)
    far_ring = upper_sec & (rr >= 1.75 * rad_raw) & (rr <= 2.4 * rad_raw)
    if int(far_ring.sum()) < 100:
        return score
    sky_far = float(np.median(score[far_ring]))

    n_bins = 24
    r_edges = np.linspace(rad_raw, 2.2 * rad_raw, n_bins + 1)
    r_mids = 0.5 * (r_edges[:-1] + r_edges[1:])
    deltas = np.zeros(n_bins, dtype=np.float32)
    for i in range(n_bins):
        rm = upper_sec & (rr >= r_edges[i]) & (rr < r_edges[i + 1])
        if int(rm.sum()) >= 30:
            deltas[i] = max(0.0, sky_far - float(np.median(score[rm])))
    for i in range(n_bins - 2, -1, -1):
        deltas[i] = max(deltas[i], deltas[i + 1])
    if float(deltas[0]) < 0.04:
        return score
    # Smooth radial profile so glow restoration is C1-continuous with zero staircase rings
    k1d = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float32)
    deltas = np.convolve(np.pad(deltas, 2, mode="edge"), k1d, mode="valid").astype(np.float32)
    for i in range(n_bins - 2, -1, -1):
        deltas[i] = max(deltas[i], deltas[i + 1])

    # Smoothly bridge the sky/cloud score across the highlight disk & shrunk-moon crescent (strictly for L02/L03;
    # L01's exact circular aperture is enforced via full_m &= prev_m!). Eliminates moon-flanking horn spikes!
    base_score = score.copy()
    pad_hl = max(2, int(round(0.9 * ppm)))
    k_hl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_hl + 1, 2 * pad_hl + 1))
    moon_fill = cv2.dilate(raw_hl.astype(np.uint8), k_hl) > 0
    if moon_fill.any():
        ring_w = max(4, int(round(2.4 * ppm)))
        ys_m = np.where(moon_fill.any(axis=1))[0]
        for row_y in ys_m:
            xs_row = np.where(moon_fill[row_y])[0]
            x_l, x_r = int(xs_row[0]), int(xs_row[-1])
            l_lo, l_hi = max(0, x_l - ring_w), x_l
            r_lo, r_hi = x_r + 1, min(Wi, x_r + 1 + ring_w)
            has_l = l_hi > l_lo
            has_r = r_hi > r_lo
            if has_l and has_r:
                vl = float(np.median(score[row_y, l_lo:l_hi]))
                vr = float(np.median(score[row_y, r_lo:r_hi]))
                t_row = np.linspace(0.0, 1.0, x_r - x_l + 1, dtype=np.float32)
                base_score[row_y, x_l:x_r + 1] = (1.0 - t_row) * vl + t_row * vr
            elif has_l:
                base_score[row_y, x_l:x_r + 1] = float(np.median(score[row_y, l_lo:l_hi]))
            elif has_r:
                base_score[row_y, x_l:x_r + 1] = float(np.median(score[row_y, r_lo:r_hi]))

    glow_rad = np.interp(rr, r_mids, deltas, left=float(deltas[0]), right=0.0).astype(np.float32)
    # Broad smooth half-cosine vertical taper (0.95*rad_raw transition) avoids any horizontal cutoff shelf
    # while preserving the exact thickness of the mid-gray sweeping cloud band beside the moon!
    y_u = np.clip((yy - (cy_raw + 0.12 * rad_raw)) / max(1.0, 0.95 * rad_raw), 0.0, 1.0).astype(np.float32)
    y_taper = (0.5 * (1.0 + np.cos(np.pi * y_u))).astype(np.float32)
    # Smooth Hermite luminance taper keeps bright cream clouds untouched and gently restores mid-gray clouds & dark sky
    b_u = np.clip((base_score - 0.24) / 0.20, 0.0, 1.0).astype(np.float32)
    bright_taper = (b_u * b_u * (3.0 - 2.0 * b_u)).astype(np.float32)

    deglow = np.clip(base_score + glow_rad * y_taper * bright_taper, 0.0, 1.0).astype(np.float32)
    # Gently smooth ONLY upper-sky cloud pixels (score < 0.68) using normalized masked Gaussian blur so dark
    # foreground silhouettes (e.g. conifer pines) contribute 0.0 to the sky blur and never bloat outward on L02/L03!
    sky_sig = max(1.2, 0.95 * float(ppm))
    sky_m = (score < 0.68).astype(np.float32)
    num_sm = cv2.GaussianBlur(deglow * sky_m, (0, 0), sigmaX=sky_sig, sigmaY=sky_sig, borderType=cv2.BORDER_REPLICATE)
    den_sm = cv2.GaussianBlur(sky_m, (0, 0), sigmaX=sky_sig, sigmaY=sky_sig, borderType=cv2.BORDER_REPLICATE)
    deglow_sm = np.where(den_sm > 0.08, num_sm / np.maximum(den_sm, 1e-4), deglow).astype(np.float32)
    sm_y_u = np.clip((yy - (cy_raw + 0.60 * rad_raw)) / max(1.0, 0.55 * rad_raw), 0.0, 1.0).astype(np.float32)
    sm_w = (0.5 * (1.0 + np.cos(np.pi * sm_y_u))) * sky_m
    return np.clip(deglow * (1.0 - sm_w) + deglow_sm * sm_w, 0.0, 1.0).astype(np.float32)


def _preserve_pointed_spires(m_u8: np.ndarray, k_detail: np.ndarray, ppm: float) -> np.ndarray:
    """Apply detail close/open while reinforcing narrow vertical silhouette spires into peel-safe pointed conical peaks."""
    cl = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k_detail)
    op = cv2.morphologyEx(cl, cv2.MORPH_OPEN, k_detail)
    erased = (cl > 0) & (op == 0)
    if not erased.any():
        return op
    n_e, cc_e, st_e, _ = cv2.connectedComponentsWithStats(erased.astype(np.uint8), connectivity=8)
    if n_e <= 1:
        return op
    op_dil = cv2.dilate(op, k_detail) > 0
    out = op.copy()
    Hs, Ws = m_u8.shape
    ppm_f = max(float(ppm), 1e-6)
    min_h = max(4, int(round(1.0 * ppm_f)))
    r_tip = max(1, int(round(0.28 * ppm_f)))
    r_base = max(r_tip + 2, int(round(0.92 * ppm_f)))
    for lb in range(1, n_e):
        bh = int(st_e[lb, cv2.CC_STAT_HEIGHT])
        bw = int(st_e[lb, cv2.CC_STAT_WIDTH])
        area = int(st_e[lb, cv2.CC_STAT_AREA])
        if bh < min_h or bh < int(1.3 * max(1, bw)) or area < min_h:
            continue
        cm = cc_e == lb
        if not (cm & op_dil).any():
            continue
        y0 = int(st_e[lb, cv2.CC_STAT_TOP])
        y1 = y0 + bh
        x0 = int(st_e[lb, cv2.CC_STAT_LEFT])
        x1 = x0 + bw
        # Only reinforce upward-pointing vertical apexes anchored directly into solid silhouette below
        if y1 >= Hs or not op[y1:min(Hs, y1 + 3), max(0, x0 - 2):min(Ws, x1 + 2)].any():
            continue
        ys_t, xs_t = np.where(cm)
        x_apex = float(np.mean(xs_t[ys_t <= y0 + 2]))
        cx_r = int(round(x_apex))
        y_end = min(Hs, y1 + 3)
        span = float(max(1, y_end - 1 - y0))
        for ry in range(y0, y_end):
            t_y = float(ry - y0) / span
            rx = int(round(r_tip + (r_base - r_tip) * (t_y ** 0.85)))
            out[ry, max(0, cx_r - rx):min(Ws, cx_r + rx + 1)] = 1
    return out


def _trim_ghost_halo_fringes(
    ordered_masks: list[np.ndarray],
    center_roi: np.ndarray,
    min_diff_px: int,
    ppm: float,
    skip_l1: bool = False,
) -> list[np.ndarray]:
    """Snap thin <=1.7mm stair-stepped anti-aliased ghost fringes on rear sheets cleanly behind sharper foreground silhouettes."""
    if len(ordered_masks) < 3:
        return ordered_masks
    ppm_f = max(float(ppm), 1e-6)
    r_fr = max(3, int(round(0.85 * ppm_f)))
    k_fr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_fr + 1, 2 * r_fr + 1))
    r_rec = max(1, int(round(0.35 * ppm_f)))
    k_rec = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rec + 1, 2 * r_rec + 1))
    r_stub = max(2, int(round(0.55 * ppm_f)))
    k_stub = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_stub + 1, 2 * r_stub + 1))
    min_hole_px2 = max(16, int(round(12.0 * ppm_f * ppm_f)))
    out = [m.copy() for m in ordered_masks]
    start_k = 2 if skip_l1 else 1
    for k in range(len(out) - 2, start_k - 1, -1):
        prev_m = out[k - 1]
        cur_m = out[k]
        fg_m = out[k + 1]
        diff = cur_m & (~fg_m)
        if not diff.any():
            continue
        # Keep all genuine wide receding depth planes (clouds, mountains, midground trees) while dropping
        # thin <=1.7mm anti-aliased double-exposure rims and any <=1.1mm overshot tail stubs.
        # Opening (real_diff | fg_m) before masking to diff avoids carving seam pinholes along fg_m while
        # leaving fg_m's pointed foreground silhouettes 100% untouched.
        seed = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, k_fr) > 0
        if seed.any():
            real_diff = (cv2.dilate(seed.astype(np.uint8), k_rec) > 0) & diff
            real_diff = (cv2.morphologyEx(
                (real_diff | fg_m).astype(np.uint8), cv2.MORPH_OPEN, k_stub,
                borderType=cv2.BORDER_CONSTANT, borderValue=1,
            ) > 0) & diff
        else:
            real_diff = np.zeros_like(diff, dtype=bool)
        cand = _keep_rim_connected((real_diff | fg_m) & prev_m)
        holes_c = binary_fill_holes(cand) & (~cand) & prev_m
        if holes_c.any():
            nh, cch, sth, _ = cv2.connectedComponentsWithStats(holes_c.astype(np.uint8), connectivity=8)
            for lbl in range(1, nh):
                if int(sth[lbl, cv2.CC_STAT_AREA]) < min_hole_px2:
                    cand[cch == lbl] = True
        cand = _heal_pinched_tips(cand, prev_m, ppm_f)
        if (fg_m & (~cand)).any():
            cand = _heal_pinched_tips(_keep_rim_connected((cand | fg_m) & prev_m), prev_m, ppm_f)
        else:
            cand = _keep_rim_connected(cand & prev_m)
        d_prev = int(((prev_m ^ cand) & center_roi).sum())
        d_next = int(((cand ^ fg_m) & center_roi).sum())
        if d_prev >= min_diff_px and d_next >= min_diff_px:
            out[k] = cand
    return out


def _snap_score_valley(score_inner: np.ndarray, lo: float, hi: float) -> float:
    """Snap a threshold to the deepest local minimum of the 100-bin score histogram inside [lo, hi]."""
    if hi <= lo + 1e-4:
        return float(lo)
    hist, edges = np.histogram(score_inner, bins=100, range=(0.0, 1.0))
    k1 = np.array([0.25, 0.50, 0.25], dtype=np.float32)
    h_sm = np.convolve(np.pad(hist.astype(np.float32), 1, mode="edge"), k1, mode="valid")
    mids = 0.5 * (edges[:-1] + edges[1:])
    in_rng = (mids >= lo) & (mids <= hi)
    if not in_rng.any():
        return float(0.5 * (lo + hi))
    idxs = np.where(in_rng)[0]
    return float(mids[idxs[int(np.argmin(h_sm[idxs]))]])


def _distinct_thresholds(
    score_inner: np.ndarray,
    k_cut: int,
    upper_score: np.ndarray | None = None,
) -> np.ndarray:
    """Compute k_cut strictly increasing valley-snapped thresholds isolating bright focal highlights and clean tonal strata."""
    hist, edges = np.histogram(score_inner, bins=100, range=(0.0, 1.0))
    k1 = np.array([0.20, 0.60, 0.20], dtype=np.float32)
    h_sm = np.convolve(np.pad(hist.astype(np.float32), 1, mode="edge"), k1, mode="valid")
    mids = 0.5 * (edges[:-1] + edges[1:])

    def _valley_snap(target: float, lo: float, hi: float) -> float:
        lo_c = max(0.02, float(lo))
        hi_c = min(0.95, float(hi))
        if hi_c <= lo_c + 1e-4:
            return float(np.clip(target, 0.02, 0.95))
        in_rng = (mids >= lo_c) & (mids <= hi_c)
        if not in_rng.any():
            return float(np.clip(target, lo_c, hi_c))
        idxs = np.where(in_rng)[0]
        best_i = idxs[int(np.argmin(h_sm[idxs]))]
        t_idx = int(np.clip(np.searchsorted(mids, target), 0, len(mids) - 1))
        if h_sm[best_i] <= 0.88 * max(float(h_sm[t_idx]), 1.0):
            return float(mids[best_i])
        return float(np.clip(target, lo_c, hi_c))

    q005 = float(np.quantile(score_inner, 0.005))
    q03 = float(np.quantile(score_inner, 0.03))
    q08 = float(np.quantile(score_inner, 0.08))
    q25 = float(np.quantile(score_inner, 0.25))
    q88 = float(np.quantile(score_inner, 0.88))

    # Highlight-anchored path: isolate the brightest luminous mode (full moon, crescent moon, or bright upper glow)
    # by snapping t_moon into the FIRST real histogram valley right above the highlight mode so moons never fuse into horizon snow!
    if k_cut >= 3 and q005 < 0.085 and q03 < 0.14 and q25 > 0.20:
        b_idxs = np.where((mids >= max(0.0, q005 - 0.008)) & (mids <= min(0.095, q005 + 0.025)))[0]
        p0 = float(mids[b_idxs[int(np.argmax(h_sm[b_idxs]))]]) if len(b_idxs) else q005
        p0_idx = int(np.clip(np.searchsorted(mids, p0), 0, len(mids) - 1))
        peak_h = max(float(h_sm[p0_idx]), 1.0)
        search_lo = max(0.045, p0 + 0.015)
        search_hi = min(0.135, max(p0 + 0.055, q08 + 0.03))
        v_idxs = np.where((mids >= search_lo) & (mids <= search_hi))[0]
        t_moon = min(0.135, max(0.045, q08 + 0.035))
        if len(v_idxs) >= 2:
            found_early = False
            for vi in v_idxs:
                if 0 < vi < len(h_sm) - 1:
                    if h_sm[vi] <= h_sm[vi - 1] and h_sm[vi] <= h_sm[vi + 1] and h_sm[vi] < 0.68 * peak_h:
                        t_moon = float(mids[vi])
                        found_early = True
                        break
            if not found_early:
                t_moon = float(mids[v_idxs[int(np.argmin(h_sm[v_idxs]))]])

        glow_lo = max(t_moon + 0.12, 0.22)
        glow_hi = min(0.36, max(glow_lo + 0.06, q25 + 0.08))
        t_glow = _valley_snap(0.5 * (glow_lo + glow_hi), glow_lo, glow_hi)
        hi_cap = min(0.91 if q88 >= 0.88 else 0.86, q88)
        hi_lo = max(t_glow + 0.28, min(0.86 if q88 >= 0.88 else 0.76, hi_cap - (0.045 if q88 >= 0.88 else 0.07)))
        hi_top = _valley_snap(0.5 * (hi_lo + hi_cap), hi_lo, max(hi_lo, hi_cap))
        if k_cut == 3:
            merged = [t_moon, 0.5 * (t_glow + hi_top), hi_top]
        elif k_cut == 4:
            merged = [t_moon, t_glow, 0.52 * t_glow + 0.48 * hi_top, hi_top]
        else:
            # Spread remaining k_cut - 2 thresholds along exponential Beer-Lambert transmittance steps
            mid_lo = max(t_glow + 0.12, float(np.quantile(score_inner, 0.34)))
            s_lin = np.linspace(0.0, 1.0, k_cut - 2)
            s_bl = (1.0 - np.exp(-1.15 * s_lin)) / float(1.0 - np.exp(-1.15))
            tail_q = mid_lo + (hi_top - mid_lo) * s_bl
            merged = [t_moon, t_glow] + [float(v) for v in tail_q]
        # Snap every interior threshold cleanly into its local histogram valley without slicing uniform silhouettes
        min_step = min(0.055, max(0.025, (hi_top - t_glow) / float(max(k_cut - 2, 1)))) if k_cut >= 6 else 0.055
        out = [merged[0]]
        for i in range(1, len(merged)):
            is_last = (i == len(merged) - 1)
            snap_r = 0.025 if is_last else 0.045
            lo_s = max(out[-1] + min_step, merged[i] - snap_r)
            hi_s = min(
                hi_top if (not is_last) else min(0.93, hi_cap + 0.02),
                merged[i] + snap_r,
                (merged[i + 1] - 0.4 * min_step) if (not is_last) else (merged[i] + snap_r),
            )
            v = _valley_snap(merged[i], lo_s, hi_s)
            if v - out[-1] < min_step:
                v = out[-1] + min_step
            out.append(min(v, hi_top if (k_cut >= 6 and i < len(merged) - 1) else 0.94))
        return np.array(out, dtype=np.float32)

    q_pts = np.linspace(0.10, 0.86, k_cut)
    q_vals = np.quantile(score_inner, q_pts).astype(np.float64)
    lo = float(np.quantile(score_inner, 0.08))
    hi = float(np.quantile(score_inner, 0.90))
    if hi - lo < 0.05:
        lo, hi = float(score_inner.min()), float(score_inner.max())
    u_vals = np.linspace(lo, max(lo + 0.04, hi - 0.02), k_cut)

    # Blend quantiles with uniform grid whenever adjacent quantiles collapse, then snap into local histogram valleys
    raw = []
    min_gap = max(0.035, (hi - lo) / float(max(k_cut + 2, 4)) * 0.55)
    # Preserve gentle upper-half luminance contrast (e.g. sunlit water ripples / soft clouds) on L01 instead of
    # clipping the entire upper 40% to z=0 when bright upper bands carry real tonal structure below q(0.25).
    anchor_upper_t0: float | None = None
    if upper_score is not None and k_cut >= 4 and upper_score.size >= 100:
        up_q15, up_q44, up_q85 = np.quantile(upper_score, [0.15, 0.44, 0.85])
        if float(up_q15) < 0.08 and (float(up_q85) - float(up_q15)) >= 0.04 and float(up_q85) <= 0.22:
            anchor_upper_t0 = float(np.clip(up_q44, 0.052, 0.066))
    for i in range(k_cut):
        v = anchor_upper_t0 if (i == 0 and anchor_upper_t0 is not None) else float(q_vals[i])
        if raw and (v - raw[-1]) < min_gap:
            v = max(float(u_vals[i]), raw[-1] + min_gap)
        raw.append(min(v, 0.95))
    out = []
    for i, rv in enumerate(raw):
        if i == 0 and anchor_upper_t0 is not None:
            lo_s = max(0.045, rv - 0.008)
            hi_s = min(0.072, rv + 0.008)
        else:
            lo_s = max((out[-1] + min_gap) if out else 0.03, rv - 0.045)
            hi_s = min(0.95, rv + 0.045, (raw[i + 1] - 0.5 * min_gap) if (i + 1 < len(raw)) else (rv + 0.045))
        v = _valley_snap(rv, lo_s, hi_s)
        if out and (v - out[-1]) < min_gap:
            v = out[-1] + min_gap
        out.append(min(v, 0.95))
    return np.array(out, dtype=np.float32)


def _connect_components_mst(
    mask_bool: np.ndarray,
    env_mask: np.ndarray,
    rim_mask: np.ndarray,
    bridge_w_px: int,
    ppm: float,
    min_comp_mm2: float = 4.0,
    prefer_env_only: bool = False,
) -> np.ndarray:
    """Connect every significant component of mask_bool to rim_mask via shortest Prim-MST sturdy bridges."""
    H, W = mask_bool.shape
    conn = _keep_rim_connected(mask_bool | rim_mask)
    rem = mask_bool & (~conn)
    if not rem.any():
        return conn
    min_c_px = max(16, int(round(float(min_comp_mm2) * float(ppm) * float(ppm))))
    n_c, cc_c, st_c, _ = cv2.connectedComponentsWithStats(rem.astype(np.uint8), connectivity=8)
    remaining = [
        (int(st_c[lbl, cv2.CC_STAT_AREA]), cc_c == lbl)
        for lbl in range(1, n_c)
        if int(st_c[lbl, cv2.CC_STAT_AREA]) >= min_c_px
    ]
    bw = max(5, int(bridge_w_px))
    while remaining:
        target_conn = (conn & env_mask & (~rim_mask)) if prefer_env_only else conn
        if not target_conn.any():
            target_conn = conn
        dist_c, idx_c = distance_transform_edt(~target_conn, return_indices=True)
        best_i = -1
        best_d = 1e9
        best_pts = None
        for i, (_area, cm) in enumerate(remaining):
            ys, xs = np.where(cm)
            dv = dist_c[ys, xs]
            k_min = int(np.argmin(dv))
            d_min = float(dv[k_min])
            if d_min < best_d:
                best_d = d_min
                best_i = i
                y1, x1 = int(ys[k_min]), int(xs[k_min])
                y2, x2 = int(idx_c[0, y1, x1]), int(idx_c[1, y1, x1])
                best_pts = (x1, y1, x2, y2)
        if best_i < 0 or best_pts is None:
            break
        _, cm = remaining.pop(best_i)
        x1, y1, x2, y2 = best_pts
        tab = np.zeros((H, W), dtype=np.uint8)
        cv2.line(tab, (x1, y1), (x2, y2), 1, thickness=bw)
        cv2.circle(tab, (x1, y1), bw // 2, 1, -1)
        cv2.circle(tab, (x2, y2), bw // 2, 1, -1)
        tab_b = tab > 0
        cand_env = conn | cm | (tab_b & env_mask)
        merged_env = _keep_rim_connected(cand_env)
        if int((merged_env & cm).sum()) >= int(0.8 * int(cm.sum())):
            conn = merged_env
        else:
            conn = _keep_rim_connected(conn | cm | tab_b)
    return conn


def _decompose_light_bg_subject(
    fitted_rgb: np.ndarray,
    score: np.ndarray,
    gray_s: np.ndarray,
    K: int,
    pad_px: int,
    rim_in: int,
    ppm_eff: float,
    in_w_mm: float,
    in_h_mm: float,
) -> list[np.ndarray] | None:
    """Compile a grounded backlit cameo + multi-strata tonal relief LED stack for centered light-bg illustrations."""
    Hi, Wi = gray_s.shape
    H, W = Hi + 2 * pad_px, Wi + 2 * pad_px
    border_g = np.concatenate([gray_s[0, :], gray_s[-1, :], gray_s[:, 0], gray_s[:, -1]])
    if float(np.median(border_g)) < 0.65:
        return None
    bg_score = 1.0 - float(np.median(border_g))

    lab = cv2.cvtColor(fitted_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    border_lab = np.vstack([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])
    bg_lab = np.median(border_lab, axis=0)
    dist_bg = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

    # Require genuine foreground subject contrast (keeps solid white/gray/flat inputs untouched, while permitting
    # cuttable centered subjects down to ~16 mm^2 / fg_frac >= 0.0015!)
    fg_raw = (dist_bg >= 8.0) | (score >= bg_score + 0.05)
    r_cl = max(2, int(round(0.9 * ppm_eff)))
    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl + 1, 2 * r_cl + 1))
    fg_in = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_CLOSE, k_cl) > 0
    fg_in = cv2.morphologyEx(fg_in.astype(np.uint8), cv2.MORPH_OPEN, k_cl) > 0
    fg_in = binary_fill_holes(fg_in)
    fg_frac = float(fg_in.mean())
    if fg_frac < 0.0015 or fg_frac > 0.88:
        return None

    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(fg_in.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return None
    max_a = int(st[1:, cv2.CC_STAT_AREA].max())
    if max_a < max(64, int(round(16.0 * ppm_eff * ppm_eff))):
        return None
    fg_keep = np.zeros_like(fg_in, dtype=bool)
    for lbl in range(1, n_cc):
        if int(st[lbl, cv2.CC_STAT_AREA]) >= max(40, int(0.015 * max_a)):
            fg_keep |= (cc == lbl)
    if float(np.quantile(dist_bg[fg_keep], 0.85)) < 10.0 and float(np.quantile(score[fg_keep], 0.85) - bg_score) < 0.08:
        return None

    # Gently denoise flat-color illustration tones so JPEG dithering never speckles mid-tone faces/panels
    gray_clean = cv2.bilateralFilter(cv2.cvtColor(fitted_rgb, cv2.COLOR_RGB2GRAY), 9, 28, 18).astype(np.float32) / 255.0
    score_clean = 1.0 - gray_clean

    fg_full = np.zeros((H, W), dtype=bool)
    fg_full[pad_px:pad_px + Hi, pad_px:pad_px + Wi] = fg_keep
    sc_full = np.zeros((H, W), dtype=np.float32)
    sc_full[pad_px:pad_px + Hi, pad_px:pad_px + Wi] = score_clean
    rim_mask = np.ones((H, W), dtype=bool)
    rim_mask[pad_px + rim_in:H - pad_px - rim_in, pad_px + rim_in:W - pad_px - rim_in] = False

    # Gentle curved bottom horizon grounding connects the lowest subject silhouette cleanly to the perimeter rim
    ys_fg, xs_fg = np.where(fg_full)
    y_bot_fg = int(ys_fg.max())
    subj_min_dim = min(int(ys_fg.max() - ys_fg.min() + 1), int(xs_fg.max() - xs_fg.min() + 1))
    yy, xx = np.mgrid[0:H, 0:W]
    x_norm = (xx.astype(np.float32) - 0.5 * float(W - 1)) / max(1.0, 0.5 * float(Wi))
    y_min_hor = pad_px + int(round(0.76 * Hi))
    y_horizon = np.maximum(
        float(y_min_hor),
        float(y_bot_fg - int(round(2.0 * ppm_eff))) + float(max(8.0, 0.08 * Hi)) * (x_norm ** 2),
    )
    horizon_mask = (yy >= y_horizon) & (~rim_mask)

    ground_w = min(
        max(12, int(round(5.0 * ppm_eff))),
        max(int(round(2.6 * ppm_eff)), int(round(0.65 * float(subj_min_dim)))),
    )
    m_subj = _connect_components_mst(
        fg_full | horizon_mask,
        np.ones((H, W), dtype=bool),
        rim_mask,
        ground_w,
        ppm_eff,
        min_comp_mm2=4.0,
    )
    r_fil = max(3, int(round(1.6 * ppm_eff)))
    k_fil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_fil + 1, 2 * r_fil + 1))
    m_subj = cv2.morphologyEx(
        m_subj.astype(np.uint8), cv2.MORPH_CLOSE, k_fil,
        borderType=cv2.BORDER_CONSTANT, borderValue=1,
    ) > 0
    m_subj = _heal_pinched_tips(_keep_rim_connected(m_subj), np.ones((H, W), dtype=bool), ppm_eff)
    bridges_only = m_subj & (~fg_full)

    # Soft backlit glowing aura vignette framing the subject above the curved horizon
    dist_fg_mm = distance_transform_edt(~fg_full) / float(ppm_eff)
    max_bg_d = float(dist_fg_mm[(~rim_mask) & (~horizon_mask)].max()) if ((~rim_mask) & (~horizon_mask)).any() else 8.0
    scale_dim = min(float(in_w_mm), float(in_h_mm)) / 140.0
    r_aura = min(max_bg_d * 0.45, max(4.5, 9.0 * scale_dim))
    m_aura = _keep_rim_connected((dist_fg_mm >= r_aura) | horizon_mask | rim_mask)
    m_aura = _heal_pinched_tips(m_aura, np.ones((H, W), dtype=bool), ppm_eff)

    min_diff = max(140, int(0.005 * Hi * Wi))
    masks: list[np.ndarray] = [np.ones((H, W), dtype=bool)]
    if int((m_aura ^ masks[-1]).sum()) >= min_diff and int((~m_aura).sum()) >= min_diff:
        masks.append(m_aura)
    if int((m_subj ^ masks[-1]).sum()) >= min_diff:
        masks.append(m_subj)

    # Spread interior tonal relief strata strictly across darker features inside fg_full (skipping uniform light body
    # and snapping each threshold to the nearest local histogram valley so flat color regions never speckle!)
    fg_sc = score_clean[fg_keep]
    hist_fg, bin_edges = np.histogram(fg_sc, bins=64, range=(0.0, 1.0))
    hist_sm = np.convolve(np.pad(hist_fg.astype(np.float32), 2, mode="edge"), [0.15, 0.2, 0.3, 0.2, 0.15], mode="valid")
    bin_mids = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    def _snap_valley(tv_in: float) -> float:
        idx0 = int(np.clip(np.searchsorted(bin_mids, tv_in), 0, len(bin_mids) - 1))
        lo_i = max(1, idx0 - 4)
        hi_i = min(len(bin_mids) - 1, idx0 + 5)
        best_i = lo_i + int(np.argmin(hist_sm[lo_i:hi_i]))
        return float(bin_mids[best_i])

    s_body = float(np.quantile(fg_sc, 0.25))
    s_dark_pool = fg_sc[fg_sc >= s_body + 0.05]
    n_rem = max(1, int(K) - (len(masks) - 1))
    t_cands: list[float] = []
    if len(s_dark_pool) >= max(64, int(0.08 * len(fg_sc))):
        qs = np.linspace(0.14, 0.86, n_rem) if n_rem > 1 else np.array([0.35])
        raw_t = [_snap_valley(float(np.quantile(s_dark_pool, q))) for q in qs]
        for tv in raw_t:
            if not t_cands or (tv - t_cands[-1]) >= 0.055:
                t_cands.append(tv)
            else:
                nxt = _snap_valley(t_cands[-1] + 0.06)
                if nxt > t_cands[-1] + 0.03 and nxt <= float(np.quantile(s_dark_pool, 0.94)) + 0.02:
                    t_cands.append(nxt)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    in_bridge_w = max(6, int(round(2.3 * ppm_eff)))
    r_sh = max(2, int(round(1.6 * ppm_eff)))
    k_sh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sh + 1, 2 * r_sh + 1))
    fg_shell = fg_full & (~(cv2.erode(fg_full.astype(np.uint8), k_sh) > 0))
    min_feat_px = max(80, int(round(5.0 * ppm_eff * ppm_eff)))
    min_hole_px = max(16, int(round(5.5 * ppm_eff * ppm_eff)))
    prev_s = m_subj
    for idx_s, tv in enumerate(t_cands):
        if len(masks) >= int(K) + 1:
            break
        feat = fg_full & (sc_full >= tv)
        feat = cv2.morphologyEx(feat.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
        feat = cv2.morphologyEx(feat.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
        if int(feat.sum()) < min_feat_px:
            continue
        seed_m = (feat | fg_shell | bridges_only) if idx_s == 0 else (feat | horizon_mask)
        comp_min_mm2 = 9.0 if idx_s == 0 else 12.0
        cand = _connect_components_mst(
            seed_m, prev_s, rim_mask, in_bridge_w, ppm_eff,
            min_comp_mm2=comp_min_mm2, prefer_env_only=True,
        )
        holes_c = binary_fill_holes(cand) & (~cand)
        if holes_c.any():
            nh, cch, sth, _ = cv2.connectedComponentsWithStats(holes_c.astype(np.uint8), connectivity=8)
            for lbl_h in range(1, nh):
                if int(sth[lbl_h, cv2.CC_STAT_AREA]) < min_hole_px:
                    cand[cch == lbl_h] = True
        cand = _heal_pinched_tips(_keep_rim_connected(cand), prev_s, ppm_eff)
        if int((cand ^ prev_s).sum()) >= min_diff and int((cand & fg_full).sum()) >= min_feat_px:
            masks.append(cand)
            prev_s = cand

    # For low-contrast/flat-tone centered illustrations that yielded < min(K+1, 4) sheets, insert a second soft
    # outer glowing halo step behind m_aura so every centered white-bg subject gets rich multi-layer backlit depth
    if len(masks) < min(int(K) + 1, 4) and max_bg_d > r_aura + 3.5:
        r_outer = min(max_bg_d * 0.72, r_aura + max(4.0, 5.5 * scale_dim))
        m_outer = _keep_rim_connected((dist_fg_mm >= r_outer) | horizon_mask | rim_mask)
        m_outer = _heal_pinched_tips(m_outer, np.ones((H, W), dtype=bool), ppm_eff)
        if int((m_outer ^ masks[0]).sum()) >= min_diff and int((m_outer ^ masks[1]).sum()) >= min_diff:
            masks.insert(1, m_outer)

    return masks if len(masks) >= 3 else None


def _build_isoluminant_scalar_field(
    fitted_rgb: np.ndarray,
    K: int,
    ppm_eff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build a deterministic depth-ordered scalar field in [0, 1] from CIELAB chromatic contrast for isoluminant art."""
    Hi, Wi = fitted_rgb.shape[:2]
    lab_f = cv2.cvtColor(fitted_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    border_lab = np.vstack([lab_f[0, :], lab_f[-1, :], lab_f[:, 0], lab_f[:, -1]])
    bg_lab = np.median(border_lab, axis=0)
    med_lab = np.median(lab_f.reshape(-1, 3), axis=0)
    dist_b = np.linalg.norm(lab_f - bg_lab[None, None, :], axis=2)
    dist_m = np.linalg.norm(lab_f - med_lab[None, None, :], axis=2)
    chrom_fg = (dist_b >= 12.0) | (dist_m >= 12.0)
    min_cc_px = max(36, int(round(4.0 * float(ppm_eff) * float(ppm_eff))))
    if int(chrom_fg.sum()) < min_cc_px or max(float(dist_b.max()), float(dist_m.max())) < 14.0:
        return None
    n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(chrom_fg.astype(np.uint8), connectivity=8)
    if n_cc <= 1 or int(st_cc[1:, cv2.CC_STAT_AREA].max()) < min_cc_px:
        return None

    smooth_rgb = cv2.bilateralFilter(fitted_rgb, 5, 18, 10)
    lab_s = cv2.cvtColor(smooth_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    pts = lab_s.reshape(-1, 3)
    step = max(1, len(pts) // 40000)
    pts_s = pts[::step]
    bins, cnts = np.unique(np.round(pts_s / 6.0).astype(np.int32), axis=0, return_counts=True)
    order = np.argsort(-cnts)
    c_labs: list[np.ndarray] = []
    c_cnts: list[int] = []
    for bi in order:
        cand = bins[bi].astype(np.float32) * 6.0
        cn = int(cnts[bi])
        best_j = -1
        best_d = 16.0
        for j, cl in enumerate(c_labs):
            dj = float(np.linalg.norm(cand - cl))
            if dj < best_d:
                best_d = dj
                best_j = j
        if best_j >= 0:
            tot = c_cnts[best_j] + cn
            c_labs[best_j] = (c_labs[best_j] * c_cnts[best_j] + cand * cn) / float(tot)
            c_cnts[best_j] = tot
        else:
            c_labs.append(cand)
            c_cnts.append(cn)

    min_samp = max(12, int(round(0.002 * float(len(pts_s)))))
    kept_pairs = [(cl, cn) for cl, cn in zip(c_labs, c_cnts) if cn >= min_samp]
    kept_pairs.sort(key=lambda x: x[1], reverse=True)
    max_clusters = max(2, min(int(K) + 1, 7))
    kept_labs = [cl for cl, _ in kept_pairs[:max_clusters]]
    if len(kept_labs) < 2:
        # Smooth continuous chromatic field fallback when no >=2 discrete clusters dominate
        d_hi = max(float(np.percentile(dist_b, 99.5)), 14.0)
        d_norm = np.clip(dist_b / d_hi, 0.0, 1.0).astype(np.float32)
        score_iso = np.clip(0.90 - 0.72 * d_norm, 0.18, 0.90).astype(np.float32)
        gray_iso = np.clip(np.round((1.0 - score_iso) * 255.0), 0, 255).astype(np.uint8)
        thr_iso = np.linspace(0.28, 0.80, max(2, min(int(K), 5)), dtype=np.float32)
        return gray_iso, score_iso, thr_iso

    ctrs = np.stack(kept_labs, axis=0).astype(np.float32)
    d_all = np.linalg.norm(pts[:, None, :] - ctrs[None, :, :], axis=2)
    lbl_map = np.argmin(d_all, axis=1).reshape(Hi, Wi)

    border_lbls = np.concatenate([lbl_map[0, :], lbl_map[-1, :], lbl_map[:, 0], lbl_map[:, -1]])
    b_counts = np.bincount(border_lbls, minlength=len(kept_labs)).astype(np.float64)
    b_fracs = b_counts / max(1.0, float(len(border_lbls)))
    outer_cid = int(np.argmax(b_counts))
    dist_from_outer = distance_transform_edt(lbl_map != outer_cid)

    rank_rows = []
    for cid in range(len(kept_labs)):
        cm_i = lbl_map == cid
        mean_do = float(dist_from_outer[cm_i].mean()) if cm_i.any() else 0.0
        lab_db = float(np.linalg.norm(ctrs[cid] - ctrs[outer_cid]))
        hue_ang = float(np.arctan2(float(ctrs[cid, 2]), float(ctrs[cid, 1])))
        key = (
            0 if cid == outer_cid else 1,
            -b_fracs[cid] if b_fracs[cid] >= 0.08 else 0.0,
            mean_do,
            lab_db,
            hue_ang,
        )
        rank_rows.append((key, cid))
    rank_rows.sort(key=lambda x: x[0])
    sorted_cids = [cid for _, cid in rank_rows]

    # Map outermost border color -> highest score (solid rim = 0.90) down to innermost -> lowest score (brightest glow = 0.18)
    n_lvls = len(sorted_cids)
    score_levels = np.linspace(0.90, 0.18, n_lvls, dtype=np.float32)
    score_iso = np.empty((Hi, Wi), dtype=np.float32)
    for rank_i, cid in enumerate(sorted_cids):
        score_iso[lbl_map == cid] = score_levels[rank_i]
    gray_iso = np.clip(np.round((1.0 - score_iso) * 255.0), 0, 255).astype(np.uint8)
    # Exact midpoints between adjacent discrete score strata (ascending from brightest window cut to outermost cut)
    thr_iso = np.array(
        [0.5 * (float(score_levels[i]) + float(score_levels[i - 1])) for i in range(n_lvls - 1, 0, -1)],
        dtype=np.float32,
    )
    return gray_iso, score_iso, thr_iso


def _decompose_dark_bg_small_subject(
    fitted_rgb: np.ndarray,
    gray_s: np.ndarray,
    pad_px: int,
    rim_in: int,
    ppm_eff: float,
    in_w_mm: float,
    in_h_mm: float,
) -> list[np.ndarray] | None:
    """Compile a crisp backlit window + outer glow step for small high-contrast subjects on dark/mid backgrounds."""
    Hi, Wi = gray_s.shape
    H, W = Hi + 2 * pad_px, Wi + 2 * pad_px
    lab = cv2.cvtColor(fitted_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    border_lab = np.vstack([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])
    bg_lab = np.median(border_lab, axis=0)
    dist_bg = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

    fg_raw = dist_bg >= 12.0
    r_cl = max(2, int(round(0.9 * ppm_eff)))
    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl + 1, 2 * r_cl + 1))
    fg_in = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_CLOSE, k_cl) > 0
    fg_in = cv2.morphologyEx(fg_in.astype(np.uint8), cv2.MORPH_OPEN, k_cl) > 0
    fg_in = binary_fill_holes(fg_in)
    fg_frac = float(fg_in.mean())
    if fg_frac < 0.0015 or fg_frac > 0.85:
        return None
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(fg_in.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return None
    max_a = int(st[1:, cv2.CC_STAT_AREA].max())
    if max_a < max(64, int(round(16.0 * ppm_eff * ppm_eff))):
        return None
    fg_keep = np.zeros_like(fg_in, dtype=bool)
    for lbl in range(1, n_cc):
        if int(st[lbl, cv2.CC_STAT_AREA]) >= max(40, int(0.015 * max_a)):
            fg_keep |= (cc == lbl)

    fg_full = np.zeros((H, W), dtype=bool)
    fg_full[pad_px:pad_px + Hi, pad_px:pad_px + Wi] = fg_keep
    rim_mask = np.ones((H, W), dtype=bool)
    rim_mask[pad_px + rim_in:H - pad_px - rim_in, pad_px + rim_in:W - pad_px - rim_in] = False

    m_win = _keep_rim_connected((~fg_full) | rim_mask)
    m_win = _heal_pinched_tips(m_win, np.ones((H, W), dtype=bool), ppm_eff)
    dist_fg_mm = distance_transform_edt(~fg_full) / float(ppm_eff)
    scale_dim = min(float(in_w_mm), float(in_h_mm)) / 140.0
    r_aura = max(4.5, 9.0 * scale_dim)
    m_halo = _keep_rim_connected((dist_fg_mm >= r_aura) | rim_mask)
    m_halo = _heal_pinched_tips(m_halo, m_win, ppm_eff)

    masks: list[np.ndarray] = [np.ones((H, W), dtype=bool)]
    if int((m_win ^ masks[-1]).sum()) >= max(64, int(round(16.0 * ppm_eff * ppm_eff))):
        masks.append(m_win)
    if int((m_halo ^ masks[-1]).sum()) >= max(140, int(0.005 * Hi * Wi)):
        masks.append(m_halo)
    return masks if len(masks) >= 3 else None


def _is_uncraftable_high_freq_led(fitted_rgb: np.ndarray, ppm_eff: float) -> bool:
    """Return True if fitted_rgb consists of uncraftable sub-millimeter micro-stripes/noise destroyed by 0.65mm blade width."""
    Hi, Wi = fitted_rgb.shape[:2]
    if Hi < 8 or Wi < 8:
        return False
    lab = cv2.cvtColor(fitted_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    sigma_px = max(1.0, 0.65 * float(ppm_eff))
    lab_blur = cv2.GaussianBlur(lab, (0, 0), sigmaX=sigma_px)
    self_blur_de = float(np.sqrt(np.sum((lab - lab_blur) ** 2, axis=2)).mean())
    if self_blur_de < 18.0:
        return False
    dh = np.sqrt(np.sum((lab[:, 1:] - lab[:, :-1]) ** 2, axis=2))
    dv = np.sqrt(np.sum((lab[1:, :] - lab[:-1, :]) ** 2, axis=2))
    n_edges = max(1, int(dh.size + dv.size))
    micro_tv_de = float(dh.sum() + dv.sum()) / float(n_edges)
    hf_edge_frac = float((dh > 30.0).sum() + (dv > 30.0).sum()) / float(n_edges)
    return bool(micro_tv_de >= 10.0 or hf_edge_frac >= 0.12)


def decompose_led_lightbox_v2(img_rgb, outer_w_mm=203.2, outer_h_mm=203.2,
                              max_interior_layers=5, pad_mm=5.0, ppm=5.0,
                              paper_hex="#FAF7F0", depth=None, depth_weight=0.28):
    """Decompose an image into pure monochrome LED luminance strata (no framing, foam, or preview rendering)."""
    in_w_mm = outer_w_mm - 2.0 * pad_mm
    in_h_mm = outer_h_mm - 2.0 * pad_mm
    fitted_rgb = fit_image_to_interior(img_rgb, in_w_mm, in_h_mm, ppm=ppm)

    ppm_eff = float(ppm)
    if _is_uncraftable_high_freq_led(fitted_rgb, ppm_eff):
        raise ValueError(
            "Uploaded image contains extreme sub-millimeter noise or micro-patterns that cannot be cut cleanly "
            "for an LED lightbox at this size."
        )
    pad_px = max(4, int(round(pad_mm * ppm_eff)))
    Hi, Wi = fitted_rgb.shape[:2]
    H, W = Hi + 2 * pad_px, Wi + 2 * pad_px

    K = max(2, min(11, int(max_interior_layers)))
    gray = cv2.cvtColor(fitted_rgb, cv2.COLOR_RGB2GRAY)
    g_p01, g_p99 = np.percentile(gray, [1, 99])
    g_span = float(g_p99 - g_p01)
    g_std = float(gray.std())
    g_full = float(int(gray.max()) - int(gray.min()))
    is_isoluminant = bool(g_span < 12.0 and g_std < 3.5 and g_full < 28.0)
    iso_thresholds = None
    if is_isoluminant:
        iso_res = _build_isoluminant_scalar_field(fitted_rgb, K=K, ppm_eff=ppm_eff)
        if iso_res is None:
            raise ValueError(
                "Uploaded artwork has insufficient tonal or color contrast to cut an LED lightbox."
            )
        gray, score, iso_thresholds = iso_res
        gray_s = (1.0 - score).astype(np.float32)
    else:
        if depth is None:
            # Edge-preserving two-pass bilateral + interior speckle conditioning before luminance slicing
            gray_s = _precondition_led_luminance(gray, ppm_eff)
            score = 1.0 - gray_s
            # Anti-welding for bright diagonal sky/water sunbeam gradients in the upper half:
            # only activate when >=2 bright sunbeam shafts enter from the top band (never touching a
            # single circular full moon like wolf_moon_led, dark foreground silhouettes, or roof beams).
            y_norm = np.linspace(0.0, 1.0, Hi, dtype=np.float32)[:, None]
            up_w = np.clip((0.62 - y_norm) / 0.22, 0.0, 1.0).astype(np.float32)
            bright_sun = (score < 0.26) & (y_norm < 0.60)
            top_band = (score < 0.24) & (y_norm < 0.28)
            n_sh, _, st_sh, _ = cv2.connectedComponentsWithStats(top_band.astype(np.uint8), connectivity=8)
            min_sh_px = max(64, int(round(20.0 * ppm_eff * ppm_eff)))
            n_top_shafts = sum(
                1 for lb in range(1, n_sh)
                if int(st_sh[lb, cv2.CC_STAT_AREA]) >= min_sh_px and int(st_sh[lb, cv2.CC_STAT_TOP]) <= int(0.10 * Hi)
            )
            if n_top_shafts >= 2 and int(bright_sun.sum()) >= max(32, int(0.005 * Hi * Wi)):
                span_px = max(9, int(round(min(0.38 * Wi, 56.0 * ppm_eff))) | 1)
                k_hbeam = np.ones((1, span_px), dtype=np.uint8)
                # Grayscale horizontal opening removes narrow high-score (darker) inter-beam water/sky bars
                # at EVERY luminance level across the upper half while preserving wide silhouettes & dark foregrounds!
                score_hopen = cv2.morphologyEx(score, cv2.MORPH_OPEN, k_hbeam)
                score_hopen = cv2.GaussianBlur(
                    score_hopen, (0, 0), sigmaX=max(2.0, 1.4 * ppm_eff), sigmaY=max(1.5, 0.9 * ppm_eff)
                )
                dark_protect = np.clip((0.65 - score) / 0.18, 0.0, 1.0)
                bar_alpha = np.clip(up_w * dark_protect, 0.0, 1.0)
                score = np.minimum(
                    score,
                    np.clip(score * (1.0 - bar_alpha) + score_hopen * bar_alpha, 0.0, 1.0),
                ).astype(np.float32)
            # Minimal vertical tie-breaker on high-contrast scenes so tall vertical trunks stay uniform top-to-bottom
            mid_gate = (
                np.clip((score - 0.14) / 0.12, 0.0, 1.0)
                * np.clip((0.94 - score) / 0.12, 0.0, 1.0)
            ).astype(np.float32)
            v_bias = 0.015 if g_span >= 100.0 else 0.06
            score = np.clip(score + v_bias * (y_norm - 0.45) * mid_gate, 0.0, 1.0).astype(np.float32)
        else:
            gray_s = _precondition_led_luminance(gray, ppm_eff)
            score = 1.0 - gray_s
            dw = float(np.clip(depth_weight, 0.0, 0.40))
            d_rs = cv2.resize(depth.astype(np.float32), (Wi, Hi), interpolation=cv2.INTER_LINEAR)
            score = (1.0 - dw) * score + dw * np.clip(d_rs, 0.0, 1.0)

    # Compute thresholds strictly on interior (exclude 5% dark image borders so borders never collapse quantiles)
    by = max(4, int(round(Hi * 0.05)))
    bx = max(4, int(round(Wi * 0.05)))
    score_inner = score[by:Hi - by, bx:Wi - bx] if (Hi > 2 * by and Wi > 2 * bx) else score
    up_hi = by + max(8, int(round(0.32 * max(1, Hi - 2 * by))))
    upper_score = score[by:min(Hi - by, up_hi), bx:Wi - bx] if (Hi > 2 * by and Wi > 2 * bx) else None

    thresholds = iso_thresholds if iso_thresholds is not None else _distinct_thresholds(score_inner, K, upper_score=upper_score)
    # Crisp 3x3 detail kernel preserves separated wolf front legs & sharp pine needles (never fuses 7px gaps!)
    k_sm_detail = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # Gentle feature-preserving cloud kernel for upper sky layers (preserves crisp distant ridge pine tips!)
    k_sky_d = max(3, int(round(1.0 * ppm_eff)) | 1)
    k_sky_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sky_d, k_sky_d))
    rim_in = max(6, int(round(4.5 * ppm_eff)))

    # Protect dark printed rectangular source borders while keeping forced interior wall margins strictly recessed
    # behind the canonical front arch aperture wall so zero artificial border strips ever protrude into open glowing sky.
    b_top, b_bot, b_left, b_right = _detect_dark_printed_borders(gray)
    # Neutralize detected printed dark borders (+2px JPEG AA transition) in score before radial sky-glow blurring
    # and thresholding so dark source borders never bleed 2-5px vertical slits into open glowing sky inside L06!
    if (not is_isoluminant) and (b_top > 0 or b_bot > 0 or b_left > 0 or b_right > 0):
        score = score.copy()
        if b_left > 0 and (b_left + 2) < Wi:
            score[:, :b_left + 2] = score[:, b_left + 2:b_left + 3]
        if b_right > 0 and (Wi - b_right - 3) >= 0:
            score[:, Wi - b_right - 2:] = score[:, Wi - b_right - 3:Wi - b_right - 2]
        if b_top > 0 and (b_top + 2) < Hi:
            score[:b_top + 2, :] = score[b_top + 2:b_top + 3, :]
        if b_bot > 0 and (Hi - b_bot - 3) >= 0:
            score[Hi - b_bot - 2:, :] = score[Hi - b_bot - 3:Hi - b_bot - 2, :]
    arch_margin_mm = 7.5 if min(float(in_w_mm), float(in_h_mm)) >= 150.0 else 9.5
    max_rim_arch = max(rim_in, int(np.floor((arch_margin_mm - 0.6) * ppm_eff)))
    max_rim_y = min(max_rim_arch, max(rim_in, int(round(0.10 * Hi))))
    max_rim_x = min(max_rim_arch, max(rim_in, int(round(0.10 * Wi))))
    rim_top = min(max_rim_y, max(rim_in, b_top))
    rim_bot = min(max_rim_y, max(rim_in, b_bot))
    rim_left = min(max_rim_x, max(rim_in, b_left))
    rim_right = min(max_rim_x, max(rim_in, b_right))

    # Precompute tonally uniform dark foreground silhouettes (L* < 28) AND tall vertical framing columns
    # (L* < 64, e.g. birch trunks/coral pillars) strictly inside the non-border interior so mid-tone horizon bands
    # or slight shading never horizontally slice a continuous tree trunk into floating forklift claws.
    dark_obj_cc: np.ndarray | None = None
    dark_obj_meta: list[tuple[int, int, float]] = []
    vert_obj_cc: np.ndarray | None = None
    vert_obj_meta: list[tuple[int, int, float]] = []
    L_src_s: np.ndarray | None = None
    k_obj_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    if not is_isoluminant:
        rgb_bi = cv2.bilateralFilter(fitted_rgb, 7, 24, 14)
        L_src_s = cv2.cvtColor(rgb_bi.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[:, :, 0]
        gx_l = cv2.Sobel(L_src_s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy_l = cv2.Sobel(L_src_s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        gmag_l = np.hypot(gx_l, gy_l)
        inner_art = np.zeros((Hi, Wi), dtype=bool)
        yt_i = max(2, b_top)
        yb_i = Hi - max(2, b_bot)
        xl_i = max(2, b_left)
        xr_i = Wi - max(2, b_right)
        if yb_i > yt_i and xr_i > xl_i:
            inner_art[yt_i:yb_i, xl_i:xr_i] = True
            uni_dark = (L_src_s < 28.0) & inner_art & (gmag_l < 2.2)
            n_dc, dark_obj_cc, st_dc, _ = cv2.connectedComponentsWithStats(uni_dark.astype(np.uint8), connectivity=4)
            min_obj_px = max(120, int(round(12.0 * ppm_eff * ppm_eff)))
            for lb_d in range(1, n_dc):
                a_d = int(st_dc[lb_d, cv2.CC_STAT_AREA])
                if a_d >= min_obj_px:
                    med_l = float(np.median(L_src_s[dark_obj_cc == lb_d]))
                    dark_obj_meta.append((lb_d, a_d, med_l))
            uni_vert = (L_src_s < 64.0) & inner_art & (gmag_l < 2.8)
            n_vc, vert_obj_cc, st_vc, _ = cv2.connectedComponentsWithStats(uni_vert.astype(np.uint8), connectivity=4)
            for lb_v in range(1, n_vc):
                a_v = int(st_vc[lb_v, cv2.CC_STAT_AREA])
                vh = int(st_vc[lb_v, cv2.CC_STAT_HEIGHT])
                vw = int(st_vc[lb_v, cv2.CC_STAT_WIDTH])
                if a_v >= min_obj_px and vh >= int(0.32 * Hi) and vh >= int(1.5 * max(1, vw)):
                    med_v = float(np.median(L_src_s[vert_obj_cc == lb_v]))
                    vert_obj_meta.append((lb_v, a_v, med_v))

    ordered_masks = [np.ones((H, W), dtype=bool)]
    prev_m = ordered_masks[0]
    min_diff_px = max(120, int(0.002 * Hi * Wi)) if is_isoluminant else max(250, int(0.012 * Hi * Wi))
    min_hole_px2_tiny = max(12, int(round(10.0 * ppm_eff * ppm_eff)))
    min_rim_slit_px2 = max(24, int(round(20.0 * ppm_eff * ppm_eff)))
    k_rim_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(round(1.6 * ppm_eff)) | 1),) * 2)
    side_band_w = min(max_rim_x, int(round(0.035 * Wi)))
    rim_x_lo = pad_px + side_band_w
    rim_x_hi = pad_px + Wi - side_band_w
    side_rim_band = np.zeros((H, W), dtype=bool)
    side_rim_band[:, :rim_x_lo] = True
    side_rim_band[:, rim_x_hi:] = True
    rim_slit_px = max(rim_in + 4, int(round(15.0 * ppm_eff)))
    rim_slit_zone = np.ones((H, W), dtype=bool)
    if H > 2 * rim_slit_px and W > 2 * rim_slit_px:
        rim_slit_zone[rim_slit_px:H - rim_slit_px, rim_slit_px:W - rim_slit_px] = False
    bot_moat_zone = np.zeros((H, W), dtype=bool)
    bot_moat_zone[pad_px + int(round(0.85 * Hi)):, :] = True
    score_full = np.ones((H, W), dtype=np.float32)
    score_full[pad_px:pad_px + Hi, pad_px:pad_px + Wi] = score
    prev_rescued_hero: np.ndarray | None = None
    hl_circle = None
    score_sky_eff = score
    yy_i, _ = np.mgrid[0:Hi, 0:Wi]
    # Inner central aperture check prevents flat outer corners from counting as unique silhouette area
    in_c = max(rim_in + 4, int(round(min(Hi, Wi) * 0.12)))
    center_roi = np.zeros((H, W), dtype=bool)
    if Hi > 2 * in_c and Wi > 2 * in_c:
        center_roi[pad_px + in_c:pad_px + Hi - in_c, pad_px + in_c:pad_px + Wi - in_c] = True
    else:
        center_roi[pad_px:pad_px + Hi, pad_px:pad_px + Wi] = True
    roi_px = max(1, int(center_roi.sum()))
    border_med_g = float(np.median(np.concatenate([gray_s[0, :], gray_s[-1, :], gray_s[:, 0], gray_s[:, -1]])))
    rim_mask_full = np.ones((H, W), dtype=bool)
    rim_mask_full[pad_px + rim_top:H - pad_px - rim_bot, pad_px + rim_left:W - pad_px - rim_right] = False
    rescued_l1_base: np.ndarray | None = None
    rescued_l1_lost: np.ndarray | None = None

    t_retry_cap = float(thresholds[-1]) if ((not is_isoluminant) and len(thresholds) >= 3 and float(thresholds[0]) < 0.16) else 0.92
    for idx_t, thresh in enumerate(thresholds):
        t_cur = float(thresh)
        chosen = None
        chosen_rescued_info: tuple[np.ndarray, np.ndarray] | None = None
        chosen_hero_mask: np.ndarray | None = None
        is_highlight_cut = (not is_isoluminant) and (idx_t == 0 and t_cur < 0.16)
        is_sky_layer = (not is_isoluminant) and (not is_highlight_cut) and (idx_t < min(2, max(1, K - 3)))
        for retry in range(6):
            sc_use = score_sky_eff if idx_t in (1, 2) else score
            m_in = (sc_use >= t_cur).astype(np.uint8)
            if (not is_isoluminant) and idx_t == 1:
                # Heal thin-outlined bright anatomical pockets (e.g. pale turtle flipper/neck/belly enclosed on L01)
                # on the primary mid-dark hero tier BEFORE morphological opening ruptures their thin outline!
                m_in = _heal_thin_outlined_interior_pockets(
                    m_in,
                    prev_m[pad_px:pad_px + Hi, pad_px:pad_px + Wi],
                    ppm_eff,
                    rim_bounds=(rim_top, rim_bot, rim_left, rim_right),
                )
            if is_highlight_cut:
                # Preserve exact crisp circular full-moon / focal highlight aperture without cloud-sag distortion
                m_in = cv2.morphologyEx(m_in, cv2.MORPH_CLOSE, k_sm_detail)
                m_in = cv2.morphologyEx(m_in, cv2.MORPH_OPEN, k_sm_detail)
                blob_hl, clean_disk, circ_info = _fit_highlight_disk((m_in == 0).astype(np.uint8), score, ppm_eff)
                if clean_disk is not None and blob_hl is not None:
                    m_in[blob_hl] = 1
                    m_in[clean_disk] = 0
                    hl_circle = circ_info
                    score_sky_eff = _suppress_radial_sky_glow(
                        score, hl_circle, clean_disk, by, blob_hl=blob_hl, ppm=ppm_eff,
                    )
            elif is_sky_layer:
                # Smooth upper-sky cloud sweeps gently while preserving crisp conifer tips along lower mountain ridges
                m_sky = cv2.morphologyEx(m_in, cv2.MORPH_OPEN, k_sky_open)
                if hl_circle is not None and hl_circle[1] < 0.44 * Hi:
                    sky_zone = (yy_i < (hl_circle[1] + 0.90 * hl_circle[2])) & (score < 0.62)
                else:
                    sky_zone = score < 0.54
                m_in = np.where(sky_zone, m_sky, m_in).astype(np.uint8)
                m_in = _preserve_pointed_spires(m_in, k_sm_detail, ppm_eff)
            else:
                # Keep foreground silhouette sheets (idx_t >= 3) clear of dark upper twilight sky above an upper-sky moon
                # BEFORE spire reinforcement so foreground sheets never hang down as a dark 3D cave-overhang shelf
                # above the moon, while dark foreground tree spires rising above cy_h + 0.15*r_h stay pointed!
                if idx_t >= 3 and hl_circle is not None and hl_circle[1] < 0.44 * Hi:
                    _, cy_h, r_h = hl_circle
                    top_sky_zone = (yy_i < (cy_h + 0.15 * r_h)) & (score < 0.80)
                    m_in[top_sky_zone] = 0
                m_in = _preserve_pointed_spires(m_in, k_sm_detail, ppm_eff)
                # Connected-component depth coherence: if a single continuous uniform-dark foreground silhouette
                # (L* < 28, e.g. foreground pine/spire) is >=40% anchored on this foreground sheet, keep the entire
                # dark silhouette unified on this layer instead of slicing its upper crown horizontally!
                if idx_t >= 3 and dark_obj_cc is not None and L_src_s is not None and dark_obj_meta:
                    m_in_b = m_in > 0
                    promoted_fg = np.zeros((Hi, Wi), dtype=bool)
                    for lb_d, a_d, med_l in dark_obj_meta:
                        cm_d = dark_obj_cc == lb_d
                        if float((cm_d & m_in_b).sum()) / float(a_d) >= 0.40:
                            edge_rim = (cv2.dilate(cm_d.astype(np.uint8), k_obj_edge) > 0) & (L_src_s < min(28.0, med_l + 7.0))
                            promoted_fg |= cm_d | edge_rim
                    if promoted_fg.any():
                        m_in[promoted_fg] = 1
            if idx_t >= 1 and vert_obj_cc is not None and L_src_s is not None and vert_obj_meta:
                m_in_b = m_in > 0
                promoted_v = np.zeros((Hi, Wi), dtype=bool)
                for lb_v, a_v, med_v in vert_obj_meta:
                    cm_v = vert_obj_cc == lb_v
                    if float((cm_v & m_in_b).sum()) / float(a_v) >= 0.55:
                        edge_rim = (cv2.dilate(cm_v.astype(np.uint8), k_obj_edge) > 0) & (L_src_s < min(64.0, med_v + 8.0))
                        promoted_v |= cm_v | edge_rim
                if promoted_v.any():
                    m_in[promoted_v] = 1
            # Keep solid clean inner-edge rim (including any detected uniform dark printed border)
            m_in[:rim_top, :] = 1
            m_in[Hi - rim_bot:, :] = 1
            m_in[:, :rim_left] = 1
            m_in[:, Wi - rim_right:] = 1

            full_m = np.ones((H, W), dtype=bool)
            full_m[pad_px:pad_px + Hi, pad_px:pad_px + Wi] = (m_in > 0)
            full_m &= prev_m
            # Seal narrow horizontal pine/arch border light-leak slits strictly in outer left/right perimeter strips
            if idx_t >= 1:
                rim_cl = cv2.morphologyEx(
                    full_m.astype(np.uint8), cv2.MORPH_CLOSE, k_rim_close,
                    borderType=cv2.BORDER_CONSTANT, borderValue=1,
                ) > 0
                full_m = np.where(side_rim_band, (full_m | rim_cl) & prev_m, full_m)
            # Fill micro-pinholes, sub-1.85mm sliver trenches, and ragged bottom/perimeter snow moats
            if not is_isoluminant:
                full_m = _clean_perimeter_moats_and_specks(
                    full_m, ppm_eff, min_hole_px2_tiny, min_rim_slit_px2, rim_slit_zone, bot_moat_zone,
                )
                if is_highlight_cut:
                    full_m = _prune_highlight_sky_slivers(full_m, pad_px, Hi, Wi, ppm_eff)
            else:
                holes_m = binary_fill_holes(full_m) & (~full_m)
                if holes_m.any():
                    nh, cch, sth, _ = cv2.connectedComponentsWithStats(holes_m.astype(np.uint8), connectivity=8)
                    max_hole_a = int(sth[1:, cv2.CC_STAT_AREA].max()) if nh > 1 else 0
                    for lbl in range(1, nh):
                        h_area = int(sth[lbl, cv2.CC_STAT_AREA])
                        if h_area < min_hole_px2_tiny and max_hole_a >= min_hole_px2_tiny:
                            full_m[cch == lbl] = True
            full_m = cv2.morphologyEx(
                full_m.astype(np.uint8), cv2.MORPH_OPEN, k_sm_detail,
                borderType=cv2.BORDER_CONSTANT, borderValue=1,
            ) > 0
            conn_m = _keep_rim_connected(full_m)
            lost_m = full_m & (~conn_m)
            rescued_here = False
            hero_mask_here: np.ndarray | None = None
            lost_cut_here: np.ndarray | None = None
            base_conn_here: np.ndarray | None = None
            if lost_m.any():
                # Rescue substantial cuttable disconnected interior silhouettes (e.g. concentric rings / enclosed motifs)
                # via peel-safe Prim-MST bridges strictly inside prev_m, while leaving stray specks dropped and deferring
                # single solid light-bg subjects to _decompose_light_bg_subject for backlit cameo aura!
                r_keep = max(2, int(round(0.75 * ppm_eff)))
                k_keep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_keep + 1, 2 * r_keep + 1))
                lost_cut = cv2.morphologyEx(lost_m.astype(np.uint8), cv2.MORPH_OPEN, k_keep) > 0
                lost_roi_px = int((lost_cut & center_roi).sum())
                dark_roi_px = max(1, int((full_m & center_roi).sum()))
                conn_roi_px = int((conn_m & center_roi).sum())
                min_rescue_px = max(200, int(round(0.03 * float(roi_px))), int(round(20.0 * ppm_eff * ppm_eff)))
                n_lc, _, st_lc, _ = cv2.connectedComponentsWithStats(lost_cut.astype(np.uint8), connectivity=8)
                min_c_px = max(36, int(round(10.0 * ppm_eff * ppm_eff)))
                n_sig = sum(1 for lb in range(1, n_lc) if int(st_lc[lb, cv2.CC_STAT_AREA]) >= min_c_px)
                inner_hole_px = int((binary_fill_holes(lost_cut) & (~lost_cut) & center_roi).sum())
                has_inner_hole = inner_hole_px >= max(min_c_px, int(0.10 * max(1, lost_roi_px)))
                is_single_solid_light_bg = (
                    (not is_isoluminant)
                    and border_med_g >= 0.65
                    and (n_sig <= 1 or conn_roi_px == 0)
                    and (not has_inner_hole)
                )
                # Prefer unified central swimming-hero rescue (graceful 3.5-4.5mm curved organic touch + >=2.5mm inset
                # shell-scute relief) whenever a strong connected foreground reef/frame exists without concentric ring holes.
                if (
                    (not is_isoluminant)
                    and (not is_single_solid_light_bg)
                    and (not has_inner_hole)
                    and conn_roi_px >= int(0.15 * float(roi_px))
                ):
                    conn_m, rescued_here, hero_mask_here = _rescue_central_hero_silhouette(
                        conn_m, lost_cut, prev_m, center_roi, roi_px, ppm_eff,
                        score_full=score_full, prev_hero_mask=prev_rescued_hero,
                    )
                if (not rescued_here) and lost_roi_px >= min_rescue_px and (
                    lost_roi_px >= int(0.18 * dark_roi_px) or conn_roi_px < int(0.12 * float(roi_px))
                ):
                    if not is_single_solid_light_bg:
                        bw_ring = max(10, int(round(2.8 * ppm_eff)))
                        base_conn_here = conn_m
                        lost_cut_here = lost_cut
                        conn_m = _connect_components_mst(
                            conn_m | lost_cut,
                            prev_m,
                            rim_mask_full,
                            bw_ring,
                            ppm_eff,
                            min_comp_mm2=10.0,
                            prefer_env_only=False,
                        )
                        conn_m = _keep_rim_connected(conn_m & prev_m)
                        rescued_here = True
                elif (
                    (not rescued_here)
                    and (not is_isoluminant)
                    and (not is_single_solid_light_bg)
                    and conn_roi_px >= int(0.08 * float(roi_px))
                ):
                    # Rescue a substantial detached central hero silhouette (e.g. swimming sea turtle >=85mm^2)
                    # across a short <=9.5mm gap into adjacent connected foreground reef/frame strictly inside prev_m
                    conn_m, rescued_here, hero_mask_here = _rescue_central_hero_silhouette(
                        conn_m, lost_cut, prev_m, center_roi, roi_px, ppm_eff,
                        score_full=score_full, prev_hero_mask=prev_rescued_hero,
                    )
            elif (not is_isoluminant) and (not is_highlight_cut) and idx_t >= 1:
                conn_m = _slim_chunky_hero_bridge(conn_m, prev_m, center_roi, roi_px, ppm_eff)
            full_m = conn_m
            if (not is_isoluminant) and not (is_highlight_cut and hl_circle is not None):
                full_m = _smooth_led_mask_sdf(full_m, prev_m, rim_mask_full, ppm_eff)
            if (not is_isoluminant) and is_highlight_cut:
                full_m = _prune_highlight_sky_slivers(full_m, pad_px, Hi, Wi, ppm_eff)
            if (not is_highlight_cut) or rescued_here:
                full_m = _heal_pinched_tips(full_m, prev_m, ppm_eff)
            # Final post-heal pinhole sweep: remove tiny (<12mm^2) or sub-1.90mm micro-voids strictly inside prev_m
            if not is_isoluminant:
                holes_p = binary_fill_holes(full_m) & (~full_m) & prev_m
                if holes_p.any():
                    nh_p, cch_p, sth_p, _ = cv2.connectedComponentsWithStats(holes_p.astype(np.uint8), connectivity=8)
                    if nh_p > 2:
                        max_hp = int(sth_p[1:, cv2.CC_STAT_AREA].max())
                        ppm2_p = float(ppm_eff) * float(ppm_eff)
                        if max_hp >= max(80, int(round(60.0 * ppm2_p))):
                            for lb_p in range(1, nh_p):
                                ap_mm2 = float(sth_p[lb_p, cv2.CC_STAT_AREA]) / ppm2_p
                                cm_p = cch_p == lb_p
                                if ap_mm2 < 12.0 or (ap_mm2 < 24.0 and (2.0 * float(distance_transform_edt(cm_p).max()) / float(ppm_eff)) < 1.90):
                                    full_m[cm_p] = True
            diff_px = int(((prev_m ^ full_m) & center_roi).sum())
            # Anti-ghosting silhouette guard: reject near-duplicate consecutive silhouettes (e.g. wolf L03/L04 IoU=0.98)
            inter_c = int((prev_m & full_m & center_roi).sum())
            union_c = int(((prev_m | full_m) & center_roi).sum())
            iou_prev = float(inter_c) / float(max(1, union_c))
            solid_c = int((full_m & center_roi).sum())
            # Permit isolated crisp sky highlights (e.g. crescent moon >=35mm^2) on L01 without inflating into horizon glow
            min_diff_eff = (
                max(200, int(round(0.0035 * Hi * Wi)), int(round(35.0 * ppm_eff * ppm_eff)))
                if is_highlight_cut
                else min_diff_px
            )
            max_iou = 0.996 if is_highlight_cut else 0.89
            if diff_px >= min_diff_eff and solid_c >= min_diff_px and iou_prev <= max_iou:
                chosen = full_m
                chosen_hero_mask = hero_mask_here
                if rescued_here and base_conn_here is not None and lost_cut_here is not None:
                    chosen_rescued_info = (base_conn_here, lost_cut_here)
                break
            if t_cur >= t_retry_cap - 1e-4:
                break
            t_cur = min(t_retry_cap, t_cur + 0.04)
        if chosen is not None:
            if len(ordered_masks) == 1 and chosen_rescued_info is not None:
                rescued_l1_base, rescued_l1_lost = chosen_rescued_info
            if chosen_hero_mask is not None:
                prev_rescued_hero = chosen_hero_mask
            ordered_masks.append(chosen)
            prev_m = chosen

    if (not is_isoluminant) and len(ordered_masks) >= 3:
        ordered_masks = _trim_ghost_halo_fringes(
            ordered_masks, center_roi, min_diff_px, ppm_eff, skip_l1=(hl_circle is not None),
        )
        # Ground or prune narrow vertical downward-hanging stalks (e.g. mid-air birch trunks) front-to-back
        # while maintaining strict Beer-Lambert monotonic containment (L00 >= L01 >= ... >= Lk).
        for k_st in range(len(ordered_masks) - 1, 1, -1):
            fixed_k = _ground_or_prune_hanging_vertical_stalks(ordered_masks[k_st], ppm_eff, pad_px=pad_px)
            if np.array_equal(fixed_k, ordered_masks[k_st]):
                continue
            added_k = fixed_k & (~ordered_masks[k_st])
            removed_k = ordered_masks[k_st] & (~fixed_k)
            if added_k.any():
                for j_back in range(1, k_st):
                    ordered_masks[j_back] = _heal_pinched_tips(
                        _keep_rim_connected(ordered_masks[j_back] | added_k),
                        ordered_masks[j_back - 1],
                        ppm_eff,
                    )
            ordered_masks[k_st] = _heal_pinched_tips(
                _keep_rim_connected(fixed_k & ordered_masks[k_st - 1]),
                ordered_masks[k_st - 1],
                ppm_eff,
            )
            if removed_k.any():
                for j_fwd in range(k_st + 1, len(ordered_masks)):
                    ordered_masks[j_fwd] = _heal_pinched_tips(
                        _keep_rim_connected(ordered_masks[j_fwd] & ordered_masks[j_fwd - 1]),
                        ordered_masks[j_fwd - 1],
                        ppm_eff,
                    )

    # If a 2-tone concentric-ring / multi-island pattern yielded only L00 + L01 (with >=2 rescued interior components),
    # step the outer ring subset onto L02 strictly inside L01 so even binary rings gain backlit 3D layered depth!
    if len(ordered_masks) == 2 and K >= 3 and rescued_l1_base is not None and rescued_l1_lost is not None:
        n_rc, cc_rc, st_rc, _ = cv2.connectedComponentsWithStats(rescued_l1_lost.astype(np.uint8), connectivity=8)
        min_c_px = max(36, int(round(10.0 * ppm_eff * ppm_eff)))
        dist_rim_rc = distance_transform_edt(~rim_mask_full)
        rc_list = []
        for lb in range(1, n_rc):
            if int(st_rc[lb, cv2.CC_STAT_AREA]) >= min_c_px:
                cm_r = cc_rc == lb
                rc_list.append((float(dist_rim_rc[cm_r].min()), cm_r))
        if len(rc_list) >= 2:
            rc_list.sort(key=lambda x: x[0])
            outer_keep = rescued_l1_base.copy()
            for _, cm_r in rc_list[:-1]:
                outer_keep |= cm_r
            bw_ring = max(10, int(round(2.8 * ppm_eff)))
            m_step = _connect_components_mst(
                outer_keep,
                ordered_masks[1],
                rim_mask_full,
                bw_ring,
                ppm_eff,
                min_comp_mm2=10.0,
                prefer_env_only=True,
            )
            m_step = _heal_pinched_tips(_keep_rim_connected(m_step & ordered_masks[1]), ordered_masks[1], ppm_eff)
            diff_step = int(((ordered_masks[1] ^ m_step) & center_roi).sum())
            solid_step = int((m_step & center_roi).sum())
            if diff_step >= min_diff_px and solid_step >= min_diff_px:
                ordered_masks.append(m_step)

    # Light/white-background centered-subject fallback: when the outer border is bright/uniform so every raw
    # darkness stratum floats disconnected from the perimeter rim (leaving <= 2 sheets), compile a grounded
    # backlit cameo + multi-strata tonal relief stack; also rescue small bright subjects on dark/mid backgrounds!
    if len(ordered_masks) <= 2 and (not is_isoluminant) and (rescued_l1_lost is None or border_med_g >= 0.65):
        lbg_masks = _decompose_light_bg_subject(
            fitted_rgb=fitted_rgb,
            score=score,
            gray_s=gray_s,
            K=K,
            pad_px=pad_px,
            rim_in=rim_in,
            ppm_eff=ppm_eff,
            in_w_mm=in_w_mm,
            in_h_mm=in_h_mm,
        )
        if lbg_masks is not None and len(lbg_masks) >= 3:
            ordered_masks = lbg_masks
        elif len(ordered_masks) <= 1:
            dbg_masks = _decompose_dark_bg_small_subject(
                fitted_rgb=fitted_rgb,
                gray_s=gray_s,
                pad_px=pad_px,
                rim_in=rim_in,
                ppm_eff=ppm_eff,
                in_w_mm=in_w_mm,
                in_h_mm=in_h_mm,
            )
            if dbg_masks is not None and len(dbg_masks) >= 3:
                ordered_masks = dbg_masks

    # Never silently ship a blank 1-layer stack (which becomes an empty L=2 arch frame with 0 interior cutouts!)
    roi_px = max(1, int(center_roi.sum()))
    min_art_px = max(64, int(round(0.002 * float(roi_px))))
    has_interior_cutout = any(
        min(int((m & center_roi).sum()), int(((~m) & center_roi).sum())) >= min_art_px
        for m in ordered_masks[1:]
    )
    if len(ordered_masks) < 2 or not has_interior_cutout:
        raise ValueError(
            "Uploaded artwork has insufficient contrast or cuttable interior detail for an LED lightbox."
        )

    mono_colors = [paper_hex] * len(ordered_masks)
    bondings = ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(ordered_masks) - 1)
    return {
        "masks": ordered_masks,
        "colors": mono_colors,
        "bondings": bondings,
        "pen_draw_paths": [],
        "text_boxes": [],
        "ppm": ppm_eff,
        "pad_px": pad_px,
        "target_w_mm": float(outer_w_mm),
        "target_h_mm": float(outer_h_mm),
    }


def build_led_lightbox_v2(img_rgb, outer_w_mm=203.2, outer_h_mm=203.2,
                          frame_shape="arch", max_interior_layers=5,
                          pad_mm=5.0, ppm=5.0, paper_hex="#FAF7F0", depth=None):
    """Compatibility helper wrapping pure LED decomposition + optional frame/preview for standalone callers."""
    from .assembly_guide_v2 import compute_human_foam_placements
    from .custom_frames_v2 import apply_shadowbox_frame_v2
    from .led_lightbox_mode import render_daytime_unlit_preview
    from .preview_renderer import render_led_backlight_v2
    from .registration_and_export import add_registration_pinholes

    base = decompose_led_lightbox_v2(
        img_rgb, outer_w_mm=outer_w_mm, outer_h_mm=outer_h_mm,
        max_interior_layers=max_interior_layers, pad_mm=pad_mm, ppm=ppm,
        paper_hex=paper_hex, depth=depth,
    )
    sealed_masks = base["masks"]
    mono_colors = base["colors"]
    bondings = base["bondings"]
    ppm_eff = base["ppm"]
    pad_px = base["pad_px"]

    if frame_shape and frame_shape != "none":
        sealed_masks, mono_colors, bondings, pin_centers = apply_shadowbox_frame_v2(
            sealed_masks, mono_colors, bondings, ppm_eff, pad_px,
            shape=frame_shape, n_bevel_steps=0, bevel_step_mm=2.5,
            frame_swatch_hexes=(paper_hex,),
            clamp_interior=True,
        )
    else:
        sealed_masks, pin_centers = add_registration_pinholes(sealed_masks, pad_px, ppm_eff, hole_d_mm=1.8)

    placements, eff_bondings = compute_human_foam_placements(sealed_masks, bondings, ppm_eff, max_dots=20)
    layer_names = [f"L{i:02d}_{'Base' if i == 0 else 'LED'}_Warm_Ivory" for i in range(len(sealed_masks))]
    swatches = [
        {"layer_idx": i, "orig_hex": paper_hex, "swatch_name": "65lb_Warm_Ivory_LED", "swatch_hex": paper_hex, "swatch_dE": 0.0}
        for i in range(len(sealed_masks))
    ]
    warm_led = render_led_backlight_v2(sealed_masks, ppm_eff, led_rgb=(255, 205, 125))
    cool_led = render_led_backlight_v2(sealed_masks, ppm_eff, led_rgb=(135, 195, 255))
    day_unlit = render_daytime_unlit_preview(sealed_masks, ppm_eff)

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
        "target_w_mm": float(outer_w_mm),
        "target_h_mm": float(outer_h_mm),
    }
