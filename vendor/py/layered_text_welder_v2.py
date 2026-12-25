"""Generate bar-free 3D cut-out layered typography with Mode-B Joy Pen faint glue-placement guides on the shadow backer."""
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from contracts import CUTTABLE_TEXT_RE, PLACEMENT_GUIDE_HEX

FONT_ROUNDED = "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"
FONT_SCRIPT = "/System/Library/Fonts/Supplemental/Brush Script.ttf"
GLYPH_REINFORCE_FLOOR_MM = 1.25


def _load_font_safe(style: str, size: int):
    """Load rounded or script TrueType font with cross-platform fallback."""
    cands = (
        [FONT_SCRIPT, "/System/Library/Fonts/Supplemental/SnellRoundhand.ttc", FONT_ROUNDED]
        if style == "script"
        else [FONT_ROUNDED]
    ) + [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in cands:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=max(8, int(size)))
            except Exception:
                pass
    return ImageFont.load_default()


def _wrap_long_lines(lines, styles, max_chars=18):
    """Wrap overly long single-line banner text into at most 2 balanced lines."""
    out_l, out_s = [], []
    for txt, st in zip(lines, styles):
        t = txt.strip()
        if len(t) <= max_chars:
            out_l.append(t)
            out_s.append(st)
            continue
        words = t.split()
        if len(words) >= 2:
            mid = len(t) // 2
            best_i = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - mid))
            out_l.extend([" ".join(words[:best_i]), " ".join(words[best_i:])])
            out_s.extend([st, st])
        else:
            half = len(t) // 2
            out_l.extend([t[:half], t[half:]])
            out_s.extend([st, st])
    return out_l, out_s


def _count_interior_holes(mask_b: np.ndarray) -> int:
    """Count distinct interior counter holes inside a binary glyph mask."""
    m = mask_b > 0
    if not m.any():
        return 0
    holes = binary_fill_holes(m) & (~m)
    if not holes.any():
        return 0
    return int(cv2.connectedComponents(holes.astype(np.uint8), connectivity=8)[0] - 1)


def _count_real_interior_holes(mask_b: np.ndarray, ppm: float, min_hole_mm2: float = 1.0) -> int:
    """Count physical interior counter holes with area >= min_hole_mm2 (ignoring 1px AA specks)."""
    m = mask_b > 0
    if not m.any() or float(ppm) <= 0.0:
        return 0
    holes = binary_fill_holes(m) & (~m)
    if not holes.any():
        return 0
    n_h, _cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    p2 = float(ppm) * float(ppm)
    return sum(
        1
        for lbl in range(1, n_h)
        if (float(st_h[lbl, cv2.CC_STAT_AREA]) / p2) >= float(min_hole_mm2)
    )


def _fill_subkerf_aa_holes(mask_b: np.ndarray, ppm: float, max_speck_mm2: float = 0.25) -> np.ndarray:
    """Fill tiny sub-kerf (<max_speck_mm2) interior raster AA pinholes without touching real letter counters."""
    m = (mask_b > 0).copy()
    if not m.any() or float(ppm) <= 0.0:
        return m
    holes = binary_fill_holes(m) & (~m)
    if not holes.any():
        return m
    n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    p2 = float(ppm) * float(ppm)
    for lbl in range(1, n_h):
        if (float(st_h[lbl, cv2.CC_STAT_AREA]) / p2) < float(max_speck_mm2):
            m[cc_h == lbl] = True
    return m


def _upsize_punctuation_dots(
    mask_b: np.ndarray,
    ppm: float,
    *,
    target_diam_mm: float = 2.25,
    min_gap_mm: float = 1.28,
    min_non_dot_area_mm2: float = 3.55,
) -> np.ndarray:
    """Ensure compact punctuation dots (! ? i j : ;) render >= target_diam_mm with >= min_gap_mm stem clearance."""
    cur = (mask_b > 0).copy()
    ppm_f = float(ppm)
    if not cur.any() or ppm_f <= 0.0:
        return cur
    H, W = cur.shape
    p2 = ppm_f * ppm_f
    n_cc0, cc_lab, st, cents = cv2.connectedComponentsWithStats(cur.astype(np.uint8), connectivity=8)
    n_outer0 = n_cc0 - 1
    if n_outer0 < 2:
        return cur
    real_holes0 = _count_real_interior_holes(cur, ppm_f, min_hole_mm2=1.0)

    # Precompute component bounding boxes and centroids in mm for stem-alignment queries
    comp_meta = []
    for lbl in range(1, n_cc0):
        area_mm2 = float(st[lbl, cv2.CC_STAT_AREA]) / p2
        x0 = float(st[lbl, cv2.CC_STAT_LEFT]) / ppm_f
        y0 = float(st[lbl, cv2.CC_STAT_TOP]) / ppm_f
        w_mm = float(st[lbl, cv2.CC_STAT_WIDTH]) / ppm_f
        h_mm = float(st[lbl, cv2.CC_STAT_HEIGHT]) / ppm_f
        cx_mm = float(cents[lbl, 0]) / ppm_f
        cy_mm = float(cents[lbl, 1]) / ppm_f
        comp_meta.append((lbl, area_mm2, x0, y0, x0 + w_mm, y0 + h_mm, w_mm, h_mm, cx_mm, cy_mm))

    eff_diam_mm = max(float(target_diam_mm), 1.85)
    r_mm = 0.5 * eff_diam_mm
    r_px = r_mm * ppm_f + 0.08
    min_target_area_mm2 = math.pi * (0.5 * (eff_diam_mm - 0.08)) ** 2
    # Edge-to-edge clearance threshold in EDT pixel-center distance
    req_dist_mm = float(min_gap_mm) + (0.60 / ppm_f)

    # Identify compact punctuation dot candidates aligned vertically with a nearby stem (<= 5.0 mm).
    # Dots smaller than eff_diam_mm are upsized to a crisp circle; larger dots keep native bold shape
    # while still enforcing >= min_gap_mm stem clearance.
    dot_targets = []
    dot_lbls = set()
    for idx_i, (lbl, area_mm2, x0_i, y0_i, x1_i, y1_i, w_mm, h_mm, cx_i, cy_i) in enumerate(comp_meta):
        if area_mm2 < 0.35 or area_mm2 >= 7.5:
            continue
        aspect = w_mm / max(h_mm, 1e-6)
        if not (0.55 <= aspect <= 1.80):
            continue
        solidity = area_mm2 / max(w_mm * h_mm, 1e-6)
        if solidity < 0.45:
            continue
        # Must not have an interior counter hole (excludes tiny '%' rings)
        comp_sub = cc_lab[
            int(st[lbl, cv2.CC_STAT_TOP]):int(st[lbl, cv2.CC_STAT_TOP] + st[lbl, cv2.CC_STAT_HEIGHT]),
            int(st[lbl, cv2.CC_STAT_LEFT]):int(st[lbl, cv2.CC_STAT_LEFT] + st[lbl, cv2.CC_STAT_WIDTH]),
        ] == lbl
        if _count_interior_holes(comp_sub) > 0:
            continue
        # Check vertical alignment with a nearby stem/partner CC within <= 5.0 mm
        best_stem = None
        for idx_j, (_lj, _aj, x0_j, y0_j, x1_j, y1_j, _wj, _hj, _cxj, cy_j) in enumerate(comp_meta):
            if idx_j == idx_i:
                continue
            if not ((x0_j - 0.70) <= cx_i <= (x1_j + 0.70)):
                continue
            if y1_j <= y0_i + 0.35:
                vgap = max(0.0, y0_i - y1_j)
                away_dir = 1.0  # stem is above -> nudge downward
            elif y0_j >= y1_i - 0.35:
                vgap = max(0.0, y0_j - y1_i)
                away_dir = -1.0  # stem is below -> nudge upward
            else:
                continue
            if vgap <= 5.0:
                if best_stem is None or vgap < best_stem[0]:
                    best_stem = (vgap, away_dir)
        if best_stem is None:
            continue
        dot_lbls.add(lbl)
        needs_upsize = (area_mm2 < min_target_area_mm2) or (min(w_mm, h_mm) < eff_diam_mm - 0.05)
        needs_gap_fix = best_stem[0] < req_dist_mm
        if needs_upsize or needs_gap_fix:
            dot_targets.append((lbl, cx_i, cy_i, best_stem[1], needs_upsize))

    # Process dots in deterministic order, re-evaluating live clearance against all other components
    for lbl, cx_orig_mm, cy_orig_mm, away_dir, needs_upsize in dot_targets:
        comp_mask = cc_lab == lbl
        if not comp_mask.any():
            continue
        other_mask = cur & (~comp_mask)
        if not other_mask.any():
            continue
        other_dist_mm = distance_transform_edt(~other_mask) / ppm_f

        cur_gap_ok = float(other_dist_mm[comp_mask].min()) >= req_dist_mm
        if (not needs_upsize) and cur_gap_ok:
            continue

        placed = False
        if not needs_upsize:
            ys_c, xs_c = np.where(comp_mask)
            for dy_px in range(1, max(2, int(math.ceil(2.2 * ppm_f))) + 1):
                ny = ys_c + int(round(away_dir * dy_px))
                if ny.min() < 0 or ny.max() >= H:
                    break
                if float(other_dist_mm[ny, xs_c].min()) < req_dist_mm:
                    continue
                cand = other_mask.copy()
                cand[ny, xs_c] = True
                if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) != n_outer0:
                    continue
                if _count_real_interior_holes(cand, ppm_f, min_hole_mm2=1.0) != real_holes0:
                    continue
                cur = cand
                placed = True
                break
        else:
            cy_px0 = cy_orig_mm * ppm_f
            cx_px0 = cx_orig_mm * ppm_f
            rad_ceil = int(math.ceil(r_px)) + 1

            shift_cands = [
                (0.0, away_dir * dy_mm)
                for dy_mm in (0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.00, 1.20, 1.45, 1.70, 2.00)
            ] + [
                (dx_mm, away_dir * dy_mm)
                for dy_mm in (0.0, 0.30, 0.60, 0.90, 1.25, 1.60, 2.00)
                for dx_mm in (-0.20, 0.20, -0.40, 0.40, -0.60, 0.60)
            ]

            for dx_mm, dy_mm in shift_cands:
                cx_c = cx_px0 + dx_mm * ppm_f
                cy_c = cy_px0 + dy_mm * ppm_f
                y_lo = int(math.floor(cy_c - rad_ceil))
                y_hi = int(math.ceil(cy_c + rad_ceil)) + 1
                x_lo = int(math.floor(cx_c - rad_ceil))
                x_hi = int(math.ceil(cx_c + rad_ceil)) + 1
                if y_lo < 0 or y_hi > H or x_lo < 0 or x_hi > W:
                    continue
                yy, xx = np.ogrid[y_lo:y_hi, x_lo:x_hi]
                disk_sub = ((xx - cx_c) ** 2 + (yy - cy_c) ** 2) <= (r_px * r_px)
                if not disk_sub.any():
                    continue
                if float(other_dist_mm[y_lo:y_hi, x_lo:x_hi][disk_sub].min()) < req_dist_mm:
                    continue
                cand = other_mask.copy()
                cand[y_lo:y_hi, x_lo:x_hi] |= disk_sub
                if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) != n_outer0:
                    continue
                if _count_real_interior_holes(cand, ppm_f, min_hole_mm2=1.0) != real_holes0:
                    continue
                cur = cand
                placed = True
                break
        if placed:
            cc_lab[comp_mask] = 0

    # Ensure tiny non-dot punctuation cutouts (apostrophe ', quote ", semicolon tail ;) also stay >= min_non_dot_area_mm2
    if float(min_non_dot_area_mm2) > 0.0:
        k_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for _step in range(2):
            n_g, cc_g, st_g, _ = cv2.connectedComponentsWithStats(cur.astype(np.uint8), connectivity=8)
            grew = False
            for lbl in range(1, n_g):
                a_mm2 = float(st_g[lbl, cv2.CC_STAT_AREA]) / p2
                if a_mm2 >= float(min_non_dot_area_mm2):
                    continue
                comp = cc_g == lbl
                other = cur & (~comp)
                if not other.any():
                    continue
                dil = cv2.dilate(comp.astype(np.uint8), k_3) > 0
                d_oth = distance_transform_edt(~other) / ppm_f
                if float(d_oth[dil].min()) < req_dist_mm:
                    continue
                cand = other | dil
                if (
                    int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) == n_outer0
                    and _count_real_interior_holes(cand, ppm_f, min_hole_mm2=1.0) == real_holes0
                ):
                    cur = cand
                    grew = True
            if not grew:
                break
    return cur


def _enforce_min_aperture_gaps(
    mask_b: np.ndarray,
    ppm: float,
    *,
    min_gap_mm: float = 1.28,
    max_iters: int = 10,
) -> np.ndarray:
    """Nudge closely spaced sibling glyph pieces (e.g. '=', '\"', '%', ';') apart until solid-paper webs stay >= min_gap_mm."""
    cur = (mask_b > 0).copy()
    ppm_f = float(ppm)
    if not cur.any() or ppm_f <= 0.0:
        return cur
    H, W = cur.shape
    req_dist_mm = float(min_gap_mm) + (0.60 / ppm_f)
    n_cc0 = int(cv2.connectedComponents(cur.astype(np.uint8), connectivity=8)[0] - 1)
    if n_cc0 < 2:
        return cur
    real_holes0 = _count_real_interior_holes(cur, ppm_f, min_hole_mm2=1.0)

    for _ in range(max_iters):
        n_cc, cc_lab, st, cents = cv2.connectedComponentsWithStats(cur.astype(np.uint8), connectivity=8)
        if n_cc - 1 != n_cc0:
            break
        worst_pair = None
        for lbl in range(1, n_cc):
            comp = cc_lab == lbl
            other = cur & (~comp)
            if not other.any():
                continue
            d_oth = distance_transform_edt(~other) / ppm_f
            min_d = float(d_oth[comp].min())
            if min_d < req_dist_mm:
                # Find closest neighboring component label
                ys_c, xs_c = np.where(comp)
                k_min = int(np.argmin(d_oth[ys_c, xs_c]))
                py, px = int(ys_c[k_min]), int(xs_c[k_min])
                r_q = max(3, int(math.ceil(req_dist_mm * ppm_f)) + 2)
                y0, y1 = max(0, py - r_q), min(H, py + r_q + 1)
                x0, x1 = max(0, px - r_q), min(W, px + r_q + 1)
                sub_l = cc_lab[y0:y1, x0:x1]
                nb_lbls = [int(v) for v in np.unique(sub_l) if v > 0 and v != lbl]
                if not nb_lbls:
                    continue
                best_nb = min(
                    nb_lbls,
                    key=lambda nb: float(
                        ((np.where(sub_l == nb)[0] + y0 - py) ** 2 + (np.where(sub_l == nb)[1] + x0 - px) ** 2).min()
                    ),
                )
                if worst_pair is None or min_d < worst_pair[0]:
                    worst_pair = (min_d, lbl, best_nb, (px, py))
        if worst_pair is None:
            break
        _, l1, l2, _ = worst_pair
        # Move the smaller component away from the larger along the dominant axis separating their centroids
        a1 = int(st[l1, cv2.CC_STAT_AREA])
        a2 = int(st[l2, cv2.CC_STAT_AREA])
        mover, anchor = (l1, l2) if a1 <= a2 else (l2, l1)
        dx_c = float(cents[mover, 0] - cents[anchor, 0])
        dy_c = float(cents[mover, 1] - cents[anchor, 1])
        if abs(dy_c) >= abs(dx_c):
            step_dirs = [(0, 1 if dy_c >= 0 else -1), (1 if dx_c >= 0 else -1, 0)]
        else:
            step_dirs = [(1 if dx_c >= 0 else -1, 0), (0, 1 if dy_c >= 0 else -1)]
        if abs(dx_c) > 0.5 and abs(dy_c) > 0.5:
            step_dirs.insert(0, (1 if dx_c >= 0 else -1, 1 if dy_c >= 0 else -1))

        moved = False
        for target_lbl, sign in ((mover, 1), (anchor, -1)):
            comp = cc_lab == target_lbl
            other = cur & (~comp)
            ys_c, xs_c = np.where(comp)
            d_oth = distance_transform_edt(~other) / ppm_f
            base_min = float(d_oth[comp].min())
            for sx, sy in step_dirs:
                dx_px, dy_px = sx * sign, sy * sign
                ny = ys_c + dy_px
                nx = xs_c + dx_px
                if ny.min() < 0 or ny.max() >= H or nx.min() < 0 or nx.max() >= W:
                    continue
                new_min = float(d_oth[ny, nx].min())
                if new_min <= base_min + 1e-4:
                    continue
                cand = other.copy()
                cand[ny, nx] = True
                if (
                    int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) == n_cc0
                    and _count_real_interior_holes(cand, ppm_f, min_hole_mm2=1.0) == real_holes0
                ):
                    cur = cand
                    moved = True
                    break
            if moved:
                break
        if not moved:
            break
    return cur


def _min_inter_cc_gap_mm(mask_b: np.ndarray, ppm: float) -> float:
    """Return minimum edge-to-edge Euclidean gap (mm) between any two distinct CCs in mask_b."""
    m = mask_b > 0
    ppm_f = max(float(ppm), 1e-6)
    n_cc, cc_lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return 999.0
    best = 999.0
    for lbl in range(1, n_cc):
        comp = cc_lab == lbl
        other = m & (~comp)
        if not other.any():
            continue
        d_px = float(distance_transform_edt(~other)[comp].min())
        best = min(best, max(0.0, d_px - 1.0) / ppm_f)
    return best


def validate_stencil_plaque_mask(
    stencil_fg: np.ndarray,
    ppm: float,
    *,
    min_web_mm: float = 1.05,
    min_aperture_mm2: float = 3.0,
    min_sliver_mm: float = 0.80,
    min_expected_apertures: int = 0,
) -> bool:
    """Verify a single-piece stencil-cutout sheet has pieces==1, peel-safe >=min_web_mm webs/bridges, and clean apertures."""
    m = stencil_fg > 0
    ppm_f = float(ppm)
    if not m.any() or ppm_f <= 0.0:
        return False
    if int(cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1) != 1:
        return False
    holes = binary_fill_holes(m) & (~m)
    if not holes.any():
        return False
    p2 = ppm_f * ppm_f
    n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    n_ap = n_h - 1
    if n_ap < max(1, int(min_expected_apertures)):
        return False
    for lbl in range(1, n_h):
        a_mm2 = float(st_h[lbl, cv2.CC_STAT_AREA]) / p2
        if a_mm2 < float(min_aperture_mm2):
            return False
        hm = (cc_h == lbl).astype(np.uint8)
        dt_h = cv2.distanceTransform(np.pad(hm, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if (2.0 * float(dt_h.max()) / ppm_f) < float(min_sliver_mm):
            return False

    # High-resolution (20 ppm) exact-EDT peel check: eroding stencil_fg by 0.5*min_web_mm must remain 1 CC
    # AND preserve every stencil cutout aperture (no web/bridge/border tear!).
    ys, xs = np.where(m)
    H, W = m.shape
    y0, y1 = max(0, int(ys.min()) - 2), min(H, int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(W, int(xs.max()) + 3)
    crop = m[y0:y1, x0:x1].astype(np.uint8)
    if ppm_f < 20.0:
        eff_ppm = 20.0
        sc = eff_ppm / ppm_f
        m_hi = (
            cv2.resize(
                crop * 255,
                (max(8, int(round(crop.shape[1] * sc))), max(8, int(round(crop.shape[0] * sc)))),
                interpolation=cv2.INTER_LINEAR,
            )
            >= 128
        ).astype(np.uint8)
    else:
        eff_ppm = ppm_f
        m_hi = crop
    dt = cv2.distanceTransform(np.pad(m_hi, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    r_px = 0.50 * float(min_web_mm) * eff_ppm
    er = (dt >= r_px).astype(np.uint8)
    if int(cv2.connectedComponents(er, connectivity=8)[0] - 1) != 1:
        return False
    er_holes = binary_fill_holes(er > 0) & (er == 0)
    n_er_h = int(cv2.connectedComponents(er_holes.astype(np.uint8), connectivity=8)[0] - 1)
    return n_er_h >= n_ap


def measure_raw_counter_holes(letters_mask: np.ndarray, ppm: float) -> Tuple[int, float, float]:
    """Return (n_counter_holes, min_area_mm2, min_inscribed_diam_mm) for interior counter islands in raw glyphs."""
    m = letters_mask > 0
    ppm_f = max(float(ppm), 1e-6)
    holes = binary_fill_holes(m) & (~m)
    if not holes.any():
        return (0, 0.0, 0.0)
    p2 = ppm_f * ppm_f
    n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    areas_mm2: List[float] = []
    diams_mm: List[float] = []
    for lbl in range(1, n_h):
        a_mm2 = float(st_h[lbl, cv2.CC_STAT_AREA]) / p2
        if a_mm2 < 0.15:
            continue
        hm = (cc_h == lbl).astype(np.uint8)
        dt_h = cv2.distanceTransform(np.pad(hm, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
        areas_mm2.append(a_mm2)
        diams_mm.append(2.0 * float(dt_h.max()) / ppm_f)
    if not areas_mm2:
        return (0, 0.0, 0.0)
    return (len(areas_mm2), min(areas_mm2), min(diams_mm))


def reinforce_stencil_sheet_webs(
    stencil_fg: np.ndarray,
    plaque_mask: Optional[np.ndarray],
    ppm: float,
    *,
    min_neck_mm: float = 1.22,
    min_comp_area_mm2: float = 0.22,
    min_aperture_mm2: float = 3.2,
    bridge_px: Optional[int] = None,
) -> np.ndarray:
    """Reinforce narrow solid-paper webs/pinches (<min_neck_mm) in a 1-piece stencil sheet without closing letter apertures."""
    fg = (stencil_fg > 0).copy()
    plq = (plaque_mask > 0) if plaque_mask is not None else binary_fill_holes(fg)
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    H, W = fg.shape
    b_px = int(bridge_px) if bridge_px is not None else max(3, int(math.ceil(max(1.15, min_neck_mm) * ppm_f)))
    base_h = binary_fill_holes(fg) & (~fg)
    n_bh, cc_bh, st_bh, _ = cv2.connectedComponentsWithStats(base_h.astype(np.uint8), connectivity=8)
    n_ap_lock = n_bh - 1
    if n_ap_lock < 1:
        return fg
    orig_ap_areas_mm2 = {
        b_lbl: float(st_bh[b_lbl, cv2.CC_STAT_AREA]) / p2
        for b_lbl in range(1, n_bh)
    }
    eff_min_ap = max(1.8, min(float(min_aperture_mm2), 0.85 * min(orig_ap_areas_mm2.values(), default=float(min_aperture_mm2))))
    reinf_thicks = sorted(
        {
            b_px,
            max(3, int(math.ceil(min_neck_mm * ppm_f))),
            max(3, int(round(1.10 * ppm_f))),
        },
        reverse=True,
    )
    max_pinch_gap_px = 4.2 * ppm_f
    for _r_it in range(8):
        ok_st, pinch_pairs = _find_glyph_edt_issues(
            fg,
            ppm_f,
            min_neck_mm=float(min_neck_mm),
            min_max_w_mm=2.0,
            min_area_mm2=25.0,
            min_comp_area_mm2=float(min_comp_area_mm2),
        )
        if ok_st or not pinch_pairs:
            break
        progressed = False
        for pt1, pt2 in pinch_pairs:
            if math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1]) > max_pinch_gap_px:
                continue
            for t_px in reinf_thicks:
                line_u8 = np.zeros((H, W), dtype=np.uint8)
                cv2.line(line_u8, pt1, pt2, 1, thickness=t_px)
                cand_fg = (fg | (line_u8 > 0)) & plq
                if not np.any(cand_fg != fg):
                    continue
                if int(cv2.connectedComponents(cand_fg.astype(np.uint8), connectivity=8)[0] - 1) != 1:
                    continue
                cand_h = binary_fill_holes(cand_fg) & (~cand_fg)
                n_ch, cc_ch, st_ch, _ = cv2.connectedComponentsWithStats(cand_h.astype(np.uint8), connectivity=8)
                if (n_ch - 1) != n_ap_lock:
                    continue
                ap_ok = True
                for h_lbl in range(1, n_ch):
                    new_a = float(st_ch[h_lbl, cv2.CC_STAT_AREA]) / p2
                    if new_a < eff_min_ap:
                        ap_ok = False
                        break
                    ov_bh = cc_bh[cc_ch == h_lbl]
                    src_ids = ov_bh[ov_bh > 0]
                    if src_ids.size > 0:
                        orig_a = max(orig_ap_areas_mm2.get(int(bid), new_a) for bid in np.unique(src_ids))
                        if new_a < 0.85 * orig_a:
                            ap_ok = False
                            break
                    hm = (cc_ch == h_lbl).astype(np.uint8)
                    dt_hm = cv2.distanceTransform(np.pad(hm, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
                    if (2.0 * float(dt_hm.max()) / ppm_f) < 0.82:
                        ap_ok = False
                        break
                if not ap_ok:
                    continue
                fg = cand_fg
                progressed = True
                break
        if not progressed:
            break
    return fg


def build_stencil_plaque_layer(
    plaque_mask: np.ndarray,
    letters_mask: np.ndarray,
    ppm: float,
    *,
    bridge_w_mm: float = 1.22,
    min_border_mm: float = 2.55,
    min_web_mm: float = 1.25,
    clip_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build a 1-piece-per-sheet inverted stencil-window plaque (solid dark bg + single-piece bridged light fg)."""
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    plq = binary_fill_holes(plaque_mask > 0)
    n_p, cc_p, st_p, _ = cv2.connectedComponentsWithStats(plq.astype(np.uint8), connectivity=8)
    if n_p > 2:
        plq = cc_p == (1 + int(np.argmax(st_p[1:, cv2.CC_STAT_AREA])))

    cur_letters = _fill_subkerf_aa_holes(letters_mask > 0, ppm_f, max_speck_mm2=0.25)
    cur_letters = _upsize_punctuation_dots(
        cur_letters, ppm_f, target_diam_mm=2.25, min_gap_mm=max(float(min_web_mm) + 0.05, 1.30), min_non_dot_area_mm2=3.55
    )
    cur_letters = _enforce_min_aperture_gaps(
        cur_letters, ppm_f, min_gap_mm=max(float(min_web_mm) + 0.05, 1.30)
    )

    # Guarantee solid >= min_border_mm outer plaque frame around every letter/punctuation cutout
    if cur_letters.any():
        dist_in_plq = distance_transform_edt(plq) / ppm_f
        if float(dist_in_plq[cur_letters].min()) < float(min_border_mm) + 0.10:
            r_b = max(2, int(math.ceil((float(min_border_mm) + 0.35) * ppm_f)))
            k_b = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_b + 1, 2 * r_b + 1))
            exp_plq = plq | (cv2.dilate(cur_letters.astype(np.uint8), k_b) > 0)
            if clip_mask is not None:
                exp_plq = exp_plq & (clip_mask > 0)
            exp_plq = binary_fill_holes(exp_plq)
            n_ep, cc_ep, st_ep, _ = cv2.connectedComponentsWithStats(exp_plq.astype(np.uint8), connectivity=8)
            if n_ep > 2:
                exp_plq = cc_ep == (1 + int(np.argmax(st_ep[1:, cv2.CC_STAT_AREA])))
            if exp_plq.any():
                plq = exp_plq
        cur_letters = cur_letters & plq

    # Iteratively connect every enclosed counter island (A, B, D, O, P, Q, R, 0, 4, 6, 8, 9, %) into the outer plaque
    # using a crisp ~1.18-1.25 mm cardinal stencil bridge that preserves crossbars and vertical stems.
    H, W = plq.shape
    eff_bridge_mm = max(1.15, float(bridge_w_mm) - 0.04)
    bridge_px = max(3, int(math.ceil(eff_bridge_mm * ppm_f)))
    lo_b = (bridge_px - 1) // 2
    hi_b = bridge_px - 1 - lo_b
    k_sliv_d = max(3, int(round(0.55 * ppm_f)) | 1)
    k_sliv = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sliv_d, k_sliv_d))
    k_roi = np.ones((3, 3), dtype=np.uint8)

    stencil_fg = plq & (~cur_letters)
    n0_init, cc0_init, st0_init, _ = cv2.connectedComponentsWithStats(stencil_fg.astype(np.uint8), connectivity=8)
    if n0_init > 1:
        orig_main_lbl = 1 + int(np.argmax(st0_init[1:, cv2.CC_STAT_AREA]))
        orig_main_mask = cc0_init == orig_main_lbl
        orig_islands_mask = stencil_fg & (~orig_main_mask)
    else:
        orig_main_mask = stencil_fg.copy()
        orig_islands_mask = np.zeros_like(stencil_fg, dtype=bool)

    bridges_added = 0
    cardinal_dirs = (("up", 0, -1), ("down", 0, 1), ("left", -1, 0), ("right", 1, 0))

    for _guard in range(64):
        n_cc, cc_lab, st, cents = cv2.connectedComponentsWithStats(stencil_fg.astype(np.uint8), connectivity=8)
        if n_cc <= 2:
            break
        main_lbl = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        main_mask = cc_lab == main_lbl
        n_ap_before, cc_ap_before = cv2.connectedComponents(cur_letters.astype(np.uint8), connectivity=8)
        n_ap_before -= 1

        best_choice = None
        for isl_lbl in range(1, n_cc):
            if isl_lbl == main_lbl:
                continue
            isl_mask = cc_lab == isl_lbl
            dt_isl = distance_transform_edt(isl_mask)
            if float(dt_isl.max()) > 0.0:
                cy, cx = np.unravel_index(int(np.argmax(dt_isl)), dt_isl.shape)
                cx, cy = int(cx), int(cy)
            else:
                cx, cy = int(round(cents[isl_lbl, 0])), int(round(cents[isl_lbl, 1]))

            # Identify the specific letter aperture enclosing this counter island so bridge never clips sibling letters
            touch_ap = cc_ap_before[cv2.dilate(isl_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0]
            host_ap_ids = [int(v) for v in np.unique(touch_ap) if v > 0]
            host_ap_mask = np.isin(cc_ap_before, host_ap_ids) if host_ap_ids else cur_letters
            allowed_bridge_env = plq & (isl_mask | host_ap_mask | main_mask)
            other_orig_isl = orig_islands_mask & (~isl_mask)

            hys, hxs = np.where(host_ap_mask)
            if len(hys) > 0:
                hx0, hx1 = int(hxs.min()), int(hxs.max())
                hy0, hy1 = int(hys.min()), int(hys.max())
                stem_w = min(max(1, (hx1 - hx0) // 4), max(2, int(round(0.70 * ppm_f))))
                left_cov = float(host_ap_mask[hy0:hy1 + 1, hx0:hx0 + stem_w].any(axis=1).mean())
                right_cov = float(host_ap_mask[hy0:hy1 + 1, max(0, hx1 - stem_w + 1):hx1 + 1].any(axis=1).mean())
                tall_enough = (hy1 - hy0) >= int(round(4.0 * ppm_f))
                has_left_stem = tall_enough and (left_cov >= 0.82)
                has_right_stem = tall_enough and (not has_left_stem) and (right_cov >= 0.82)
                other_in_host = other_orig_isl[hy0:hy1 + 1, hx0:hx1 + 1]
                is_stacked_dual_8 = False
                stacked_want_dir = "up"
                if (not has_left_stem) and (not has_right_stem) and other_in_host.any():
                    oys, oxs = np.where(other_in_host)
                    ocy = float(hy0) + float(oys.mean())
                    ocx = float(hx0) + float(oxs.mean())
                    if abs(float(cy) - ocy) >= max(3.0, 1.5 * ppm_f) and abs(float(cx) - ocx) <= max(4.0, 1.5 * ppm_f):
                        is_stacked_dual_8 = True
                        stacked_want_dir = "up" if float(cy) < ocy else "down"
                gh_ap = hy1 - hy0 + 1
                top_band = host_ap_mask[hy0:hy0 + max(2, gh_ap // 4), :]
                bot_band = host_ap_mask[max(hy0, hy1 - max(2, gh_ap // 4) + 1):hy1 + 1, :]
                top_xs = np.where(top_band.any(axis=0))[0]
                bot_xs = np.where(bot_band.any(axis=0))[0]
                top_span = int(top_xs.max() - top_xs.min()) if len(top_xs) else (hx1 - hx0)
                bot_span = int(bot_xs.max() - bot_xs.min()) if len(bot_xs) else (hx1 - hx0)
                mid_x = (hx0 + hx1) // 2
                open_bot_arch = not host_ap_mask[max(hy0, hy1 - max(1, gh_ap // 8)):hy1 + 1, max(0, mid_x - 1):min(W, mid_x + 2)].any()
                is_apex_arch_glyph = bool(
                    tall_enough
                    and (not has_left_stem)
                    and (not has_right_stem)
                    and (top_span <= 0.58 * max(1, bot_span))
                    and (cy < hy0 + 0.55 * float(gh_ap))
                    and open_bot_arch
                )
            else:
                hx0, hx1, hy0, hy1 = 0, W - 1, 0, H - 1
                has_left_stem = False
                has_right_stem = False
                is_stacked_dual_8 = False
                stacked_want_dir = "up"
                is_apex_arch_glyph = False

            for allow_merged_target in (False, True):
                found_in_pass = False
                for dname, dx, dy in cardinal_dirs:
                    x, y = cx, cy
                    hit_target = False
                    cut_steps = 0
                    in_letter = False
                    tx, ty = cx, cy
                    while True:
                        x += dx
                        y += dy
                        if not (0 <= x < W and 0 <= y < H):
                            break
                        if not plq[y, x]:
                            break
                        if (not allow_merged_target) and other_orig_isl[y, x]:
                            # Never shoot across an interior crossbar into a sibling counter island (e.g. '8', 'B')
                            break
                        target_hit = main_mask[y, x] if allow_merged_target else orig_main_mask[y, x]
                        if target_hit:
                            hit_target = True
                            tx = min(W - 1, max(0, x + dx)) if plq[min(H - 1, max(0, y + dy)), min(W - 1, max(0, x + dx))] else x
                            ty = min(H - 1, max(0, y + dy)) if plq[min(H - 1, max(0, y + dy)), min(W - 1, max(0, x + dx))] else y
                            break
                        if cur_letters[y, x]:
                            in_letter = True
                            cut_steps += 1
                        elif cc_lab[y, x] != isl_lbl:
                            break
                    if not hit_target or not in_letter or cut_steps <= 0:
                        continue

                    exits_outer = (
                        (dx < 0 and tx <= hx0)
                        or (dx > 0 and tx >= hx1)
                        or (dy < 0 and ty <= hy0)
                        or (dy > 0 and ty >= hy1)
                    )
                    b_raw = np.zeros((H, W), dtype=bool)
                    if dx != 0:
                        x_a, x_b = min(cx, tx), max(cx, tx)
                        b_raw[max(0, cy - lo_b):min(H, cy + hi_b + 1), x_a:x_b + 1] = True
                    else:
                        y_a, y_b = min(cy, ty), max(cy, ty)
                        b_raw[y_a:y_b + 1, max(0, cx - lo_b):min(W, cx + hi_b + 1)] = True
                    b_mask = b_raw & allowed_bridge_env
                    cand_letters = cur_letters & (~b_mask)
                    # Trim only razor-thin (<0.55mm) tips directly touching the bridge without eroding curved stroke ends
                    roi_b = (cv2.dilate(b_mask.astype(np.uint8), k_roi) > 0) & host_ap_mask
                    if roi_b.any():
                        ys_r, xs_r = np.where(roi_b)
                        ry0, ry1 = max(0, int(ys_r.min()) - k_sliv_d), min(H, int(ys_r.max()) + k_sliv_d + 1)
                        rx0, rx1 = max(0, int(xs_r.min()) - k_sliv_d), min(W, int(xs_r.max()) + k_sliv_d + 1)
                        sub_l = cand_letters[ry0:ry1, rx0:rx1].astype(np.uint8)
                        op_sub = cv2.morphologyEx(sub_l, cv2.MORPH_OPEN, k_sliv) > 0
                        spur = (sub_l > 0) & (~op_sub) & roi_b[ry0:ry1, rx0:rx1]
                        if spur.any():
                            cand_letters[ry0:ry1, rx0:rx1][spur] = False
                    cand_stencil = plq & (~cand_letters)
                    n_cc_after = int(cv2.connectedComponents(cand_stencil.astype(np.uint8), connectivity=8)[0] - 1)
                    if n_cc_after >= (n_cc - 1):
                        continue

                    n_ap_after, _, st_ap_after, _ = cv2.connectedComponentsWithStats(cand_letters.astype(np.uint8), connectivity=8)
                    n_ap_after -= 1
                    splits = max(0, n_ap_after - n_ap_before)
                    min_ap_a = min(
                        (float(st_ap_after[k, cv2.CC_STAT_AREA]) / p2 for k in range(1, n_ap_after + 1)),
                        default=0.0,
                    )
                    creates_confetti = 1 if min_ap_a < 3.2 else 0
                    cut_mm = float(cut_steps) / ppm_f

                    if has_left_stem:
                        pref_dir = {"left": 0, "up": 1, "right": 2, "down": 3}[dname]
                        rank = (
                            1 if allow_merged_target else 0,
                            creates_confetti,
                            splits,
                            0 if exits_outer else 1,
                            pref_dir,
                            int(round(cut_mm / 0.25)),
                            cut_mm,
                        )
                    elif has_right_stem:
                        pref_dir = {"right": 0, "up": 1, "left": 2, "down": 3}[dname]
                        rank = (
                            1 if allow_merged_target else 0,
                            creates_confetti,
                            splits,
                            0 if exits_outer else 1,
                            pref_dir,
                            int(round(cut_mm / 0.25)),
                            cut_mm,
                        )
                    elif is_stacked_dual_8:
                        # Vertically stacked dual-counter glyph ('8'): bridge top arch 'up' and bottom arch 'down'
                        # so figure-8 outer loops & central crossbar stay 100% symmetrical and legible.
                        rank = (
                            1 if allow_merged_target else 0,
                            creates_confetti,
                            0 if dname == stacked_want_dir else 1,
                            0 if exits_outer else 1,
                            splits,
                            int(round(cut_mm / 0.25)),
                            cut_mm,
                        )
                    elif is_apex_arch_glyph:
                        exits_row_outer = (
                            (dx < 0 and not host_ap_mask[ty, :max(0, tx)].any())
                            or (dx > 0 and not host_ap_mask[ty, min(W, tx + 1):].any())
                            or (dy < 0 and ty <= hy0)
                            or (dy > 0 and ty >= hy1)
                        )
                        # Preserve both pointed apex peak & horizontal crossbar on 'A' by bridging laterally across one leg
                        pref_dir = {"left": 0, "right": 1, "up": 2, "down": 3}[dname]
                        rank = (
                            1 if allow_merged_target else 0,
                            creates_confetti,
                            splits,
                            0 if exits_row_outer else 1,
                            0 if dx != 0 else 1,
                            pref_dir,
                            int(round(cut_mm / 0.25)),
                            cut_mm,
                        )
                    else:
                        lat_pen = 0 if exits_outer else (0 if dx != 0 else 1)
                        cut_bucket = int(round(cut_mm / 0.25)) if exits_outer else 0
                        pref_dir = (
                            {"up": 0, "down": 1, "left": 2, "right": 3}[dname]
                            if exits_outer
                            else {"left": 0, "right": 1, "up": 2, "down": 3}[dname]
                        )
                        rank = (
                            1 if allow_merged_target else 0,
                            creates_confetti,
                            splits,
                            0 if exits_outer else 1,
                            lat_pen,
                            cut_bucket,
                            pref_dir,
                            cut_mm,
                        )
                    if best_choice is None or rank < best_choice[0]:
                        best_choice = (rank, cand_letters, cand_stencil)
                    found_in_pass = True
                if found_in_pass and not allow_merged_target:
                    break

        if best_choice is None:
            # Euclidean fallback: connect nearest remaining counter island directly to main_mask
            d_main, (iy_m, ix_m) = distance_transform_edt(~main_mask, return_indices=True)
            rem_mask = stencil_fg & (~main_mask)
            ry, rx = np.where(rem_mask)
            if len(ry) == 0:
                break
            k_best = int(np.argmin(d_main[ry, rx]))
            y1, x1 = int(ry[k_best]), int(rx[k_best])
            y2, x2 = int(iy_m[y1, x1]), int(ix_m[y1, x1])
            b_u8 = np.zeros((H, W), dtype=np.uint8)
            cv2.line(b_u8, (x1, y1), (x2, y2), 1, thickness=bridge_px)
            cur_letters = cur_letters & (~((b_u8 > 0) & plq))
            stencil_fg = plq & (~cur_letters)
            bridges_added += 1
        else:
            _, cur_letters, stencil_fg = best_choice
            bridges_added += 1

    # Prune any sub-1.5 mm^2 stray cutout specks inside stencil_fg (never real letters or >= 3.5 mm^2 dots)
    holes_final = binary_fill_holes(stencil_fg) & (~stencil_fg)
    n_hf, cc_hf, st_hf, _ = cv2.connectedComponentsWithStats(holes_final.astype(np.uint8), connectivity=8)
    for lbl in range(1, n_hf):
        if (float(st_hf[lbl, cv2.CC_STAT_AREA]) / p2) < 1.50:
            stencil_fg[cc_hf == lbl] = True
            cur_letters[cc_hf == lbl] = False

    # Reinforce any narrow (<1.18 mm) solid-paper bay mouths (e.g. inside 'S', 'E', 'C', '3', '5', '2') or tight webs
    # in stencil_fg so mat-peel erosion stays strictly 1 CC without encroaching into adjacent letter bowls/counters.
    stencil_fg = reinforce_stencil_sheet_webs(
        stencil_fg,
        plq,
        ppm_f,
        min_neck_mm=1.18,
        min_comp_area_mm2=0.22,
        min_aperture_mm2=3.2,
        bridge_px=bridge_px,
    )
    cur_letters = plq & (~stencil_fg)

    n_final_cc = int(cv2.connectedComponents(stencil_fg.astype(np.uint8), connectivity=8)[0] - 1)
    assert n_final_cc == 1, f"Stencil foreground sheet must be strictly 1 piece, got {n_final_cc}"
    holes_clean = binary_fill_holes(stencil_fg) & (~stencil_fg)
    expected_apertures = int(cv2.connectedComponents(holes_clean.astype(np.uint8), connectivity=8)[0] - 1)
    return {
        "plaque_bg_mask": plq,
        "stencil_fg_mask": stencil_fg,
        "bridged_letters_mask": cur_letters,
        "expected_text_apertures": expected_apertures,
        "bridges_added": bridges_added,
    }


def _find_glyph_edt_issues(
    mask_b: np.ndarray,
    ppm: float,
    min_neck_mm: float = 1.0,
    min_max_w_mm: float = 2.05,
    min_area_mm2: float = 26.0,
    min_comp_area_mm2: float = 1.05,
):
    """Audit glyphs via Gate #10 exact-EDT (20 px/mm) and return (ok, pinch_pairs_native_xy)."""
    m_full = mask_b > 0
    if not m_full.any() or float(ppm) <= 0.0:
        return False, []
    ys, xs = np.where(m_full)
    H_f, W_f = m_full.shape
    y0 = max(0, int(ys.min()) - 2)
    y1 = min(H_f, int(ys.max()) + 3)
    x0 = max(0, int(xs.min()) - 2)
    x1 = min(W_f, int(xs.max()) + 3)
    crop = m_full[y0:y1, x0:x1].astype(np.uint8)
    ch_n, cw_n = crop.shape

    ppm_f = float(ppm)
    if ppm_f < 20.0:
        eff_ppm = 20.0
        scale = eff_ppm / ppm_f
        nh = max(8, int(round(ch_n * scale)))
        nw = max(8, int(round(cw_n * scale)))
        m_hi = (cv2.resize(crop * 255, (nw, nh), interpolation=cv2.INTER_LINEAR) >= 128).astype(np.uint8)
    else:
        eff_ppm = ppm_f
        m_hi = crop
    if cv2.countNonZero(m_hi) == 0:
        return False, []

    sx_to_native = float(cw_n) / float(m_hi.shape[1])
    sy_to_native = float(ch_n) / float(m_hi.shape[0])

    dist = cv2.distanceTransform(np.pad(m_hi, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    max_w_mm = 2.0 * float(dist.max()) / eff_ppm
    area_mm2 = float(cv2.countNonZero(m_hi)) / (eff_ppm * eff_ppm)
    if max_w_mm < float(min_max_w_mm) or area_mm2 < float(min_area_mm2):
        return False, []

    r_open = 0.50 * float(min_neck_mm) * eff_ppm
    r_fine = 0.375 * float(min_neck_mm) * eff_ppm
    min_eroded_lobe_px = max(4, int(round(0.18 * eff_ppm * eff_ppm)))
    min_pinch_seed_px = max(2, int(round(0.015 * eff_ppm * eff_ppm)))
    min_comp_px = max(4, int(round(float(min_comp_area_mm2) * eff_ppm * eff_ppm)))

    er_open = (dist >= (r_open + 0.5)).astype(np.uint8)
    er_pinch = (dist >= r_open).astype(np.uint8)
    er_fine = (dist >= (r_fine + 0.5)).astype(np.uint8)
    if cv2.countNonZero(er_open) > 0:
        d_open = cv2.distanceTransform((er_open == 0).astype(np.uint8), cv2.DIST_L2, 5)
        opened = ((d_open <= r_open) & (m_hi > 0)).astype(np.uint8)
    else:
        return False, []

    n_b, cc_b, st_b, _ = cv2.connectedComponentsWithStats(m_hi, connectivity=8)
    if n_b <= 1:
        return False, []

    all_ok = True
    pinch_pairs = []

    def _closest_pair_native(sub_cc, lobe_ids, ox, oy):
        # Connect the largest lobe to its nearest sibling lobe across the pinch neck
        areas = [int(np.count_nonzero(sub_cc == lid)) for lid in lobe_ids]
        main_id = lobe_ids[int(np.argmax(areas))]
        main_m = sub_cc == main_id
        d_map, (iy_m, ix_m) = distance_transform_edt(~main_m, return_indices=True)
        best = None
        for lid in lobe_ids:
            if lid == main_id:
                continue
            ly, lx = np.where(sub_cc == lid)
            if len(ly) == 0:
                continue
            k = int(np.argmin(d_map[ly, lx]))
            dv = float(d_map[ly[k], lx[k]])
            if best is None or dv < best[0]:
                y2_h, x2_h = int(ly[k]), int(lx[k])
                y1_h, x1_h = int(iy_m[y2_h, x2_h]), int(ix_m[y2_h, x2_h])
                p1 = (x0 + int(round((ox + x1_h) * sx_to_native)), y0 + int(round((oy + y1_h) * sy_to_native)))
                p2 = (x0 + int(round((ox + x2_h) * sx_to_native)), y0 + int(round((oy + y2_h) * sy_to_native)))
                best = (dv, p1, p2)
        return (best[1], best[2]) if best is not None else None

    for lbl in range(1, n_b):
        if int(st_b[lbl, cv2.CC_STAT_AREA]) < min_comp_px:
            return False, []
        bx = int(st_b[lbl, cv2.CC_STAT_LEFT])
        by = int(st_b[lbl, cv2.CC_STAT_TOP])
        bw = int(st_b[lbl, cv2.CC_STAT_WIDTH])
        bh = int(st_b[lbl, cv2.CC_STAT_HEIGHT])
        comp = cc_b[by:by + bh, bx:bx + bw] == lbl

        sub_open = (comp & (opened[by:by + bh, bx:bx + bw] > 0)).astype(np.uint8)
        n_op, cc_op = cv2.connectedComponents(sub_open, connectivity=8)
        if n_op - 1 == 0:
            return False, []
        if n_op - 1 > 1:
            all_ok = False
            pair = _closest_pair_native(cc_op, list(range(1, n_op)), bx, by)
            if pair is not None:
                pinch_pairs.append(pair)
            continue

        sub_eo = (comp & (er_open[by:by + bh, bx:bx + bw] > 0)).astype(np.uint8)
        sub_ep = (comp & (er_pinch[by:by + bh, bx:bx + bw] > 0)).astype(np.uint8)
        n_ep, cc_ep = cv2.connectedComponents(sub_ep, connectivity=8)
        if n_ep > 2:
            eo_vals = cc_ep[sub_eo > 0]
            if eo_vals.size > 0:
                counts = np.bincount(eo_vals, minlength=n_ep)
                sig_ep = [el for el in range(1, n_ep) if int(counts[el]) >= min_pinch_seed_px]
                if len(sig_ep) > 1:
                    all_ok = False
                    pair = _closest_pair_native(cc_ep, sig_ep, bx, by)
                    if pair is not None:
                        pinch_pairs.append(pair)
                    continue

        sub_ef = (comp & (er_fine[by:by + bh, bx:bx + bw] > 0)).astype(np.uint8)
        n_er, cc_er, st_er, _ = cv2.connectedComponentsWithStats(sub_ef, connectivity=8)
        sig_er = [el for el in range(1, n_er) if int(st_er[el, cv2.CC_STAT_AREA]) >= min_eroded_lobe_px]
        if len(sig_er) > 1:
            all_ok = False
            pair = _closest_pair_native(cc_er, sig_er, bx, by)
            if pair is not None:
                pinch_pairs.append(pair)

    return all_ok, pinch_pairs


def validate_cuttable_glyph_mask(
    mask_b: np.ndarray,
    ppm: float,
    min_neck_mm: float = 1.0,
    min_max_w_mm: float = 2.05,
    min_area_mm2: float = 26.0,
    min_comp_area_mm2: float = 1.05,
) -> bool:
    """Return True iff every glyph in mask_b satisfies Gate #10 exact-EDT peel, width, and area thresholds at ppm."""
    ok, _ = _find_glyph_edt_issues(
        mask_b,
        ppm,
        min_neck_mm=min_neck_mm,
        min_max_w_mm=min_max_w_mm,
        min_area_mm2=min_area_mm2,
        min_comp_area_mm2=min_comp_area_mm2,
    )
    return bool(ok)


def reinforce_glyph_pinches(
    mask_b: np.ndarray,
    ppm: float,
    min_neck_mm: float = GLYPH_REINFORCE_FLOOR_MM,
    clip_mask: np.ndarray = None,
    max_iters: int = 3,
) -> np.ndarray:
    """Locally reinforce sub-floor internal glyph pinches and slender stems without fusing letters or counter holes."""
    cur = (mask_b > 0).copy()
    if not cur.any() or float(ppm) <= 0.0:
        return cur
    ppm_f = float(ppm)
    eff_neck_mm = max(float(min_neck_mm), GLYPH_REINFORCE_FLOOR_MM)
    n_cc0 = int(cv2.connectedComponents(cur.astype(np.uint8), connectivity=8)[0] - 1)
    n_holes0 = _count_real_interior_holes(cur, ppm_f, min_hole_mm2=1.0)
    thick_cands = sorted(
        {
            max(3, int(math.ceil((eff_neck_mm + 0.30) * ppm_f))),
            max(3, int(math.ceil((eff_neck_mm + 0.15) * ppm_f))),
        },
        reverse=True,
    )
    max_gap_px = 3.2 * ppm_f
    k_stem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for _ in range(max_iters):
        ok, pairs = _find_glyph_edt_issues(cur, ppm_f, min_neck_mm=eff_neck_mm)
        if ok:
            break
        progressed = False
        if pairs:
            for p1, p2 in pairs:
                if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > max_gap_px:
                    continue
                for thick_px in thick_cands:
                    cand = cur.astype(np.uint8).copy()
                    cv2.line(cand, p1, p2, 1, thickness=thick_px)
                    cand_b = cand > 0
                    if clip_mask is not None:
                        cand_b &= (clip_mask > 0)
                    n_cc1 = int(cv2.connectedComponents(cand_b.astype(np.uint8), connectivity=8)[0] - 1)
                    if n_cc1 != n_cc0:
                        continue
                    if _count_real_interior_holes(cand_b, ppm_f, min_hole_mm2=1.0) != n_holes0:
                        continue
                    if np.any(cand_b != cur):
                        cur = cand_b
                        progressed = True
                        break
        else:
            # Uniformly slender glyph components (e.g. '!' dot or narrow 'I'/'7' stem with max_w < eff_neck_mm):
            # gently thicken ONLY those thin components by 1px while strictly preserving letter separation and holes.
            n_g, cc_g = cv2.connectedComponents(cur.astype(np.uint8), connectivity=8)
            for lbl in range(1, n_g):
                comp = cc_g == lbl
                dt_c = cv2.distanceTransform(
                    np.pad(comp.astype(np.uint8), 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                )[1:-1, 1:-1]
                max_w_c = 2.0 * float(dt_c.max()) / ppm_f
                if max_w_c >= eff_neck_mm + 0.10:
                    continue
                dil_c = cv2.dilate(comp.astype(np.uint8), k_stem) > 0
                cand_b = cur | dil_c
                if clip_mask is not None:
                    cand_b &= (clip_mask > 0)
                if int(cv2.connectedComponents(cand_b.astype(np.uint8), connectivity=8)[0] - 1) != n_cc0:
                    continue
                if _count_real_interior_holes(cand_b, ppm_f, min_hole_mm2=1.0) != n_holes0:
                    continue
                if np.any(cand_b != cur):
                    cur = cand_b
                    progressed = True
        if not progressed:
            break
    return cur


def _render_clean_text_mask(lines, target_w_mm=140.0, ppm=5.0,
                            halo_step_mm=2.4, n_halos=2, styles=None,
                            *, track_mm=1.45, stencil_mode=True):
    """Render pristine tracked cut-out letters guaranteed to fit strictly inside target_w_mm with stencil-safe webs."""
    for raw_ln in lines:
        cleaned = (raw_ln or "").strip()
        if not cleaned or not CUTTABLE_TEXT_RE.fullmatch(cleaned):
            raise ValueError(
                "Custom text must use cuttable ASCII letters, numbers, and basic punctuation "
                "(emoji and non-Latin glyphs cannot be cut cleanly on cardstock)."
            )
    if styles is None:
        styles = ["rounded"] * len(lines)
    lines, styles = _wrap_long_lines(lines, styles, max_chars=18)
    ppm_f = float(ppm)
    margin_mm = n_halos * halo_step_mm + (2.0 if stencil_mode else 5.0)
    in_w_px = max(32, int(round((target_w_mm - 2.0 * margin_mm) * ppm_f)))
    pad_px = max(18, int(round((margin_mm + 2.0) * ppm_f)))
    W = in_w_px + 2 * pad_px
    max_line_w = max(24, W - 2 * max(4, pad_px // 2))

    tmp = Image.new("L", (max(2400, W * 2), 600), 0)
    dt = ImageDraw.Draw(tmp)
    dot_diam_mm = 2.25 if stencil_mode else 1.85
    dot_gap_mm = 1.30 if stencil_mode else 0.70
    min_web_req_mm = 1.25 if stencil_mode else 0.0
    eff_track_px = max(2, int(math.ceil(max(float(track_mm), 1.35) * ppm_f))) if stencil_mode else 0
    space_px = max(6, int(round(2.8 * ppm_f)))

    def _all_glyphs_cuttable(mask_b: np.ndarray) -> bool:
        if stencil_mode and _min_inter_cc_gap_mm(mask_b, ppm_f) < 1.18:
            return False
        return validate_cuttable_glyph_mask(
            mask_b,
            ppm_f,
            min_neck_mm=1.02,
            min_max_w_mm=2.15,
            min_area_mm2=28.0,
            min_comp_area_mm2=1.05,
        )

    def _render_single_line_tracked(txt: str, st: str, f_sz: int) -> np.ndarray:
        font = _load_font_safe(st, f_sz)
        if st == "script" or not stencil_mode:
            bb2 = dt.textbbox((0, 0), txt, font=font)
            lw = max(8, bb2[2] - bb2[0] + 16)
            lh = max(12, bb2[3] - bb2[1] + 16)
            lim = Image.new("L", (lw, lh), 0)
            ImageDraw.Draw(lim).text((8 - bb2[0], 8 - bb2[1]), txt, fill=255, font=font)
            return np.array(lim) > 127
        lbb = dt.textbbox((0, 0), txt, font=font)
        lh = max(12, lbb[3] - lbb[1] + 16)
        y_off = 8 - lbb[1]
        cimgs = []
        for ch in txt:
            if ch == " ":
                cimgs.append(None)
                continue
            cb = dt.textbbox((0, 0), ch, font=font)
            cw = max(2, cb[2] - cb[0] + 8)
            im = Image.new("L", (cw, lh), 0)
            ImageDraw.Draw(im).text((4 - cb[0], y_off), ch, fill=255, font=font)
            arr_c = np.array(im) > 127
            _, xs_c = np.where(arr_c)
            if len(xs_c) > 0:
                cimgs.append(arr_c[:, int(xs_c.min()):int(xs_c.max()) + 1])
        if not any(c is not None for c in cimgs):
            return np.zeros((lh, 16), dtype=bool)
        tw_row = (
            sum((space_px if c is None else c.shape[1]) for c in cimgs)
            + eff_track_px * max(0, len(cimgs) - 1)
        )
        rc = np.zeros((lh, tw_row + 16), dtype=bool)
        x = 8
        for c in cimgs:
            if c is None:
                x += space_px + eff_track_px
            else:
                rc[:, x:x + c.shape[1]] |= c
                x += c.shape[1] + eff_track_px
        ys_r, xs_r = np.where(rc)
        if len(ys_r) == 0:
            return rc
        return rc[int(ys_r.min()):int(ys_r.max()) + 1, int(xs_r.min()):int(xs_r.max()) + 1]

    def _try_render_and_harden(cur_lines, cur_styles, *, uniform_font: bool = False):
        line_imgs = []
        raw_sizes = []
        max_f_sz = max(48, int(round(16.0 * ppm_f))) if stencil_mode else 120
        for txt, st in zip(cur_lines, cur_styles):
            f_ref = _load_font_safe(st, 120)
            if st == "script" or not stencil_mode:
                bb = dt.textbbox((0, 0), txt, font=f_ref)
                tw = max(1, bb[2] - bb[0])
                scale = min(1.0, (in_w_px * 0.92) / float(tw))
            else:
                n_sp = txt.count(" ")
                fixed_px = eff_track_px * max(0, len(txt) - 1) + space_px * n_sp
                ink_budget = max(20.0, in_w_px * 0.94 - float(fixed_px))
                ink_120 = 0
                for ch in txt:
                    if ch == " ":
                        continue
                    cb = dt.textbbox((0, 0), ch, font=f_ref)
                    ink_120 += max(1, cb[2] - cb[0])
                scale = min(1.0, ink_budget / float(max(1, ink_120)))
            if len(cur_lines) > 1 and st == "script":
                scale *= 0.80
            raw_sizes.append(min(max_f_sz, max(10, int(round(120 * scale)))))
        if uniform_font and len(raw_sizes) > 1:
            uni_sz = min(raw_sizes)
            raw_sizes = [uni_sz] * len(raw_sizes)
        for txt, st, f_sz in zip(cur_lines, cur_styles, raw_sizes):
            arr = _render_single_line_tracked(txt, st, f_sz)
            while arr.shape[1] > max_line_w and f_sz > 8:
                f_sz = max(8, int(f_sz * 0.88))
                arr = _render_single_line_tracked(txt, st, f_sz)
            if arr.shape[1] > max_line_w:
                nh = max(8, int(round(arr.shape[0] * (max_line_w / float(arr.shape[1])))))
                arr = cv2.resize(arr.astype(np.uint8) * 255, (max_line_w, nh), interpolation=cv2.INTER_AREA) > 127
            line_imgs.append(arr)

        gap_px = max(6, int(round((2.6 if stencil_mode else 2.2) * ppm_f)))
        tot_h = sum(im.shape[0] for im in line_imgs) + gap_px * max(0, len(line_imgs) - 1)
        H = tot_h + 2 * pad_px
        raw_canvas = np.zeros((H, W), dtype=bool)

        y_cur = pad_px
        for lim in line_imgs:
            lh, lw = lim.shape
            x_off = max(0, (W - lw) // 2)
            w_fit = min(lw, W - x_off)
            raw_canvas[y_cur:y_cur + lh, x_off:x_off + w_fit] |= lim[:, :w_fit]
            y_cur += lh + gap_px

        raw_canvas = _fill_subkerf_aa_holes(raw_canvas, ppm_f, max_speck_mm2=0.25)
        n_raw = int(cv2.connectedComponents(raw_canvas.astype(np.uint8), connectivity=8)[0] - 1)
        h_raw = _count_real_interior_holes(raw_canvas, ppm_f, min_hole_mm2=1.0)

        def _polish_dots_and_gaps(m_in: np.ndarray) -> np.ndarray:
            m_out = _upsize_punctuation_dots(
                m_in,
                ppm_f,
                target_diam_mm=dot_diam_mm,
                min_gap_mm=dot_gap_mm,
                min_non_dot_area_mm2=(3.55 if stencil_mode else 0.0),
            )
            if stencil_mode:
                m_out = _enforce_min_aperture_gaps(m_out, ppm_f, min_gap_mm=dot_gap_mm)
            return m_out

        canvas = _polish_dots_and_gaps(raw_canvas)

        if (
            (not stencil_mode or _min_inter_cc_gap_mm(canvas, ppm_f) >= min_web_req_mm)
            and validate_cuttable_glyph_mask(
                canvas,
                ppm_f,
                min_neck_mm=GLYPH_REINFORCE_FLOOR_MM,
                min_max_w_mm=2.15,
                min_area_mm2=28.0,
                min_comp_area_mm2=1.05,
            )
        ):
            return canvas

        reinf = _polish_dots_and_gaps(reinforce_glyph_pinches(canvas, ppm_f, min_neck_mm=GLYPH_REINFORCE_FLOOR_MM))
        if (
            int(cv2.connectedComponents(reinf.astype(np.uint8), connectivity=8)[0] - 1) == n_raw
            and _count_real_interior_holes(reinf, ppm_f, min_hole_mm2=1.0) == h_raw
            and _all_glyphs_cuttable(reinf)
        ):
            return reinf

        if _all_glyphs_cuttable(canvas):
            return canvas

        # Allow subtle 1px boldening only if it NEVER merges CCs, seals real counter holes (>=1.0mm^2), or breaks stencil webs
        k_b3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bold_raw = cv2.dilate(raw_canvas.astype(np.uint8), k_b3) > 0
        n_after = int(cv2.connectedComponents(bold_raw.astype(np.uint8), connectivity=8)[0] - 1)
        h_after = _count_real_interior_holes(bold_raw, ppm_f, min_hole_mm2=1.0)
        bold_cand = None
        if n_after == n_raw and h_after == h_raw:
            bold_cand = bold_raw
        else:
            # Per-component safe 1px bolding when global dilation would pinch a dot or counter hole
            cur_pb = raw_canvas.copy()
            n_g, cc_g = cv2.connectedComponents(cur_pb.astype(np.uint8), connectivity=8)
            safe_g = (dot_gap_mm + 0.40 / ppm_f) if stencil_mode else (0.50 / ppm_f)
            for lbl in range(1, n_g):
                comp = cc_g == lbl
                other = cur_pb & (~comp)
                dil_c = cv2.dilate(comp.astype(np.uint8), k_b3) > 0
                if other.any() and float((distance_transform_edt(~other) / ppm_f)[dil_c].min()) < safe_g:
                    continue
                cand_b = other | dil_c
                if (
                    int(cv2.connectedComponents(cand_b.astype(np.uint8), connectivity=8)[0] - 1) == n_raw
                    and _count_real_interior_holes(cand_b, ppm_f, min_hole_mm2=1.0) == h_raw
                ):
                    cur_pb = cand_b
            if np.any(cur_pb != raw_canvas):
                bold_cand = cur_pb
        if bold_cand is not None:
            bold = _polish_dots_and_gaps(bold_cand)
            if _all_glyphs_cuttable(bold):
                bold_reinf = _polish_dots_and_gaps(
                    reinforce_glyph_pinches(bold, ppm_f, min_neck_mm=GLYPH_REINFORCE_FLOOR_MM)
                )
                if (
                    int(cv2.connectedComponents(bold_reinf.astype(np.uint8), connectivity=8)[0] - 1) == n_raw
                    and _count_real_interior_holes(bold_reinf, ppm_f, min_hole_mm2=1.0) == h_raw
                    and _all_glyphs_cuttable(bold_reinf)
                ):
                    return bold_reinf
                return bold
            bold_reinf = _polish_dots_and_gaps(
                reinforce_glyph_pinches(bold, ppm_f, min_neck_mm=GLYPH_REINFORCE_FLOOR_MM)
            )
            if (
                int(cv2.connectedComponents(bold_reinf.astype(np.uint8), connectivity=8)[0] - 1) == n_raw
                and _count_real_interior_holes(bold_reinf, ppm_f, min_hole_mm2=1.0) == h_raw
                and _all_glyphs_cuttable(bold_reinf)
            ):
                return bold_reinf
        return None

    canvas = _try_render_and_harden(lines, styles, uniform_font=False)
    if canvas is None and len(lines) == 1 and len(lines[0].split()) >= 2:
        # Balanced 2-line fallback when a multi-word single line (e.g. "MERRY CHRISTMAS!" at 100mm) is too fine on 1 line
        wrapped_l, wrapped_s = _wrap_long_lines(lines, styles, max_chars=0)
        if len(wrapped_l) > 1:
            canvas = _try_render_and_harden(wrapped_l, wrapped_s, uniform_font=True)
            if canvas is None:
                canvas = _try_render_and_harden(wrapped_l, wrapped_s, uniform_font=False)
    if canvas is None:
        raise ValueError(
            "Custom banner text is too long or fine to cut cleanly at this craft size "
            "(strokes fall below 1.0 mm Joy Xtra peel / 2.0 mm minimum cardstock width thresholds). "
            "Shorten the text or choose a larger size preset."
        )
    return canvas


def extract_placement_guide_polylines(letter_mask, ppm, host_layer_idx,
                                      inset_mm=0.45, pen_color=PLACEMENT_GUIDE_HEX):
    """Extract inset closed-loop Mode-B Joy Pen placement guide polylines hidden beneath glued letters."""
    er_px = max(1, int(round(inset_mm * ppm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_px + 1, 2 * er_px + 1))
    eroded = cv2.erode(letter_mask.astype(np.uint8) * 255, k)
    cnts, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    eps = max(0.8, 0.35 * ppm)
    polylines = []
    for c in cnts:
        if cv2.contourArea(c) < 4.0:
            continue
        ap = cv2.approxPolyDP(c, eps, True)
        pts = [(float(p[0][0]), float(p[0][1])) for p in ap]
        if len(pts) >= 3:
            pts.append(pts[0])
            polylines.append(pts)
    if not polylines:
        return []
    return [{"host_layer_idx": int(host_layer_idx), "color": pen_color.upper(), "polylines_px": polylines}]
