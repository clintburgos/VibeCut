"""Fit and compile cardstock layers to exact physical frame dimensions within the Cricut Joy Xtra mat."""
import re

import cv2
import numpy as np

from contracts import PT_PER_MM


def _detect_uniform_border(arr, axis, from_start=True, max_frac=0.22):
    """Detect a uniform printed border strip (up to max_frac) sitting immediately before varied artwork."""
    n = arr.shape[axis]
    max_b = min(int(round(max_frac * n)), max(1, n // 4))
    if max_b < 2:
        return 0
    m = arr.shape[1 - axis]
    lo, hi = max(0, int(round(0.08 * m))), min(m, int(round(0.92 * m)))
    if hi <= lo:
        return 0

    def _get_line(idx):
        return arr[idx, lo:hi].astype(np.float32) if axis == 0 else arr[lo:hi, idx].astype(np.float32)

    ref = np.median(_get_line(0 if from_start else n - 1), axis=0)
    b = 0
    for k in range(max_b):
        idx = k if from_start else (n - 1 - k)
        line = _get_line(idx)
        if float(line.std(axis=0).mean()) < 4.5 and float(np.linalg.norm(np.median(line, axis=0) - ref)) < 12.0:
            b = k + 1
        else:
            break
    if b <= 1 or b >= max_b:
        return 0
    chk_lines = [_get_line((b + j) if from_start else (n - 1 - b - j)) for j in range(min(12, n - b))]
    if not chk_lines:
        return 0
    chk = np.concatenate(chk_lines, axis=0)
    return b if float(chk.std(axis=0).mean()) >= 10.0 else 0


def _smooth_reflect_strip(strip_src, fill_len, is_start=True, axis=0, max_ref_frac=0.08):
    """Reflect a shallow border band and dissolve into soft atmospheric depth (no hard seams or barcode streaks)."""
    arr = strip_src if axis == 0 else np.transpose(strip_src, (1, 0, 2))
    nh = arr.shape[0]
    h_ref = max(8, min(nh - 1, int(round(max_ref_frac * nh))))
    band = arr[:h_ref] if is_start else arr[nh - h_ref:]
    if is_start:
        ref = cv2.copyMakeBorder(band, fill_len, 0, 0, 0, cv2.BORDER_REFLECT_101)[:fill_len]
        t = np.linspace(1.0, 0.0, fill_len, dtype=np.float32)[:, None, None]
    else:
        ref = cv2.copyMakeBorder(band, 0, fill_len, 0, 0, cv2.BORDER_REFLECT_101)[h_ref:]
        t = np.linspace(0.0, 1.0, fill_len, dtype=np.float32)[:, None, None]
    ref_f = ref.astype(np.float32)
    sm1 = cv2.GaussianBlur(ref_f, (15, 15), 4.5)
    sm2 = cv2.GaussianBlur(ref_f, (41, 41), 14.0)
    w1 = np.clip(t * 2.5, 0.0, 1.0)
    w2 = np.clip((t - 0.25) / 0.75, 0.0, 1.0)
    out = ref_f * (1.0 - w1) + sm1 * w1
    out = np.clip(out * (1.0 - w2) + sm2 * w2, 0, 255).astype(np.uint8)
    return out if axis == 0 else np.transpose(out, (1, 0, 2))


def fit_image_to_interior(img_rgb, in_w_mm, in_h_mm, ppm=5.0):
    """Aspect-preserve fit img_rgb into interior (in_w_mm x in_h_mm) with seamless organic edge bleed."""
    target_w = int(round(in_w_mm * ppm))
    target_h = int(round(in_h_mm * ppm))
    ih, iw = img_rgb.shape[:2]
    if ih < 1 or iw < 1 or target_w < 1 or target_h < 1:
        raise ValueError(f"Invalid image or interior dimensions ({iw}x{ih} -> {target_w}x{target_h}).")
    aspect_ratio = float(max(iw, ih)) / float(min(iw, ih))
    scale = min(target_w / float(iw), target_h / float(ih))
    nw_f = float(iw) * scale
    nh_f = float(ih) * scale
    if aspect_ratio > 20.0 or (min(target_w, target_h) >= 32 and min(nw_f, nh_f) < 8.0):
        raise ValueError(
            f"Artwork aspect ratio ({iw}x{ih} px, {aspect_ratio:.1f}:1) is too extreme to cut safely on a cardstock frame."
        )
    nw = max(1, int(round(nw_f)))
    nh = max(1, int(round(nh_f)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=interp)
    if nw == target_w and nh == target_h:
        return resized

    edge_px = np.concatenate([
        resized[0, :, :], resized[-1, :, :], resized[:, 0, :], resized[:, -1, :]
    ], axis=0)
    bg_col = np.median(edge_px, axis=0).astype(np.uint8)
    canvas = np.full((target_h, target_w, 3), bg_col, dtype=np.uint8)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    if nw < 24 or nh < 24:
        return canvas

    # Portrait letterboxing: seamlessly continue top & bottom margins without slicing corner canopies or clouds flat
    if oy > 0:
        top_b = _detect_uniform_border(resized, axis=0, from_start=True)
        y0 = min(nh - 4, top_b + 2) if top_b > 0 else 0
        fill_top = oy + y0
        if top_b > 0:
            # Bordered artwork (e.g. ramen_shop): reflect only the shallow pure-canopy edge (~2.8% nh, strictly above
            # stars/clouds/roof) and gracefully tuck corner foliage behind the upper frame rim into a serene sky dome!
            h_leaf = max(10, min(nh - y0 - 1, int(round(0.028 * nh))))
            leaf_band = resized[y0:y0 + h_leaf].copy()
            left_b = _detect_uniform_border(resized, axis=1, from_start=True)
            right_b = _detect_uniform_border(resized, axis=1, from_start=False)
            if left_b > 0:
                leaf_band[:, :left_b + 2] = leaf_band[:, min(nw - 1, left_b + 2):min(nw - 1, left_b + 2) + 1]
            if right_b > 0:
                leaf_band[:, nw - right_b - 2:] = leaf_band[:, max(0, nw - right_b - 3):max(0, nw - right_b - 3) + 1]
            sky_col = np.median(leaf_band[:, nw // 3:2 * nw // 3].astype(np.float32), axis=(0, 1))
            ref_top = cv2.copyMakeBorder(leaf_band, fill_top, 0, 0, 0, cv2.BORDER_REFLECT_101)[:fill_top].astype(np.float32)
            xs = np.arange(nw, dtype=np.float32)
            cx = 0.5 * (nw - 1)
            canopy_h = max(34.0, 0.34 * float(fill_top))
            ext_top = np.empty((fill_top, nw, 3), dtype=np.float32)
            for y in range(fill_top):
                dy = float(fill_top - y)
                t_c = min(1.0, dy / canopy_h)
                # Arch foliage smoothly outward into corners over ~canopy_h px (rounded boughs, zero diagonal wedge!)
                sx = np.clip(cx + (xs - cx) / (1.0 + 1.45 * (t_c ** 1.6)), 0.0, float(nw - 1))
                i0 = np.floor(sx).astype(np.int32)
                i1 = np.minimum(nw - 1, i0 + 1)
                f = (sx - i0)[:, None]
                row_s = ref_top[y, i0] * (1.0 - f) + ref_top[y, i1] * f
                # Above canopy_h dissolve smoothly into the clean center sky tone
                fade_sky = float(np.clip((dy - 0.85 * canopy_h) / max(10.0, 0.35 * canopy_h), 0.0, 1.0))
                ext_top[y] = row_s * (1.0 - fade_sky) + sky_col[None, :] * fade_sky
            ext_blur = cv2.GaussianBlur(ext_top, (9, 9), 2.2)
            a_b = np.clip(np.linspace(0.35, 0.0, fill_top, dtype=np.float32), 0.0, 0.35)[:, None, None]
            canvas[0:fill_top, ox:ox + nw] = np.clip(ext_top * (1.0 - a_b) + ext_blur * a_b, 0, 255).astype(np.uint8)
        else:
            canvas[0:fill_top, ox:ox + nw] = _smooth_reflect_strip(
                resized, fill_top, is_start=True, axis=0, max_ref_frac=0.10
            )

    bot_start = oy + nh
    fill_bot = target_h - bot_start
    if fill_bot > 0:
        bot_b = _detect_uniform_border(resized, axis=0, from_start=False)
        if bot_b > 0:
            # Uniform bottom border (e.g. under a text banner): keep clean solid border, never mirror bottom text
            b_col = np.median(resized[nh - bot_b:nh].astype(np.float32), axis=(0, 1))
            canvas[bot_start:target_h, ox:ox + nw] = np.clip(b_col, 0, 255).astype(np.uint8)
        else:
            canvas[bot_start:target_h, ox:ox + nw] = _smooth_reflect_strip(
                resized, fill_bot, is_start=False, axis=0, max_ref_frac=0.032
            )

    # Landscape letterboxing: seamlessly continue left & right margins
    if ox > 0:
        left_b = _detect_uniform_border(resized, axis=1, from_start=True)
        if left_b > 0:
            l_col = np.median(resized[:, :left_b].astype(np.float32), axis=(0, 1))
            canvas[:, :ox] = np.clip(l_col, 0, 255).astype(np.uint8)
        else:
            canvas[:, :ox] = _smooth_reflect_strip(
                canvas[:, ox:ox + nw], ox, is_start=True, axis=1, max_ref_frac=0.06
            )
    right_start = ox + nw
    fill_right = target_w - right_start
    if fill_right > 0:
        right_b = _detect_uniform_border(resized, axis=1, from_start=False)
        if right_b > 0:
            r_col = np.median(resized[:, nw - right_b:].astype(np.float32), axis=(0, 1))
            canvas[:, right_start:target_w] = np.clip(r_col, 0, 255).astype(np.uint8)
        else:
            canvas[:, right_start:target_w] = _smooth_reflect_strip(
                canvas[:, ox:ox + nw], fill_right, is_start=False, axis=1, max_ref_frac=0.06
            )
    return canvas


def _rescale_svg_to_exact_pt(svg_path, target_w_pt, target_h_pt):
    """Rescale SVG width, height, viewBox, and numeric path coordinates when v8 clamped 560x740."""
    with open(svg_path, "r", encoding="utf-8") as f:
        txt = f.read()

    m_vb = re.search(r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"', txt)
    if not m_vb:
        return 1.0
    cur_w_pt = float(m_vb.group(1))
    cur_h_pt = float(m_vb.group(2))
    sx = target_w_pt / max(cur_w_pt, 1e-6)
    sy = target_h_pt / max(cur_h_pt, 1e-6)
    target_w_mm = target_w_pt / PT_PER_MM
    target_h_mm = target_h_pt / PT_PER_MM

    if abs(sx - 1.0) >= 1e-3 or abs(sy - 1.0) >= 1e-3:
        s = 0.5 * (sx + sy)
        def _scale_d(match):
            tokens = match.group(1).split()
            out = []
            xy = 0
            for tok in tokens:
                if tok in ("M", "L", "C", "Z"):
                    out.append(tok)
                    xy = 0
                else:
                    v = float(tok) * (sx if xy % 2 == 0 else sy)
                    out.append(f"{v:.2f}")
                    xy += 1
            return 'd="' + " ".join(out) + '"'
        txt = re.sub(r'\bd="([^"]+)"', _scale_d, txt)
        txt = re.sub(
            r'stroke-width="([0-9.]+)"',
            lambda m: f'stroke-width="{float(m.group(1)) * s:.2f}"',
            txt,
        )
    else:
        s = 1.0

    txt = re.sub(r'width="[0-9.]+(?:pt|mm)"', f'width="{target_w_mm:.2f}mm"', txt, count=1)
    txt = re.sub(r'height="[0-9.]+(?:pt|mm)"', f'height="{target_h_mm:.2f}mm"', txt, count=1)
    txt = re.sub(
        r'viewBox="0 0 [0-9.]+ [0-9.]+"',
        f'viewBox="0 0 {target_w_pt:.2f} {target_h_pt:.2f}"',
        txt,
        count=1,
    )
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(txt)
    return s
