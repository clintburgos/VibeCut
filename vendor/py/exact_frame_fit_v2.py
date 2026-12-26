"""Compile exact-scale cardstock layers with strict ID-safe SVG scaling."""
import math
import re

from contracts import JOY_XTRA_MAX_H_PT, JOY_XTRA_MAX_W_PT, PT_PER_MM
from .svg_compiler import compile_stack_to_svg_v8


def _rescale_svg_to_exact_pt_v2(svg_path, target_w_pt, target_h_pt):
    """Strictly rescale path geometry (\\bd=...) and viewBox while asserting all group IDs remain intact."""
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

    if abs(sx - 1.0) >= 1e-6 or abs(sy - 1.0) >= 1e-6:
        s = 0.5 * (sx + sy)

        def _scale_d(match):
            ops = _parse_d_to_abs_ops(match.group(1))
            out = []
            for op, coords in ops:
                if op == "M":
                    out.append(f"M {coords[0] * sx:.3f} {coords[1] * sy:.3f}")
                elif op == "L":
                    out.append(f"L {coords[0] * sx:.3f} {coords[1] * sy:.3f}")
                elif op == "C":
                    x1, y1, x2, y2, x3, y3 = coords
                    out.append(
                        f"C {x1 * sx:.3f} {y1 * sy:.3f} "
                        f"{x2 * sx:.3f} {y2 * sy:.3f} "
                        f"{x3 * sx:.3f} {y3 * sy:.3f}"
                    )
                elif op == "Q":
                    x1, y1, x2, y2 = coords
                    out.append(
                        f"Q {x1 * sx:.3f} {y1 * sy:.3f} "
                        f"{x2 * sx:.3f} {y2 * sy:.3f}"
                    )
                elif op == "Z":
                    out.append("Z")
            return 'd="' + " ".join(out) + '"'

        txt = re.sub(r'\bd="([^"]+)"', _scale_d, txt)
    else:
        s = 1.0

    txt = re.sub(r'width="[0-9.]+(?:pt|mm)"', f'width="{target_w_mm:.4f}mm"', txt, count=1)
    txt = re.sub(r'height="[0-9.]+(?:pt|mm)"', f'height="{target_h_mm:.4f}mm"', txt, count=1)
    txt = re.sub(
        r'viewBox="0 0 [0-9.]+ [0-9.]+"',
        f'viewBox="0 0 {target_w_pt:.4f} {target_h_pt:.4f}"',
        txt,
        count=1,
    )

    # Hard post-compile ID integrity assertion
    for gid in re.findall(r'\bid="([^"]+)"', txt):
        if not re.match(r'^L\d{2}_', gid):
            raise AssertionError(f"Corrupted group ID after rescale: {gid}")
        if "_Pen_" in gid and not re.search(r'_Pen_#?[0-9A-Fa-f]{6}$', gid):
            raise AssertionError(f"Corrupted Pen hex ID after rescale: {gid}")

    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(txt)
    return s


def _cubic_extrema_1d(p0: float, p1: float, p2: float, p3: float):
    """Return exact min and max of 1D cubic Bezier B(t) over t in [0, 1]."""
    vals = [p0, p3]
    a = -p0 + 3.0 * p1 - 3.0 * p2 + p3
    b = 2.0 * (p0 - 2.0 * p1 + p2)
    c = p1 - p0
    if abs(a) < 1e-12:
        if abs(b) > 1e-12:
            t = -c / b
            if 0.0 < t < 1.0:
                mt = 1.0 - t
                vals.append(mt * mt * mt * p0 + 3.0 * mt * mt * t * p1 + 3.0 * mt * t * t * p2 + t * t * t * p3)
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            for t in ((-b + sq) / (2.0 * a), (-b - sq) / (2.0 * a)):
                if 0.0 < t < 1.0:
                    mt = 1.0 - t
                    vals.append(mt * mt * mt * p0 + 3.0 * mt * mt * t * p1 + 3.0 * mt * t * t * p2 + t * t * t * p3)
    return min(vals), max(vals)


def _quad_extrema_1d(p0: float, p1: float, p2: float):
    """Return exact min and max of 1D quadratic Bezier B(t) over t in [0, 1]."""
    vals = [p0, p2]
    denom = p0 - 2.0 * p1 + p2
    if abs(denom) > 1e-12:
        t = (p0 - p1) / denom
        if 0.0 < t < 1.0:
            mt = 1.0 - t
            vals.append(mt * mt * p0 + 2.0 * mt * t * p1 + t * t * p2)
    return min(vals), max(vals)


_PATH_TOK_RE = re.compile(r"[MLHVCSQTZmlhvcsqtz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse_d_to_abs_ops(d_str: str):
    """Parse SVG path d string (M/L/H/V/C/S/Q/T/Z and relative) into absolute ('M'|'L'|'C'|'Q'|'Z', coords)."""
    tokens = _PATH_TOK_RE.findall(d_str or "")
    ops = []
    i = 0
    n = len(tokens)
    cmd = ""
    cx = cy = sx0 = sy0 = 0.0
    prev_cp_x = prev_cp_y = None
    prev_cmd = ""

    def _is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    while i < n:
        if _is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1
        elif not cmd:
            break

        if cmd in ("Z", "z"):
            ops.append(("Z", ()))
            cx, cy = sx0, sy0
            prev_cp_x = prev_cp_y = None
            prev_cmd = cmd
            cmd = ""
            continue

        if cmd in ("M", "m"):
            first = True
            while i + 1 < n and not _is_cmd(tokens[i]) and not _is_cmd(tokens[i + 1]):
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                i += 2
                if cmd == "m":
                    nx += cx
                    ny += cy
                if first:
                    ops.append(("M", (nx, ny)))
                    sx0, sy0 = nx, ny
                    first = False
                else:
                    ops.append(("L", (nx, ny)))
                cx, cy = nx, ny
                prev_cp_x = prev_cp_y = None
                prev_cmd = cmd
            continue

        if cmd in ("L", "l"):
            while i + 1 < n and not _is_cmd(tokens[i]) and not _is_cmd(tokens[i + 1]):
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                i += 2
                if cmd == "l":
                    nx += cx
                    ny += cy
                ops.append(("L", (nx, ny)))
                cx, cy = nx, ny
                prev_cp_x = prev_cp_y = None
                prev_cmd = cmd
            continue

        if cmd in ("H", "h"):
            while i < n and not _is_cmd(tokens[i]):
                nx = float(tokens[i])
                i += 1
                if cmd == "h":
                    nx += cx
                ops.append(("L", (nx, cy)))
                cx = nx
                prev_cp_x = prev_cp_y = None
                prev_cmd = cmd
            continue

        if cmd in ("V", "v"):
            while i < n and not _is_cmd(tokens[i]):
                ny = float(tokens[i])
                i += 1
                if cmd == "v":
                    ny += cy
                ops.append(("L", (cx, ny)))
                cy = ny
                prev_cp_x = prev_cp_y = None
                prev_cmd = cmd
            continue

        if cmd in ("C", "c"):
            while i + 5 < n and all(not _is_cmd(tokens[i + k]) for k in range(6)):
                x1, y1, x2, y2, x3, y3 = (float(tokens[i + k]) for k in range(6))
                i += 6
                if cmd == "c":
                    x1 += cx; y1 += cy
                    x2 += cx; y2 += cy
                    x3 += cx; y3 += cy
                ops.append(("C", (x1, y1, x2, y2, x3, y3)))
                prev_cp_x, prev_cp_y = x2, y2
                cx, cy = x3, y3
                prev_cmd = cmd
            continue

        if cmd in ("S", "s"):
            while i + 3 < n and all(not _is_cmd(tokens[i + k]) for k in range(4)):
                x2, y2, x3, y3 = (float(tokens[i + k]) for k in range(4))
                i += 4
                if cmd == "s":
                    x2 += cx; y2 += cy
                    x3 += cx; y3 += cy
                if prev_cmd in ("C", "c", "S", "s") and prev_cp_x is not None:
                    x1, y1 = 2.0 * cx - prev_cp_x, 2.0 * cy - prev_cp_y
                else:
                    x1, y1 = cx, cy
                ops.append(("C", (x1, y1, x2, y2, x3, y3)))
                prev_cp_x, prev_cp_y = x2, y2
                cx, cy = x3, y3
                prev_cmd = cmd
            continue

        if cmd in ("Q", "q"):
            while i + 3 < n and all(not _is_cmd(tokens[i + k]) for k in range(4)):
                x1, y1, x2, y2 = (float(tokens[i + k]) for k in range(4))
                i += 4
                if cmd == "q":
                    x1 += cx; y1 += cy
                    x2 += cx; y2 += cy
                ops.append(("Q", (x1, y1, x2, y2)))
                prev_cp_x, prev_cp_y = x1, y1
                cx, cy = x2, y2
                prev_cmd = cmd
            continue

        if cmd in ("T", "t"):
            while i + 1 < n and not _is_cmd(tokens[i]) and not _is_cmd(tokens[i + 1]):
                x2, y2 = float(tokens[i]), float(tokens[i + 1])
                i += 2
                if cmd == "t":
                    x2 += cx; y2 += cy
                if prev_cmd in ("Q", "q", "T", "t") and prev_cp_x is not None:
                    x1, y1 = 2.0 * cx - prev_cp_x, 2.0 * cy - prev_cp_y
                else:
                    x1, y1 = cx, cy
                ops.append(("Q", (x1, y1, x2, y2)))
                prev_cp_x, prev_cp_y = x1, y1
                cx, cy = x2, y2
                prev_cmd = cmd
            continue

        break
    return ops


def fit_svg_geometry_to_exact_viewbox(svg_path, target_w_mm, target_h_mm):
    """Affinely normalize final SVG path coordinates using exact analytical Bezier extrema (0.00mm error)."""
    with open(svg_path, "r", encoding="utf-8") as f:
        txt = f.read()

    target_w_pt = float(target_w_mm) * PT_PER_MM
    target_h_pt = float(target_h_mm) * PT_PER_MM
    min_x = float("inf")
    max_x = float("-inf")
    min_y = float("inf")
    max_y = float("-inf")
    parsed_paths = []
    for m in re.finditer(r'\bd="([^"]+)"', txt):
        ops = _parse_d_to_abs_ops(m.group(1))
        parsed_paths.append(ops)
        cx = cy = sx0 = sy0 = 0.0
        for op, coords in ops:
            if op == "M":
                cx, cy = coords
                sx0, sy0 = cx, cy
                min_x = min(min_x, cx); max_x = max(max_x, cx)
                min_y = min(min_y, cy); max_y = max(max_y, cy)
            elif op == "L":
                nx, ny = coords
                min_x = min(min_x, cx, nx); max_x = max(max_x, cx, nx)
                min_y = min(min_y, cy, ny); max_y = max(max_y, cy, ny)
                cx, cy = nx, ny
            elif op == "C":
                x1, y1, x2, y2, x3, y3 = coords
                lx0, lx1 = _cubic_extrema_1d(cx, x1, x2, x3)
                ly0, ly1 = _cubic_extrema_1d(cy, y1, y2, y3)
                min_x = min(min_x, lx0); max_x = max(max_x, lx1)
                min_y = min(min_y, ly0); max_y = max(max_y, ly1)
                cx, cy = x3, y3
            elif op == "Q":
                x1, y1, x2, y2 = coords
                lx0, lx1 = _quad_extrema_1d(cx, x1, x2)
                ly0, ly1 = _quad_extrema_1d(cy, y1, y2)
                min_x = min(min_x, lx0); max_x = max(max_x, lx1)
                min_y = min(min_y, ly0); max_y = max(max_y, ly1)
                cx, cy = x2, y2
            elif op == "Z":
                cx, cy = sx0, sy0

    if not parsed_paths or not math.isfinite(min_x) or not math.isfinite(min_y):
        return

    cur_w = max_x - min_x
    cur_h = max_y - min_y
    if cur_w <= 1e-4 or cur_h <= 1e-4:
        return

    max_x_pt = math.floor(target_w_pt * 1000.0) / 1000.0
    max_y_pt = math.floor(target_h_pt * 1000.0) / 1000.0
    sx = max_x_pt / cur_w
    sy = max_y_pt / cur_h
    if abs(min_x) > 1e-4 or abs(min_y) > 1e-4 or abs(cur_w - max_x_pt) > 1e-4 or abs(cur_h - max_y_pt) > 1e-4:
        def _tx_on_curve(x: float) -> float:
            return max(0.0, min(max_x_pt, (x - min_x) * sx))

        def _ty_on_curve(y: float) -> float:
            return max(0.0, min(max_y_pt, (y - min_y) * sy))

        def _tx_ctrl(x: float) -> float:
            # NEVER clamp off-curve control handles!
            return (x - min_x) * sx

        def _ty_ctrl(y: float) -> float:
            return (y - min_y) * sy

        def _fit_d(match):
            ops = _parse_d_to_abs_ops(match.group(1))
            out = []
            for op, coords in ops:
                if op == "M":
                    out.append(f"M {_tx_on_curve(coords[0]):.3f} {_ty_on_curve(coords[1]):.3f}")
                elif op == "L":
                    out.append(f"L {_tx_on_curve(coords[0]):.3f} {_ty_on_curve(coords[1]):.3f}")
                elif op == "C":
                    x1, y1, x2, y2, x3, y3 = coords
                    out.append(
                        f"C {_tx_ctrl(x1):.3f} {_ty_ctrl(y1):.3f} "
                        f"{_tx_ctrl(x2):.3f} {_ty_ctrl(y2):.3f} "
                        f"{_tx_on_curve(x3):.3f} {_ty_on_curve(y3):.3f}"
                    )
                elif op == "Q":
                    x1, y1, x2, y2 = coords
                    out.append(
                        f"Q {_tx_ctrl(x1):.3f} {_ty_ctrl(y1):.3f} "
                        f"{_tx_on_curve(x2):.3f} {_ty_on_curve(y2):.3f}"
                    )
                elif op == "Z":
                    out.append("Z")
            return 'd="' + " ".join(out) + '"'

        txt = re.sub(r'\bd="([^"]+)"', _fit_d, txt)

    txt = re.sub(r'width="[0-9.]+(?:pt|mm)"', f'width="{float(target_w_mm):.4f}mm"', txt, count=1)
    txt = re.sub(r'height="[0-9.]+(?:pt|mm)"', f'height="{float(target_h_mm):.4f}mm"', txt, count=1)
    txt = re.sub(
        r'viewBox="0 0 [0-9.]+ [0-9.]+"',
        f'viewBox="0 0 {target_w_pt:.4f} {target_h_pt:.4f}"',
        txt,
        count=1,
    )
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(txt)


def compile_exact_scale_svg_v2(stack_res, out_svg_path, target_w_mm, target_h_mm):
    """Compile stack to SVG and enforce exact 1:1 physical mm with strict ID preservation."""
    target_w_pt = target_w_mm * PT_PER_MM
    target_h_pt = target_h_mm * PT_PER_MM
    if target_w_pt > JOY_XTRA_MAX_W_PT or target_h_pt > JOY_XTRA_MAX_H_PT:
        raise ValueError(
            f"Target {target_w_pt:.1f}x{target_h_pt:.1f}pt exceeds Joy Xtra mat {JOY_XTRA_MAX_W_PT}x{JOY_XTRA_MAX_H_PT}pt"
        )

    is_palette_locked = bool(stack_res.get("palette_locked", False))
    res_svg = compile_stack_to_svg_v8(
        stack_res.get("masks") or [],
        stack_res["colors"],
        stack_res["layer_names"],
        stack_res["ppm"],
        out_svg_path,
        pen_draw_paths=stack_res.get("pen_draw_paths"),
        pack_same_color_mats=is_palette_locked,
        bondings=stack_res.get("bondings"),
        verify_hausdorff=False,
        run_vector_audit=False,
        vector_layer_paths_pt=stack_res.get("vector_layer_paths_pt"),
        vector_rings_mm=stack_res.get("vector_rings_mm"),
        target_w_mm=target_w_mm,
        target_h_mm=target_h_mm,
        text_layer_indices=stack_res.get("text_layer_indices"),
        palette_locked=is_palette_locked,
    )
    rescale = _rescale_svg_to_exact_pt_v2(out_svg_path, target_w_pt, target_h_pt)
    return {
        "svg_meta": res_svg,
        "rescale_applied": rescale,
        "target_w_pt": target_w_pt,
        "target_h_pt": target_h_pt,
    }
