"""Audit and harden Cricut Joy Xtra SVGs against swivel drag-blade paper tearing via micro-jitter collapse and hairpin-corner relief fillets."""
import math
import re
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from contracts import MM_PER_PT, PT_PER_MM

from .audit_manufacturing_v7 import (
    IDENTITY_MAT,
    _CMD_RE,
    _SKIP_WS_RE,
    _arc_center_params,
    _arc_len,
    _cubic_len,
    _parse_inline_style,
    _quad_len,
    _read_flag,
    _read_num,
    apply_affine,
    collect_svg_cut_and_pen_groups,
    invert_affine,
    mul_affine,
    parse_svg_len_pt,
    parse_svg_transform,
    sample_svg_path_rings,
)


from .r19_core import fit_ring_to_spline_d_v3

_SKIP_CONTAINER_TAGS = frozenset({"defs", "clippath", "mask", "symbol"})
_XML_TOK_RE = re.compile(
    r"<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<![\s\S]*?>|<(\/?)([A-Za-z_][A-Za-z0-9:._-]*)((?:[^\"'>]|\"[^\"]*\"|'[^']*')*)>",
    re.S,
)
_parse_svg_len_pt = parse_svg_len_pt


def _parse_xml_attrs_with_spans(attrs: str):
    """Linearly tokenize XML attributes, skipping quoted values, returning {lower_name: (val, start, end)}."""
    out = {}
    if not attrs:
        return out
    pos = 0
    n = len(attrs)
    while pos < n:
        while pos < n and attrs[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if attrs[pos] == "/":
            pos += 1
            continue
        name_start = pos
        while pos < n and attrs[pos] not in " \t\r\n=/>\"'":
            pos += 1
        name = attrs[name_start:pos]
        if not name:
            pos += 1
            continue
        while pos < n and attrs[pos].isspace():
            pos += 1
        if pos < n and attrs[pos] == "=":
            pos += 1
            while pos < n and attrs[pos].isspace():
                pos += 1
            if pos < n and attrs[pos] in ("\"", "'"):
                q = attrs[pos]
                pos += 1
                val_start = pos
                close_idx = attrs.find(q, pos)
                if close_idx == -1:
                    val_end = n
                    pos = n
                else:
                    val_end = close_idx
                    pos = close_idx + 1
            else:
                val_start = pos
                while pos < n and attrs[pos] not in " \t\r\n/>":
                    pos += 1
                val_end = pos
            key = name.lower()
            if key not in out:
                out[key] = (attrs[val_start:val_end], val_start, val_end)
    return out


def _sample_subpaths_mm(d_str, mat=IDENTITY_MAT):
    """Parse all standard SVG path commands (with optional affine transform) into (pts_mm, closed) subpaths."""
    subpaths = []
    for pts, closed in sample_svg_path_rings(d_str or "", mat=mat, cubic_steps=10, quad_steps=6):
        if pts:
            subpaths.append((np.array(pts, dtype=np.float64) * MM_PER_PT, closed))
    return subpaths


def _attrs_hidden(amap) -> bool:
    """Return True if parsed XML attr map declares display:none or visibility:hidden/collapse."""
    style_map = _parse_inline_style(amap["style"][0] if "style" in amap else None)
    disp = style_map.get("display", (amap["display"][0] if "display" in amap else "").strip().lower())
    if disp == "none":
        return True
    vis = style_map.get("visibility", (amap["visibility"][0] if "visibility" in amap else "").strip().lower())
    return vis in ("hidden", "collapse")


def _iter_cut_paths(svg_text):
    """Yield ((d_start, d_end), d_str, affine_mat) for visible Cut <path>s, skipping <defs>/<clipPath>/<mask>/_Pen_/draw/hidden."""
    tag_stack = []
    mat_stack = [IDENTITY_MAT]
    skip_depth = 0

    svg_depth = 0
    for m in _XML_TOK_RE.finditer(svg_text):
        raw_tag = m.group(2)
        if raw_tag is None:
            continue
        is_close = m.group(1) == "/"
        tag = raw_tag.rsplit(":", 1)[-1].lower()
        attrs = m.group(3) or ""
        self_close = bool(re.search(r"/\s*$", attrs))

        if is_close:
            if tag_stack:
                ptag, was_skipped = tag_stack.pop()
                if ptag == "svg" and svg_depth > 0:
                    svg_depth -= 1
                if was_skipped:
                    skip_depth = max(0, skip_depth - 1)
                if len(mat_stack) > 1:
                    mat_stack.pop()
            continue

        amap = _parse_xml_attrs_with_spans(attrs)
        tr_str = amap["transform"][0] if "transform" in amap else None
        cur_mat = mul_affine(mat_stack[-1], parse_svg_transform(tr_str))
        if tag == "svg" and svg_depth > 0:
            sx_off = parse_svg_len_pt(amap["x"][0] if "x" in amap else None)
            sy_off = parse_svg_len_pt(amap["y"][0] if "y" in amap else None)
            if sx_off != 0.0 or sy_off != 0.0:
                cur_mat = mul_affine(cur_mat, (1.0, 0.0, 0.0, 1.0, sx_off, sy_off))

        op_val = (amap["data-operation"][0] if "data-operation" in amap else "").strip().lower()
        gid = amap["id"][0] if "id" in amap else ""
        is_draw_or_pen = op_val == "draw" or ("_Pen_" in gid and not gid.endswith("_PenGroup"))

        skip_here = tag in _SKIP_CONTAINER_TAGS or _attrs_hidden(amap) or (tag == "g" and is_draw_or_pen)

        if tag == "path" and skip_depth == 0 and not skip_here and not is_draw_or_pen and "d" in amap:
            d_str, ds, de = amap["d"]
            attr_off = m.start(3)
            yield (attr_off + ds, attr_off + de), d_str, cur_mat

        if not self_close:
            tag_stack.append((tag, skip_here))
            if tag == "svg":
                svg_depth += 1
            if skip_here:
                skip_depth += 1
            mat_stack.append(cur_mat)


def _measure_subpath_hazards(pts, closed, acute_deg=28.0, micro_mm=0.25):
    """Return (hairpin_pts_mm, micro_count, anchor_count) including degenerate 2-vertex slits & 2-hop reversals."""
    if closed and len(pts) >= 2 and np.hypot(*(pts[0] - pts[-1])) < 1e-4:
        pts = pts[:-1]
    n = len(pts)
    if n < 2:
        return [], 0, n
    if n == 2:
        if closed:
            # Degenerate 2-vertex closed slit forces two 0 deg / 180 deg dead-reversal drag-blade plunges!
            seg_len = float(np.hypot(*(pts[1] - pts[0])))
            return (
                [(float(pts[0][0]), float(pts[0][1])), (float(pts[1][0]), float(pts[1][1]))],
                (2 if seg_len < micro_mm else 0),
                2,
            )
        seg_len = float(np.hypot(*(pts[1] - pts[0])))
        return [], (1 if seg_len < micro_mm else 0), 2

    hairpins = []
    micro = 0
    bevel_check_mm = max(float(micro_mm), 0.35)
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_cur = pts[i]
        p_next = pts[(i + 1) % n]
        if not closed and (i == 0 or i == n - 1):
            if i == 0:
                d_seg = float(np.hypot(*(p_next - p_cur)))
                if d_seg < micro_mm:
                    micro += 1
            continue
        v1 = p_prev - p_cur
        v2 = p_next - p_cur
        l1 = float(np.hypot(*v1))
        l2 = float(np.hypot(*v2))
        if l2 < micro_mm:
            micro += 1
        if l1 > 1e-4 and l2 > 1e-4:
            cos_t = float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))
            ang = math.degrees(math.acos(cos_t))
            if ang < acute_deg:
                hairpins.append((float(p_cur[0]), float(p_cur[1])))
        # Check disguised 2-hop micro-bevel reversals (e.g. razor-slit chamfered to <0.35mm bevel chord)
        if l2 < bevel_check_mm and n >= 4 and (closed or (0 < i < n - 2)):
            p_after = pts[(i + 2) % n]
            u1 = p_prev - p_cur
            u2 = p_after - p_next
            ul1 = float(np.hypot(*u1))
            ul2 = float(np.hypot(*u2))
            if ul1 > 1e-4 and ul2 > 1e-4:
                cos_2 = float(np.clip(np.dot(u1, u2) / (ul1 * ul2), -1.0, 1.0))
                ang_2 = math.degrees(math.acos(cos_2))
                if ang_2 < acute_deg:
                    mid = 0.5 * (p_cur + p_next)
                    hairpins.append((float(mid[0]), float(mid[1])))
    return hairpins, micro, n


def _collect_xml_cut_path_groups(root: ET.Element):
    """Return cut shapes grouped per physical sheet (cut_group + display:none + unpaired bare draw) for per-sheet proximity audits."""
    svg_struct = collect_svg_cut_and_pen_groups(root, base_mat=IDENTITY_MAT)
    groups = []
    for _gid, shapes in svg_struct["cut_groups"]:
        g_paths = []
        for el, mat in shapes:
            d_str = el.attrib.get("d", "")
            if d_str:
                g_paths.append((d_str, mat))
        if g_paths:
            groups.append(g_paths)
    # CriCanvas.wasm ignores display="none" and physically drag-cuts those shapes -> audit them for blade hazards!
    disp_paths = []
    for el, mat in svg_struct.get("display_none_cut_shapes", []):
        d_str = el.attrib.get("d", "")
        if d_str:
            disp_paths.append((d_str, mat))
    if disp_paths:
        groups.append(disp_paths)
    # Malformed/unpaired bare draw shapes lacking _Pen_ ID & host layer are cut by Cricut's drag blade -> audit them!
    for pid, host_id, shapes in svg_struct["pen_groups"]:
        if (not host_id) and ("_Pen_" not in str(pid or "")):
            b_paths = []
            for el, mat in shapes:
                d_str = el.attrib.get("d", "")
                if d_str:
                    b_paths.append((d_str, mat))
            if b_paths:
                groups.append(b_paths)
    return groups


def _collect_xml_cut_paths(root: ET.Element):
    """Delegate cut-shape extraction (including display:none paths cut by CriCanvas, primitives, and <use>) to audit_manufacturing_v7."""
    out = []
    for g_paths in _collect_xml_cut_path_groups(root):
        out.extend(g_paths)
    return out


def _unit_vec(dx, dy):
    """Return unit 2D vector (ux, uy) or None if near-zero."""
    mag = math.hypot(dx, dy)
    if mag <= 1e-9:
        return None
    return (dx / mag, dy / mag)


def _interior_angle_deg(v_back, v_fwd):
    """Return interior angle in degrees [0, 180] between backward incoming and forward outgoing unit rays."""
    if v_back is None or v_fwd is None:
        return 180.0
    dot = max(-1.0, min(1.0, v_back[0] * v_fwd[0] + v_back[1] * v_fwd[1]))
    return math.degrees(math.acos(dot))


def _signed_turn_deg(t_a, t_b):
    """Return signed turning angle in degrees [-180, 180] from unit tangent t_a to unit tangent t_b."""
    if t_a is None or t_b is None:
        return 0.0
    cross = t_a[0] * t_b[1] - t_a[1] * t_b[0]
    dot = max(-1.0, min(1.0, t_a[0] * t_b[0] + t_a[1] * t_b[1]))
    return math.degrees(math.atan2(cross, dot))


def _sampled_curve_hairpins_mm(
    sample_fn,
    acute_deg=28.0,
    steps=48,
    min_turn_deg=135.0,
    max_turn_arc_mm=0.55,
):
    """Detect instantaneous cusps or tight U-turn reversals (>=min_turn_deg within <=max_turn_arc_mm) on a curve."""
    base_ts = [k / float(steps) for k in range(steps + 1)]
    peak_t = None
    peak_k = -1.0
    min_spd = float("inf")
    min_spd_t = None
    for t in base_ts:
        _px, _py, vx, vy, ax, ay = sample_fn(t)
        spd = math.hypot(vx, vy)
        if spd < min_spd:
            min_spd = spd
            min_spd_t = t
        if spd > 1e-9:
            kappa = abs(vx * ay - vy * ax) / (spd * spd * spd)
            if kappa > peak_k:
                peak_k = kappa
                peak_t = t

    ts_set = set(base_ts)
    for center_t in (peak_t, min_spd_t):
        if center_t is None:
            continue
        for dt in (-0.02, -0.01, -0.005, -0.002, 0.002, 0.005, 0.01, 0.02):
            nt = center_t + dt
            if 0.0 < nt < 1.0:
                ts_set.add(nt)
    ts = sorted(ts_set)

    samples = []
    cum_s = 0.0
    prev_pt = None
    for t in ts:
        px, py, vx, vy, _ax, _ay = sample_fn(t)
        pt = (float(px), float(py))
        if prev_pt is not None:
            cum_s += math.hypot(pt[0] - prev_pt[0], pt[1] - prev_pt[1])
        prev_pt = pt
        tan = _unit_vec(vx, vy)
        if tan is not None:
            samples.append((cum_s, pt, tan))

    if len(samples) < 2:
        return []

    cusps = []

    def _add_unique(pt_xy):
        for ex, ey in cusps:
            if math.hypot(pt_xy[0] - ex, pt_xy[1] - ey) < 0.30:
                return
        cusps.append((float(pt_xy[0]), float(pt_xy[1])))

    cum_turn = [0.0]
    for idx in range(1, len(samples)):
        _s0, p0, t0 = samples[idx - 1]
        _s1, p1, t1 = samples[idx]
        if _interior_angle_deg((-t0[0], -t0[1]), t1) < acute_deg:
            _add_unique((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))
        cross = t0[0] * t1[1] - t0[1] * t1[0]
        dot = max(-1.0, min(1.0, t0[0] * t1[0] + t0[1] * t1[1]))
        cum_turn.append(cum_turn[-1] + abs(math.degrees(math.atan2(cross, dot))))

    left = 0
    for right in range(1, len(samples)):
        while left < right and (samples[right][0] - samples[left][0]) > max_turn_arc_mm:
            left += 1
        if left >= right:
            continue
        t_left = samples[left][2]
        t_right = samples[right][2]
        net_turn = 180.0 - _interior_angle_deg((-t_left[0], -t_left[1]), t_right)
        abs_turn = cum_turn[right] - cum_turn[left]
        if net_turn >= min_turn_deg and abs_turn >= min_turn_deg:
            mid_pt = samples[(left + right) // 2][1]
            _add_unique(mid_pt)
            left = right
    return cusps


def _cubic_internal_cusps_mm(p0, p1, p2, p3, acute_deg=28.0):
    """Detect sharp internal cusps or tight U-turn reversals inside a single cubic Bezier curve in world mm."""
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3

    # Hodograph convex-hull O(1) fast-accept: if all control legs stay within a <=90 deg cone, no cusp/reversal exists.
    v0x, v0y = x1 - x0, y1 - y0
    v1x, v1y = x2 - x1, y2 - y1
    v2x, v2y = x3 - x2, y3 - y2
    l0 = math.hypot(v0x, v0y)
    l1 = math.hypot(v1x, v1y)
    l2 = math.hypot(v2x, v2y)
    if l0 > 1e-4 and l1 > 1e-4 and l2 > 1e-4:
        u0x, u0y = v0x / l0, v0y / l0
        u1x, u1y = v1x / l1, v1y / l1
        u2x, u2y = v2x / l2, v2y / l2
        if (
            (u0x * u1x + u0y * u1y) >= 0.7071
            and (u1x * u2x + u1y * u2y) >= 0.7071
            and (u0x * u2x + u0y * u2y) >= 0.2588
        ):
            return []

    def _sample(t):
        u = 1.0 - t
        px = u * u * u * x0 + 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t * x3
        py = u * u * u * y0 + 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t * y3
        vx = 3.0 * u * u * (x1 - x0) + 6.0 * u * t * (x2 - x1) + 3.0 * t * t * (x3 - x2)
        vy = 3.0 * u * u * (y1 - y0) + 6.0 * u * t * (y2 - y1) + 3.0 * t * t * (y3 - y2)
        ax = 6.0 * u * (x2 - 2.0 * x1 + x0) + 6.0 * t * (x3 - 2.0 * x2 + x1)
        ay = 6.0 * u * (y2 - 2.0 * y1 + y0) + 6.0 * t * (y3 - 2.0 * y2 + y1)
        return px, py, vx, vy, ax, ay

    return _sampled_curve_hairpins_mm(_sample, acute_deg=acute_deg, steps=48)


def _quad_internal_cusps_mm(p0, p1, p2, acute_deg=28.0):
    """Detect sharp internal cusps or tight U-turn reversals inside a single quadratic Bezier curve in world mm."""
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2

    # Hodograph convex-hull O(1) fast-accept: if control legs stay within <=60 deg, no cusp/reversal exists.
    v0x, v0y = x1 - x0, y1 - y0
    v1x, v1y = x2 - x1, y2 - y1
    l0 = math.hypot(v0x, v0y)
    l1 = math.hypot(v1x, v1y)
    if l0 > 1e-4 and l1 > 1e-4:
        if ((v0x / l0) * (v1x / l1) + (v0y / l0) * (v1y / l1)) >= 0.50:
            return []

    ax = 2.0 * (x2 - 2.0 * x1 + x0)
    ay = 2.0 * (y2 - 2.0 * y1 + y0)

    def _sample(t):
        u = 1.0 - t
        px = u * u * x0 + 2.0 * u * t * x1 + t * t * x2
        py = u * u * y0 + 2.0 * u * t * y1 + t * t * y2
        vx = 2.0 * u * (x1 - x0) + 2.0 * t * (x2 - x1)
        vy = 2.0 * u * (y1 - y0) + 2.0 * t * (y2 - y1)
        return px, py, vx, vy, ax, ay

    return _sampled_curve_hairpins_mm(_sample, acute_deg=acute_deg, steps=36)


def _parse_svg_subpath_primitives_mm(d_str, mat=IDENTITY_MAT, acute_deg=28.0):
    """Parse SVG path commands into analytical world-mm primitives [(kind, p0, p1, t0, t1, len_mm, int_hp), ...]."""
    if not d_str:
        return []

    def _to_mm(x, y):
        tx, ty = apply_affine(mat, x, y)
        return (tx * MM_PER_PT, ty * MM_PER_PT)

    subpaths = []
    cur_prims = []
    cx = cy = sx = sy = 0.0
    last_c2x = last_c2y = 0.0
    last_qx = last_qy = 0.0
    cmd = ""
    prev_cmd = ""
    pos = 0
    n = len(d_str)
    a_m, b_m, c_m, d_m, _e_m, _f_m = mat

    def _add_line(x0, y0, x1, y1):
        p0 = _to_mm(x0, y0)
        p1 = _to_mm(x1, y1)
        seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if seg_len <= 1e-6:
            return
        u = ((p1[0] - p0[0]) / seg_len, (p1[1] - p0[1]) / seg_len)
        cur_prims.append(("L", p0, p1, u, u, seg_len, []))

    def _add_cubic(x0, y0, x1, y1, x2, y2, x3, y3):
        p0, p1, p2, p3 = _to_mm(x0, y0), _to_mm(x1, y1), _to_mm(x2, y2), _to_mm(x3, y3)
        seg_len = _cubic_len(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
        if seg_len <= 1e-6:
            return
        t0 = (
            _unit_vec(p1[0] - p0[0], p1[1] - p0[1])
            or _unit_vec(p2[0] - p0[0], p2[1] - p0[1])
            or _unit_vec(p3[0] - p0[0], p3[1] - p0[1])
        )
        t1 = (
            _unit_vec(p3[0] - p2[0], p3[1] - p2[1])
            or _unit_vec(p3[0] - p1[0], p3[1] - p1[1])
            or _unit_vec(p3[0] - p0[0], p3[1] - p0[1])
        )
        int_hp = _cubic_internal_cusps_mm(p0, p1, p2, p3, acute_deg=acute_deg)
        cur_prims.append(("C", p0, p3, t0, t1, seg_len, int_hp))

    def _add_quad(x0, y0, qx, qy, x2, y2):
        p0, p1, p2 = _to_mm(x0, y0), _to_mm(qx, qy), _to_mm(x2, y2)
        seg_len = _quad_len(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1])
        if seg_len <= 1e-6:
            return
        t0 = _unit_vec(p1[0] - p0[0], p1[1] - p0[1]) or _unit_vec(p2[0] - p0[0], p2[1] - p0[1])
        t1 = _unit_vec(p2[0] - p1[0], p2[1] - p1[1]) or _unit_vec(p2[0] - p0[0], p2[1] - p0[1])
        int_hp = _quad_internal_cusps_mm(p0, p1, p2, acute_deg=acute_deg)
        cur_prims.append(("Q", p0, p2, t0, t1, seg_len, int_hp))

    def _add_arc(x0, y0, rx, ry, rot, large_arc, sweep, x1, y1):
        params = _arc_center_params(x0, y0, rx, ry, rot, large_arc, sweep, x1, y1)
        if params is None:
            _add_line(x0, y0, x1, y1)
            return
        acx, acy, arx, ary, cos_p, sin_p, theta1, dtheta = params
        seg_len = _arc_len(x0, y0, rx, ry, rot, large_arc, sweep, x1, y1, mat=mat) * MM_PER_PT
        if seg_len <= 1e-6:
            return
        sgn = 1.0 if dtheta >= 0.0 else -1.0

        def _arc_tan(t_ang):
            st, ct = math.sin(t_ang), math.cos(t_ang)
            dxl = sgn * (-cos_p * arx * st - sin_p * ary * ct)
            dyl = sgn * (-sin_p * arx * st + cos_p * ary * ct)
            return _unit_vec(a_m * dxl + c_m * dyl, b_m * dxl + d_m * dyl)

        p0_mm = _to_mm(x0, y0)
        p1_mm = _to_mm(x1, y1)
        t0 = _arc_tan(theta1)
        t1 = _arc_tan(theta1 + dtheta)

        # Evaluate physical world-mm curvature radius & cumulative sweep (Cricut Fine-Point swivel offset ~0.25mm)
        ux_mm = (a_m * (arx * cos_p) + c_m * (arx * sin_p)) * MM_PER_PT
        uy_mm = (b_m * (arx * cos_p) + d_m * (arx * sin_p)) * MM_PER_PT
        vx_mm = (a_m * (-ary * sin_p) + c_m * (ary * cos_p)) * MM_PER_PT
        vy_mm = (b_m * (-ary * sin_p) + d_m * (ary * cos_p)) * MM_PER_PT
        cx_mm, cy_mm = _to_mm(acx, acy)
        cross_uv = abs(ux_mm * vy_mm - uy_mm * vx_mm)

        steps_a = max(24, int(math.ceil(abs(dtheta) / (math.pi / 16.0))))
        min_r_mm = float("inf")
        min_r_pt = (0.5 * (p0_mm[0] + p1_mm[0]), 0.5 * (p0_mm[1] + p1_mm[1]))
        cum_turn_deg = 0.0
        prev_t = None
        arc_samples = []
        cum_s_a = 0.0
        prev_p = None
        for k_a in range(steps_a + 1):
            ang = theta1 + dtheta * (k_a / float(steps_a))
            ct, st = math.cos(ang), math.sin(ang)
            px_a = cx_mm + ct * ux_mm + st * vx_mm
            py_a = cy_mm + ct * uy_mm + st * vy_mm
            if prev_p is not None:
                cum_s_a += math.hypot(px_a - prev_p[0], py_a - prev_p[1])
            prev_p = (px_a, py_a)
            dx_a = sgn * (-st * ux_mm + ct * vx_mm)
            dy_a = sgn * (-st * uy_mm + ct * vy_mm)
            spd_a = math.hypot(dx_a, dy_a)
            r_loc = (spd_a * spd_a * spd_a) / max(cross_uv, 1e-12) if cross_uv > 1e-12 else 0.0
            if r_loc < min_r_mm:
                min_r_mm = r_loc
                min_r_pt = (float(px_a), float(py_a))
            cur_t = _unit_vec(dx_a, dy_a)
            if cur_t is not None:
                if prev_t is not None:
                    cr = prev_t[0] * cur_t[1] - prev_t[1] * cur_t[0]
                    dt_v = max(-1.0, min(1.0, prev_t[0] * cur_t[0] + prev_t[1] * cur_t[1]))
                    cum_turn_deg += abs(math.degrees(math.atan2(cr, dt_v)))
                arc_samples.append((cum_s_a, (float(px_a), float(py_a)), cur_t, cum_turn_deg))
                prev_t = cur_t

        int_hp = []
        chord_mm = math.hypot(p1_mm[0] - p0_mm[0], p1_mm[1] - p0_mm[1])
        sweep_deg = max(abs(math.degrees(dtheta)), cum_turn_deg)
        if sweep_deg >= 115.0 and min_r_mm < 0.22:
            int_hp.append(min_r_pt)
        elif 135.0 <= sweep_deg <= 225.0 and chord_mm < 0.44:
            int_hp.append(min_r_pt)
        elif len(arc_samples) >= 2:
            left_a = 0
            for right_a in range(1, len(arc_samples)):
                while left_a < right_a and (arc_samples[right_a][0] - arc_samples[left_a][0]) > 0.55:
                    left_a += 1
                if left_a < right_a:
                    t_l = arc_samples[left_a][2]
                    t_r = arc_samples[right_a][2]
                    if (
                        (180.0 - _interior_angle_deg((-t_l[0], -t_l[1]), t_r)) >= 135.0
                        and (arc_samples[right_a][3] - arc_samples[left_a][3]) >= 135.0
                    ):
                        int_hp.append(arc_samples[(left_a + right_a) // 2][1])
                        break

        cur_prims.append(("A", p0_mm, p1_mm, t0, t1, seg_len, int_hp))

    while pos < n:
        m_ws = _SKIP_WS_RE.match(d_str, pos)
        if m_ws:
            pos = m_ws.end()
            if pos >= n:
                break
        m_cmd = _CMD_RE.match(d_str, pos)
        if m_cmd:
            cmd = m_cmd.group(0)
            pos = m_cmd.end()
            if cmd in ("Z", "z"):
                _add_line(cx, cy, sx, sy)
                if cur_prims:
                    subpaths.append((cur_prims, True))
                    cur_prims = []
                cx, cy = sx, sy
                prev_cmd = cmd
                cmd = ""
            continue
        if not cmd:
            pos += 1
            continue

        if cmd in ("M", "m"):
            r1 = _read_num(d_str, pos)
            if r1 is None:
                break
            r2 = _read_num(d_str, r1[1])
            if r2 is None:
                break
            x, y = r1[0], r2[0]
            pos = r2[1]
            if cur_prims:
                subpaths.append((cur_prims, False))
                cur_prims = []
            if cmd == "m":
                cx, cy = cx + x, cy + y
                cmd = "l"
            else:
                cx, cy = x, y
                cmd = "L"
            sx, sy = cx, cy
            prev_cmd = "M"
        elif cmd in ("L", "l"):
            r1 = _read_num(d_str, pos)
            if r1 is None:
                break
            r2 = _read_num(d_str, r1[1])
            if r2 is None:
                break
            x, y = r1[0], r2[0]
            pos = r2[1]
            nx, ny = (cx + x, cy + y) if cmd == "l" else (x, y)
            _add_line(cx, cy, nx, ny)
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            r1 = _read_num(d_str, pos)
            if r1 is None:
                break
            pos = r1[1]
            nx = cx + r1[0] if cmd == "h" else r1[0]
            _add_line(cx, cy, nx, cy)
            cx = nx
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            r1 = _read_num(d_str, pos)
            if r1 is None:
                break
            pos = r1[1]
            ny = cy + r1[0] if cmd == "v" else r1[0]
            _add_line(cx, cy, cx, ny)
            cy = ny
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            vals = []
            p_cur = pos
            for _ in range(6):
                r = _read_num(d_str, p_cur)
                if r is None:
                    break
                vals.append(r[0])
                p_cur = r[1]
            if len(vals) < 6:
                break
            pos = p_cur
            bx, by = cx, cy
            if cmd == "c":
                x1, y1 = bx + vals[0], by + vals[1]
                x2, y2 = bx + vals[2], by + vals[3]
                x3, y3 = bx + vals[4], by + vals[5]
            else:
                x1, y1, x2, y2, x3, y3 = vals
            _add_cubic(bx, by, x1, y1, x2, y2, x3, y3)
            last_c2x, last_c2y = x2, y2
            cx, cy = x3, y3
            prev_cmd = cmd
        elif cmd in ("S", "s"):
            vals = []
            p_cur = pos
            for _ in range(4):
                r = _read_num(d_str, p_cur)
                if r is None:
                    break
                vals.append(r[0])
                p_cur = r[1]
            if len(vals) < 4:
                break
            pos = p_cur
            bx, by = cx, cy
            if prev_cmd in ("C", "c", "S", "s"):
                x1, y1 = 2.0 * bx - last_c2x, 2.0 * by - last_c2y
            else:
                x1, y1 = bx, by
            if cmd == "s":
                x2, y2 = bx + vals[0], by + vals[1]
                x3, y3 = bx + vals[2], by + vals[3]
            else:
                x2, y2, x3, y3 = vals
            _add_cubic(bx, by, x1, y1, x2, y2, x3, y3)
            last_c2x, last_c2y = x2, y2
            cx, cy = x3, y3
            prev_cmd = cmd
        elif cmd in ("Q", "q"):
            vals = []
            p_cur = pos
            for _ in range(4):
                r = _read_num(d_str, p_cur)
                if r is None:
                    break
                vals.append(r[0])
                p_cur = r[1]
            if len(vals) < 4:
                break
            pos = p_cur
            bx, by = cx, cy
            if cmd == "q":
                qx, qy = bx + vals[0], by + vals[1]
                x2, y2 = bx + vals[2], by + vals[3]
            else:
                qx, qy, x2, y2 = vals
            _add_quad(bx, by, qx, qy, x2, y2)
            last_qx, last_qy = qx, qy
            cx, cy = x2, y2
            prev_cmd = cmd
        elif cmd in ("T", "t"):
            r1 = _read_num(d_str, pos)
            if r1 is None:
                break
            r2 = _read_num(d_str, r1[1])
            if r2 is None:
                break
            pos = r2[1]
            bx, by = cx, cy
            if prev_cmd in ("Q", "q", "T", "t"):
                qx, qy = 2.0 * bx - last_qx, 2.0 * by - last_qy
            else:
                qx, qy = bx, by
            x2, y2 = (bx + r1[0], by + r2[0]) if cmd == "t" else (r1[0], r2[0])
            _add_quad(bx, by, qx, qy, x2, y2)
            last_qx, last_qy = qx, qy
            cx, cy = x2, y2
            prev_cmd = cmd
        elif cmd in ("A", "a"):
            r_rx = _read_num(d_str, pos)
            r_ry = _read_num(d_str, r_rx[1]) if r_rx else None
            r_rot = _read_num(d_str, r_ry[1]) if r_ry else None
            r_fa = _read_flag(d_str, r_rot[1]) if r_rot else None
            r_fs = _read_flag(d_str, r_fa[1]) if r_fa else None
            r_x = _read_num(d_str, r_fs[1]) if r_fs else None
            r_y = _read_num(d_str, r_x[1]) if r_x else None
            if not r_y:
                break
            pos = r_y[1]
            nx, ny = (cx + r_x[0], cy + r_y[0]) if cmd == "a" else (r_x[0], r_y[0])
            _add_arc(cx, cy, r_rx[0], r_ry[0], r_rot[0], r_fa[0], r_fs[0], nx, ny)
            cx, cy = nx, ny
            prev_cmd = cmd
        else:
            pos += 1

    if cur_prims:
        subpaths.append((cur_prims, False))
    return subpaths


def _collect_coherent_wall_mm(
    prims,
    start_idx,
    n,
    eff_closed,
    ref_t,
    step_dir,
    max_dev_deg=25.0,
    cap_mm=3.5,
    skip_count=0,
    forbidden=None,
):
    """Collect consecutive primitives aligned within max_dev_deg of ref_t along step_dir (-1 or +1)."""
    if ref_t is None or n <= 0:
        return [], 0.0, set()
    pts = [prims[start_idx][2 if step_dir < 0 else 1]]
    tot = 0.0
    cur = start_idx
    visited = set()
    forb = forbidden if forbidden is not None else ()
    max_steps = min(max(0, n - skip_count), 24)
    for _ in range(max_steps):
        if cur in forb or cur in visited:
            break
        p = prims[cur]
        t_end = p[4] if step_dir < 0 else p[3]
        t_other = p[3] if step_dir < 0 else p[4]
        if t_end is None or abs(_signed_turn_deg(t_end, ref_t)) > max_dev_deg:
            break
        if t_other is not None and abs(_signed_turn_deg(t_other, ref_t)) > max_dev_deg:
            break
        visited.add(cur)
        tot += float(p[5])
        pts.append(p[1 if step_dir < 0 else 2])
        if tot >= cap_mm:
            break
        if not eff_closed:
            if (step_dir < 0 and cur == 0) or (step_dir > 0 and cur == n - 1):
                break
        cur = (cur + step_dir) % n
    return pts, tot, visited


def _coherent_wall_len_mm(prims, start_idx, n, eff_closed, ref_t, step_dir, max_dev_deg=15.0, cap_mm=2.0, skip_count=0):
    """Accumulate consecutive primitive lengths aligned within max_dev_deg of ref_t along step_dir (-1 or +1)."""
    _pts, tot, _vis = _collect_coherent_wall_mm(
        prims,
        start_idx,
        n,
        eff_closed,
        ref_t,
        step_dir,
        max_dev_deg=max_dev_deg,
        cap_mm=cap_mm,
        skip_count=skip_count,
    )
    return tot


def _opposing_wall_slit_metrics(prims, i, k_win, n, eff_closed, max_dev_deg=25.0, wall_cap_mm=3.5):
    """Measure opposing-wall alignment, longitudinal overlap, and perpendicular clearance across a k_win cap chain."""
    prev_idx = (i - 1) % n
    next_idx = (i + k_win) % n
    t_in = prims[prev_idx][4]
    t_out = prims[next_idx][3]
    if t_in is None or t_out is None:
        return None
    cap_set = {(i + c) % n for c in range(k_win)}
    in_pts, len_in, in_vis = _collect_coherent_wall_mm(
        prims,
        prev_idx,
        n,
        eff_closed,
        t_in,
        -1,
        max_dev_deg=max_dev_deg,
        cap_mm=wall_cap_mm,
        skip_count=k_win,
        forbidden=cap_set | {next_idx},
    )
    out_pts, len_out, _out_vis = _collect_coherent_wall_mm(
        prims,
        next_idx,
        n,
        eff_closed,
        t_out,
        +1,
        max_dev_deg=max_dev_deg,
        cap_mm=wall_cap_mm,
        skip_count=k_win,
        forbidden=cap_set | in_vis,
    )
    if len(in_pts) < 2 or len(out_pts) < 2:
        return None
    w_in_back = _unit_vec(in_pts[-1][0] - in_pts[0][0], in_pts[-1][1] - in_pts[0][1])
    w_out_fwd = _unit_vec(out_pts[-1][0] - out_pts[0][0], out_pts[-1][1] - out_pts[0][1])
    if w_in_back is None or w_out_fwd is None:
        return None
    shaft_ang = _interior_angle_deg(w_in_back, w_out_fwd)
    u_axis = _unit_vec(w_in_back[0] + w_out_fwd[0], w_in_back[1] + w_out_fwd[1])
    if u_axis is None:
        return None

    ox, oy = in_pts[0]
    ax, ay = u_axis
    in_sd = [((x - ox) * ax + (y - oy) * ay, (x - ox) * (-ay) + (y - oy) * ax) for x, y in in_pts]
    out_sd = [((x - ox) * ax + (y - oy) * ay, (x - ox) * (-ay) + (y - oy) * ax) for x, y in out_pts]
    ov_lo = max(min(p[0] for p in in_sd), min(p[0] for p in out_sd))
    ov_hi = min(max(p[0] for p in in_sd), max(p[0] for p in out_sd))
    overlap = max(0.0, ov_hi - ov_lo)
    if overlap <= 1e-6:
        return None

    def _eval_d(sd, s_val):
        for (s0, d0), (s1, d1) in zip(sd[:-1], sd[1:]):
            lo_s = s0 if s0 <= s1 else s1
            hi_s = s1 if s0 <= s1 else s0
            if (lo_s - 1e-9) <= s_val <= (hi_s + 1e-9):
                denom = s1 - s0
                if abs(denom) < 1e-9:
                    return 0.5 * (d0 + d1)
                t = max(0.0, min(1.0, (s_val - s0) / denom))
                return d0 + t * (d1 - d0)
        return None

    near_span = min(overlap, 0.75)
    near_gaps = []
    for ks in range(5):
        sv = ov_lo + near_span * (ks / 4.0)
        di = _eval_d(in_sd, sv)
        do = _eval_d(out_sd, sv)
        if di is not None and do is not None:
            near_gaps.append(abs(do - di))
    wide_span = min(overlap, 2.0)
    wide_gaps = list(near_gaps)
    if wide_span > near_span + 1e-6:
        for ks in range(1, 5):
            sv = ov_lo + near_span + (wide_span - near_span) * (ks / 4.0)
            di = _eval_d(in_sd, sv)
            do = _eval_d(out_sd, sv)
            if di is not None and do is not None:
                wide_gaps.append(abs(do - di))
    if not near_gaps:
        return None
    return {
        "shaft_ang": shaft_ang,
        "len_in": len_in,
        "len_out": len_out,
        "overlap": overlap,
        "gap_min": min(wide_gaps),
        "gap_near": sum(near_gaps) / float(len(near_gaps)),
    }


def _is_razor_slit_cap(
    prims,
    i,
    k_win,
    n,
    eff_closed,
    win_len,
    has_curve,
    rev_ang,
    csb,
    cab,
    for_heal=False,
):
    """Canonical symmetric detector for opposing-wall razor-slit caps (monotonic OR S-wiggle/multi-leg/curved)."""
    if k_win < 1 or k_win > 8 or n < k_win + 2:
        return False
    if not (eff_closed or (0 < i and i + k_win < n)):
        return False
    max_win = 2.45 if for_heal else 2.40
    max_win_deep = 4.55 if for_heal else 4.50
    max_rev = 31.5 if for_heal else 30.0
    max_rev_deep = 26.0 if for_heal else 25.0
    if win_len > max_win_deep or rev_ang > max_rev:
        return False

    prev_idx = (i - 1) % n
    next_idx = (i + k_win) % n
    t_in = prims[prev_idx][4]
    t_out = prims[next_idx][3]
    if t_in is None or t_out is None:
        return False

    p_beg = prims[i][1]
    p_end = prims[(i + k_win - 1) % n][2]
    dx_cap = float(p_end[0]) - float(p_beg[0])
    dy_cap = float(p_end[1]) - float(p_beg[1])
    chord_cap = math.hypot(dx_cap, dy_cap)
    max_chord = 2.05 if for_heal else 2.00
    max_chord_deep = 4.05 if for_heal else 4.00
    if chord_cap > max_chord_deep:
        return False

    max_dev = 26.0 if for_heal else 25.0
    min_wall = 0.78 if for_heal else 0.85

    # 1) Turn-agnostic opposing-wall clearance check: catches ANY razor slit (<0.27mm gap) regardless of S-wiggle/cap shape
    wall_cap = max(3.5, chord_cap + 2.0)
    metrics = _opposing_wall_slit_metrics(
        prims, i, k_win, n, eff_closed, max_dev_deg=max_dev, wall_cap_mm=wall_cap
    )
    if metrics is not None:
        if win_len <= max_win and chord_cap <= max_chord:
            min_ov = 0.55 if for_heal else 0.60
            max_gmin = 0.285 if for_heal else 0.270
            max_gnear = 0.315 if for_heal else 0.300
            if (
                metrics["shaft_ang"] <= max_rev
                and metrics["len_in"] >= min_wall
                and metrics["len_out"] >= min_wall
                and metrics["overlap"] >= min_ov
                and metrics["gap_min"] < max_gmin
                and metrics["gap_near"] < max_gnear
            ):
                return True
        # 1b) Wide-cap deep parallel-walled inward razor slit (e.g. 2-leg skewed cap up to 4.5mm/4.0mm chord)
        deep_min_wall = 1.45 if for_heal else 1.50
        deep_min_ov = 0.95 if for_heal else 1.00
        deep_max_gmin = 0.260 if for_heal else 0.250
        deep_max_gnear = 0.290 if for_heal else 0.280
        deep_max_area = 1.55 if for_heal else 1.50
        if (
            rev_ang <= max_rev_deep
            and metrics["shaft_ang"] <= max_rev_deep
            and metrics["len_in"] >= deep_min_wall
            and metrics["len_out"] >= deep_min_wall
            and metrics["overlap"] >= deep_min_ov
            and metrics["gap_min"] < deep_max_gmin
            and metrics["gap_near"] < deep_max_gnear
        ):
            cap_pts = [prims[i][1]] + [prims[(i + c) % n][2] for c in range(k_win)]
            cap_area_mm2 = 0.0
            if len(cap_pts) >= 3:
                acc = 0.0
                m_cp = len(cap_pts)
                for ci in range(m_cp):
                    x0, y0 = cap_pts[ci]
                    x1, y1 = cap_pts[(ci + 1) % m_cp]
                    acc += float(x0) * float(y1) - float(x1) * float(y0)
                cap_area_mm2 = 0.5 * abs(acc)
            if cap_area_mm2 <= deep_max_area:
                return True

    if win_len > max_win or chord_cap > max_chord:
        return False

    # 2) Monotonic linear reversal cap check for 0.27-0.30mm caps & tight <0.40mm multi-leg caps on short walls
    mono_win = 1.40 if for_heal else 1.35
    mono_csb = 148.5 if for_heal else 150.0
    mono_dev = 11.0 if for_heal else 10.0
    if (
        (not has_curve)
        and k_win in (1, 2, 3)
        and win_len <= mono_win
        and abs(csb) >= mono_csb
        and (cab - abs(csb)) <= mono_dev
    ):
        u_axis = _unit_vec(t_out[0] - t_in[0], t_out[1] - t_in[1])
        if u_axis is not None:
            perp_gap = abs(dx_cap * u_axis[1] - dy_cap * u_axis[0])
            mono_perp = 0.32 if for_heal else 0.30
            mono_chord = 1.28 if for_heal else 1.25
            tight_chord = 0.42 if for_heal else 0.40
            if perp_gap < mono_perp and chord_cap <= mono_chord:
                if k_win in (2, 3) and chord_cap < tight_chord:
                    return True
                wall_in = _coherent_wall_len_mm(
                    prims, prev_idx, n, eff_closed, t_in, -1, max_dev_deg=15.0, skip_count=k_win
                )
                wall_out = _coherent_wall_len_mm(
                    prims, next_idx, n, eff_closed, t_out, +1, max_dev_deg=15.0, skip_count=k_win
                )
                if wall_in >= min_wall and wall_out >= min_wall:
                    return True
    return False


def _measure_primitive_subpath_hazards(prims, closed, acute_deg=28.0, micro_mm=0.25):
    """Audit analytical tangent junctions, open cut subpaths, arc-bounded U-turns, and micro-jitter."""
    n = len(prims)
    if n == 0:
        return [], 0, 0, 0

    hairpins = []
    micro = 0
    bevel_check_mm = max(float(micro_mm), 0.35)
    p_start = prims[0][1]
    p_end_sub = prims[-1][2]
    end_gap_mm = math.hypot(p_end_sub[0] - p_start[0], p_end_sub[1] - p_start[1])
    is_single_line = n == 1 and prims[0][0] == "L"
    is_open = (not closed) and (end_gap_mm > 0.10 or is_single_line)
    eff_closed = closed or (not is_open)
    if is_open:
        # Genuinely open cut subpath (e.g. bisecting 2-vertex slit or unclosed perimeter missing Z)
        hairpins.append((float(p_end_sub[0]), float(p_end_sub[1])))

    # Precompute junction interior angles & signed primitive/junction turns in O(n)
    junc_angles = [180.0] * n
    junc_turn = [0.0] * n
    int_turn = [0.0] * n
    for i in range(n):
        kind_i, p0_i, _p1_i, t0_i, t1_i, _len_i, int_hp_i = prims[i]
        if int_hp_i:
            hairpins.extend(int_hp_i)
        if t0_i is not None and t1_i is not None:
            int_turn[i] = _signed_turn_deg(t0_i, t1_i)
        if not eff_closed and i == 0:
            continue
        prev_p = prims[(i - 1) % n]
        t1_prev = prev_p[4]
        if t1_prev is not None and t0_i is not None:
            junc_turn[i] = _signed_turn_deg(t1_prev, t0_i)
        v_back = (-t1_prev[0], -t1_prev[1]) if t1_prev is not None else None
        ang = _interior_angle_deg(v_back, t0_i)
        junc_angles[i] = ang
        if ang < acute_deg:
            hairpins.append((float(p0_i[0]), float(p0_i[1])))

    for i in range(n):
        kind_i, p0_i, p1_i, _t0_i, _t1_i, len_i, _int_hp_i = prims[i]
        # Disguised 2-hop micro-bevel reversal across a short <0.35mm linear bevel chord
        flagged_win = False
        if kind_i == "L" and len_i < bevel_check_mm and n >= 3 and (eff_closed or (0 < i < n - 1)):
            prev_p = prims[(i - 1) % n]
            next_p = prims[(i + 1) % n]
            t1_prev = prev_p[4]
            t0_next = next_p[3]
            v_back = (-t1_prev[0], -t1_prev[1]) if t1_prev is not None else None
            if _interior_angle_deg(v_back, t0_next) < acute_deg:
                hairpins.append((0.5 * (float(p0_i[0]) + float(p1_i[0])), 0.5 * (float(p0_i[1]) + float(p1_i[1]))))
                flagged_win = True
        # Arc-length-bounded sliding window across ANY number of consecutive primitives k >= 1:
        # catches N-subdivided tight U-turns (<=0.72mm curved covering r<=0.22mm / <=0.55mm linear)
        # AND narrow 1-leg/2-leg/3-leg linear razor-slit reversal caps (<=1.35mm, >=150 deg reversal, <0.30mm perp gap)
        if not flagged_win:
            max_k = n if eff_closed else (n - i)
            win_len = 0.0
            has_curve = False
            cum_signed_direct = 0.0
            cum_abs_direct = 0.0
            has_bracket_start = eff_closed or i > 0
            t_in_bracket = prims[(i - 1) % n][4] if has_bracket_start else None
            junc_in_turn = junc_turn[i] if has_bracket_start else 0.0
            for k_win in range(1, max_k + 1):
                idx_last = (i + k_win - 1) % n
                p_last = prims[idx_last]
                win_len += p_last[5]
                if win_len > 4.50 or (win_len > 0.72 and k_win > 8):
                    break
                if p_last[0] != "L":
                    has_curve = True
                if k_win > 1:
                    dt_j = junc_turn[idx_last]
                    cum_signed_direct += dt_j
                    cum_abs_direct += abs(dt_j)
                dt_i = int_turn[idx_last]
                cum_signed_direct += dt_i
                cum_abs_direct += abs(dt_i)

                lim_mm = 0.72 if has_curve else 0.55

                if (
                    n >= k_win + 2
                    and (eff_closed or (0 < i and i + k_win < n))
                ):
                    next_idx = (i + k_win) % n
                    t_out = prims[next_idx][3]
                    v_back = (-t_in_bracket[0], -t_in_bracket[1]) if t_in_bracket is not None else None
                    junc_out_turn = junc_turn[next_idx]
                    cum_signed_bracket = junc_in_turn + cum_signed_direct + junc_out_turn
                    cum_abs_bracket = abs(junc_in_turn) + cum_abs_direct + abs(junc_out_turn)
                    rev_ang = _interior_angle_deg(v_back, t_out)
                    if (
                        not (k_win == 1 and kind_i == "L")
                        and win_len <= lim_mm
                        and (rev_ang <= 40.0 or abs(cum_signed_bracket) >= 140.0)
                    ):
                        p_end = p_last[2]
                        hairpins.append((0.5 * (float(p0_i[0]) + float(p_end[0])), 0.5 * (float(p0_i[1]) + float(p_end[1]))))
                        flagged_win = True
                        break
                    if _is_razor_slit_cap(
                        prims,
                        i,
                        k_win,
                        n,
                        eff_closed,
                        win_len,
                        has_curve,
                        rev_ang,
                        cum_signed_bracket,
                        cum_abs_bracket,
                        for_heal=False,
                    ):
                        p_end = p_last[2]
                        hairpins.append((0.5 * (float(p0_i[0]) + float(p_end[0])), 0.5 * (float(p0_i[1]) + float(p_end[1]))))
                        flagged_win = True
                        break
                if has_curve and win_len <= lim_mm and n >= k_win and (eff_closed or i + k_win <= n):
                    t_in = prims[i][3]
                    t_out = p_last[4]
                    v_back = (-t_in[0], -t_in[1]) if t_in is not None else None
                    if _interior_angle_deg(v_back, t_out) <= 40.0 or abs(cum_signed_direct) >= 140.0:
                        p_end = p_last[2]
                        hairpins.append((0.5 * (float(p0_i[0]) + float(p_end[0])), 0.5 * (float(p0_i[1]) + float(p_end[1]))))
                        flagged_win = True
                        break
        # Micro-jitter: flag sub-micro_mm linear segments, and only flag sub-micro_mm curves at sharp (>20 deg) corners
        if len_i < micro_mm:
            if kind_i == "L":
                micro += 1
            else:
                turn_start = 180.0 - junc_angles[i] if (eff_closed or i > 0) else 0.0
                turn_end = 180.0 - junc_angles[(i + 1) % n] if (eff_closed or i < n - 1) else 0.0
                if turn_start > 20.0 or turn_end > 20.0:
                    micro += 1
    return hairpins, micro, n, (1 if is_open else 0)


def _seg_to_seg_closest(ax, ay, bx, by, cx, cy, dx, dy):
    """Return exact (dist, t_ab, t_cd, mid_x, mid_y) between closed 2D segments AB and CD."""
    abx, aby = bx - ax, by - ay
    cdx, cdy = dx - cx, dy - cy
    denom = abx * cdy - aby * cdx
    acx, acy = cx - ax, cy - ay
    if abs(denom) > 1e-12:
        t = (acx * cdy - acy * cdx) / denom
        u = (acx * aby - acy * abx) / denom
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            ix = ax + t * abx
            iy = ay + t * aby
            return 0.0, t, u, ix, iy

    best_d = 1e18
    best_ta = 0.0
    best_tb = 0.0
    best_mx = ax
    best_my = ay

    l_cd2 = cdx * cdx + cdy * cdy
    l_ab2 = abx * abx + aby * aby

    # A -> CD
    u = 0.0 if l_cd2 <= 1e-12 else max(0.0, min(1.0, ((ax - cx) * cdx + (ay - cy) * cdy) / l_cd2))
    qx, qy = cx + u * cdx, cy + u * cdy
    d = math.hypot(ax - qx, ay - qy)
    if d < best_d:
        best_d, best_ta, best_tb, best_mx, best_my = d, 0.0, u, 0.5 * (ax + qx), 0.5 * (ay + qy)

    # B -> CD
    u = 0.0 if l_cd2 <= 1e-12 else max(0.0, min(1.0, ((bx - cx) * cdx + (by - cy) * cdy) / l_cd2))
    qx, qy = cx + u * cdx, cy + u * cdy
    d = math.hypot(bx - qx, by - qy)
    if d < best_d:
        best_d, best_ta, best_tb, best_mx, best_my = d, 1.0, u, 0.5 * (bx + qx), 0.5 * (by + qy)

    # C -> AB
    t = 0.0 if l_ab2 <= 1e-12 else max(0.0, min(1.0, ((cx - ax) * abx + (cy - ay) * aby) / l_ab2))
    px, py = ax + t * abx, ay + t * aby
    d = math.hypot(cx - px, cy - py)
    if d < best_d:
        best_d, best_ta, best_tb, best_mx, best_my = d, t, 0.0, 0.5 * (px + cx), 0.5 * (py + cy)

    # D -> AB
    t = 0.0 if l_ab2 <= 1e-12 else max(0.0, min(1.0, ((dx - ax) * abx + (dy - ay) * aby) / l_ab2))
    px, py = ax + t * abx, ay + t * aby
    d = math.hypot(dx - px, dy - py)
    if d < best_d:
        best_d, best_ta, best_tb, best_mx, best_my = d, t, 1.0, 0.5 * (px + dx), 0.5 * (py + dy)

    return best_d, best_ta, best_tb, best_mx, best_my


def _sample_ring_for_kdtree(pts_mm, step_mm=0.25):
    """Sample closed polygon edges at <=step_mm intervals for exact cKDTree proximity queries."""
    pts = np.asarray(pts_mm, dtype=np.float64)
    n = len(pts)
    nxt = np.roll(pts, -1, axis=0)
    diffs = nxt - pts
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    seg_start_arc = np.empty(n, dtype=np.float64)
    seg_start_arc[0] = 0.0
    if n > 1:
        seg_start_arc[1:] = np.cumsum(seg_lens[:-1])
    perim = float(seg_start_arc[-1] + seg_lens[-1])
    counts = np.maximum(1, np.ceil(seg_lens / max(float(step_mm), 0.05)).astype(np.int32))
    total = int(counts.sum())
    seg_ids = np.repeat(np.arange(n, dtype=np.int32), counts)
    # Compute local parameter t = j / k in vectorized form
    starts = np.empty(n, dtype=np.int32)
    starts[0] = 0
    if n > 1:
        starts[1:] = np.cumsum(counts[:-1])
    j_idx = np.arange(total, dtype=np.int32) - np.repeat(starts, counts)
    t_vals = j_idx / np.repeat(counts, counts).astype(np.float64)
    samples = pts[seg_ids] + t_vals[:, None] * diffs[seg_ids]
    arcs = seg_start_arc[seg_ids] + t_vals * seg_lens[seg_ids]
    return samples, arcs, seg_ids, seg_start_arc, seg_lens, perim


def _cluster_pinch_hits(hits, radius_mm=0.8):
    """Deduplicate nearby pinch detections (d_mm, mx, my) keeping the tightest gap per spatial cluster."""
    if not hits:
        return []
    ordered = sorted(hits, key=lambda h: h[0])
    kept = []
    r2 = float(radius_mm) * float(radius_mm)
    for d_val, mx, my in ordered:
        if any((mx - kx) * (mx - kx) + (my - ky) * (my - ky) <= r2 for _kd, kx, ky in kept):
            continue
        kept.append((d_val, mx, my))
    return kept


def _audit_rings_spatial_pinches(
    rings_mm,
    self_pinch_mm=0.28,
    min_arc_sep_mm=2.0,
    inter_web_mm=0.30,
    step_mm=0.25,
    max_rings: Optional[int] = None,
    max_kdtree_pts: Optional[int] = None,
):
    """Detect non-adjacent self-pinches (csep>=min_arc_sep_mm, dist<self_pinch_mm) and <inter_web_mm inter-contour webs on one sheet."""
    if not rings_mm:
        return [], []
    if max_rings is not None and len(rings_mm) > int(max_rings):
        raise ValueError(
            "Uploaded image contains excessive micro-pattern detail unsuitable for clean cardstock cutting."
        )
    from scipy.spatial import cKDTree

    ring_data = []
    clean_rings = []
    total_kdtree_pts = 0
    for r in rings_mm:
        arr = np.asarray(r, dtype=np.float64)
        if len(arr) >= 2 and math.hypot(float(arr[0, 0] - arr[-1, 0]), float(arr[0, 1] - arr[-1, 1])) < 1e-4:
            arr = arr[:-1]
        if len(arr) < 3:
            continue
        clean_rings.append(arr)
        rd = _sample_ring_for_kdtree(arr, step_mm=step_mm)
        total_kdtree_pts += len(rd[0])
        if max_kdtree_pts is not None and total_kdtree_pts > int(max_kdtree_pts):
            raise ValueError(
                "Uploaded image contains excessive micro-pattern detail unsuitable for clean cardstock cutting."
            )
        ring_data.append(rd)

    self_hits_raw = []
    r_self_query = float(self_pinch_mm) + float(step_mm) + 0.05
    for ri, (samples, arcs, seg_ids, seg_start_arc, seg_lens, perim) in enumerate(ring_data):
        nr = len(clean_rings[ri])
        if nr < 4 or perim < 2.0 * float(min_arc_sep_mm) or len(samples) < 4:
            continue
        tree = cKDTree(samples)
        pairs = tree.query_pairs(r=r_self_query, output_type="ndarray")
        if len(pairs) == 0:
            continue
        p0 = pairs[:, 0]
        p1 = pairs[:, 1]
        ds = np.abs(arcs[p1] - arcs[p0])
        csep = np.minimum(ds, perim - ds)
        sa_arr = seg_ids[p0]
        sb_arr = seg_ids[p1]
        keep = (
            (csep >= (float(min_arc_sep_mm) - float(step_mm)))
            & (sa_arr != sb_arr)
            & (((sa_arr + 1) % nr) != sb_arr)
            & (((sb_arr + 1) % nr) != sa_arr)
        )
        if not keep.any():
            continue
        pts_r = clean_rings[ri]
        seen_seg_pairs = set()
        ring_hits = []
        for sa_i, sb_i in zip(sa_arr[keep].tolist(), sb_arr[keep].tolist()):
            key = (sa_i, sb_i) if sa_i < sb_i else (sb_i, sa_i)
            if key in seen_seg_pairs:
                continue
            seen_seg_pairs.add(key)
            sa, sb = key
            sa_n = (sa + 1) % nr
            sb_n = (sb + 1) % nr
            d_ex, ta, tb, mx, my = _seg_to_seg_closest(
                float(pts_r[sa, 0]), float(pts_r[sa, 1]),
                float(pts_r[sa_n, 0]), float(pts_r[sa_n, 1]),
                float(pts_r[sb, 0]), float(pts_r[sb, 1]),
                float(pts_r[sb_n, 0]), float(pts_r[sb_n, 1]),
            )
            if d_ex >= float(self_pinch_mm):
                continue
            # Verify exact arc-length separation at the actual closest points (prevents false positives on legal corners/bevels)
            s_a = float(seg_start_arc[sa]) + ta * float(seg_lens[sa])
            s_b = float(seg_start_arc[sb]) + tb * float(seg_lens[sb])
            ds_ex = abs(s_b - s_a)
            if min(ds_ex, perim - ds_ex) < float(min_arc_sep_mm):
                continue
            ring_hits.append((d_ex, mx, my))
        self_hits_raw.extend(_cluster_pinch_hits(ring_hits, radius_mm=0.8))

    inter_hits_raw = []
    if len(ring_data) >= 2:
        all_pts = np.vstack([rd[0] for rd in ring_data])
        all_rids = np.concatenate([np.full(len(rd[0]), ri, dtype=np.int32) for ri, rd in enumerate(ring_data)])
        all_sids = np.concatenate([rd[2] for rd in ring_data])
        tree_all = cKDTree(all_pts)
        r_inter_query = float(inter_web_mm) + float(step_mm) + 0.05
        pairs = tree_all.query_pairs(r=r_inter_query, output_type="ndarray")
        if len(pairs) > 0:
            p0 = pairs[:, 0]
            p1 = pairs[:, 1]
            ra_arr = all_rids[p0]
            rb_arr = all_rids[p1]
            keep = ra_arr != rb_arr
            if keep.any():
                seen_inter = set()
                by_ring_pair = {}
                for ra_i, sa_i, rb_i, sb_i in zip(
                    ra_arr[keep].tolist(),
                    all_sids[p0[keep]].tolist(),
                    rb_arr[keep].tolist(),
                    all_sids[p1[keep]].tolist(),
                ):
                    if ra_i > rb_i:
                        ra_i, sa_i, rb_i, sb_i = rb_i, sb_i, ra_i, sa_i
                    skey = (ra_i, sa_i, rb_i, sb_i)
                    if skey in seen_inter:
                        continue
                    seen_inter.add(skey)
                    pr_a = clean_rings[ra_i]
                    pr_b = clean_rings[rb_i]
                    na, nb = len(pr_a), len(pr_b)
                    sa_n, sb_n = (sa_i + 1) % na, (sb_i + 1) % nb
                    d_ex, _ta, _tb, mx, my = _seg_to_seg_closest(
                        float(pr_a[sa_i, 0]), float(pr_a[sa_i, 1]),
                        float(pr_a[sa_n, 0]), float(pr_a[sa_n, 1]),
                        float(pr_b[sb_i, 0]), float(pr_b[sb_i, 1]),
                        float(pr_b[sb_n, 0]), float(pr_b[sb_n, 1]),
                    )
                    if d_ex < float(inter_web_mm):
                        by_ring_pair.setdefault((ra_i, rb_i), []).append((d_ex, mx, my))
                for _rp, hits in by_ring_pair.items():
                    inter_hits_raw.extend(_cluster_pinch_hits(hits, radius_mm=1.0))

    return self_hits_raw, inter_hits_raw


def audit_svg_blade_hazards(svg_path, acute_deg=28.0, micro_mm=0.25):
    """Audit rendered Cut paths in svg_path for cusps/hairpins, open subpaths, micro-jitter, self-pinches, and sub-kerf webs."""
    with open(svg_path, "r", encoding="utf-8") as f:
        txt = f.read()

    hairpin_pts = []
    micro_segs = 0
    total_anchors = 0
    open_cut_subpaths = 0
    self_pinches = 0
    sub_kerf_webs = 0
    cubic_bezier_segs = 0
    line_segs = 0
    root = ET.fromstring(txt)
    for sheet_paths in _collect_xml_cut_path_groups(root):
        sheet_rings = []
        for d_str, path_mat in sheet_paths:
            for prims, closed in _parse_svg_subpath_primitives_mm(d_str, mat=path_mat, acute_deg=acute_deg):
                for prim in prims:
                    if prim[0] == "C":
                        cubic_bezier_segs += 1
                    elif prim[0] == "L":
                        line_segs += 1
                hp, ms, na, oc = _measure_primitive_subpath_hazards(prims, closed, acute_deg=acute_deg, micro_mm=micro_mm)
                hairpin_pts.extend(hp)
                micro_segs += ms
                total_anchors += na
                open_cut_subpaths += oc
            for rpts, closed in sample_svg_path_rings(
                d_str, mat=path_mat, cubic_steps=16, quad_steps=12, arc_steps_per_90deg=16
            ):
                if len(rpts) < 3:
                    continue
                pts_mm = [(float(x) * MM_PER_PT, float(y) * MM_PER_PT) for x, y in rpts]
                eff_c = closed or (math.hypot(pts_mm[-1][0] - pts_mm[0][0], pts_mm[-1][1] - pts_mm[0][1]) <= 0.10)
                if eff_c:
                    sheet_rings.append(pts_mm)
        sp_hits, iw_hits = _audit_rings_spatial_pinches(
            sheet_rings, self_pinch_mm=0.28, min_arc_sep_mm=2.0, inter_web_mm=0.30
        )
        for _d, mx, my in sp_hits:
            hairpin_pts.append((float(mx), float(my)))
        for _d, mx, my in iw_hits:
            hairpin_pts.append((float(mx), float(my)))
        self_pinches += len(sp_hits)
        sub_kerf_webs += len(iw_hits)

    raw_bytes = len(txt.encode("utf-8"))
    return {
        "hairpin_corners": len(hairpin_pts),
        "hairpin_pts_mm": hairpin_pts,
        "micro_jitter_segs": micro_segs,
        "open_cut_subpaths": open_cut_subpaths,
        "self_pinches": self_pinches,
        "sub_kerf_webs": sub_kerf_webs,
        "total_anchors": total_anchors,
        "cubic_bezier_segs": cubic_bezier_segs,
        "line_segs": line_segs,
        "svg_bytes": raw_bytes,
        "svg_kb": round(raw_bytes / 1024.0, 1),
    }


def _rdp_simplify_mm(pts, closed, eps_mm=0.08):
    """Apply Ramer-Douglas-Peucker polyline simplification in mm to eliminate dense Bezier vertex bloat."""
    if eps_mm <= 0.0 or len(pts) < 4:
        return pts
    import cv2
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(arr, float(eps_mm), bool(closed)).reshape(-1, 2).astype(np.float64)
    return approx if len(approx) >= 3 else pts


def _collapse_micro_segs(pts, closed, micro_mm):
    """Collapse consecutive segments shorter than micro_mm (preserving at least 3 vertices)."""
    if len(pts) < 3:
        return pts
    cleaned = [pts[0]]
    for p in pts[1:]:
        if np.hypot(*(p - cleaned[-1])) >= micro_mm:
            cleaned.append(p)
    while closed and len(cleaned) > 3 and np.hypot(*(cleaned[-1] - cleaned[0])) < micro_mm:
        cleaned.pop()
    return np.array(cleaned, dtype=np.float64)


def _heal_razor_slit_caps_once(pts, closed, acute_deg=28.0, micro_mm=0.25):
    """Collapse multi-leg tight U-turns and sub-0.30mm razor-slit caps symmetrically with audit_svg_blade_hazards."""
    n = len(pts)
    if n < 3 or (not closed and n < 4):
        return pts, False
    n_edges = n if closed else (n - 1)
    if n_edges < 3:
        return pts, False

    prims = []
    for idx in range(n_edges):
        p0 = (float(pts[idx, 0]), float(pts[idx, 1]))
        p1 = (float(pts[(idx + 1) % n, 0]), float(pts[(idx + 1) % n, 1]))
        seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        u = ((p1[0] - p0[0]) / seg_len, (p1[1] - p0[1]) / seg_len) if seg_len > 1e-9 else None
        prims.append(("L", p0, p1, u, u, seg_len, []))

    bevel_check_mm = max(float(micro_mm), 0.36)
    collapses = []
    total_removed = 0
    i = 0
    while i < n_edges:
        if not (closed or i > 0):
            i += 1
            continue
        prev_idx = (i - 1) % n_edges
        t_in = prims[prev_idx][4]
        if t_in is None:
            i += 1
            continue
        t0_i = prims[i][3]
        junc_in = _signed_turn_deg(t_in, t0_i) if t0_i is not None else 0.0
        win_len = 0.0
        cum_s = 0.0
        cum_a = 0.0
        prev_t1 = None
        max_k = min(8, n_edges - 2) if closed else min(8, n_edges - 1 - i)
        # Match audit (n >= k_win + 2): allow a closed sliver with n == k_win + 2 to collapse to 2 vertices
        # so harden_svg_for_drag_blade discards the degenerate uncraftable sliver while larger contours stay >= 3.
        min_rem = 2 if closed else 3
        matched_k = 0
        for k_win in range(1, max_k + 1):
            if n - total_removed - k_win < min_rem:
                break
            p_last = prims[(i + k_win - 1) % n_edges]
            win_len += p_last[5]
            if win_len > 4.55:
                break
            if prev_t1 is not None and p_last[3] is not None:
                dt = _signed_turn_deg(prev_t1, p_last[3])
                cum_s += dt
                cum_a += abs(dt)
            prev_t1 = p_last[4]
            next_idx = (i + k_win) % n_edges
            t_out = prims[next_idx][3]
            if t_out is None:
                continue
            v_back = (-t_in[0], -t_in[1])
            rev_ang = _interior_angle_deg(v_back, t_out)
            junc_out = _signed_turn_deg(p_last[4], t_out) if p_last[4] is not None else 0.0
            csb = junc_in + cum_s + junc_out
            cab = abs(junc_in) + cum_a + abs(junc_out)

            should_collapse = False
            if k_win == 1 and win_len < bevel_check_mm and rev_ang < (acute_deg + 1.0):
                should_collapse = True
            elif k_win >= 2 and win_len <= 0.58 and (rev_ang <= 41.5 or abs(csb) >= 138.5):
                should_collapse = True
            elif _is_razor_slit_cap(
                prims,
                i,
                k_win,
                n_edges,
                closed,
                win_len,
                False,
                rev_ang,
                csb,
                cab,
                for_heal=True,
            ):
                should_collapse = True

            if should_collapse:
                matched_k = k_win
                break

        if matched_k > 0:
            if i + matched_k >= n:
                if not collapses:
                    end_v = (i + matched_k) % n
                    mid = (0.5 * (pts[i] + pts[end_v])).reshape(1, 2)
                    return np.vstack([mid, pts[end_v + 1:i]]), True
                break
            collapses.append((i, i + matched_k))
            total_removed += matched_k
            i += matched_k + 2
        else:
            i += 1

    if not collapses:
        return pts, False
    chunks = []
    cursor = 0
    for s_idx, e_idx in collapses:
        if s_idx > cursor:
            chunks.append(pts[cursor:s_idx])
        chunks.append((0.5 * (pts[s_idx] + pts[e_idx])).reshape(1, 2))
        cursor = e_idx + 1
    if cursor < n:
        chunks.append(pts[cursor:])
    return np.vstack(chunks), True


def _harden_subpath(pts, closed, acute_deg=28.0, micro_mm=0.25, fillet_mm=0.35, rdp_eps_mm=0.08):
    """Simplify redundant vertices, protect small pinholes, collapse micro-jitter, and relief-chamfer hairpins."""
    if len(pts) < 3:
        return pts
    if closed and np.hypot(*(pts[0] - pts[-1])) < 1e-4:
        pts = pts[:-1]

    # Protect small circular/oval eye & registration holes (bbox <= 4.0mm) from polygon collapse under high RDP eps
    w_bb = float(pts[:, 0].max() - pts[:, 0].min())
    h_bb = float(pts[:, 1].max() - pts[:, 1].min())
    is_small_hole = bool(closed and w_bb <= 4.0 and h_bb <= 4.0 and max(w_bb, h_bb) >= 1.2 and min(w_bb, h_bb) >= 0.75)
    eff_rdp = min(rdp_eps_mm, 0.05) if is_small_hole else rdp_eps_mm

    if eff_rdp > 0.0 and len(pts) >= 4:
        pts = _rdp_simplify_mm(pts, closed, eps_mm=eff_rdp)

    cur = _collapse_micro_segs(pts, closed, micro_mm)
    if len(cur) < 3:
        return cur

    # Convergent bevel/collapse loop: enforces single-hop >= acute_deg, bevel chord >= 0.38mm, and zero razor-slit caps
    min_chord_mm = max(float(micro_mm) * 1.15, 0.38)
    for _ in range(64):
        n = len(cur)
        if n < 3:
            break
        out = []
        changed = False
        skip_next = False
        for i in range(n):
            if skip_next:
                skip_next = False
                continue
            p_prev = cur[(i - 1) % n]
            p_cur = cur[i]
            p_next = cur[(i + 1) % n]
            if not closed and (i == 0 or i == n - 1):
                out.append(p_cur)
                continue
            v1 = p_prev - p_cur
            v2 = p_next - p_cur
            l1 = float(np.hypot(*v1))
            l2 = float(np.hypot(*v2))
            if l1 > 1e-4 and l2 > 1e-4:
                cos_t = float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))
                ang = math.degrees(math.acos(cos_t))
                if ang < acute_deg:
                    half_sin = max(math.sin(math.radians(max(ang, 0.5)) * 0.5), 1e-3)
                    d_req = min_chord_mm / (2.0 * half_sin)
                    d_cap = 0.45 * min(l1, l2)
                    if d_req <= d_cap:
                        d = max(min(fillet_mm, d_cap), d_req)
                        q1 = p_cur + (d / l1) * v1
                        q2 = p_cur + (d / l2) * v2
                        if float(np.hypot(*(q2 - q1))) >= min_chord_mm * 0.95:
                            out.append(q1)
                            out.append(q2)
                            changed = True
                            continue
                    # Razor-slit too narrow for a >=0.38mm swivel bevel: collapse the apex tip cleanly
                    changed = True
                    continue
            # Also catch existing disguised 2-hop micro-bevel reversals (<0.38mm chord between near-antiparallel walls)
            if l2 < min_chord_mm and n >= 4 and (closed or (0 < i < n - 2)):
                p_after = cur[(i + 2) % n]
                u1 = p_prev - p_cur
                u2 = p_after - p_next
                ul1 = float(np.hypot(*u1))
                ul2 = float(np.hypot(*u2))
                if ul1 > 1e-4 and ul2 > 1e-4:
                    cos_2 = float(np.clip(np.dot(u1, u2) / (ul1 * ul2), -1.0, 1.0))
                    if math.degrees(math.acos(cos_2)) < acute_deg:
                        # Collapse the razor-slit bevel pair to their midpoint (resolved cleanly next iteration)
                        out.append(0.5 * (p_cur + p_next))
                        skip_next = True
                        changed = True
                        continue
            out.append(p_cur)
        cur_next = _collapse_micro_segs(np.array(out, dtype=np.float64), closed, micro_mm) if out else cur
        cur_healed, healed_slit = _heal_razor_slit_caps_once(
            cur_next, closed, acute_deg=acute_deg, micro_mm=micro_mm
        )
        if healed_slit:
            cur_next = _collapse_micro_segs(cur_healed, closed, micro_mm)
            changed = True
        if not changed and len(cur_next) == len(cur):
            cur = cur_next
            break
        cur = cur_next
    return cur


def _densify_subpath(pts, closed, max_step_mm=0.4):
    """Interpolate segments so sparse straight edges never inflate point-cloud Hausdorff."""
    if len(pts) < 2:
        return pts
    out = [pts[0]]
    n = len(pts)
    limit = n if closed else n - 1
    for i in range(limit):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        d = float(np.hypot(*(p1 - p0)))
        if d > max_step_mm:
            k = int(math.ceil(d / max_step_mm))
            for s in range(1, k):
                out.append(p0 + (s / float(k)) * (p1 - p0))
        out.append(p1)
    return np.array(out, dtype=np.float64)


def _approx_hausdorff_mm(pts_a, pts_b):
    """Compute symmetric Hausdorff distance in mm between densified point clouds."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0
    from scipy.spatial import cKDTree
    ta = cKDTree(pts_a)
    tb = cKDTree(pts_b)
    da, _ = tb.query(pts_a)
    db, _ = ta.query(pts_b)
    return float(max(da.max(), db.max()))


def _rasterize_rings_xor(rings_mm, x0_mm, y0_mm, W, H, ppm):
    """Exact pixel-center XOR rasterizer: pixel (c, r) is inside iff center (x0+(c+0.5)/ppm, y0+(r+0.5)/ppm) is inside."""
    import cv2

    mask = np.zeros((H, W), dtype=np.uint8)
    s2 = 2.0 * float(ppm)
    W2, H2 = 2 * int(W), 2 * int(H)
    for r in rings_mm:
        arr = np.asarray(r, dtype=np.float64)
        if len(arr) < 3:
            continue
        poly2 = np.rint(np.column_stack([(arr[:, 0] - x0_mm) * s2, (arr[:, 1] - y0_mm) * s2])).astype(np.int32)
        bx0 = max(0, (int(poly2[:, 0].min()) // 2) * 2)
        by0 = max(0, (int(poly2[:, 1].min()) // 2) * 2)
        bx1 = min(W2, ((int(poly2[:, 0].max()) + 2) // 2) * 2)
        by1 = min(H2, ((int(poly2[:, 1].max()) + 2) // 2) * 2)
        if bx1 <= bx0 or by1 <= by0:
            continue
        tmp = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
        shifted = poly2 - np.array([bx0, by0], dtype=np.int32)
        cv2.fillPoly(tmp, [shifted], 1)
        mask[by0 // 2 : by1 // 2, bx0 // 2 : bx1 // 2] ^= tmp[1::2, 1::2]
    return mask


def _find_local_void_merges(mask_u8, probe_u8, ppm, min_void_mm2=1.3, pad=6):
    """Return (tears, merges, cc_b, cc_a, ext_lbl, st_b) where probe_u8 merges >=2 significant voids."""
    import cv2

    pad_b = np.pad(mask_u8, pad, mode="constant", constant_values=0)
    n_vb, cc_b, st_b, _ = cv2.connectedComponentsWithStats((pad_b == 0).astype(np.uint8), connectivity=4)
    ext_lbl = int(cc_b[0, 0])
    min_void_px = max(4, int(round(float(min_void_mm2) * float(ppm) * float(ppm))))
    sig_b = [ext_lbl]
    for lb in range(1, n_vb):
        if lb != ext_lbl and int(st_b[lb, cv2.CC_STAT_AREA]) >= min_void_px:
            sig_b.append(lb)
    if len(sig_b) <= 1:
        return 0, [], None, None, ext_lbl, st_b

    pad_a = np.pad(probe_u8, pad, mode="constant", constant_values=0)
    _n_va, cc_a = cv2.connectedComponents((pad_a == 0).astype(np.uint8), connectivity=4)
    groups = {}
    for lb in sig_b:
        if lb == ext_lbl:
            la = int(cc_a[0, 0])
        else:
            x0_v = int(st_b[lb, cv2.CC_STAT_LEFT])
            y0_v = int(st_b[lb, cv2.CC_STAT_TOP])
            bw_v = int(st_b[lb, cv2.CC_STAT_WIDTH])
            rel_x = int(np.argmax(cc_b[y0_v, x0_v:x0_v + bw_v] == lb))
            la = int(cc_a[y0_v, x0_v + rel_x])
        groups.setdefault(la, []).append(lb)
    merges = [(la, lbs) for la, lbs in groups.items() if len(lbs) >= 2]
    tears = sum(len(lbs) - 1 for _la, lbs in merges)
    return tears, merges, cc_b, cc_a, ext_lbl, st_b


def _check_sheet_ring_tears(rings_mm, min_neck_mm=1.08, ppm=10.0, min_void_mm2=1.3):
    """Fast tight-crop check whether closed sheet rings suffer any loop/ring-pinch tear under min_neck_mm opening."""
    if len(rings_mm) < 2:
        return False
    import cv2

    xs = [float(np.min(r[:, 0])) for r in rings_mm] + [float(np.max(r[:, 0])) for r in rings_mm]
    ys = [float(np.min(r[:, 1])) for r in rings_mm] + [float(np.max(r[:, 1])) for r in rings_mm]
    pad_mm = 1.0
    x0_mm = math.floor(min(xs) - pad_mm)
    y0_mm = math.floor(min(ys) - pad_mm)
    W = max(8, int(math.ceil((max(xs) + pad_mm - x0_mm) * ppm)) + 2)
    H = max(8, int(math.ceil((max(ys) + pad_mm - y0_mm) * ppm)) + 2)
    mask = _rasterize_rings_xor(rings_mm, x0_mm, y0_mm, W, H, ppm)
    if cv2.countNonZero(mask) == 0:
        return False
    r_op = 0.50 * float(min_neck_mm) * float(ppm)
    dist = cv2.distanceTransform(np.pad(mask, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    er = (dist >= (r_op + 0.5)).astype(np.uint8)
    if cv2.countNonZero(er) == 0:
        return False
    # Exact superset fast-reject: zero void merges in {er == 0} guarantees zero merges in {op == 0} and {er_p == 0}
    tears_er, *_ = _find_local_void_merges(mask, er, ppm, min_void_mm2=min_void_mm2, pad=6)
    if tears_er == 0:
        return False
    d_op = cv2.distanceTransform((er == 0).astype(np.uint8), cv2.DIST_L2, 5)
    op = ((d_op <= r_op) & (mask > 0)).astype(np.uint8)
    tears, *_ = _find_local_void_merges(mask, op, ppm, min_void_mm2=min_void_mm2, pad=6)
    if tears > 0:
        return True
    er_p = (dist >= r_op).astype(np.uint8)
    if cv2.countNonZero(er_p) > 0:
        tears_p, *_ = _find_local_void_merges(mask, er_p, ppm, min_void_mm2=min_void_mm2, pad=6)
        if tears_p > 0:
            return True
    return False


def _accept_carve_preserving_cc(
    test_m: np.ndarray,
    n_fg_orig: int,
    carve_prot: np.ndarray,
    max_crumb_px: int,
) -> Optional[np.ndarray]:
    """Accept a pixel-removal edit only if foreground CC count stays n_fg_orig, absorbing tiny unprotected detached crumbs."""
    import cv2

    n_all, cc, st, _ = cv2.connectedComponentsWithStats(test_m, connectivity=8)
    n_cc = int(n_all - 1)
    if n_cc == n_fg_orig:
        return test_m
    if n_cc < n_fg_orig or n_fg_orig <= 0:
        return None
    # Excess detached fragments: absorb only if every excess fragment is a tiny unprotected crumb (<= max_crumb_px)
    areas = sorted(((int(st[lb, cv2.CC_STAT_AREA]), lb) for lb in range(1, n_all)), reverse=True)
    excess = areas[n_fg_orig:]
    pruned = test_m.copy()
    for area_px, lb in excess:
        if area_px > max_crumb_px:
            return None
        frag = cc == lb
        if np.any(frag & carve_prot):
            return None
        pruned[frag] = 0
    if int(cv2.connectedComponents(pruned, connectivity=8)[0] - 1) == n_fg_orig:
        return pruned
    return None


def _resolve_2x2_saddles(
    mask: np.ndarray,
    add_env: np.ndarray,
    carve_prot: np.ndarray,
    n_fg_orig: int,
) -> np.ndarray:
    """Eliminate 2x2 diagonal checkerboard saddles so 4-connectivity equals 8-connectivity and contours stay simple Jordan curves."""
    import cv2

    m = mask.copy()
    for _ in range(4):
        a = m[:-1, :-1] > 0
        b = m[:-1, 1:] > 0
        c = m[1:, :-1] > 0
        d = m[1:, 1:] > 0
        s1 = a & (~b) & (~c) & d  # [1,0 / 0,1]
        s2 = (~a) & b & c & (~d)  # [0,1 / 1,0]
        ys1, xs1 = np.where(s1)
        ys2, xs2 = np.where(s2)
        if len(ys1) == 0 and len(ys2) == 0:
            break
        # Fast vectorized batch pass: fill one add_env 0-corner per saddle in O(1) connectedComponents call
        batch = m.copy()
        batch_added = False
        rem_s1 = []
        for y, x in zip(ys1.tolist(), xs1.tolist()):
            if add_env[y, x + 1]:
                batch[y, x + 1] = 1; batch_added = True
            elif add_env[y + 1, x]:
                batch[y + 1, x] = 1; batch_added = True
            else:
                rem_s1.append((y, x))
        rem_s2 = []
        for y, x in zip(ys2.tolist(), xs2.tolist()):
            if add_env[y, x]:
                batch[y, x] = 1; batch_added = True
            elif add_env[y + 1, x + 1]:
                batch[y + 1, x + 1] = 1; batch_added = True
            else:
                rem_s2.append((y, x))
        changed = False
        if batch_added and int(cv2.connectedComponents(batch, connectivity=8)[0] - 1) == n_fg_orig:
            m = batch
            changed = True
            s1_todo, s2_todo = rem_s1, rem_s2
        else:
            s1_todo = list(zip(ys1.tolist(), xs1.tolist()))
            s2_todo = list(zip(ys2.tolist(), xs2.tolist()))
        for y, x in s1_todo:
            candidates = [
                (y, x + 1, 1, bool(add_env[y, x + 1])),
                (y + 1, x, 1, bool(add_env[y + 1, x])),
                (y, x, 0, not bool(carve_prot[y, x])),
                (y + 1, x + 1, 0, not bool(carve_prot[y + 1, x + 1])),
            ]
            for cy, cx, val, allowed in candidates:
                if not allowed:
                    continue
                old_v = int(m[cy, cx])
                m[cy, cx] = val
                if int(cv2.connectedComponents(m, connectivity=8)[0] - 1) == n_fg_orig:
                    changed = True
                    break
                m[cy, cx] = old_v
        for y, x in s2_todo:
            candidates = [
                (y, x, 1, bool(add_env[y, x])),
                (y + 1, x + 1, 1, bool(add_env[y + 1, x + 1])),
                (y, x + 1, 0, not bool(carve_prot[y, x + 1])),
                (y + 1, x, 0, not bool(carve_prot[y + 1, x])),
            ]
            for cy, cx, val, allowed in candidates:
                if not allowed:
                    continue
                old_v = int(m[cy, cx])
                m[cy, cx] = val
                if int(cv2.connectedComponents(m, connectivity=8)[0] - 1) == n_fg_orig:
                    changed = True
                    break
                m[cy, cx] = old_v
        if not changed:
            break
    return m


def _extract_exact_grid_loops(mask: np.ndarray) -> List[np.ndarray]:
    """Extract unbiased 0.5-midpoint grid-corner boundary loops on pixel grid [c,c+1]x[r,r+1] with zero figure-8 crossing."""
    m = mask > 0
    H, W = m.shape
    p = np.zeros((H + 2, W + 2), dtype=bool)
    p[1:-1, 1:-1] = m
    # Directed boundary edges keeping foreground on the RIGHT (CW outer, CCW hole) on grid corners (X,Y) in [0..W]x[0..H]
    top_r, top_c = np.where(p[1:-1, 1:-1] & (~p[:-2, 1:-1]))
    bot_r, bot_c = np.where(p[1:-1, 1:-1] & (~p[2:, 1:-1]))
    rgt_r, rgt_c = np.where(p[1:-1, 1:-1] & (~p[1:-1, 2:]))
    lft_r, lft_c = np.where(p[1:-1, 1:-1] & (~p[1:-1, :-2]))

    stride = W + 2
    adj: Dict[int, List[int]] = {}
    for c, r in zip(top_c.tolist(), top_r.tolist()):
        u = r * stride + c
        adj.setdefault(u, []).append(u + 1)
    for c, r in zip(bot_c.tolist(), bot_r.tolist()):
        u = (r + 1) * stride + (c + 1)
        adj.setdefault(u, []).append(u - 1)
    for c, r in zip(rgt_c.tolist(), rgt_r.tolist()):
        u = r * stride + (c + 1)
        adj.setdefault(u, []).append(u + stride)
    for c, r in zip(lft_c.tolist(), lft_r.tolist()):
        u = (r + 1) * stride + c
        adj.setdefault(u, []).append(u - stride)

    loops: List[np.ndarray] = []
    while adj:
        start = next(iter(adj))
        cur = start
        prev_dx, prev_dy = 0, 0
        raw: List[Tuple[int, int]] = []
        while True:
            cx, cy = cur % stride, cur // stride
            raw.append((cx, cy))
            outs = adj.get(cur)
            if not outs:
                adj.pop(cur, None)
                break
            if len(outs) == 1:
                nv = outs[0]
                del adj[cur]
            else:
                # Rare unresolved 2x2 saddle: take sharpest right turn (keeps foreground on right, never crosses!)
                best_i = 0
                if prev_dx != 0 or prev_dy != 0:
                    # Right turn of (prev_dx, prev_dy) in image coords (+x right, +y down) is (-prev_dy, prev_dx)
                    rx, ry = -prev_dy, prev_dx
                    for idx_o, cand in enumerate(outs):
                        if (cand % stride - cx) == rx and (cand // stride - cy) == ry:
                            best_i = idx_o
                            break
                nv = outs.pop(best_i)
                if not outs:
                    del adj[cur]
            prev_dx = (nv % stride) - cx
            prev_dy = (nv // stride) - cy
            if nv == start:
                break
            cur = nv
        if len(raw) < 4:
            continue
        pts = []
        n = len(raw)
        for i in range(n):
            p0 = raw[(i - 1) % n]
            p1 = raw[i]
            p2 = raw[(i + 1) % n]
            if (p1[0] - p0[0]) * (p2[1] - p1[1]) != (p1[1] - p0[1]) * (p2[0] - p1[0]):
                pts.append(p1)
        if len(pts) >= 3:
            loops.append(np.asarray(pts, dtype=np.int32))
    return loops


def _point_to_ring_min_dist_mm(mx: float, my: float, pts: np.ndarray, closed: bool = True) -> float:
    """Compute exact Euclidean minimum distance from (mx, my) to all segments of a polyline or closed ring."""
    n = len(pts)
    if n == 0:
        return float("inf")
    if n == 1:
        return math.hypot(float(mx) - float(pts[0, 0]), float(my) - float(pts[0, 1]))
    p0 = pts if closed else pts[:-1]
    p1 = np.roll(pts, -1, axis=0) if closed else pts[1:]
    dx = p1[:, 0] - p0[:, 0]
    dy = p1[:, 1] - p0[:, 1]
    l2 = dx * dx + dy * dy
    safe_l2 = np.where(l2 > 1e-12, l2, 1.0)
    t = np.where(l2 > 1e-12, ((float(mx) - p0[:, 0]) * dx + (float(my) - p0[:, 1]) * dy) / safe_l2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    qx = p0[:, 0] + t * dx
    qy = p0[:, 1] + t * dy
    return float(np.min(np.hypot(float(mx) - qx, float(my) - qy)))


def _ring_hits_pinches(pts: np.ndarray, closed: bool, hits, margin_mm: float = 0.55) -> bool:
    """Return True if any segment of pts passes within pinch clearance of a spatial pinch hit (d_val, mx, my)."""
    if len(pts) == 0 or not hits:
        return False
    pad = float(margin_mm) + 0.50
    x0 = float(np.min(pts[:, 0])) - pad
    x1 = float(np.max(pts[:, 0])) + pad
    y0 = float(np.min(pts[:, 1])) - pad
    y1 = float(np.max(pts[:, 1])) + pad
    for d_val, mx, my in hits:
        fmx, fmy = float(mx), float(my)
        if not (x0 <= fmx <= x1 and y0 <= fmy <= y1):
            continue
        thr = max(float(margin_mm), float(d_val) * 0.5 + 0.45)
        if _point_to_ring_min_dist_mm(fmx, fmy, pts, closed=closed) <= thr:
            return True
    return False


def _polygon_area_centroid_mm(pts: np.ndarray) -> Tuple[float, float]:
    """Compute exact shoelace area-weighted centroid of a closed 2D ring (invariant to vertex density)."""
    if len(pts) < 3:
        return float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    x = pts[:, 0]
    y = pts[:, 1]
    x1 = np.roll(x, -1)
    y1 = np.roll(y, -1)
    cross = x * y1 - x1 * y
    a2 = float(np.sum(cross))
    if abs(a2) < 1e-9:
        return float(np.mean(x)), float(np.mean(y))
    inv = 1.0 / (3.0 * a2)
    return float(np.sum((x + x1) * cross)) * inv, float(np.sum((y + y1) * cross)) * inv


def _shoelace_signed_area_pts(pts) -> float:
    """Return signed shoelace area of a 2D ring (>0 CW-screen outer, <0 CCW-screen hole)."""
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 3:
        return 0.0
    return 0.5 * float(np.sum(arr[:, 0] * np.roll(arr[:, 1], -1) - np.roll(arr[:, 0], -1) * arr[:, 1]))


def _build_valid_ring_poly(pts):
    """Build a valid Shapely Polygon from 2D ring points (returning None if degenerate)."""
    try:
        cand = Polygon(pts)
        if not cand.is_valid:
            cand = cand.buffer(0)
        if cand.is_empty:
            return None
        if cand.geom_type != "Polygon":
            parts = [g for g in getattr(cand, "geoms", ()) if g.geom_type == "Polygon" and not g.is_empty]
            cand = max(parts, key=lambda g: g.area) if parts else None
        if cand is None or cand.is_empty or float(cand.area) <= 1e-9:
            return None
        return cand
    except Exception:
        return None


def _compute_rings_nesting_depths(rings_with_closed, open_tol: float = 0.10):
    """Compute (depths, poly_areas, signed_areas, is_closed, has_violation) via signed area + point-in-polygon nesting."""
    n = len(rings_with_closed)
    polys = [None] * n
    poly_areas = [0.0] * n
    signed_areas = [0.0] * n
    rep_pts = [None] * n
    bboxes = [None] * n
    is_closed = [False] * n

    for i, (pts, closed) in enumerate(rings_with_closed):
        if pts is None or len(pts) < 3:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        eff_closed = bool(closed) or (math.hypot(float(arr[-1, 0] - arr[0, 0]), float(arr[-1, 1] - arr[0, 1])) <= open_tol)
        if not eff_closed:
            continue
        is_closed[i] = True
        s_area = _shoelace_signed_area_pts(arr)
        signed_areas[i] = s_area
        poly = _build_valid_ring_poly(arr)
        if poly is not None:
            polys[i] = poly
            poly_areas[i] = float(poly.area)
            rep_pts[i] = poly.representative_point()
            bboxes[i] = poly.bounds
        else:
            poly_areas[i] = abs(s_area)

    depths = [0] * n
    has_violation = False
    valid_idxs = [i for i in range(n) if polys[i] is not None and rep_pts[i] is not None]
    if len(valid_idxs) >= 2:
        if len(valid_idxs) >= 12:
            tree = STRtree([polys[i] for i in valid_idxs])
            for i in valid_idxs:
                rp = rep_pts[i]
                ai = poly_areas[i]
                for cand_pos in tree.query(rp):
                    j = valid_idxs[int(cand_pos)]
                    if j == i or poly_areas[j] <= ai + 1e-6:
                        continue
                    if polys[j].contains(rp):
                        depths[i] += 1
                        if j < i:
                            has_violation = True
        else:
            for i in valid_idxs:
                rp = rep_pts[i]
                rx, ry = rp.x, rp.y
                ai = poly_areas[i]
                for j in valid_idxs:
                    if j == i or poly_areas[j] <= ai + 1e-6:
                        continue
                    bx0, by0, bx1, by1 = bboxes[j]
                    if not (bx0 <= rx <= bx1 and by0 <= ry <= by1):
                        continue
                    if polys[j].contains(rp):
                        depths[i] += 1
                        if j < i:
                            has_violation = True
    return depths, poly_areas, signed_areas, is_closed, has_violation


def _order_subpaths_topological(subs, *, force_sort: bool = False):
    """Order millimeter subpath tuples so highest nesting depth / smallest interior holes execute before outer shells."""
    n = len(subs)
    if n <= 1:
        return subs, list(range(n))
    depths, poly_areas, _s_areas, is_closed, has_violation = _compute_rings_nesting_depths(
        [(item[0], item[1]) for item in subs], open_tol=0.10
    )
    if (not force_sort) and (not has_violation):
        return subs, list(range(n))
    order = sorted(range(n), key=lambda idx: (0 if is_closed[idx] else 1, -depths[idx], poly_areas[idx], idx))
    return [subs[idx] for idx in order], order


def _split_subpaths_d_for_reorder(d_str: str):
    """Split a compound SVG path d string into self-contained absolute-M subpath chunks for lossless reordering."""
    s = (d_str or "").strip()
    if not s:
        return None
    ms = list(re.finditer(r"[Mm]", s))
    if len(ms) <= 1:
        return None
    chunks = []
    for idx, m in enumerate(ms):
        start = m.start()
        end = ms[idx + 1].start() if (idx + 1) < len(ms) else len(s)
        chunk = s[start:end].strip()
        if chunk:
            chunks.append(chunk)
    if len(chunks) <= 1:
        return None
    if not any(ch[0] == "m" for ch in chunks):
        return chunks
    rings_abs = sample_svg_path_rings(s, mat=IDENTITY_MAT, cubic_steps=4, quad_steps=4)
    if len(rings_abs) != len(chunks):
        return None
    norm_chunks = []
    for ch, (rpts, _rclosed) in zip(chunks, rings_abs):
        if ch[0] != "m":
            norm_chunks.append(ch)
            continue
        if not rpts:
            return None
        r_dx = _read_num(ch, 1)
        r_dy = _read_num(ch, r_dx[1]) if r_dx is not None else None
        if r_dy is None:
            return None
        sx, sy = rpts[0]
        rest = ch[r_dy[1]:].lstrip(" \t\r\n,")
        if rest and rest[0] not in "MLHVCSQTAZmlhvcsqtaz":
            norm_chunks.append(f"M {sx:.4f} {sy:.4f} l {rest}")
        elif rest:
            norm_chunks.append(f"M {sx:.4f} {sy:.4f} {rest}")
        else:
            norm_chunks.append(f"M {sx:.4f} {sy:.4f}")
    return norm_chunks


def reorder_svg_path_d_topological(d_str: str, mat=IDENTITY_MAT) -> str:
    """Topologically reorder compound SVG path subpaths so deepest holes/islands always precede enclosing outer shells."""
    chunks = _split_subpaths_d_for_reorder(d_str)
    if not chunks:
        return d_str
    sampled = []
    for ch in chunks:
        rings = sample_svg_path_rings(ch, mat=mat, cubic_steps=16, quad_steps=8)
        if len(rings) != 1:
            return d_str
        sampled.append(rings[0])
    depths, poly_areas, _s_areas, is_closed, has_violation = _compute_rings_nesting_depths(
        sampled, open_tol=0.10 * PT_PER_MM
    )
    if not has_violation:
        return d_str
    order = sorted(range(len(chunks)), key=lambda idx: (0 if is_closed[idx] else 1, -depths[idx], poly_areas[idx], idx))
    return " ".join(chunks[idx] for idx in order)


def _format_pts_to_linear_d(h_pts: np.ndarray, closed: bool, inv_mat=None) -> str:
    """Format a millimeter subpath into an SVG M/L/[Z] path string in points with a flat 180-deg mid-edge seam."""
    pts_mm = np.asarray(h_pts, dtype=np.float64)
    if closed and len(pts_mm) >= 2 and np.hypot(*(pts_mm[0] - pts_mm[-1])) < 1e-4:
        pts_mm = pts_mm[:-1]
    if closed and len(pts_mm) >= 3:
        n = len(pts_mm)
        nxt = np.roll(pts_mm, -1, axis=0)
        edge_lens = np.hypot(nxt[:, 0] - pts_mm[:, 0], nxt[:, 1] - pts_mm[:, 1])
        best_i = int(np.argmax(edge_lens))
        best_len = float(edge_lens[best_i])
        v_angs = []
        for vi in range(n):
            v1 = pts_mm[(vi - 1) % n] - pts_mm[vi]
            v2 = pts_mm[(vi + 1) % n] - pts_mm[vi]
            l1 = float(np.hypot(*v1))
            l2 = float(np.hypot(*v2))
            if l1 > 1e-6 and l2 > 1e-6:
                ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))))
            else:
                ang = 180.0
            v_angs.append(ang)
        best_v_idx = int(np.argmax(v_angs))
        best_v_ang = v_angs[best_v_idx]
        # Keep existing flat >=175-deg mid-edge seam idempotent; otherwise split longest straight edge at midpoint
        # so both halves stay safely above micro-stab & 0.25 mm swivel lever-arm floors (exact 180-deg seam).
        already_flat_seam = (v_angs[0] >= 175.0 and float(edge_lens[0]) >= 0.38 and float(edge_lens[-1]) >= 0.38)
        if not already_flat_seam:
            if (
                best_v_ang >= 175.0
                and float(edge_lens[best_v_idx]) >= 0.38
                and float(edge_lens[(best_v_idx - 1) % n]) >= 0.38
            ):
                pts_mm = np.vstack([pts_mm[best_v_idx:], pts_mm[:best_v_idx]])
            elif best_len >= 0.76 or (best_len >= 0.56 and best_v_ang < 150.0):
                mid_mm = 0.5 * (pts_mm[best_i] + pts_mm[(best_i + 1) % n])
                if (best_i + 1) < n:
                    pts_mm = np.vstack([mid_mm.reshape(1, 2), pts_mm[best_i + 1 :], pts_mm[: best_i + 1]])
                else:
                    pts_mm = np.vstack([mid_mm.reshape(1, 2), pts_mm])
            elif best_v_idx > 0:
                pts_mm = np.vstack([pts_mm[best_v_idx:], pts_mm[:best_v_idx]])

    pts_pt = pts_mm * PT_PER_MM
    if inv_mat is not None:
        pts_pt = np.array([apply_affine(inv_mat, float(px), float(py)) for px, py in pts_pt], dtype=np.float64)
    seg_s = f"M {pts_pt[0, 0]:.2f} {pts_pt[0, 1]:.2f}"
    for px, py in pts_pt[1:]:
        seg_s += f" L {px:.2f} {py:.2f}"
    if closed:
        seg_s += " Z"
    return seg_s


def _heal_sheet_spatial_and_ring_hazards(
    hardened_subs,
    prev_rings_mm=None,
    next_rings_mm=None,
    acute_deg=28.0,
    micro_mm=0.25,
    fillet_mm=0.35,
    rdp_eps_mm=0.08,
):
    """Surgically repair post-Potrace non-adjacent self-pinches, sub-kerf webs, and ring-pinch tears while preserving untouched contours verbatim."""
    closed_subs = [(h_pts, s_area) for h_pts, closed, s_area in hardened_subs if closed and len(h_pts) >= 3]
    open_subs = [(h_pts, closed, s_area) for h_pts, closed, s_area in hardened_subs if not closed]
    if not closed_subs:
        return hardened_subs

    cur_closed_rings = [h_pts for h_pts, _a in closed_subs]
    if len(cur_closed_rings) > 200:
        raise ValueError(
            "Uploaded image contains excessive micro-pattern detail unsuitable for clean cardstock cutting."
        )
    sp_hits, iw_hits = _audit_rings_spatial_pinches(
        cur_closed_rings,
        self_pinch_mm=0.36,
        min_arc_sep_mm=2.0,
        inter_web_mm=0.38,
        max_rings=200,
        max_kdtree_pts=40000,
    )
    if (len(sp_hits) + len(iw_hits)) > 150:
        raise ValueError(
            "Uploaded image contains excessive micro-pattern detail unsuitable for clean cardstock cutting."
        )
    has_tears = False
    if not sp_hits and not iw_hits:
        total_pts_chk = sum(len(r) for r in cur_closed_rings)
        if len(cur_closed_rings) <= 8 and total_pts_chk <= 450:
            try:
                from shapely.geometry import Polygon as _ShpPoly
                polys_chk = []
                all_valid = True
                for r in cur_closed_rings:
                    p = _ShpPoly(r)
                    if not p.is_valid or (hasattr(p, "minimum_clearance") and p.minimum_clearance < 0.34):
                        all_valid = False
                        break
                    polys_chk.append(p)
                if all_valid and polys_chk:
                    if len(polys_chk) == 1:
                        op_p = polys_chk[0].buffer(-0.54).buffer(0.54)
                        if op_p.is_empty or op_p.geom_type != "Polygon" or len(op_p.interiors) != len(polys_chk[0].interiors):
                            has_tears = True
                    else:
                        min_pair_d = float("inf")
                        for idx_a in range(len(polys_chk)):
                            for idx_b in range(idx_a + 1, len(polys_chk)):
                                pa, pb = polys_chk[idx_a], polys_chk[idx_b]
                                d_ring = pa.exterior.distance(pb.exterior) if (pa.contains(pb) or pb.contains(pa)) else pa.distance(pb)
                                if d_ring < min_pair_d:
                                    min_pair_d = d_ring
                                if min_pair_d < 1.08:
                                    break
                            if min_pair_d < 1.08:
                                break
                        if min_pair_d < 1.08:
                            has_tears = _check_sheet_ring_tears(cur_closed_rings, min_neck_mm=1.08, ppm=10.0, min_void_mm2=1.3)
                else:
                    has_tears = _check_sheet_ring_tears(cur_closed_rings, min_neck_mm=1.08, ppm=10.0, min_void_mm2=1.3)
            except Exception:
                has_tears = _check_sheet_ring_tears(cur_closed_rings, min_neck_mm=1.08, ppm=10.0, min_void_mm2=1.3)
        else:
            has_tears = _check_sheet_ring_tears(cur_closed_rings, min_neck_mm=1.08, ppm=10.0, min_void_mm2=1.3)
    else:
        has_tears = _check_sheet_ring_tears(cur_closed_rings, min_neck_mm=1.08, ppm=10.0, min_void_mm2=1.3)
    if not sp_hits and not iw_hits and not has_tears:
        return hardened_subs

    import cv2

    ppm = 10.0
    xs = [float(np.min(r[:, 0])) for r in cur_closed_rings] + [float(np.max(r[:, 0])) for r in cur_closed_rings]
    ys = [float(np.min(r[:, 1])) for r in cur_closed_rings] + [float(np.max(r[:, 1])) for r in cur_closed_rings]
    orig_min_x, orig_max_x = min(xs), max(xs)
    orig_min_y, orig_max_y = min(ys), max(ys)
    pad_mm = 2.0
    x0_mm = math.floor(orig_min_x - pad_mm)
    y0_mm = math.floor(orig_min_y - pad_mm)
    W = max(16, int(math.ceil((orig_max_x + pad_mm - x0_mm) * ppm)) + 2)
    H = max(16, int(math.ceil((orig_max_y + pad_mm - y0_mm) * ppm)) + 2)

    orig_mask = _rasterize_rings_xor(cur_closed_rings, x0_mm, y0_mm, W, H, ppm)
    if cv2.countNonZero(orig_mask) == 0:
        return hardened_subs

    orig_area_px = int(cv2.countNonZero(orig_mask))
    add_env = np.ones((H, W), dtype=bool)
    if prev_rings_mm:
        prev_mask = _rasterize_rings_xor(prev_rings_mm, x0_mm, y0_mm, W, H, ppm)
        if int(cv2.countNonZero((orig_mask & prev_mask))) >= int(0.80 * max(1, orig_area_px)):
            add_env = prev_mask > 0
    carve_prot = np.zeros((H, W), dtype=bool)
    if next_rings_mm:
        next_mask = _rasterize_rings_xor(next_rings_mm, x0_mm, y0_mm, W, H, ppm)
        next_area_px = int(cv2.countNonZero(next_mask))
        if next_area_px > 0 and int(cv2.countNonZero((orig_mask & next_mask))) >= int(0.85 * next_area_px):
            carve_prot = next_mask > 0

    # Restrict edits strictly inside original bbox so outer viewBox never drifts
    bx0 = max(0, int(math.floor((orig_min_x - x0_mm) * ppm)))
    bx1 = min(W, int(math.ceil((orig_max_x - x0_mm) * ppm)) + 1)
    by0 = max(0, int(math.floor((orig_min_y - y0_mm) * ppm)))
    by1 = min(H, int(math.ceil((orig_max_y - y0_mm) * ppm)) + 1)
    bbox_env = np.zeros((H, W), dtype=bool)
    bbox_env[by0:by1, bx0:bx1] = True
    add_env = add_env & bbox_env

    k_4n = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    k_3x3 = np.ones((3, 3), dtype=np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_erode_slit = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_open_neck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    k_widen_gentle = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_widen_web = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    k_stub_roi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    orig_depths, _oa, _osa, _oc, _ov = _compute_rings_nesting_depths(
        [(r, True) for r in cur_closed_rings], open_tol=0.10
    )
    n_vec_outer = sum(1 for d in orig_depths if d % 2 == 0)
    n_fg_orig = int(cv2.connectedComponents(orig_mask, connectivity=8)[0] - 1)
    if n_vec_outer >= 1 and n_fg_orig > n_vec_outer:
        # 10-ppm rasterization pinched a sub-0.10mm hole mouth shut and severed an attached peninsula;
        # preserve Pass-1 vector rings rather than baking a rasterization fracture into the SVG.
        return hardened_subs

    orig_meta = []
    for h_pts, s_area in closed_subs:
        obbox = (
            float(np.min(h_pts[:, 0])),
            float(np.min(h_pts[:, 1])),
            float(np.max(h_pts[:, 0])),
            float(np.max(h_pts[:, 1])),
        )
        orig_meta.append((h_pts, float(s_area), _polygon_area_centroid_mm(h_pts), obbox))
    largest_orig_pts = max(closed_subs, key=lambda item: item[1])[0]
    outer_sign = 1.0 if _shoelace_signed_area_pts(largest_orig_pts) >= 0.0 else -1.0

    cur_mask = orig_mask.copy()
    best_subs = hardened_subs
    repair_rdp = min(float(rdp_eps_mm), 0.12) if float(rdp_eps_mm) > 0.0 else 0.08
    max_seal_px = max(12, int(round(5.0 * ppm * ppm)))
    max_crumb_px = max(12, int(round(12.0 * ppm * ppm)))
    tiny_counter_max_px = int(round(25.0 * ppm * ppm))
    small_counter_max_px = int(round(100.0 * ppm * ppm))

    step_a_neck_mm = 1.10
    for _it in range(8):
        changed = False

        # Step A: Heal loop/ring-pinch webs at step_a_neck_mm exact EDT (safely above 10/20/40ppm audit even after RDP!)
        if has_tears:
            pad = 6
            r_op = 0.50 * step_a_neck_mm * ppm
            dist_c = cv2.distanceTransform(np.pad(cur_mask, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            er_c = (dist_c >= (r_op + 0.5)).astype(np.uint8)
            tears, merges, cc_b, cc_a, ext_lbl, st_b = 0, [], None, None, 0, None
            op_c = np.zeros_like(cur_mask)
            if cv2.countNonZero(er_c) > 0:
                d_op = cv2.distanceTransform((er_c == 0).astype(np.uint8), cv2.DIST_L2, 5)
                op_c = ((d_op <= r_op) & (cur_mask > 0)).astype(np.uint8)
                tears, merges, cc_b, cc_a, ext_lbl, st_b = _find_local_void_merges(
                    cur_mask, op_c, ppm, min_void_mm2=1.3, pad=pad
                )
            if tears == 0:
                er_p = (dist_c >= r_op).astype(np.uint8)
                if cv2.countNonZero(er_p) > 0:
                    tears, merges, cc_b, cc_a, ext_lbl, st_b = _find_local_void_merges(
                        cur_mask, er_p, ppm, min_void_mm2=1.3, pad=pad
                    )
                    op_c = er_p
            if tears == 0 and step_a_neck_mm < 1.30:
                # cur_mask cleared step_a_neck_mm but post-RDP vector rings still had a tear: tighten probe slightly without re-filleting
                step_a_neck_mm += 0.08
                r_op = 0.50 * step_a_neck_mm * ppm
                er_c = (dist_c >= (r_op + 0.5)).astype(np.uint8)
                if cv2.countNonZero(er_c) > 0:
                    d_op = cv2.distanceTransform((er_c == 0).astype(np.uint8), cv2.DIST_L2, 5)
                    op_c = ((d_op <= r_op) & (cur_mask > 0)).astype(np.uint8)
                    tears, merges, cc_b, cc_a, ext_lbl, st_b = _find_local_void_merges(
                        cur_mask, op_c, ppm, min_void_mm2=1.3, pad=pad
                    )
                if tears == 0:
                    er_p = (dist_c >= r_op).astype(np.uint8)
                    if cv2.countNonZero(er_p) > 0:
                        tears, merges, cc_b, cc_a, ext_lbl, st_b = _find_local_void_merges(
                            cur_mask, er_p, ppm, min_void_mm2=1.3, pad=pad
                        )
                        op_c = er_p
            if tears > 0 and merges:
                torn_all = (cur_mask > 0) & (op_c == 0)
                cc_b_crop = cc_b[pad:-pad, pad:-pad]
                cc_a_crop = cc_a[pad:-pad, pad:-pad]
                for la, lbs in merges:
                    torn_la = torn_all & (cc_a_crop == la)
                    if not torn_la.any():
                        continue
                    lbs_set = set(lbs)
                    n_tw, cc_tw, st_tw, _ = cv2.connectedComponentsWithStats(torn_la.astype(np.uint8), connectivity=8)
                    web_px = np.zeros((H, W), dtype=np.uint8)
                    for tl in range(1, n_tw):
                        tx0 = max(0, int(st_tw[tl, cv2.CC_STAT_LEFT]) - 1)
                        ty0 = max(0, int(st_tw[tl, cv2.CC_STAT_TOP]) - 1)
                        tx1 = min(W, int(st_tw[tl, cv2.CC_STAT_LEFT]) + int(st_tw[tl, cv2.CC_STAT_WIDTH]) + 1)
                        ty1 = min(H, int(st_tw[tl, cv2.CC_STAT_TOP]) + int(st_tw[tl, cv2.CC_STAT_HEIGHT]) + 1)
                        tm_crop = (cc_tw[ty0:ty1, tx0:tx1] == tl).astype(np.uint8)
                        touch_v = set(np.unique(cc_b_crop[ty0:ty1, tx0:tx1][cv2.dilate(tm_crop, k_4n) > 0]).tolist()) & lbs_set
                        if len(touch_v) >= 2:
                            web_px[ty0:ty1, tx0:tx1] |= tm_crop
                    if not web_px.any():
                        web_px = torn_la.astype(np.uint8)

                    non_ext_lbs = [lb for lb in lbs if lb != ext_lbl]
                    non_ext_void_mask = np.isin(cc_b_crop, non_ext_lbs) if non_ext_lbs else np.zeros((H, W), dtype=bool)
                    max_non_ext_area = max((int(st_b[lb, cv2.CC_STAT_AREA]) for lb in non_ext_lbs), default=0)

                    healed_grp = False
                    # Balanced small interior counters (e.g. letter B/8 crossbars, small panes <=100mm^2):
                    # gently widen strictly INTO those interior voids (never outward into exterior or sibling letters!)
                    if ext_lbl not in lbs_set and max_non_ext_area <= small_counter_max_px:
                        w_ker = k_3x3 if max_non_ext_area <= tiny_counter_max_px else k_widen_gentle
                        wid_in = (cv2.dilate(web_px, w_ker) > 0) & non_ext_void_mask & add_env
                        if wid_in.any():
                            test_m = cur_mask.copy()
                            test_m[wid_in] = 1
                            if int(cv2.connectedComponents(test_m, connectivity=8)[0] - 1) == n_fg_orig:
                                cur_mask = test_m
                                changed = True
                                healed_grp = True

                    # Never carve or seal away a corner registration pinhole (<=8mm^2 within 8mm of top-left/bottom-right corner)
                    has_corner_pinhole = False
                    for v_lb in non_ext_lbs:
                        va_mm2 = float(st_b[v_lb, cv2.CC_STAT_AREA]) / (ppm * ppm)
                        if va_mm2 <= 8.0:
                            vx_mm = x0_mm + (float(st_b[v_lb, cv2.CC_STAT_LEFT] - pad) + 0.5 * float(st_b[v_lb, cv2.CC_STAT_WIDTH])) / ppm
                            vy_mm = y0_mm + (float(st_b[v_lb, cv2.CC_STAT_TOP] - pad) + 0.5 * float(st_b[v_lb, cv2.CC_STAT_HEIGHT])) / ppm
                            if (
                                (vx_mm - orig_min_x < 8.0 and vy_mm - orig_min_y < 8.0)
                                or (orig_max_x - vx_mm < 8.0 and orig_max_y - vy_mm < 8.0)
                            ):
                                has_corner_pinhole = True
                                break

                    # Interior-to-interior thin web bordering a large (>100mm^2) aperture (e.g. LED arch twig):
                    # ONLY carve if the entire web is unprotected and does NOT merge a corner registration pinhole!
                    if not healed_grp and not has_corner_pinhole and ext_lbl not in lbs_set and not np.any((web_px > 0) & carve_prot):
                        carve_px = web_px > 0
                        if carve_px.any():
                            test_m = cur_mask.copy()
                            test_m[carve_px] = 0
                            # Clean any newly exposed <1.30mm dangling stub strictly within tight bbox of carved web
                            c_ys, c_xs = np.where(carve_px)
                            pad_s = 28
                            sy0 = max(0, int(c_ys.min()) - pad_s)
                            sy1 = min(H, int(c_ys.max()) + pad_s + 1)
                            sx0 = max(0, int(c_xs.min()) - pad_s)
                            sx1 = min(W, int(c_xs.max()) + pad_s + 1)
                            stub_roi_sub = (
                                cv2.dilate(carve_px[sy0:sy1, sx0:sx1].astype(np.uint8), k_stub_roi) > 0
                            ) & (~carve_prot[sy0:sy1, sx0:sx1])
                            opened_s = cv2.morphologyEx(test_m[sy0:sy1, sx0:sx1], cv2.MORPH_OPEN, k_open_neck)
                            test_m[sy0:sy1, sx0:sx1][stub_roi_sub & (opened_s == 0)] = 0
                            kept_m = _accept_carve_preserving_cc(test_m, n_fg_orig, carve_prot, max_crumb_px)
                            if kept_m is not None:
                                cur_mask = kept_m
                                changed = True
                                healed_grp = True
                    if not healed_grp and not has_corner_pinhole and ext_lbl not in lbs_set:
                        # Fallback for protected tiny <=5mm^2 non-exterior pockets: seal strictly inside add_env
                        non_ext = sorted(non_ext_lbs, key=lambda lb: int(st_b[lb, cv2.CC_STAT_AREA]))
                        for v_lb in non_ext:
                            if int(st_b[v_lb, cv2.CC_STAT_AREA]) > max_seal_px:
                                continue
                            v_mask = cc_b_crop == v_lb
                            fill_v = v_mask & add_env
                            if int(fill_v.sum()) >= int(0.85 * max(1, int(v_mask.sum()))):
                                test_m = cur_mask.copy()
                                test_m[fill_v] = 1
                                if int(cv2.connectedComponents(test_m, connectivity=8)[0] - 1) == n_fg_orig:
                                    cur_mask = test_m
                                    changed = True
                                    healed_grp = True
                                    break
                    if not healed_grp:
                        # Outer rail or carving/sealing blocked: widen torn web strictly INWARD into non_ext_void_mask.
                        # Use minimal incremental dilation (+0.10mm) on small counters (e.g. letter bowls '8'/'B'/'R')
                        # so counters stay crisp and open while reaching >=min_neck_mm wall thickness.
                        if non_ext_lbs and max_non_ext_area <= tiny_counter_max_px:
                            w_ker = k_3x3
                        elif non_ext_lbs and max_non_ext_area <= small_counter_max_px:
                            w_ker = k_widen_gentle
                        else:
                            w_ker = k_widen_web
                        widened = (cv2.dilate(web_px, w_ker) > 0) & non_ext_void_mask & add_env
                        if not widened.any():
                            widened = (cv2.dilate(web_px, w_ker) > 0) & (cur_mask == 0) & add_env
                        if widened.any():
                            test_m = cur_mask.copy()
                            test_m[widened] = 1
                            if int(cv2.connectedComponents(test_m, connectivity=8)[0] - 1) == n_fg_orig:
                                cur_mask = test_m
                                changed = True

        # Step B: Heal every spatial self-pinch (<0.32mm) & sub-kerf inter-subpath web (<0.34mm)
        for _d_val, mx, my in (sp_hits + iw_hits):
            px = int(round((mx - x0_mm) * ppm))
            py = int(round((my - y0_mm) * ppm))
            if not (0 <= px < W and 0 <= py < H):
                continue
            r_roi = int(round(1.6 * ppm))
            ry0, ry1 = max(0, py - r_roi), min(H, py + r_roi + 1)
            rx0, rx1 = max(0, px - r_roi), min(W, px + r_roi + 1)
            yy, xx = np.ogrid[ry0:ry1, rx0:rx1]
            roi_local = ((xx - px) ** 2 + (yy - py) ** 2) <= (r_roi * r_roi)

            # Determine if pinch center is a narrow void slit (0) or narrow cardstock neck (1)
            y_c0, y_c1 = max(0, py - 1), min(H, py + 2)
            x_c0, x_c1 = max(0, px - 1), min(W, px + 2)
            is_cardstock_pinch = int(cur_mask[py, px]) > 0 and float(cur_mask[y_c0:y_c1, x_c0:x_c1].mean()) >= 0.5

            pad_r = 8
            sy0, sy1 = max(0, ry0 - pad_r), min(H, ry1 + pad_r)
            sx0, sx1 = max(0, rx0 - pad_r), min(W, rx1 + pad_r)
            sub_m = cur_mask[sy0:sy1, sx0:sx1]
            oy0, ox0 = ry0 - sy0, rx0 - sx0
            oy1, ox1 = ry1 - sy0, rx1 - sx0

            if not is_cardstock_pinch:
                # Hairline void/air gap: ONLY close if both sides belong to the SAME foreground component
                # (NEVER bridge two separate positive pieces/letters across a kerning channel!)
                closed_ok = False
                closed_sub = cv2.morphologyEx(sub_m, cv2.MORPH_CLOSE, k_close)[oy0:oy1, ox0:ox1]
                add_local = (closed_sub > 0) & (cur_mask[ry0:ry1, rx0:rx1] == 0) & roi_local & add_env[ry0:ry1, rx0:rx1]
                if add_local.any():
                    test_m = cur_mask.copy()
                    test_m[ry0:ry1, rx0:rx1][add_local] = 1
                    if int(cv2.connectedComponents(test_m, connectivity=8)[0] - 1) == n_fg_orig:
                        cur_mask = test_m
                        changed = True
                        closed_ok = True
                if not closed_ok:
                    # Two separate positive components (e.g. adjacent glyphs or cut tiles):
                    # recede ONLY the exact facing 1px skin wherever two components come within <0.44mm,
                    # avoiding circular divots on long straight seams while never fusing distinct pieces.
                    receded_pair = False
                    if n_fg_orig > 1:
                        _n_cc, cc_fg, st_fg, _ = cv2.connectedComponentsWithStats(cur_mask, connectivity=8)
                        near_lbls = [int(lb) for lb in np.unique(cc_fg[ry0:ry1, rx0:rx1][roi_local]) if lb > 0]
                        if len(near_lbls) >= 2:
                            # Pick the two foreground components closest to (px, py)
                            def _min_dist_to_hit(lb: int) -> float:
                                ys_l, xs_l = np.where((cc_fg[ry0:ry1, rx0:rx1] == lb) & roi_local)
                                if len(ys_l) == 0:
                                    return 1e9
                                return float(np.min((xs_l + rx0 - px) ** 2 + (ys_l + ry0 - py) ** 2))
                            near_lbls.sort(key=_min_dist_to_hit)
                            c1, c2 = near_lbls[0], near_lbls[1]
                            ux0 = max(0, min(int(st_fg[c1, cv2.CC_STAT_LEFT]), int(st_fg[c2, cv2.CC_STAT_LEFT])) - 4)
                            uy0 = max(0, min(int(st_fg[c1, cv2.CC_STAT_TOP]), int(st_fg[c2, cv2.CC_STAT_TOP])) - 4)
                            ux1 = min(W, max(
                                int(st_fg[c1, cv2.CC_STAT_LEFT] + st_fg[c1, cv2.CC_STAT_WIDTH]),
                                int(st_fg[c2, cv2.CC_STAT_LEFT] + st_fg[c2, cv2.CC_STAT_WIDTH]),
                            ) + 4)
                            uy1 = min(H, max(
                                int(st_fg[c1, cv2.CC_STAT_TOP] + st_fg[c1, cv2.CC_STAT_HEIGHT]),
                                int(st_fg[c2, cv2.CC_STAT_TOP] + st_fg[c2, cv2.CC_STAT_HEIGHT]),
                            ) + 4)
                            cc_box = cc_fg[uy0:uy1, ux0:ux1]
                            m1 = (cc_box == c1).astype(np.uint8)
                            m2 = (cc_box == c2).astype(np.uint8)
                            d1 = cv2.distanceTransform((m1 == 0).astype(np.uint8), cv2.DIST_L2, 5)
                            d2 = cv2.distanceTransform((m2 == 0).astype(np.uint8), cv2.DIST_L2, 5)
                            sep_thr = 0.44 * ppm
                            skin1 = (m1 > 0) & (cv2.erode(m1, k_4n) == 0) & (d2 <= sep_thr)
                            skin2 = (m2 > 0) & (cv2.erode(m2, k_4n) == 0) & (d1 <= sep_thr)
                            rem_box = (skin1 | skin2) & (~carve_prot[uy0:uy1, ux0:ux1])
                            if rem_box.any():
                                test_m = cur_mask.copy()
                                test_m[uy0:uy1, ux0:ux1][rem_box] = 0
                                kept_m = _accept_carve_preserving_cc(test_m, n_fg_orig, carve_prot, max_crumb_px)
                                if kept_m is not None:
                                    cur_mask = kept_m
                                    changed = True
                                    receded_pair = True
                    if not receded_pair:
                        # Single-component slit over air (or fallback): gently open facing edges in roi_local
                        er_sub = cv2.erode(sub_m, k_erode_slit)[oy0:oy1, ox0:ox1]
                        rem_local = (
                            (cur_mask[ry0:ry1, rx0:rx1] > 0)
                            & (er_sub == 0)
                            & roi_local
                            & (~carve_prot[ry0:ry1, rx0:rx1])
                        )
                        if rem_local.any():
                            test_m = cur_mask.copy()
                            test_m[ry0:ry1, rx0:rx1][rem_local] = 0
                            kept_m = _accept_carve_preserving_cc(test_m, n_fg_orig, carve_prot, max_crumb_px)
                            if kept_m is not None:
                                cur_mask = kept_m
                                changed = True
            else:
                # Hairline cardstock kiss/neck: open locally if foreground CC count stays unchanged, else widen neck inside add_env
                op_sub = cv2.morphologyEx(sub_m, cv2.MORPH_OPEN, k_open_neck)[oy0:oy1, ox0:ox1]
                rem_local = (cur_mask[ry0:ry1, rx0:rx1] > 0) & (op_sub == 0) & roi_local & (~carve_prot[ry0:ry1, rx0:rx1])
                opened_ok = False
                if rem_local.any():
                    test_m = cur_mask.copy()
                    test_m[ry0:ry1, rx0:rx1][rem_local] = 0
                    kept_m = _accept_carve_preserving_cc(test_m, n_fg_orig, carve_prot, max_crumb_px)
                    if kept_m is not None:
                        cur_mask = kept_m
                        changed = True
                        opened_ok = True
                if not opened_ok:
                    dil_sub = cv2.dilate(sub_m, k_widen_web)[oy0:oy1, ox0:ox1]
                    add_local = (dil_sub > 0) & (cur_mask[ry0:ry1, rx0:rx1] == 0) & roi_local & add_env[ry0:ry1, rx0:rx1]
                    if add_local.any():
                        test_m = cur_mask.copy()
                        test_m[ry0:ry1, rx0:rx1][add_local] = 1
                        if int(cv2.connectedComponents(test_m, connectivity=8)[0] - 1) == n_fg_orig:
                            cur_mask = test_m
                            changed = True

        if not changed:
            break

        # Eliminate 2x2 diagonal saddles so 4-connectivity == 8-connectivity and contours never form figure-8 specks
        cur_mask = _resolve_2x2_saddles(cur_mask, add_env, carve_prot, n_fg_orig)

        # Exact untouched-contour bijection: keep original polygons verbatim wherever >0.35mm from changed pixels
        diff_u8 = (cur_mask ^ orig_mask).astype(np.uint8)
        dist_diff_mm = (
            cv2.distanceTransform((diff_u8 == 0).astype(np.uint8), cv2.DIST_L2, 5) / ppm
            if cv2.countNonZero(diff_u8) > 0
            else np.full((H, W), 999.0, dtype=np.float32)
        )
        contours = _extract_exact_grid_loops(cur_mask)
        used_orig = set()
        rebuilt_closed = []
        rebuilt_was_orig = []
        max_area = 0.0
        for cnt in contours:
            if len(cnt) < 3:
                continue
            pts_px = cnt.reshape(-1, 2)
            px_xs = np.clip(pts_px[:, 0], 0, W - 1)
            px_ys = np.clip(pts_px[:, 1], 0, H - 1)
            min_d_diff = float(dist_diff_mm[px_ys, px_xs].min())
            pts_mm = np.column_stack([
                np.clip(x0_mm + pts_px[:, 0].astype(np.float64) / ppm, orig_min_x, orig_max_x),
                np.clip(y0_mm + pts_px[:, 1].astype(np.float64) / ppm, orig_min_y, orig_max_y),
            ])
            c_area = 0.5 * abs(float(np.sum(
                pts_mm[:, 0] * np.roll(pts_mm[:, 1], -1) - np.roll(pts_mm[:, 0], -1) * pts_mm[:, 1]
            )))
            if c_area < 0.05:
                continue

            matched_orig = None
            if min_d_diff > 0.35:
                cx_n, cy_n = _polygon_area_centroid_mm(pts_mm)
                nb0, nb1 = float(np.min(pts_mm[:, 0])), float(np.min(pts_mm[:, 1]))
                nb2, nb3 = float(np.max(pts_mm[:, 0])), float(np.max(pts_mm[:, 1]))
                best_idx = -1
                best_score = 1e18
                for oi, (_op, oa, (ocx, ocy), (ob0, ob1, ob2, ob3)) in enumerate(orig_meta):
                    if oi in used_orig:
                        continue
                    cdist = math.hypot(cx_n - ocx, cy_n - ocy)
                    bdiff = max(abs(nb0 - ob0), abs(nb1 - ob1), abs(nb2 - ob2), abs(nb3 - ob3))
                    if cdist <= 0.6 and bdiff <= 0.6 and abs(c_area - oa) <= max(0.35, 0.15 * max(c_area, oa)):
                        score = cdist + 0.5 * bdiff
                        if score < best_score:
                            best_score = score
                            best_idx = oi
                if best_idx >= 0:
                    used_orig.add(best_idx)
                    matched_orig = (orig_meta[best_idx][0], orig_meta[best_idx][1])

            if matched_orig is not None:
                h_pts, s_area = matched_orig
                was_orig = True
            else:
                h_pts = _harden_subpath(
                    pts_mm, True, acute_deg=acute_deg, micro_mm=micro_mm, fillet_mm=fillet_mm, rdp_eps_mm=repair_rdp
                )
                if len(h_pts) >= 2 and np.hypot(*(h_pts[0] - h_pts[-1])) < 1e-4:
                    h_pts = h_pts[:-1]
                if len(h_pts) < 3:
                    continue
                s_area = 0.5 * abs(float(np.sum(
                    h_pts[:, 0] * np.roll(h_pts[:, 1], -1) - np.roll(h_pts[:, 0], -1) * h_pts[:, 1]
                )))
                if s_area < 0.05:
                    continue
                was_orig = False
            if s_area > max_area:
                max_area = s_area
            rebuilt_closed.append((h_pts, True, s_area))
            rebuilt_was_orig.append(was_orig)

        if not rebuilt_closed:
            break
        # Drop sub-kerf detached dust crumbs (<0.50mm^2) on real cut sheets (>=10mm^2)
        if max_area >= 10.0:
            kept_rb = [(item, wo) for item, wo in zip(rebuilt_closed, rebuilt_was_orig) if item[2] >= 0.50]
            rebuilt_closed = [p[0] for p in kept_rb]
            rebuilt_was_orig = [p[1] for p in kept_rb]
        if not rebuilt_closed:
            break
        # Enforce opposite nonzero winding on newly rebuilt rings AND topological holes-before-outer order
        # (counteracting _extract_exact_grid_loops top-to-bottom row scan order!).
        rb_depths, rb_areas, rb_sareas, _rb_c, _rb_v = _compute_rings_nesting_depths(
            [(item[0], True) for item in rebuilt_closed], open_tol=0.10
        )
        n_rb_outer = sum(1 for d in rb_depths if d % 2 == 0)
        for rb_i in range(len(rebuilt_closed)):
            if not rebuilt_was_orig[rb_i]:
                want_sign = outer_sign if (rb_depths[rb_i] % 2 == 0) else -outer_sign
                if rb_sareas[rb_i] * want_sign < 0.0:
                    rebuilt_closed[rb_i] = (rebuilt_closed[rb_i][0][::-1].copy(), True, rebuilt_closed[rb_i][2])
        rb_order = sorted(range(len(rebuilt_closed)), key=lambda idx: (-rb_depths[idx], rb_areas[idx], idx))
        rebuilt_closed = [rebuilt_closed[idx] for idx in rb_order]
        new_rings = [item[0] for item in rebuilt_closed]
        # Verify final vectorized rings preserve foreground CC count AND vector outer-piece count!
        vec_mask = _rasterize_rings_xor(new_rings, x0_mm, y0_mm, W, H, ppm)
        n_fg_vec = int(cv2.connectedComponents(vec_mask, connectivity=8)[0] - 1)
        if n_vec_outer >= 1 and n_rb_outer > n_vec_outer:
            break
        if n_fg_vec == n_fg_orig:
            best_subs = rebuilt_closed + open_subs
        elif n_fg_vec > n_fg_orig:
            kept_vec = _accept_carve_preserving_cc(vec_mask, n_fg_orig, carve_prot, max_crumb_px)
            if kept_vec is not None:
                cur_mask = _resolve_2x2_saddles(kept_vec, add_env, carve_prot, n_fg_orig)
                repair_rdp = min(repair_rdp, 0.06)
                continue
            # Never overwrite an n_fg_orig-piece sheet with a fractured rebuilt_closed that increased piece count!
            break
        else:
            best_subs = rebuilt_closed + open_subs
        sp_hits, iw_hits = _audit_rings_spatial_pinches(
            new_rings,
            self_pinch_mm=0.36,
            min_arc_sep_mm=2.0,
            inter_web_mm=0.38,
            max_rings=200,
            max_kdtree_pts=40000,
        )
        has_tears = _check_sheet_ring_tears(new_rings, min_neck_mm=1.08, ppm=10.0, min_void_mm2=1.3)
        if not sp_hits and not iw_hits and not has_tears and n_fg_vec == n_fg_orig:
            break

    return best_subs


def harden_svg_for_drag_blade(
    in_svg_path,
    out_svg_path,
    acute_deg=28.0,
    micro_mm=0.25,
    fillet_mm=0.35,
    rdp_eps_mm=0.08,
    audit_report: bool = True,
    allow_cubic_upgrade: bool = True,
    preserve_layer_indices=None,
):
    """Harden Cut paths in in_svg_path while preserving _Pen_ groups and optional contour-relief layers."""
    with open(in_svg_path, "r", encoding="utf-8") as f:
        txt = f.read()

    preserve_set = {int(idx) for idx in (preserve_layer_indices or ())}
    acute_guard = float(acute_deg) + 1.8
    micro_guard = float(micro_mm) + 0.035
    harden_micro_mm = max(float(micro_mm), 0.28)

    before = audit_svg_blade_hazards(in_svg_path, acute_deg=acute_deg, micro_mm=micro_mm) if audit_report else None
    orig_cloud = []
    new_cloud = []

    # Pass 1: Harden each cut path's individual subpaths first so we have neighbor-layer envelopes for spatial/ring healing
    raw_layers = []
    preserved_d_by_layer = []
    preserved_sub_d_by_layer = []
    for layer_iter_idx, ((d_start, d_end), d_str, path_mat) in enumerate(_iter_cut_paths(txt)):
        layer_rdp_eps = 0.0 if layer_iter_idx in preserve_set else rdp_eps_mm
        prim_subs = _parse_svg_subpath_primitives_mm(d_str, mat=path_mat, acute_deg=acute_guard)
        has_cubic = any(any(p[0] == "C" for p in prims) for prims, _pc in prim_subs)
        subs = _sample_subpaths_mm(d_str, mat=path_mat)
        raw_sub_chunks = (
            [c.strip() for c in re.split(r"(?=M)", d_str.strip()) if c.strip()]
            if (path_mat == IDENTITY_MAT and "m" not in d_str)
            else []
        )
        can_preserve_sub = (
            has_cubic
            and len(raw_sub_chunks) == len(prim_subs)
            and len(raw_sub_chunks) == len(subs)
        )
        clean_sub_flags = []
        if has_cubic and prim_subs:
            for prims, p_closed in prim_subs:
                hp, ms, _na, oc = _measure_primitive_subpath_hazards(
                    prims, p_closed, acute_deg=acute_guard, micro_mm=micro_guard
                )
                clean_sub_flags.append((not hp) and (ms == 0) and (oc == 0) and any(p[0] == "C" for p in prims))
        all_clean_cubic = bool(has_cubic and prim_subs and len(clean_sub_flags) == len(prim_subs) and all(clean_sub_flags))
        if has_cubic:
            cubic_closed_rings = [pts for pts, closed in subs if closed and len(pts) >= 3]
            if cubic_closed_rings:
                c_sp_hits, c_iw_hits = _audit_rings_spatial_pinches(
                    cubic_closed_rings, self_pinch_mm=0.36, min_arc_sep_mm=2.0, inter_web_mm=0.38
                )
                all_c_hits = list(c_sp_hits) + list(c_iw_hits)
                if all_c_hits:
                    all_clean_cubic = False
                    for si, (pts, closed) in enumerate(subs):
                        if si >= len(clean_sub_flags) or not clean_sub_flags[si] or len(pts) == 0:
                            continue
                        if _ring_hits_pinches(pts, closed, all_c_hits, margin_mm=0.55):
                            clean_sub_flags[si] = False

        inv_mat = invert_affine(path_mat) if path_mat != IDENTITY_MAT else None
        hardened_subs = []
        preserved_sub_d = []
        max_sub_area = 0.0
        for si, (pts, closed) in enumerate(subs):
            if audit_report:
                orig_cloud.append(_densify_subpath(pts, closed))
            is_clean_sub = all_clean_cubic or (can_preserve_sub and si < len(clean_sub_flags) and clean_sub_flags[si])
            if is_clean_sub:
                h_pts = pts.copy()
            else:
                h_pts = _harden_subpath(
                    pts,
                    closed,
                    acute_deg=acute_guard,
                    micro_mm=harden_micro_mm,
                    fillet_mm=fillet_mm,
                    rdp_eps_mm=layer_rdp_eps,
                )
            if closed and len(h_pts) >= 2 and np.hypot(*(h_pts[0] - h_pts[-1])) < 1e-4:
                h_pts = h_pts[:-1]
            if len(h_pts) == 0 or (closed and len(h_pts) < 3):
                continue
            s_area = 0.0
            if closed:
                s_area = 0.5 * abs(float(np.sum(
                    h_pts[:, 0] * np.roll(h_pts[:, 1], -1) - np.roll(h_pts[:, 0], -1) * h_pts[:, 1]
                )))
                if s_area < 0.05:
                    continue
                if s_area > max_sub_area:
                    max_sub_area = s_area
            hardened_subs.append((h_pts, closed, s_area))
            preserved_sub_d.append(raw_sub_chunks[si] if (is_clean_sub and can_preserve_sub) else None)
        # Drop sub-kerf detached dust crumbs (<0.50 mm^2) on real cut sheets (>=10 mm^2)
        if max_sub_area >= 10.0:
            kept_pairs = [
                (item, psub)
                for item, psub in zip(hardened_subs, preserved_sub_d)
                if (not item[1]) or (item[2] >= 0.50)
            ]
            hardened_subs = [p[0] for p in kept_pairs]
            preserved_sub_d = [p[1] for p in kept_pairs]
        hardened_subs, p1_order = _order_subpaths_topological(hardened_subs, force_sort=False)
        preserved_sub_d = [preserved_sub_d[idx] for idx in p1_order]
        raw_layers.append((d_start, d_end, inv_mat, path_mat, hardened_subs))
        preserved_d_by_layer.append(d_str if all_clean_cubic else None)
        preserved_sub_d_by_layer.append(preserved_sub_d)

    # Pass 2: TOP-DOWN surgical per-sheet spatial pinch, sub-kerf web, and ring-pinch healing
    # (top-down ensures upper layers clear thin twigs first so lower backing layers aren't blocked by stale carve_prot!)
    layer_closed_rings = [
        [h_pts for h_pts, closed, _a in item[4] if closed and len(h_pts) >= 3]
        for item in raw_layers
    ]
    final_subs_by_idx = [None] * len(raw_layers)
    layer_modified_pass2 = [False] * len(raw_layers)
    for li in range(len(raw_layers) - 1, -1, -1):
        _d_start, _d_end, _inv_mat, _path_mat, hardened_subs = raw_layers[li]
        prev_rings = layer_closed_rings[li - 1] if li > 0 else None
        next_rings = layer_closed_rings[li + 1] if (li + 1) < len(raw_layers) else None
        layer_rdp_eps = 0.0 if li in preserve_set else rdp_eps_mm
        final_subs = _heal_sheet_spatial_and_ring_hazards(
            hardened_subs,
            prev_rings_mm=prev_rings,
            next_rings_mm=next_rings,
            acute_deg=acute_guard,
            micro_mm=harden_micro_mm,
            fillet_mm=fillet_mm,
            rdp_eps_mm=layer_rdp_eps,
        )
        final_subs_by_idx[li] = final_subs
        layer_modified_pass2[li] = final_subs is not hardened_subs
        layer_closed_rings[li] = [h_pts for h_pts, closed, _a in final_subs if closed and len(h_pts) >= 3]

    # Pass 2b: Conditional BOTTOM-UP follow-up strictly for any layer that still has a ring-pinch tear
    # previously blocked during top-down Pass 2 by an un-widened backing layer (li - 1).
    for li in range(1, len(raw_layers)):
        if not layer_modified_pass2[li]:
            continue
        cur_rings = layer_closed_rings[li]
        if not cur_rings or not _check_sheet_ring_tears(cur_rings, min_neck_mm=1.08, ppm=10.0, min_void_mm2=1.3):
            continue
        prev_rings = layer_closed_rings[li - 1]
        next_rings = layer_closed_rings[li + 1] if (li + 1) < len(raw_layers) else None
        layer_rdp_eps = 0.0 if li in preserve_set else rdp_eps_mm
        final_subs = _heal_sheet_spatial_and_ring_hazards(
            final_subs_by_idx[li],
            prev_rings_mm=prev_rings,
            next_rings_mm=next_rings,
            acute_deg=acute_guard,
            micro_mm=harden_micro_mm,
            fillet_mm=fillet_mm,
            rdp_eps_mm=layer_rdp_eps,
        )
        final_subs_by_idx[li] = final_subs
        layer_closed_rings[li] = [h_pts for h_pts, closed, _a in final_subs if closed and len(h_pts) >= 3]

    replacements = []
    for li, (d_start, d_end, inv_mat, path_mat, hardened_subs) in enumerate(raw_layers):
        final_subs = final_subs_by_idx[li]
        preserved_d = preserved_d_by_layer[li]
        preserved_sub_d = preserved_sub_d_by_layer[li]
        if preserved_d is not None and final_subs is hardened_subs:
            if audit_report:
                for h_pts, closed, _s_area in final_subs:
                    new_cloud.append(_densify_subpath(h_pts, closed))
            replacements.append((d_start, d_end, preserved_d, path_mat))
            continue
        can_use_sub_preserved = (final_subs is hardened_subs) and (len(preserved_sub_d) == len(final_subs))
        # Map untouched Pass-1 ring object identity -> verbatim cubic subpath so Pass-2 edits on 1 ring never drop clean siblings.
        preserved_by_pts_id = {
            id(item[0]): psub
            for item, psub in zip(hardened_subs, preserved_sub_d)
            if psub is not None
        }
        new_cmds = []
        linear_fallback_cmds = []
        upgraded_mask = []
        preserved_mask = []
        upgraded_any_cubic = False
        preserved_after_pass2 = False
        for si, (h_pts, closed, _s_area) in enumerate(final_subs):
            if audit_report:
                new_cloud.append(_densify_subpath(h_pts, closed))
            pres_d = (
                preserved_sub_d[si]
                if (can_use_sub_preserved and preserved_sub_d[si] is not None)
                else preserved_by_pts_id.get(id(h_pts))
            )
            if pres_d is not None:
                new_cmds.append(pres_d)
                linear_fallback_cmds.append(pres_d)
                upgraded_mask.append(False)
                preserved_mask.append(True)
                if final_subs is not hardened_subs:
                    preserved_after_pass2 = True
                continue
            seg_s = _format_pts_to_linear_d(h_pts, closed, inv_mat=inv_mat)
            linear_fallback_cmds.append(seg_s)
            emitted_s = seg_s
            is_upgraded = False
            if allow_cubic_upgrade and closed and len(h_pts) >= 6 and inv_mat is None:
                pts_pt = h_pts * PT_PER_MM
                try:
                    cand_d, _nt, nc, _nl, _mh = fit_ring_to_spline_d_v3(
                        pts_pt,
                        max_err_pt=0.28,
                        corner_deg=34.0,
                        window_mm=0.65,
                        presmooth_raster=False,
                    )
                    if nc > 0 and cand_d:
                        cand_prims = _parse_svg_subpath_primitives_mm(cand_d, mat=IDENTITY_MAT, acute_deg=acute_guard)
                        if len(cand_prims) == 1:
                            c_prims, c_closed = cand_prims[0]
                            c_hp, c_ms, _c_na, c_oc = _measure_primitive_subpath_hazards(
                                c_prims, c_closed, acute_deg=acute_guard, micro_mm=micro_guard
                            )
                            c_no_micro_stab = all(float(p[5]) >= float(micro_mm) for p in c_prims)
                            if (not c_hp) and c_ms == 0 and c_oc == 0 and c_no_micro_stab:
                                emitted_s = cand_d
                                upgraded_any_cubic = True
                                is_upgraded = True
                except Exception:
                    emitted_s = seg_s
            new_cmds.append(emitted_s)
            upgraded_mask.append(is_upgraded)
            preserved_mask.append(False)
        if inv_mat is None and (upgraded_any_cubic or preserved_after_pass2):
            def _sample_cmds_with_owners(cmds_list):
                rings_mm = []
                owners = []
                for idx_c, cmd_s in enumerate(cmds_list):
                    for r_pts, r_closed in sample_svg_path_rings(cmd_s, mat=IDENTITY_MAT, cubic_steps=16, quad_steps=8):
                        if r_closed and len(r_pts) >= 3:
                            rings_mm.append(np.array(r_pts, dtype=np.float64) * MM_PER_PT)
                            owners.append(idx_c)
                return rings_mm, owners

            # Tier 1: Surgically revert ONLY colliding newly-upgraded cubic subpath(s) without nuking clean siblings.
            for _rev_it in range(3):
                chk_rings, ring_owners = _sample_cmds_with_owners(new_cmds)
                if not chk_rings:
                    up_sp, up_iw = [], []
                    break
                up_sp, up_iw = _audit_rings_spatial_pinches(
                    chk_rings, self_pinch_mm=0.36, min_arc_sep_mm=2.0, inter_web_mm=0.38
                )
                if not up_sp and not up_iw:
                    break
                all_up_hits = list(up_sp) + list(up_iw)
                reverted_any = False
                for r_pts, owner_si in zip(chk_rings, ring_owners):
                    if upgraded_mask[owner_si] and _ring_hits_pinches(r_pts, True, all_up_hits, margin_mm=0.55):
                        new_cmds[owner_si] = linear_fallback_cmds[owner_si]
                        upgraded_mask[owner_si] = False
                        reverted_any = True
                if not reverted_any:
                    break

            # Tier 2: If a pinch still remains involving a Pass-2-preserved cubic ring, revert only that colliding ring.
            if (up_sp or up_iw) and any(preserved_mask):
                all_up_hits = list(up_sp) + list(up_iw)
                reverted_pres = False
                for r_pts, owner_si in zip(chk_rings, ring_owners):
                    if preserved_mask[owner_si] and _ring_hits_pinches(r_pts, True, all_up_hits, margin_mm=0.55):
                        h_pts_p, closed_p, _a_p = final_subs[owner_si]
                        new_cmds[owner_si] = _format_pts_to_linear_d(h_pts_p, closed_p, inv_mat=inv_mat)
                        preserved_mask[owner_si] = False
                        reverted_pres = True
                if reverted_pres:
                    chk_rings, ring_owners = _sample_cmds_with_owners(new_cmds)
                    if chk_rings:
                        up_sp, up_iw = _audit_rings_spatial_pinches(
                            chk_rings, self_pinch_mm=0.36, min_arc_sep_mm=2.0, inter_web_mm=0.38
                        )

            # Tier 3: Last-resort safety net only if an unattributed pinch persists among remaining upgraded subpaths.
            if (up_sp or up_iw) and any(upgraded_mask):
                for si_u in range(len(new_cmds)):
                    if upgraded_mask[si_u]:
                        new_cmds[si_u] = linear_fallback_cmds[si_u]
                        upgraded_mask[si_u] = False
        assembled_d = " ".join(new_cmds)
        replacements.append((d_start, d_end, assembled_d, path_mat))

    # Final topological subpath reorder pass across ALL emitted Cut paths (Pass 1 / Pass 2 / Pass 2b / preserved / fallback):
    # guarantees highest nesting depth / smallest interior holes always execute strictly before enclosing outer shells.
    out_chunks = []
    last = 0
    for s_idx, e_idx, rep, p_mat in replacements:
        rep_ordered = reorder_svg_path_d_topological(rep, mat=p_mat)
        out_chunks.append(txt[last:s_idx])
        out_chunks.append(rep_ordered)
        last = e_idx
    out_chunks.append(txt[last:])
    out_txt = "".join(out_chunks)

    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write(out_txt)

    if not audit_report:
        return {}

    after = audit_svg_blade_hazards(out_svg_path, acute_deg=acute_deg, micro_mm=micro_mm)
    all_a = np.vstack(orig_cloud) if orig_cloud else np.zeros((0, 2))
    all_b = np.vstack(new_cloud) if new_cloud else np.zeros((0, 2))
    h_mm = round(_approx_hausdorff_mm(all_a, all_b), 3)

    return {
        "before": {k: v for k, v in before.items() if k != "hairpin_pts_mm"},
        "after": {k: v for k, v in after.items() if k != "hairpin_pts_mm"},
        "before_pts_mm": before["hairpin_pts_mm"],
        "after_pts_mm": after["hairpin_pts_mm"],
        "hausdorff_mm": h_mm,
    }
