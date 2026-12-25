"""Remap any cardstock stack onto a user's owned 5-color cardstock pack via adjacency-safe graph coloring with instant SVG re-skinning."""
import re
import time

import cv2
import numpy as np

from contracts import CARDSTOCK_PACKS  # noqa: E402


def _hex_to_lab(hx):
    hx = hx.lstrip("#")
    rgb = np.uint8([[[int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]]])
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


def compute_layer_adjacency(masks_b2f):
    """Compute symmetric visible-boundary pixel adjacency matrix adj[i, j] between cardstock layers."""
    n = len(masks_b2f)
    H, W = masks_b2f[0].shape
    vis = np.full((H, W), -1, dtype=np.int32)
    for k, m in enumerate(masks_b2f):
        vis[np.asarray(m) > 0] = k

    adj = np.zeros((n, n), dtype=np.int64)
    for a, b in [(vis[:, :-1], vis[:, 1:]), (vis[:-1, :], vis[1:, :])]:
        diff = (a != b) & (a >= 0) & (b >= 0)
        if diff.any():
            np.add.at(adj, (a[diff], b[diff]), 1)
    adj = adj + adj.T
    np.fill_diagonal(adj, 0)
    return adj


def count_collapsed_boundaries(adj, hexes, thresh_px=50):
    """Count (n_colliding_edges, total_collapsed_boundary_px) where touching layers share a hex."""
    n = len(hexes)
    n_col = 0
    px_col = 0
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j] > thresh_px and hexes[i].upper() == hexes[j].upper():
                n_col += 1
                px_col += int(adj[i, j])
    return n_col, px_col


def remap_stack_naive(orig_hexes, pack_swatches):
    """Baseline: snap each layer independently to nearest CIELAB swatch in pack_swatches."""
    p_labs = [_hex_to_lab(hx) for _, hx in pack_swatches]
    new_hexes, new_names = [], []
    for ohx in orig_hexes:
        ol = _hex_to_lab(ohx)
        dists = [float(np.linalg.norm(ol - pl)) for pl in p_labs]
        bi = int(np.argmin(dists))
        new_names.append(pack_swatches[bi][0])
        new_hexes.append(pack_swatches[bi][1])
    return new_hexes, new_names


def remap_stack_graph_colored(masks_b2f, orig_hexes, pack_swatches, adj_thresh_px=50):
    """Remap layers onto pack_swatches via luminance-preserving adjacency-safe graph coloring."""
    t0 = time.time()
    n = len(orig_hexes)
    m = len(pack_swatches)
    adj = compute_layer_adjacency(masks_b2f)
    o_labs = [_hex_to_lab(hx) for hx in orig_hexes]
    p_labs = [_hex_to_lab(hx) for _, hx in pack_swatches]

    # Tonal cost: blend CIELAB distance + normalized luminance-rank matching
    o_lums = np.array([ol[0] for ol in o_labs])
    p_lums = np.array([pl[0] for pl in p_labs])
    o_min, o_max = float(o_lums.min()), float(max(o_lums.max(), o_lums.min() + 1e-3))
    p_min, p_max = float(p_lums.min()), float(max(p_lums.max(), p_lums.min() + 1e-3))

    cost_mat = np.zeros((n, m), dtype=np.float64)
    for i in range(n):
        o_norm = (o_lums[i] - o_min) / (o_max - o_min)
        for c in range(m):
            p_norm = (p_lums[c] - p_min) / (p_max - p_min)
            lum_pen = abs(o_norm - p_norm) * 65.0
            de_pen = float(np.linalg.norm(o_labs[i] - p_labs[c])) * 0.45
            cost_mat[i, c] = lum_pen + de_pen

    # Greedy initialization sorted by descending adjacency degree
    deg = adj.sum(axis=1)
    order = sorted(range(n), key=lambda i: deg[i], reverse=True)
    assign = [-1] * n
    for i in order:
        best_c, best_v = 0, 1e18
        for c in range(m):
            col_pen = sum(float(adj[i, j]) * 50.0 for j in range(n) if assign[j] == c and adj[i, j] > adj_thresh_px)
            val = cost_mat[i, c] + col_pen
            if val < best_v:
                best_v = val
                best_c = c
        assign[i] = best_c

    # 3 passes of 1-layer local refinement to eliminate any residual collisions
    for _ in range(3):
        improved = False
        for i in range(n):
            cur_c = assign[i]
            best_c, best_v = cur_c, 1e18
            for c in range(m):
                col_pen = sum(float(adj[i, j]) * 50.0 for j in range(n) if j != i and assign[j] == c and adj[i, j] > adj_thresh_px)
                val = cost_mat[i, c] + col_pen
                if val < best_v:
                    best_v = val
                    best_c = c
            if best_c != cur_c:
                assign[i] = best_c
                improved = True
        if not improved:
            break

    new_hexes = [pack_swatches[c][1] for c in assign]
    new_names = [pack_swatches[c][0] for c in assign]
    n_col, px_col = count_collapsed_boundaries(adj, new_hexes, thresh_px=adj_thresh_px)
    elapsed_ms = round((time.time() - t0) * 1000.0, 2)
    return new_hexes, new_names, n_col, px_col, elapsed_ms


def reskin_svg_colors(in_svg_path, new_hexes, out_svg_path):
    """Replace Cut-layer fill="#HEX" in order while preserving _Pen_ Draw groups and geometry verbatim."""
    with open(in_svg_path, "r", encoding="utf-8") as f:
        txt = f.read()

    pen_spans = [
        (gm.start(), gm.end())
        for gm in re.finditer(r'<g\b[^>]*?(?:data-operation="draw"|id="[^"]*_Pen_[^"]*")[^>]*>.*?</g>', txt, flags=re.S)
    ]

    def _in_pen(pos):
        return any(s <= pos < e for (s, e) in pen_spans)

    idx = 0
    out = []
    last = 0
    for fm in re.finditer(r'\bfill="(#[0-9A-Fa-f]{6})"', txt):
        if _in_pen(fm.start()):
            continue
        if idx < len(new_hexes):
            out.append(txt[last:fm.start(1)])
            out.append(new_hexes[idx].upper())
            last = fm.end(1)
            idx += 1
    out.append(txt[last:])
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write("".join(out))
