#!/usr/bin/env python3
"""Generate red-pen marker-annotated critique & Before-vs-Revised comparison galleries."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "research_tournament" / "critique_annotations"
DEFAULT_GALLERY_MD = PROJECT_ROOT / "research_tournament" / "critique_revision_gallery.md"

MARKER_FONT_CANDIDATES = (
    "/System/Library/Fonts/MarkerFelt.ttc",
    "/System/Library/Fonts/Noteworthy.ttc",
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc",
)
SANS_FONT_CANDIDATES = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)

RED_PEN = (206, 20, 32, 255)
RED_PEN_LIGHT = (230, 52, 58, 175)
BOARD_BG = (239, 235, 226)
REVISED_GREEN = (24, 128, 72, 255)
PENDING_TEAL = (18, 108, 128, 255)
CRITIQUE_AMBER = (176, 86, 14, 255)


@dataclass(frozen=True)
class DefectCallout:
    """One hand-drawn red-pen circle/ellipse, curved arrow, and marker note."""

    cx_norm: float
    cy_norm: float
    rx_norm: float
    ry_norm: float
    text: str
    side: str = "right"  # "left" | "right" | "bottom" | "top"
    anchor_norm: float = 0.5  # vertical (0..1) for left/right, horizontal (0..1) for top/bottom
    tilt_deg: float = -2.5
    ellipse_rot_deg: float = 0.0
    bend: float = 0.18
    seed: int = 7


@dataclass(frozen=True)
class AnnotatedPanelSpec:
    """Configuration for a single annotated card render."""

    slug: str
    stage_label: str
    project_id: str
    callouts: Tuple[DefectCallout, ...] = ()
    is_revised: bool = False
    revised_note: str = ""
    preserve_existing: bool = False


@dataclass(frozen=True)
class CraftArcSpec:
    """Full critique-to-revision arc for one Cardstock Studio design."""

    arc_id: str
    title: str
    project_prefix: str
    panels: Tuple[AnnotatedPanelSpec, ...] = field(default_factory=tuple)


def _load_marker_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in MARKER_FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            for idx in (1, 0):
                try:
                    return ImageFont.truetype(str(p), size=size, index=idx)
                except Exception:
                    continue
    return ImageFont.load_default()


def _load_sans_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in SANS_FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            for idx in ((1, 0) if bold else (0, 1)):
                try:
                    return ImageFont.truetype(str(p), size=size, index=idx)
                except Exception:
                    continue
    return _load_marker_font(size)


def _sample_jittered_ellipse(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rot_deg: float,
    seed: int,
    n_pts: int = 84,
) -> np.ndarray:
    rng = random.Random(seed)
    th = math.radians(rot_deg)
    ct, st = math.cos(th), math.sin(th)
    p1 = rng.uniform(0.0, math.tau)
    p2 = rng.uniform(0.0, math.tau)
    start_ang = rng.uniform(-0.4, 0.4)
    end_ang = start_ang + math.tau * rng.uniform(1.08, 1.16)
    pts: List[Tuple[float, float]] = []
    for i in range(n_pts):
        u = i / float(max(1, n_pts - 1))
        a = start_ang + (end_ang - start_ang) * u
        wobble = 1.0 + 0.042 * math.sin(3.0 * a + p1) + 0.024 * math.cos(5.0 * a + p2)
        spiral = 1.0 + 0.028 * (u - 0.5)
        lx = rx * wobble * spiral * math.cos(a)
        ly = ry * wobble * spiral * math.sin(a)
        gx = cx + lx * ct - ly * st
        gy = cy + lx * st + ly * ct
        pts.append((gx, gy))
    return np.array(pts, dtype=np.float32)


def _draw_aa_polyline(
    overlay: Image.Image,
    pts: np.ndarray,
    color: Tuple[int, int, int, int],
    thickness: float,
) -> None:
    """Render anti-aliased RGBA polyline via 2x supersampled cv2 canvas."""
    if len(pts) < 2:
        return
    w, h = overlay.size
    ss = 2
    buf = np.zeros((h * ss, w * ss, 4), dtype=np.uint8)
    ip = np.round(pts * ss).astype(np.int32).reshape((-1, 1, 2))
    rgba_cv = (color[0], color[1], color[2], color[3])
    cv2.polylines(buf, [ip], False, rgba_cv, max(1, int(round(thickness * ss))), cv2.LINE_AA)
    layer = Image.fromarray(buf, mode="RGBA").resize((w, h), Image.Resampling.LANCZOS)
    overlay.alpha_composite(layer)


def _draw_curved_arrow(
    overlay: Image.Image,
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    bend: float,
    seed: int,
    thickness: float = 4.2,
) -> None:
    sx, sy = start_xy
    ex, ey = end_xy
    dx, dy = ex - sx, ey - sy
    dist = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / dist, dx / dist
    rng = random.Random(seed + 101)
    ctrl_x = 0.5 * (sx + ex) + nx * dist * bend + rng.uniform(-3.0, 3.0)
    ctrl_y = 0.5 * (sy + ey) + ny * dist * bend + rng.uniform(-3.0, 3.0)
    steps = 36
    curve: List[Tuple[float, float]] = []
    for i in range(steps):
        t = i / float(steps - 1)
        u = 1.0 - t
        px = u * u * sx + 2.0 * u * t * ctrl_x + t * t * ex
        py = u * u * sy + 2.0 * u * t * ctrl_y + t * t * ey
        wob = 1.4 * math.sin(math.pi * t * 2.0)
        curve.append((px + nx * wob, py + ny * wob))
    curve_arr = np.array(curve, dtype=np.float32)
    _draw_aa_polyline(overlay, curve_arr, RED_PEN, thickness)

    # Tangent at tip for flared hand-drawn arrowhead
    tx_v = ex - ctrl_x
    ty_v = ey - ctrl_y
    t_mag = max(1e-6, math.hypot(tx_v, ty_v))
    ux, uy = tx_v / t_mag, ty_v / t_mag
    head_len = max(14.0, min(22.0, dist * 0.16))
    for sign in (-1.0, 1.0):
        ang = math.radians(27.0 * sign + rng.uniform(-3.0, 3.0))
        ca, sa = math.cos(ang), math.sin(ang)
        bx = ux * ca - uy * sa
        by = ux * sa + uy * ca
        wing = np.array(
            [
                (ex - bx * head_len, ey - by * head_len),
                (ex - bx * head_len * 0.45 + sign * nx * 1.1, ey - by * head_len * 0.45 + sign * ny * 1.1),
                (ex, ey),
            ],
            dtype=np.float32,
        )
        _draw_aa_polyline(overlay, wing, RED_PEN, thickness * 0.95)


def _render_marker_callout(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    tilt_deg: float,
) -> Image.Image:
    """Render tilted red-marker note with soft cream paper backing & crisp white halo."""
    lines = [ln.strip() for ln in text.strip().split("\n") if ln.strip()]
    probe = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    dr_p = ImageDraw.Draw(probe)
    line_heights: List[int] = []
    line_widths: List[int] = []
    for ln in lines:
        bb = dr_p.textbbox((0, 0), ln, font=font, stroke_width=3)
        line_widths.append(max(1, bb[2] - bb[0]))
        line_heights.append(max(14, bb[3] - bb[1]))
    pad_x, pad_y = 14, 10
    gap_y = 5
    bw = max(line_widths, default=20) + 2 * pad_x
    bh = sum(line_heights) + gap_y * max(0, len(lines) - 1) + 2 * pad_y

    card = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(card)
    dr.rounded_rectangle(
        (2, 2, bw - 3, bh - 3),
        radius=12,
        fill=(255, 252, 245, 232),
        outline=(206, 20, 32, 110),
        width=2,
    )
    y = pad_y
    for ln, lh in zip(lines, line_heights):
        bb = dr.textbbox((0, 0), ln, font=font, stroke_width=3)
        dr.text(
            (pad_x - bb[0], y - bb[1]),
            ln,
            font=font,
            fill=RED_PEN,
            stroke_width=3,
            stroke_fill=(255, 255, 255, 245),
        )
        y += lh + gap_y

    if abs(tilt_deg) > 0.1:
        card = card.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return card


def _ellipse_rim_toward(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rot_deg: float,
    from_xy: Tuple[float, float],
) -> Tuple[float, float]:
    th = math.radians(rot_deg)
    ct, st = math.cos(th), math.sin(th)
    dx, dy = from_xy[0] - cx, from_xy[1] - cy
    lx = dx * ct + dy * st
    ly = -dx * st + dy * ct
    ang = math.atan2(ly / max(ry, 1.0), lx / max(rx, 1.0))
    px_l = (rx + 3.0) * math.cos(ang)
    py_l = (ry + 3.0) * math.sin(ang)
    return (cx + px_l * ct - py_l * st, cy + px_l * st + py_l * ct)


def render_annotated_panel(
    spec: AnnotatedPanelSpec,
    projects_dir: Path,
    *,
    target_card_h: int = 860,
) -> Image.Image:
    """Render one card onto a drafting board with hand-drawn red-pen critiques or revised badge."""
    img_path = projects_dir / spec.project_id / "preview_25d.png"
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing preview image: {img_path}")
    card_im = Image.open(img_path).convert("RGB")
    cw0, ch0 = card_im.size
    scale = float(target_card_h) / float(max(1, ch0))
    cw = max(240, int(round(cw0 * scale)))
    ch = target_card_h
    card_im = card_im.resize((cw, ch), Image.Resampling.LANCZOS)

    has_left = any(c.side == "left" for c in spec.callouts)
    has_right = any(c.side == "right" for c in spec.callouts)
    has_bottom = any(c.side == "bottom" for c in spec.callouts)
    has_top = any(c.side == "top" for c in spec.callouts)

    pad_l = 270 if has_left else 44
    pad_r = 270 if has_right else 44
    pad_t = 128 if has_top else 76
    pad_b = 160 if (has_bottom or spec.is_revised or spec.revised_note) else 56
    bw, bh = pad_l + cw + pad_r, pad_t + ch + pad_b

    board = Image.new("RGB", (bw, bh), BOARD_BG)

    # Subtle drop shadow under card
    shadow = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    dr_sh = ImageDraw.Draw(shadow)
    dr_sh.rounded_rectangle(
        (pad_l + 6, pad_t + 8, pad_l + cw + 6, pad_t + ch + 8),
        radius=8,
        fill=(32, 28, 22, 62),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=9))
    board_rgba = board.convert("RGBA")
    board_rgba.alpha_composite(shadow)
    board_rgba.paste(card_im, (pad_l, pad_t))

    # Stage badge at top
    badge_font = _load_sans_font(18, bold=True)
    sub_font = _load_sans_font(14, bold=False)
    dr_b = ImageDraw.Draw(board_rgba)
    is_pending = (spec.is_revised and ("Pending" in spec.stage_label or "pending" in spec.revised_note.lower())) or (not spec.is_revised and bool(spec.revised_note))
    pill_col = PENDING_TEAL if is_pending else (REVISED_GREEN if spec.is_revised else CRITIQUE_AMBER)
    pill_bg = (234, 245, 248, 245) if is_pending else (234, 248, 239, 245)
    dr_b.rounded_rectangle(
        (pad_l, 16, pad_l + cw, 58),
        radius=10,
        fill=(255, 253, 248, 242),
        outline=pill_col,
        width=2,
    )
    dr_b.text((pad_l + 14, 26), spec.stage_label, font=badge_font, fill=pill_col)
    id_bb = dr_b.textbbox((0, 0), spec.project_id, font=sub_font)
    dr_b.text(
        (pad_l + cw - 14 - (id_bb[2] - id_bb[0]), 29),
        spec.project_id,
        font=sub_font,
        fill=(92, 86, 78, 255),
    )

    overlay = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    marker_font = _load_marker_font(22)

    if (spec.is_revised or not has_bottom) and spec.revised_note:
        note_font = _load_sans_font(16, bold=True)
        max_nw = max(cw + 36, bw - 28)
        words = spec.revised_note.split()
        note_lines: List[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            cbb = dr_b.textbbox((0, 0), cand, font=note_font)
            if cur and (cbb[2] - cbb[0]) + 28 > max_nw:
                note_lines.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            note_lines.append(cur)
        line_hs = [
            max(16, dr_b.textbbox((0, 0), ln, font=note_font)[3] - dr_b.textbbox((0, 0), ln, font=note_font)[1])
            for ln in note_lines
        ]
        line_ws = [
            dr_b.textbbox((0, 0), ln, font=note_font)[2] - dr_b.textbbox((0, 0), ln, font=note_font)[0]
            for ln in note_lines
        ]
        nw = max(line_ws, default=60) + 28
        nh = sum(line_hs) + 6 * max(0, len(note_lines) - 1) + 20
        nx0 = max(12, pad_l + (cw - nw) // 2)
        ny0 = pad_t + ch + 18
        dr_b.rounded_rectangle(
            (nx0, ny0, nx0 + nw, ny0 + nh),
            radius=12,
            fill=pill_bg,
            outline=pill_col,
            width=2,
        )
        ty = ny0 + 10
        for ln, lh, lw in zip(note_lines, line_hs, line_ws):
            lbb = dr_b.textbbox((0, 0), ln, font=note_font)
            dr_b.text((nx0 + (nw - lw) // 2 - lbb[0], ty - lbb[1]), ln, font=note_font, fill=pill_col)
            ty += lh + 6

    # Pre-render callouts and resolve vertical stacking per side so boxes never collide
    rendered_items: List[Tuple[DefectCallout, Image.Image, float, float]] = []
    side_groups: Dict[str, List[Tuple[DefectCallout, Image.Image]]] = {
        "left": [],
        "right": [],
        "top": [],
        "bottom": [],
    }
    for c in spec.callouts:
        box = _render_marker_callout(c.text, marker_font, c.tilt_deg)
        side_groups.setdefault(c.side, []).append((c, box))

    for side in ("left", "right"):
        items = sorted(side_groups[side], key=lambda t: t[0].anchor_norm)
        cursor_y = float(pad_t + 10)
        for c, box in items:
            bw_c, bh_c = box.size
            if side == "left":
                bx = max(12.0, float(pad_l - 16 - bw_c))
            else:
                bx = min(float(bw - bw_c - 12), float(pad_l + cw + 16))
            desired_y = pad_t + c.anchor_norm * ch - 0.5 * bh_c
            by = max(cursor_y, min(float(bh - bh_c - 14), desired_y))
            cursor_y = by + bh_c + 14.0
            rendered_items.append((c, box, bx, by))

    for side in ("bottom", "top"):
        items = sorted(side_groups[side], key=lambda t: t[0].anchor_norm)
        cursor_x = 12.0
        for c, box in items:
            bw_c, bh_c = box.size
            desired_x = pad_l + c.anchor_norm * cw - 0.5 * bw_c
            bx = max(cursor_x, min(float(bw - bw_c - 12), desired_x))
            if side == "bottom":
                by = float(pad_t + ch + 18)
            else:
                by = max(62.0, float(pad_t - bh_c - 10))
            cursor_x = bx + bw_c + 14.0
            rendered_items.append((c, box, bx, by))

    # Draw ellipses, curved arrows, and marker callout cards
    for c, box, bx, by in rendered_items:
        cx = pad_l + c.cx_norm * cw
        cy = pad_t + c.cy_norm * ch
        rx = max(14.0, c.rx_norm * cw)
        ry = max(14.0, c.ry_norm * ch)
        ell_pts = _sample_jittered_ellipse(cx, cy, rx, ry, c.ellipse_rot_deg, c.seed)
        _draw_aa_polyline(overlay, ell_pts, RED_PEN, 4.4)
        ell_pts2 = _sample_jittered_ellipse(cx + 1.0, cy + 1.0, rx * 0.985, ry * 0.985, c.ellipse_rot_deg + 1.5, c.seed + 7)
        _draw_aa_polyline(overlay, ell_pts2, RED_PEN_LIGHT, 2.2)

        bw_c, bh_c = box.size
        if c.side == "left":
            start_xy = (bx + bw_c - 4.0, by + 0.5 * bh_c)
        elif c.side == "right":
            start_xy = (bx + 4.0, by + 0.5 * bh_c)
        elif c.side == "bottom":
            start_xy = (bx + 0.5 * bw_c, by + 4.0)
        else:
            start_xy = (bx + 0.5 * bw_c, by + bh_c - 4.0)

        end_xy = _ellipse_rim_toward(cx, cy, rx, ry, c.ellipse_rot_deg, start_xy)
        _draw_curved_arrow(overlay, start_xy, end_xy, c.bend, c.seed)
        overlay.alpha_composite(box, (int(round(bx)), int(round(by))))

    board_rgba.alpha_composite(overlay)
    return board_rgba.convert("RGB")


def stitch_comparison_board(
    arc: CraftArcSpec,
    panel_images: Sequence[Image.Image],
) -> Image.Image:
    """Stitch annotated Before / Critique / Revised panels side-by-side with a crisp title banner."""
    if not panel_images:
        raise ValueError("Cannot stitch empty panel list")
    max_h = max(im.size[1] for im in panel_images)
    gap_x = 24
    margin_x = 26
    header_h = 68
    footer_h = 26
    total_w = margin_x * 2 + sum(im.size[0] for im in panel_images) + gap_x * max(0, len(panel_images) - 1)
    total_h = header_h + max_h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), BOARD_BG)
    dr = ImageDraw.Draw(canvas)
    title_font = _load_sans_font(26, bold=True)
    sub_font = _load_sans_font(16, bold=False)
    dr.rectangle((0, 0, total_w, header_h - 6), fill=(36, 33, 30))
    dr.text((margin_x, 16), f"r/CardstockShadowbox Critique & Revision — {arc.title}", font=title_font, fill=(247, 243, 234))
    right_lbl = (
        "Before -> Critique -> Revised"
        if len(panel_images) >= 3
        else ("Annotated Flagship Build" if len(panel_images) == 1 else "Before -> Revised")
    )
    rbb = dr.textbbox((0, 0), right_lbl, font=sub_font)
    dr.text((total_w - margin_x - (rbb[2] - rbb[0]), 23), right_lbl, font=sub_font, fill=(214, 196, 168))

    x = margin_x
    for idx, im in enumerate(panel_images):
        y = header_h + (max_h - im.size[1]) // 2
        canvas.paste(im, (x, y))
        if idx < len(panel_images) - 1:
            ax = x + im.size[0] + gap_x // 2
            ay = header_h + max_h // 2
            dr.line((ax - 8, ay, ax + 8, ay), fill=(110, 102, 92), width=4)
            dr.polygon([(ax + 10, ay), (ax + 1, ay - 7), (ax + 1, ay + 7)], fill=(110, 102, 92))
        x += im.size[0] + gap_x
    return canvas


def build_default_arcs(
    projects_dir: Path,
    revised_overrides: Optional[Dict[str, str]] = None,
    auto_latest: bool = False,
) -> List[CraftArcSpec]:
    """Return the 10 curated Cardstock Studio critique-to-revision arcs."""
    ov = dict(revised_overrides or {})

    def _rev(arc_id: str, prefix: str, default_pid: str) -> str:
        if arc_id in ov:
            return ov[arc_id]
        if auto_latest:
            cands = sorted(
                (p for p in projects_dir.glob(f"{prefix}*") if (p / "preview_25d.png").is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in cands:
                mp = p / "manifest.json"
                if mp.is_file():
                    try:
                        m = json.loads(mp.read_text())
                        if m.get("qa_overall") == "PASS" and not m.get("severe_defects"):
                            return p.name
                    except Exception:
                        pass
            if cands:
                return cands[0].name
        return default_pid

    return [
        CraftArcSpec(
            arc_id="20_merry_christmas_baubles",
            title="20 — Merry Christmas Baubles (5x7\" Scalloped)",
            project_prefix="hol_20_merry_christmas",
            panels=(
                AnnotatedPanelSpec(
                    slug="before",
                    stage_label="BEFORE (Baseline)",
                    project_id="hol_20_merry_christmas_b_ba0f7a",
                    callouts=(
                        DefectCallout(
                            0.27, 0.49, 0.095, 0.125,
                            "left bauble got chopped\ninto 3 floating slices??\nstraight to the shredder",
                            side="left", anchor_norm=0.45, tilt_deg=-3.5, bend=-0.22, seed=201,
                        ),
                        DefectCallout(
                            0.50, 0.725, 0.27, 0.068,
                            "loose red confetti letters\nglued on a rectangle -\nbro skipped stencil mode",
                            side="bottom", anchor_norm=0.50, tilt_deg=2.0, bend=0.14, seed=202,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="critique",
                    stage_label="CRITIQUE ROUND",
                    project_id="hol_20_merry_christmas_b_1c6292",
                    callouts=(
                        DefectCallout(
                            0.50, 0.48, 0.17, 0.125,
                            "center bauble looks like\nwhite dough dropped on\na waffle iron",
                            side="left", anchor_norm=0.42, tilt_deg=-3.0, bend=-0.18, seed=203,
                        ),
                        DefectCallout(
                            0.595, 0.698, 0.048, 0.036,
                            "'Y' literally punched out\nthe top plaque border into\nthe gold snowflake lmao",
                            side="right", anchor_norm=0.66, tilt_deg=3.0, bend=0.22, seed=204,
                        ),
                        DefectCallout(
                            0.55, 0.76, 0.16, 0.042,
                            "tiny 'R' & 'A' bowls barely\nbreathing + plaque fighting\nthe snowflake for space",
                            side="bottom", anchor_norm=0.52, tilt_deg=-2.0, bend=-0.15, seed=205,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("20_merry_christmas_baubles", "proj_w2_20_baubles", "proj_w2_20_baubles"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10 · VM 100.0 (BlindEye 8.5 · Aes 6.85): D8-symmetric 8-pt starbursts across all 3 baubles, 6 open bow loops, unclipped holly & 1-piece 'MERRY CHRISTMAS' stencil",
                ),
            ),
        ),
        CraftArcSpec(
            arc_id="10_castle_cake_topper",
            title="10 — Birthday Castle Cake Topper ('HAPPY 7TH!')",
            project_prefix="str_10_castle_birthday",
            panels=(
                AnnotatedPanelSpec(
                    slug="before",
                    stage_label="BEFORE (Baseline)",
                    project_id="str_10_castle_birthday_c_11a97c",
                    callouts=(
                        DefectCallout(
                            0.50, 0.51, 0.14, 0.065,
                            "center battlements half\nswallowed behind the\nyellow gate wall",
                            side="left", anchor_norm=0.48, tilt_deg=-3.5, bend=-0.20, seed=101,
                        ),
                        DefectCallout(
                            0.818, 0.890, 0.042, 0.052,
                            "bro really shipped 'HAPPY 7TH'\nwith a missing '!' dot\nsmh (oof)",
                            side="bottom", anchor_norm=0.64, tilt_deg=2.5, bend=0.18, seed=102,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("10_castle_cake_topper", "proj_w2_10_castle", "proj_w2_10_castle"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10 (Wave 3 storybook_display): Unmistakable '!' dot aperture + crisp castle turrets & cloud stars",
                ),
            ),
        ),
        CraftArcSpec(
            arc_id="15_retro_camper_ornament",
            title="15 — Retro Camper Ornament ('ROAD TRIP')",
            project_prefix="aes_15_retro_camper",
            panels=(
                AnnotatedPanelSpec(
                    slug="before",
                    stage_label="BEFORE (Baseline)",
                    project_id="aes_15_retro_camper_coas_b5c556",
                    callouts=(
                        DefectCallout(
                            0.71, 0.67, 0.085, 0.085,
                            "VW nose melted flat into\none white blob — zero\nbumper crispness",
                            side="right", anchor_norm=0.64, tilt_deg=3.0, bend=0.18, seed=151,
                        ),
                        DefectCallout(
                            0.50, 0.885, 0.36, 0.058,
                            "glued micro-dots inside\n'O A D R P' — instant\nweeding nightmare",
                            side="bottom", anchor_norm=0.50, tilt_deg=-2.5, bend=-0.16, seed=152,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="critique",
                    stage_label="CRITIQUE ROUND",
                    project_id="aes_15_retro_camper_coas_2b5ef0",
                    callouts=(
                        DefectCallout(
                            0.69, 0.595, 0.075, 0.048,
                            "turquoise MST bridge straight\nacross the VW bumper =\nmelted duck-beak mod",
                            side="right", anchor_norm=0.56, tilt_deg=3.5, bend=0.22, seed=153,
                        ),
                        DefectCallout(
                            0.50, 0.82, 0.28, 0.125,
                            "over-wide stencil gaps\nchewing up 'O A R'",
                            side="bottom", anchor_norm=0.50, tilt_deg=-2.0, bend=0.15, seed=154,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("15_retro_camper_ornament", "proj_w2_15_camper", "proj_w2_15_camper"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10 (Wave 3 retro_rounded): Crisp VW headlight & V-nose bumper + coral wave sunset + 1-piece 'ROAD TRIP' plaque",
                ),
            ),
        ),
        CraftArcSpec(
            arc_id="13_canyon_hot_air_balloons",
            title="13 — Canyon Hot Air Balloons (5x7\" Arch)",
            project_prefix="aes_13_canyon_hot_air",
            panels=(
                AnnotatedPanelSpec(
                    slug="critique_1",
                    stage_label="CRITIQUE ROUND 1 (078fbc)",
                    project_id="aes_13_canyon_hot_air_ba_078fbc",
                    callouts=(
                        DefectCallout(
                            0.26, 0.20, 0.12, 0.12,
                            "left balloon clipped off\nwith zero stripes — just\na brown teardrop ghost",
                            side="left", anchor_norm=0.22, tilt_deg=-3.5, bend=-0.18, seed=131,
                        ),
                        DefectCallout(
                            0.635, 0.315, 0.205, 0.095,
                            "wavy stripes sawed the\nouter balloon rim into\n4 floating scraps",
                            side="right", anchor_norm=0.30, tilt_deg=3.0, bend=0.20, seed=132,
                        ),
                        DefectCallout(
                            0.30, 0.66, 0.115, 0.068,
                            "what are these Rorschach\nmud blobs floating on\nthe canyon wall??",
                            side="left", anchor_norm=0.68, tilt_deg=2.5, bend=0.16, seed=133,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="critique_2",
                    stage_label="CRITIQUE ROUND 2 (9a7c6d)",
                    project_id="aes_13_canyon_hot_air_ba_9a7c6d",
                    callouts=(
                        DefectCallout(
                            0.335, 0.175, 0.16, 0.048,
                            "flat-top haircut on the\nballoon crown?! somebody\nguillotined the dome",
                            side="left", anchor_norm=0.20, tilt_deg=-3.0, bend=-0.20, seed=134,
                        ),
                        DefectCallout(
                            0.74, 0.24, 0.14, 0.14,
                            "right balloon still chewed\ninto swiss-cheese shreds",
                            side="right", anchor_norm=0.24, tilt_deg=3.0, bend=0.18, seed=135,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("13_canyon_hot_air_balloons", "aes_13_canyon_hot_air", "aes_13_canyon_hot_air_ba_d68f96"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10: Intact rounded balloon domes & chevron cutouts + desert sunrise & river canyon",
                ),
            ),
        ),
        CraftArcSpec(
            arc_id="17_nutcracker_tree",
            title="17 — Nutcracker & Christmas Tree (5x7\" Arch)",
            project_prefix="hol_17_nutcracker",
            panels=(
                AnnotatedPanelSpec(
                    slug="before",
                    stage_label="BEFORE (Baseline)",
                    project_id="hol_17_nutcracker_poinse_8d6771",
                    callouts=(
                        DefectCallout(
                            0.355, 0.49, 0.135, 0.19,
                            "sir this Nutcracker is\nliterally a solid brown\npotato — zero face/tunic",
                            side="left", anchor_norm=0.45, tilt_deg=-3.5, bend=-0.20, seed=171,
                        ),
                        DefectCallout(
                            0.50, 0.80, 0.32, 0.095,
                            "presents drowned in\na jagged poinsettia soup",
                            side="bottom", anchor_norm=0.50, tilt_deg=2.5, bend=0.16, seed=172,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="critique",
                    stage_label="CRITIQUE ROUND (de30d7)",
                    project_id="hol_17_nutcracker_poinse_de30d7",
                    callouts=(
                        DefectCallout(
                            0.365, 0.345, 0.095, 0.058,
                            "why is his entire face\nsunburned crimson red?!\nlayer z-order crime",
                            side="left", anchor_norm=0.33, tilt_deg=-3.0, bend=-0.18, seed=173,
                        ),
                        DefectCallout(
                            0.69, 0.80, 0.20, 0.095,
                            "gifts melted into a\n1-piece red castle moat",
                            side="right", anchor_norm=0.78, tilt_deg=3.0, bend=0.20, seed=174,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("17_nutcracker_tree", "hol_17_nutcracker", "hol_17_nutcracker_poinse_a1956a"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10: Peach face & mustache + crisp red/gold tunic + clean gifts, poinsettias & star tree",
                ),
            ),
        ),
        CraftArcSpec(
            arc_id="18_cardinal_holly_wreath",
            title="18 — Cardinal, Holly & Snowflakes (5x7\" Oval)",
            project_prefix="hol_18_cardinal",
            panels=(
                AnnotatedPanelSpec(
                    slug="before",
                    stage_label="BEFORE (Baseline)",
                    project_id="hol_18_cardinal_holly_sn_34dd1e",
                    callouts=(
                        DefectCallout(
                            0.56, 0.175, 0.062, 0.052,
                            "ping-pong balls !=\n6-point snowflakes smh\nzero crystal arms",
                            side="right", anchor_norm=0.18, tilt_deg=3.0, bend=0.20, seed=181,
                        ),
                        DefectCallout(
                            0.635, 0.355, 0.058, 0.048,
                            "another styrofoam dot\nfloating next to the bird",
                            side="right", anchor_norm=0.40, tilt_deg=-2.5, bend=-0.18, seed=182,
                        ),
                        DefectCallout(
                            0.46, 0.78, 0.34, 0.125,
                            "bottom half turned into\na giant green golf-course\nslab",
                            side="bottom", anchor_norm=0.50, tilt_deg=2.0, bend=0.15, seed=183,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="critique",
                    stage_label="CRITIQUE ROUND (16de88)",
                    project_id="hol_18_cardinal_holly_sn_16de88",
                    callouts=(
                        DefectCallout(
                            0.64, 0.14, 0.065, 0.052,
                            "lumpy d20 hexagons\ncosplaying as snowflakes",
                            side="right", anchor_norm=0.16, tilt_deg=3.0, bend=0.18, seed=184,
                        ),
                        DefectCallout(
                            0.57, 0.68, 0.16, 0.09,
                            "red branch tethers growing\nunder his feet like\nspider legs",
                            side="right", anchor_norm=0.68, tilt_deg=-3.0, bend=-0.20, seed=185,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("18_cardinal_holly_wreath", "hol_18_cardinal", "hol_18_cardinal_holly_sn_01e985"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10 (BlindEye 8.4): Crisp cardinal + yellow beak, three 6-pt snowflakes & 3 hanging filigree ornaments",
                ),
            ),
        ),
        CraftArcSpec(
            arc_id="16_fireplace_stockings",
            title="16 — Christmas Fireplace & Stockings (5x7\" Arch)",
            project_prefix="hol_16_christmas_firepla",
            panels=(
                AnnotatedPanelSpec(
                    slug="before",
                    stage_label="BEFORE (Baseline)",
                    project_id="hol_16_christmas_firepla_f2b869",
                    callouts=(
                        DefectCallout(
                            0.50, 0.225, 0.26, 0.052,
                            "where are the candles??\njust two sad meringue\nlumps & zero flames",
                            side="left", anchor_norm=0.22, tilt_deg=-3.5, bend=-0.18, seed=161,
                        ),
                        DefectCallout(
                            0.49, 0.64, 0.21, 0.14,
                            "muddy cardboard fireplace\nhiding a squinting flame —\nzero brick masonry",
                            side="right", anchor_norm=0.64, tilt_deg=3.0, bend=0.20, seed=162,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="critique",
                    stage_label="CRITIQUE ROUND (ee7e3b)",
                    project_id="hol_16_christmas_firepla_ee7e3b",
                    callouts=(
                        DefectCallout(
                            0.33, 0.60, 0.11, 0.14,
                            "still zero brick texture\non the hearth — looks\nlike wet brown clay",
                            side="left", anchor_norm=0.58, tilt_deg=-2.5, bend=-0.16, seed=163,
                        ),
                        DefectCallout(
                            0.79, 0.875, 0.14, 0.068,
                            "who invited the random\nyellow sleeping cat blob\nto hearth night??",
                            side="right", anchor_norm=0.84, tilt_deg=3.0, bend=0.22, seed=164,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("16_fireplace_stockings", "hol_16_christmas_firepla", "hol_16_christmas_firepla_2af388"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10 (BlindEye 8.5): 4 glowing mantel candles, holly/bow garland, 3 stockings, stone masonry & hearth flame (zero stray cat)",
                ),
            ),
        ),
        CraftArcSpec(
            arc_id="21_sleigh_reindeer_believe",
            title="21 — Sleigh & Reindeer ('BELIEVE', 5x7\" Arch)",
            project_prefix="hol_21_sleigh_reindeer",
            panels=(
                AnnotatedPanelSpec(
                    slug="before",
                    stage_label="BEFORE (CRITIQUE R5)",
                    project_id="hol_21_sleigh_reindeer_r5",
                    callouts=(
                        DefectCallout(
                            cx_norm=0.77,
                            cy_norm=0.33,
                            rx_norm=0.08,
                            ry_norm=0.07,
                            text="antlerless reindeer head?!\nzero rack or crown",
                            side="right",
                            anchor_norm=0.33,
                            tilt_deg=1.8,
                            bend=0.14,
                            seed=211,
                        ),
                        DefectCallout(
                            cx_norm=0.35,
                            cy_norm=0.44,
                            rx_norm=0.20,
                            ry_norm=0.11,
                            text="brick sleigh slab\n+ zero 'BELIEVE' plaque",
                            side="left",
                            anchor_norm=0.45,
                            tilt_deg=-2.0,
                            bend=-0.16,
                            seed=212,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("21_sleigh_reindeer_believe", "hol_21_sleigh_reindeer_r3", "hol_21_sleigh_reindeer_r3"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10 (BlindEye 7.6): Leaping reindeer with crisp antlers, full yellow moon & classic_serif 'BELIEVE' stencil",
                ),
            ),
        ),
        CraftArcSpec(
            arc_id="22_winter_gingerbread_lantern",
            title="22 — Winter Gingerbread Lantern (5x7\" Arch LED)",
            project_prefix="hol_22_winter_gingerbread",
            panels=(
                AnnotatedPanelSpec(
                    slug="critique",
                    stage_label="CRITIQUE ROUND (r3)",
                    project_id="hol_22_winter_gingerbread_r3",
                    callouts=(
                        DefectCallout(
                            cx_norm=0.41,
                            cy_norm=0.55,
                            rx_norm=0.06,
                            ry_norm=0.05,
                            text="melted crimson candy\nsplatters on gable",
                            side="left",
                            anchor_norm=0.54,
                            tilt_deg=-1.8,
                            bend=0.14,
                            seed=221,
                        ),
                        DefectCallout(
                            cx_norm=0.69,
                            cy_norm=0.77,
                            rx_norm=0.09,
                            ry_norm=0.06,
                            text="shredded crimson\npeppermint swirls",
                            side="right",
                            anchor_norm=0.76,
                            tilt_deg=1.6,
                            bend=-0.15,
                            seed=222,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("22_winter_gingerbread_lantern", "hol_22_winter_gingerbread_lantern", "hol_22_winter_gingerbread_lantern"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10 (BlindEye 7.5): 8L warm monochrome backlit arch LED lantern with clean roof/window silhouettes",
                ),
            ),
        ),
        CraftArcSpec(
            arc_id="23_aurora_cabin_contour_relief_8x8",
            title="23 — Aurora Cabin Contour-Relief (8x8\" Arch, 15L)",
            project_prefix="flagship_8x8_aurora_cabin",
            panels=(
                AnnotatedPanelSpec(
                    slug="critique",
                    stage_label="WAVE 3 FLAGSHIP (15L CONTOUR-RELIEF)",
                    project_id="flagship_8x8_aurora_cabin",
                    revised_note="Braided aurora/river wave lattice + warm backlit windows (0.000mm WASM, 0 VM err, 149.07 KB, Gate 11 PASS, BlindEye 7.8; 3 snow/spot polish items flagged)",
                    preserve_existing=True,
                    callouts=(
                        DefectCallout(
                            cx_norm=0.23,
                            cy_norm=0.61,
                            rx_norm=0.045,
                            ry_norm=0.045,
                            text="left window cutout caught\na dark green blob",
                            side="left",
                            anchor_norm=0.54,
                            tilt_deg=-1.8,
                            bend=0.14,
                            seed=231,
                        ),
                        DefectCallout(
                            cx_norm=0.22,
                            cy_norm=0.74,
                            rx_norm=0.14,
                            ry_norm=0.09,
                            text="why is the foreground snow\ndrift Petal Blush pink?!",
                            side="left",
                            anchor_norm=0.76,
                            tilt_deg=1.5,
                            bend=-0.16,
                            seed=232,
                        ),
                        DefectCallout(
                            cx_norm=0.73,
                            cy_norm=0.85,
                            rx_norm=0.06,
                            ry_norm=0.05,
                            text="green spot in the\nriver bend",
                            side="right",
                            anchor_norm=0.83,
                            tilt_deg=1.8,
                            bend=0.15,
                            seed=233,
                        ),
                    ),
                ),
                AnnotatedPanelSpec(
                    slug="revised",
                    stage_label="REVISED (CERTIFIED PASS 10/10)",
                    project_id=_rev("23_aurora_cabin_contour_relief_8x8", "flagship_8x8_aurora_cabin", "flagship_8x8_aurora_cabin"),
                    is_revised=True,
                    revised_note="CERTIFIED PASS 10/10 · VM 100.0: crisp white glitter snow, glowing multi-pane golden windows, unbroken snow roof & braided river",
                ),
            ),
        ),
    ]


def _format_md_link(target: Path, md_parent: Path) -> str:
    """Return a clean relative POSIX link when target shares gallery root or repo root, else file:// URI."""
    t_res = target.resolve()
    p_res = md_parent.resolve()
    try:
        return t_res.relative_to(p_res).as_posix()
    except ValueError:
        try:
            proj_res = PROJECT_ROOT.resolve()
            t_res.relative_to(proj_res)
            p_res.relative_to(proj_res)
            return os.path.relpath(t_res, p_res).replace(os.sep, "/")
        except ValueError:
            return t_res.as_uri()


def generate_gallery(
    projects_dir: Path,
    out_dir: Path,
    gallery_md: Path,
    *,
    revised_overrides: Optional[Dict[str, str]] = None,
    auto_latest: bool = False,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arcs = build_default_arcs(projects_dir, revised_overrides=revised_overrides, auto_latest=auto_latest)
    outputs: Dict[str, Path] = {}
    md_lines: List[str] = [
        "# r/CardstockShadowbox — Red-Pen Critique & Revision Visual Gallery",
        "",
        "Automated red-pen marker annotations pinpointing exact visual/structural defects across all 10 hero, typography & contour-relief arcs, paired with their latest revised or flagship renders.",
        "",
    ]

    for arc in arcs:
        panel_ims: List[Image.Image] = []
        panel_paths: List[Tuple[AnnotatedPanelSpec, Path]] = []
        for pspec in arc.panels:
            out_p = out_dir / f"{arc.arc_id}_{pspec.slug}.png"
            if pspec.preserve_existing and out_p.is_file():
                im = Image.open(out_p).convert("RGB")
            else:
                im = render_annotated_panel(pspec, projects_dir)
                im.save(out_p, optimize=True)
            panel_ims.append(im)
            panel_paths.append((pspec, out_p))
            outputs[f"{arc.arc_id}_{pspec.slug}"] = out_p

        comp_im = stitch_comparison_board(arc, panel_ims)
        comp_p = out_dir / f"{arc.arc_id}_comparison.png"
        comp_im.save(comp_p, optimize=True)
        outputs[f"{arc.arc_id}_comparison"] = comp_p

        comp_link = _format_md_link(comp_p, gallery_md.parent)
        md_lines.extend([
            f"## {arc.title}",
            "",
            f"![{arc.title} Comparison]({comp_link})",
            "",
            "| Stage | Project ID | Annotated Render | Key Callouts / Status |",
            "| :--- | :--- | :--- | :--- |",
        ])
        for pspec, out_p in panel_paths:
            if pspec.is_revised:
                summary = pspec.revised_note
            else:
                summary = "; ".join(c.text.replace("\n", " ") for c in pspec.callouts)
            out_link = _format_md_link(out_p, gallery_md.parent)
            md_lines.append(
                f"| {pspec.stage_label} | `{pspec.project_id}` | [`{out_p.name}`]({out_link}) | {summary} |"
            )
        md_lines.append("")

    gallery_md.parent.mkdir(parents=True, exist_ok=True)
    gallery_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    outputs["gallery_md"] = gallery_md
    return outputs


def _parse_revised_arg(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected arc_id=project_id, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects-dir", type=Path, default=PROJECT_ROOT / "projects")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--gallery-md", type=Path, default=DEFAULT_GALLERY_MD)
    parser.add_argument("--revised", action="append", default=[], help="Override revised project: arc_id=project_id")
    parser.add_argument("--auto-latest", action="store_true", help="Resolve latest passing/newest project per arc")
    args = parser.parse_args(argv)

    outputs = generate_gallery(
        args.projects_dir,
        args.out_dir,
        args.gallery_md,
        revised_overrides=_parse_revised_arg(args.revised),
        auto_latest=bool(args.auto_latest),
    )
    print(f"Generated {len(outputs) - 1} PNGs + gallery: {outputs['gallery_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
