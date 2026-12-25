"""Generate Stage-1 Cricut Joy Xtra 4x4 in Calibration Coupon SVGs and annotated blueprint preview PNG."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import MM_PER_PT, PT_PER_MM
from qa.wasm_runner import run_wasm_single
from vendor.py.audit_manufacturing_v7 import (
    collect_svg_cut_and_pen_groups,
    parse_svg_mfg,
    sample_svg_path_rings,
)
from vendor.py.cricut_calibration_coupon import (
    COUPON_H_MM,
    COUPON_W_MM,
    generate_calibration_coupon_svg,
)

DEFAULT_OUT_DIR = ROOT / "hardware_gauntlet"
CUT_ONLY_NAME = "stage1_joy_xtra_calibration_coupon.svg"
WITH_PEN_NAME = "stage1_joy_xtra_calibration_coupon_with_pen.svg"
PREVIEW_PNG_NAME = "stage1_joy_xtra_calibration_coupon_preview.png"
MANIFEST_JSON_NAME = "stage1_calibration_coupon_manifest.json"


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a crisp system sans-serif font with safe PIL default fallback."""
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_coupon_preview_png(
    svg_with_pen_path: Path,
    spec: Dict[str, Any],
    out_png_path: Path,
) -> Path:
    """Render a crisp annotated inspection diagram of the 4x4 in calibration coupon on a LightGrip mat."""
    scale = 11.0  # px per mm -> 101.6 mm = 1118 px
    pad_left = 130
    pad_right = 150
    pad_top = 154
    pad_bottom = 175
    coupon_px = int(round(COUPON_W_MM * scale))
    canvas_w = pad_left + coupon_px + pad_right
    canvas_h = pad_top + coupon_px + pad_bottom

    # LightGrip studio blueprint backdrop
    img = Image.new("RGB", (canvas_w, canvas_h), (244, 247, 250))
    draw = ImageDraw.Draw(img)

    # Draw simulated LightGrip blue mat grid behind the coupon
    mat_pad = 38
    mx0, my0 = pad_left - mat_pad, pad_top - mat_pad
    mx1, my1 = pad_left + coupon_px + mat_pad, pad_top + coupon_px + mat_pad
    draw.rounded_rectangle([mx0, my0, mx1, my1], radius=14, fill=(214, 232, 247), outline=(120, 162, 198), width=2)

    # 10 mm LightGrip grid lines
    for mm_tick in range(0, 105, 10):
        gx = int(round(pad_left + mm_tick * scale))
        gy = int(round(pad_top + mm_tick * scale))
        draw.line([(gx, my0 + 8), (gx, my1 - 8)], fill=(192, 217, 238), width=1)
        draw.line([(mx0 + 8, gy), (mx1 - 8, gy)], fill=(192, 217, 238), width=1)

    # Parse actual SVG geometry so preview matches exported vectors 1:1
    root = ET.fromstring(svg_with_pen_path.read_text(encoding="utf-8"))
    svg_struct = collect_svg_cut_and_pen_groups(root)
    cut_groups = svg_struct["cut_groups"]
    pen_groups = svg_struct["pen_groups"]

    # Rasterize kept cardstock with XOR parity so cutouts expose the blue LightGrip mat underneath
    mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cut_rings_px: List[List[Tuple[float, float]]] = []
    for _gid, paths in cut_groups:
        for p_el, p_mat in paths:
            for raw_pts, closed in sample_svg_path_rings(
                p_el.attrib.get("d", ""),
                mat=p_mat,
                cubic_steps=20,
                quad_steps=12,
                arc_steps_per_90deg=16,
            ):
                if len(raw_pts) < 3:
                    continue
                ring_px = [
                    (pad_left + x_pt * MM_PER_PT * scale, pad_top + y_pt * MM_PER_PT * scale)
                    for x_pt, y_pt in raw_pts
                ]
                cut_rings_px.append(ring_px)
                arr = np.rint(np.array(ring_px, dtype=np.float64)).astype(np.int32)
                tmp = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
                cv2.fillPoly(tmp, [arr], 1)
                mask ^= tmp

    # Composite warm ivory cardstock over mat
    arr_img = np.array(img, dtype=np.uint8)
    card_rgb = np.array([247, 241, 226], dtype=np.uint8)
    # Soft drop shadow under cardstock edge
    shadow_mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    shadow_only = (shadow_mask > 0) & (mask == 0)
    arr_img[shadow_only] = np.clip(arr_img[shadow_only].astype(np.int32) - 24, 0, 255).astype(np.uint8)
    arr_img[mask > 0] = card_rgb
    img = Image.fromarray(arr_img)
    draw = ImageDraw.Draw(img)

    # Draw crisp blade cut lines (inner holes first in deep charcoal-navy, outer perimeter in crimson-slate)
    for idx, ring_px in enumerate(cut_rings_px):
        is_outer = idx == len(cut_rings_px) - 1
        col = (44, 62, 80) if is_outer else (76, 94, 112)
        w_line = 2 if is_outer else 1
        pts_closed = ring_px + [ring_px[0]]
        draw.line(pts_closed, fill=col, width=w_line)

    # Draw optional Zone 7 Joy Fine-Point Pen registration strokes in vivid crimson-black ink
    for _pgid, _host, p_paths in pen_groups:
        for p_el, p_mat in p_paths:
            for raw_pts, closed in sample_svg_path_rings(
                p_el.attrib.get("d", ""),
                mat=p_mat,
                cubic_steps=20,
                quad_steps=12,
                arc_steps_per_90deg=16,
            ):
                if len(raw_pts) < 2:
                    continue
                stroke_px = [
                    (pad_left + x_pt * MM_PER_PT * scale, pad_top + y_pt * MM_PER_PT * scale)
                    for x_pt, y_pt in raw_pts
                ]
                if closed:
                    stroke_px.append(stroke_px[0])
                draw.line(stroke_px, fill=(185, 28, 28), width=2)

    font_title = _load_font(26, bold=True)
    font_sub = _load_font(16, bold=False)
    font_lbl = _load_font(15, bold=True)
    font_small = _load_font(13, bold=False)

    def px_x(mm: float) -> float:
        return pad_left + mm * scale

    def px_y(mm: float) -> float:
        return pad_top + mm * scale

    # Title bar
    draw.text(
        (pad_left - mat_pad, 24),
        "Cricut Joy Xtra — Stage-1 Hardware Calibration & Torture Coupon (4\" x 4\" / 101.6 mm)",
        fill=(24, 34, 48),
        font=font_title,
    )
    draw.text(
        (pad_left - mat_pad, 58),
        "Single 65lb/80lb scrap sheet | Inner-holes-FIRST cut order | Mid-edge seams | Dual 100.00 mm / 101.60 mm caliper bars",
        fill=(78, 92, 108),
        font=font_sub,
    )

    # Top dimension callout: 100.00 mm main flats + 50.00 mm notch pitch (placed cleanly above mat border)
    dim_col = (26, 86, 148)
    y_dim = pad_top - 48
    draw.line([(px_x(0.8), y_dim), (px_x(100.8), y_dim)], fill=dim_col, width=2)
    draw.line([(px_x(0.8), y_dim - 6), (px_x(0.8), y_dim + 6)], fill=dim_col, width=2)
    draw.line([(px_x(100.8), y_dim - 6), (px_x(100.8), y_dim + 6)], fill=dim_col, width=2)
    draw.text((px_x(34.5), y_dim - 22), "100.00 mm Caliper Bar (Tabs: 101.60 mm / 4.000\")", fill=dim_col, font=font_small)

    # 50.00 mm notch markers along left margin
    x_dim = pad_left - 22
    draw.line([(x_dim, px_y(25.8)), (x_dim, px_y(75.8))], fill=dim_col, width=2)
    draw.line([(x_dim - 6, px_y(25.8)), (x_dim + 6, px_y(25.8))], fill=dim_col, width=2)
    draw.line([(x_dim - 6, px_y(75.8)), (x_dim + 6, px_y(75.8))], fill=dim_col, width=2)
    draw.text((16, px_y(48.0)), "50.0 mm\nNotches", fill=dim_col, font=font_small)

    # Zone labels directly on clear cardstock margins
    lbl_col = (35, 68, 105)
    draw.text((px_x(10.0), px_y(6.8)), "Z2: PEEL-NECK LADDER  (0.8 | 1.0 cantilever   |   1.2 | 1.5 | 2.0 mm bridges)", fill=lbl_col, font=font_lbl)
    for label, cx_mm in zip(("0.8", "1.0", "1.2", "1.5", "2.0"), (17.4, 25.5, 35.4, 51.75, 68.5)):
        draw.text((px_x(cx_mm) - 10, px_y(23.0)), label, fill=(130, 52, 32), font=font_small)

    draw.text((px_x(10.0), px_y(25.3)), "Z3: SWIVEL-BLADE ACUTE TEAR DARTS  (30° | 45° | 60° | 90°)", fill=lbl_col, font=font_lbl)
    for deg_lbl, lx in zip(("30°", "45°", "60°", "90°"), (15.5, 32.5, 51.5, 74.5)):
        draw.text((px_x(lx), px_y(38.4)), deg_lbl, fill=(130, 52, 32), font=font_small)

    draw.text((px_x(10.0), px_y(41.2)), "Z4: WINDOWS (2, 3, 4 mm Arched & Rect)", fill=lbl_col, font=font_lbl)
    draw.text((px_x(68.5), px_y(41.2)), "Z5: Ø3.2 mm EYELET", fill=lbl_col, font=font_lbl)
    draw.text((px_x(72.0), px_y(58.4)), "1.8 mm solid rim", fill=(130, 52, 32), font=font_small)
    draw.text((px_x(8.2), px_y(2.9)), "Ø1.8 mm Pinhole", fill=(70, 88, 105), font=font_small)
    draw.text((px_x(79.5), px_y(94.6)), "Ø1.8 mm Pinhole", fill=(70, 88, 105), font=font_small)

    draw.text((px_x(10.0), px_y(53.0)), "Z6: STENCIL TYPOGRAPHY & CUBIC S-CURVE", fill=lbl_col, font=font_lbl)
    draw.text((px_x(10.0), px_y(78.6)), "Z7: Ø6.0 mm TARGETS + OPTIONAL 0.40 mm PEN CROSSHAIRS & 10 mm VERNIER (RED)", fill=(165, 28, 28), font=font_lbl)

    # Bottom checklist footer
    mfg = parse_svg_mfg(str(svg_with_pen_path))
    cut_min = mfg.get("est_cut_time_min", mfg.get("est_cut_min", "~2.0"))
    lifts = mfg.get("total_blade_lifts", mfg.get("blade_lifts", spec.get("subpath_count", 32)))
    fy = pad_top + coupon_px + 54
    footer_lines = [
        f"Canvas: {COUPON_W_MM:.1f} x {COUPON_H_MM:.1f} mm ({spec.get('viewbox_w_pt', 288.0):.1f} x {spec.get('viewbox_h_pt', 288.0):.1f} pt) | "
        f"Subpaths: {spec.get('hole_count', 0)} inner holes -> 1 outer frame | Lifts: {lifts} | Est. cut: {cut_min} min",
        "Physical Pass Gate: 100.00 ± 0.20 mm X / ± 0.25 mm Y | 1.0–1.2 mm bridge Grade A | 30°–45° clean apex | "
        "Ø1.8 mm toothpick snug | Pen crosshair drift <= 0.50 mm",
        "Reminder: Always flip LightGrip mat face-down and curl mat away from flat cardstock; NEVER peel paper upward.",
    ]
    for i, line in enumerate(footer_lines):
        draw.text((pad_left - mat_pad, fy + i * 28), line, fill=(45, 58, 72) if i < 2 else (140, 48, 32), font=font_sub if i == 0 else font_small)

    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png_path)
    return out_png_path


def _verify_coupon_svg(svg_path: Path, expect_pen: int) -> Dict[str, Any]:
    """Verify generated coupon SVG against CriCanvas.wasm and (if available) VirtualCricutVM."""
    wasm_row = run_wasm_single(
        str(svg_path),
        expect_pen=expect_pen,
        target_w_mm=COUPON_W_MM,
        target_h_mm=COUPON_H_MM,
    )
    summary: Dict[str, Any] = {
        "svg_path": str(svg_path),
        "expect_pen": int(expect_pen),
        "wasm_pass": bool(wasm_row.get("pass", False)),
        "scale_err_mm": wasm_row.get("scale_err_mm"),
        "layers": wasm_row.get("layers"),
        "mats": wasm_row.get("mats"),
        "pen": wasm_row.get("pen"),
        "malformed_pen": wasm_row.get("malformed_pen"),
        "wasm_row": wasm_row,
    }
    try:
        from concepts import quality_gate  # type: ignore

        sim_fn = getattr(quality_gate, "simulate_virtual_cricut", None)
        if callable(sim_fn):
            vm_report = sim_fn(
                svg_path,
                target_w_mm=COUPON_W_MM,
                target_h_mm=COUPON_H_MM,
                expect_pen=expect_pen,
                wasm_row=wasm_row,
                strict_cut_order=True,
            )
            summary["vm_passed"] = bool(vm_report.passed)
            summary["vm_error_count"] = int(vm_report.error_count)
            summary["vm_warn_count"] = int(vm_report.warn_count)
            summary["vm_finding_codes"] = [f.code for f in vm_report.findings]
    except Exception as exc:
        summary["vm_skipped_reason"] = str(exc)
    return summary


def generate_all_coupon_artifacts(
    out_dir: Path,
    *,
    cut_only_override: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
    verify: bool = False,
) -> Dict[str, Any]:
    """Generate cut-only SVG, pen-registration SVG, annotated PNG preview, and JSON manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if cut_only_override is not None:
        cut_svg_path = cut_only_override
        stem = cut_svg_path.stem
        pen_svg_path = cut_svg_path.with_name(f"{stem}_with_pen.svg")
        preview_png_path = cut_svg_path.with_name(f"{stem}_preview.png")
        manifest_path = cut_svg_path.with_name(f"{stem}_manifest.json")
    else:
        cut_svg_path = out_dir / CUT_ONLY_NAME
        pen_svg_path = out_dir / WITH_PEN_NAME
        preview_png_path = out_dir / PREVIEW_PNG_NAME
        manifest_path = out_dir / MANIFEST_JSON_NAME

    cut_meta = generate_calibration_coupon_svg(cut_svg_path, include_pen_registration=False)
    pen_meta = generate_calibration_coupon_svg(pen_svg_path, include_pen_registration=True)
    render_coupon_preview_png(pen_svg_path, pen_meta, preview_png_path)

    report: Dict[str, Any] = {
        "cut_only": cut_meta,
        "with_pen": pen_meta,
        "preview_png": str(preview_png_path.resolve()),
    }
    if verify:
        report["verification"] = {
            "cut_only": _verify_coupon_svg(cut_svg_path, expect_pen=0),
            "with_pen": _verify_coupon_svg(pen_svg_path, expect_pen=1),
        }

    manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["manifest_json"] = str(manifest_path.resolve())

    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)
        for src in (cut_svg_path, pen_svg_path, preview_png_path, manifest_path):
            shutil.copy2(src, mirror_dir / src.name)
        report["mirrored_to"] = str(mirror_dir.resolve())

    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Stage-1 Cricut Joy Xtra 4x4 in Calibration Coupon SVGs and annotated preview PNG."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for coupon artifacts (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit output directory or .svg file path (overrides --out-dir).",
    )
    parser.add_argument(
        "--mirror-dir",
        type=Path,
        default=None,
        help="Optional secondary directory to mirror generated SVG/PNG/manifest artifacts.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify both SVGs via CriCanvas.wasm (0.000 mm scale error) and VirtualCricutVM when present.",
    )
    args = parser.parse_args(argv)

    cut_override: Optional[Path] = None
    out_dir = args.out_dir
    if args.out is not None:
        if args.out.suffix.lower() == ".svg":
            cut_override = args.out
            out_dir = args.out.parent
        else:
            out_dir = args.out

    report = generate_all_coupon_artifacts(
        out_dir=out_dir,
        cut_only_override=cut_override,
        mirror_dir=args.mirror_dir,
        verify=bool(args.verify),
    )

    print(f"Cut-only SVG : {report['cut_only']['svg_path']} ({report['cut_only']['svg_bytes']} bytes, {report['cut_only']['subpath_count']} subpaths)")
    print(f"With-pen SVG : {report['with_pen']['svg_path']} ({report['with_pen']['svg_bytes']} bytes, {report['with_pen']['subpath_count']} subpaths)")
    print(f"Preview PNG  : {report['preview_png']}")
    if "mirrored_to" in report:
        print(f"Mirrored to  : {report['mirrored_to']}")

    if args.verify:
        all_ok = True
        for key in ("cut_only", "with_pen"):
            v = report["verification"][key]
            wasm_ok = bool(v.get("wasm_pass")) and float(v.get("scale_err_mm", 999.0)) <= 0.001
            vm_ok = bool(v.get("vm_passed", True))
            status = "PASS" if (wasm_ok and vm_ok) else "FAIL"
            vm_note = (
                f"vm_pass={v['vm_passed']} errs={v['vm_error_count']} warns={v['vm_warn_count']}"
                if "vm_passed" in v
                else "vm=skipped"
            )
            print(
                f"Verify [{key:8s}]: {status} | wasm_pass={v['wasm_pass']} scale_err={v['scale_err_mm']} mm "
                f"layers={v['layers']} mats={v['mats']} pen={v['pen']} malformed_pen={v['malformed_pen']} | {vm_note}"
            )
            if not (wasm_ok and vm_ok):
                all_ok = False
        return 0 if all_ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
