"""Automated 18-case adversarial torture suite and 15-champion regression sweep for VirtualCricutVM."""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import (
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    MM_PER_PT,
    PT_PER_MM,
    ToolpathOp,
    VirtualCutFinding,
    VirtualCutReport,
)
from concepts import cricut_exporter, quality_gate
from qa.wasm_runner import run_wasm_single
from vendor.py.cricut_calibration_coupon import (
    COUPON_H_MM,
    COUPON_W_MM,
    CRICUT_SVG_NS,
    _circle_ring_d_pt,
    _cricut_attr_val,
    _fmt_pt,
    _isosceles_dart_pts,
    _polygon_ring_d_pt,
    _rect_hole_d_pt,
    generate_calibration_coupon_svg,
)
from vendor.py.shadowbox_swarm_personas import render_layer_contact_sheet

CHAMPION_PREFIXES: Tuple[str, ...] = (
    "rev_01_",
    "rev_02_",
    "rev_03_",
    "rev_04_",
    "rev_05_",
    "str_06_",
    "str_07_",
    "str_08_",
    "str_09_",
    "str_10_",
    "aes_11_",
    "aes_12_",
    "aes_13_",
    "aes_14_",
    "aes_15_",
)

DEFAULT_PROJECTS_DIR = ROOT / "projects"


# ---------------------------------------------------------------------------
# Deterministic SVG fixture builders (mm -> exact pt viewBox)
# ---------------------------------------------------------------------------

def _outer_rect_d_pt(w_mm: float, h_mm: float, *, want_positive_area: bool = True) -> str:
    """Emit a [0..w_mm] x [0..h_mm] outer perimeter ring with exact 180-deg mid-edge seam."""
    pts = [(0.0, 0.0), (w_mm, 0.0), (w_mm, h_mm), (0.0, h_mm)]
    d, _ = _polygon_ring_d_pt(pts, want_positive_area=want_positive_area)
    return d


def _wrap_svg(body: str, w_mm: float = 60.0, h_mm: float = 60.0, extra_defs: str = "") -> str:
    """Wrap layer markup in a 1:1 Joy Xtra mm/pt SVG root header."""
    w_pt = float(w_mm) * PT_PER_MM
    h_pt = float(h_mm) * PT_PER_MM
    defs_block = f"  {extra_defs}\n" if extra_defs else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:cricut="{CRICUT_SVG_NS}" '
        f'width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" '
        f'viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">\n'
        f"{defs_block}"
        f"{body}\n"
        f"</svg>\n"
    )


def _cut_layer_xml(
    layer_id: str,
    d_str: str,
    *,
    fill_hex: str = "#F6F1E3",
    fill_rule: str = "nonzero",
) -> str:
    """Emit one canonical single-path Basic Cut layer group."""
    return (
        f'  <g id="{layer_id}">'
        f'<path fill="{fill_hex}" fill-rule="{fill_rule}" d="{d_str}" '
        f'cricut:layerName="{_cricut_attr_val(layer_id)}" '
        f'cricut:layerOutputType="{_cricut_attr_val("Cut")}" '
        f'cricut:originalOutputType="{_cricut_attr_val("Cut")}" '
        f'cricut:layerFillColorOriginal="{_cricut_attr_val(fill_hex)}"/>'
        f"</g>"
    )


def _pen_group_xml(
    base_id: str,
    cut_d: str,
    pen_d: str,
    *,
    cut_hex: str = "#F6F1E3",
    pen_hex: str = "#000101",
    stroke_width: str = JOY_XTRA_FINE_PEN_WIDTH_PT,
    attached: bool = True,
) -> str:
    """Emit a paired Cut + Draw group (AttachedGraphic when attached=True, unattached siblings otherwise)."""
    cut_id = f"{base_id}_Cut"
    pen_clean = pen_hex.lstrip("#").upper()
    pen_id = f"{base_id}_Pen_{pen_clean}"
    cut_block = (
        f'    <g id="{cut_id}">\n'
        f'      <path fill="{cut_hex}" fill-rule="nonzero" d="{cut_d}" '
        f'cricut:layerName="{_cricut_attr_val(cut_id)}" '
        f'cricut:layerOutputType="{_cricut_attr_val("Cut")}" '
        f'cricut:originalOutputType="{_cricut_attr_val("Cut")}" '
        f'cricut:layerFillColorOriginal="{_cricut_attr_val(cut_hex)}"/>\n'
        f"    </g>"
    )
    pen_block = (
        f'    <g id="{pen_id}" data-operation="draw" data-host-layer="{cut_id}">\n'
        f'      <path fill="none" stroke="{pen_hex}" stroke-width="{stroke_width}" '
        f'stroke-linecap="round" stroke-linejoin="round" d="{pen_d}" '
        f'cricut:layerName="{_cricut_attr_val(pen_id)}" '
        f'cricut:layerOutputType="{_cricut_attr_val("Draw")}" '
        f'cricut:originalOutputType="{_cricut_attr_val("Draw")}" '
        f'cricut:layerFillColorOriginal="{_cricut_attr_val(pen_hex)}"/>\n'
        f"    </g>"
    )
    if attached:
        grp_id = f"{base_id}_PenGroup"
        return (
            f'  <g id="{grp_id}" cricut:displayName="{_cricut_attr_val(grp_id)}" '
            f'cricut:graphicContainerSubtypeName="{_cricut_attr_val("AttachedGraphic")}">\n'
            f"{cut_block}\n"
            f"{pen_block}\n"
            f"  </g>"
        )
    return f"{cut_block}\n{pen_block}"


def _write_svg(tmp_dir: Path, filename: str, svg_text: str) -> Path:
    p = tmp_dir / filename
    p.write_text(svg_text, encoding="utf-8")
    return p


def _find_by_code(report: VirtualCutReport, code: str) -> List[VirtualCutFinding]:
    return [f for f in report.findings if f.code == code]


def _assert_finding(
    report: VirtualCutReport,
    code: str,
    *,
    severity: Optional[str] = None,
    near_xy_mm: Optional[Tuple[float, float]] = None,
    tol_mm: float = 0.75,
) -> VirtualCutFinding:
    matches = _find_by_code(report, code)
    if severity is not None:
        matches = [f for f in matches if f.severity == severity]
    assert matches, (
        f"Expected finding code={code!r} severity={severity!r}, "
        f"got findings={[(f.code, f.severity, f.x_mm, f.y_mm, f.message) for f in report.findings]}"
    )
    if near_xy_mm is not None:
        tx, ty = near_xy_mm
        with_coords = [f for f in matches if f.x_mm is not None and f.y_mm is not None]
        if with_coords:
            best = min(with_coords, key=lambda f: math.hypot(float(f.x_mm) - tx, float(f.y_mm) - ty))
            dist = math.hypot(float(best.x_mm) - tx, float(best.y_mm) - ty)
            assert dist <= tol_mm, (
                f"Finding {code!r} located at ({best.x_mm}, {best.y_mm}) mm, "
                f"expected within {tol_mm} mm of ({tx}, {ty}) mm (dist={dist:.3f} mm)"
            )
            return best
    return matches[0]


def _sim(svg_path: Path, **kwargs: Any) -> VirtualCutReport:
    """Invoke VirtualCricutVM via canonical concepts.quality_gate.simulate_virtual_cricut facade."""
    report = quality_gate.simulate_virtual_cricut(svg_path, **kwargs)
    assert isinstance(report, VirtualCutReport), f"Expected VirtualCutReport, got {type(report).__name__}"
    for f in report.findings:
        assert isinstance(f, VirtualCutFinding), f"Expected VirtualCutFinding, got {type(f).__name__}"
    return report


# ---------------------------------------------------------------------------
# 18 Single-Defect Adversarial Torture Tests
# ---------------------------------------------------------------------------

def test_01_clean_reference_passes(tmp_dir: Path) -> None:
    """Clean 60x60 mm shadowbox sheet (cut-only AND with inset AttachedGraphic pen) -> PASS, 0 errors, 0 warns."""
    hole_d, _ = _rect_hole_d_pt(20.0, 20.0, 20.0, 20.0)
    outer_d = _outer_rect_d_pt(60.0, 60.0)
    cut_d = f"{hole_d} {outer_d}"

    cut_only = _write_svg(tmp_dir, "t01_clean_cut.svg", _wrap_svg(_cut_layer_xml("L00_Clean_Frame", cut_d)))
    r_cut = _sim(cut_only, target_w_mm=60.0, target_h_mm=60.0, expect_pen=0, strict_cut_order=True)
    assert r_cut.passed, f"Clean cut-only failed: {r_cut.findings}"
    assert r_cut.error_count == 0 and r_cut.warn_count == 0, f"Unexpected findings: {r_cut.findings}"
    assert r_cut.bytecode_op_count > 0
    assert isinstance(r_cut.to_dict(), dict)

    # Paired AttachedGraphic #000101 0.40 mm open pen crosshair inset >= 6 mm from all cut borders
    pen_d = (
        f"M {_fmt_pt(6.0)} {_fmt_pt(30.0)} L {_fmt_pt(14.0)} {_fmt_pt(30.0)} "
        f"M {_fmt_pt(10.0)} {_fmt_pt(26.0)} L {_fmt_pt(10.0)} {_fmt_pt(34.0)}"
    )
    with_pen = _write_svg(
        tmp_dir,
        "t01_clean_pen.svg",
        _wrap_svg(_pen_group_xml("L00_Clean_Frame", cut_d, pen_d, attached=True)),
    )
    r_pen = _sim(with_pen, target_w_mm=60.0, target_h_mm=60.0, expect_pen=1, strict_cut_order=True)
    assert r_pen.passed, f"Clean pen-attached sheet failed: {r_pen.findings}"
    assert r_pen.error_count == 0 and r_pen.warn_count == 0, f"Unexpected pen findings: {r_pen.findings}"


def test_02_clean_calibration_coupon_passes(tmp_dir: Path) -> None:
    """Generated 4x4 in Stage-1 Calibration Coupon (cut-only AND pen-registered) -> PASS with strict cut order."""
    cut_path = tmp_dir / "t02_coupon_cut.svg"
    pen_path = tmp_dir / "t02_coupon_pen.svg"
    generate_calibration_coupon_svg(cut_path, include_pen_registration=False)
    generate_calibration_coupon_svg(pen_path, include_pen_registration=True)

    for path, exp_pen in ((cut_path, 0), (pen_path, 1)):
        rep = _sim(
            path,
            target_w_mm=COUPON_W_MM,
            target_h_mm=COUPON_H_MM,
            expect_pen=exp_pen,
            strict_cut_order=True,
        )
        assert rep.passed, f"Calibration coupon ({path.name}) failed VM: {rep.findings}"
        assert rep.error_count == 0, f"Calibration coupon errors: {[f for f in rep.findings if f.severity == 'ERROR']}"
        codes = {f.code for f in rep.findings}
        forbidden = {
            "VM_CUT_ORDER_SEPARATE_OUTER_FIRST",
            "VM_CUT_ORDER_COMPOUND_OUTER_FIRST",
            "VM_SEAM_ON_SHARP_CORNER",
            "VM_CONFETTI_SEVERE",
            "VM_CONFETTI_WASTE",
            "VM_PEEL_NECK_FAIL",
            "VM_PEN_NIB_MISMATCH",
            "VM_PEN_COLOR_UNOFFICIAL",
            "VM_PEN_UNATTACHED",
            "VM_PEN_OFF_SHEET",
            "VM_PEN_EDGE_DRIFT_WARN",
        }
        overlap = codes & forbidden
        assert not overlap, f"Calibration coupon triggered unexpected findings {sorted(overlap)}: {rep.findings}"


def test_03_swivel_acute_fail_20deg(tmp_dir: Path) -> None:
    """20-deg hairpin spike at (30, 20) -> FAIL with VM_SWIVEL_ACUTE_FAIL (ERROR)."""
    dart_pts = _isosceles_dart_pts(30.0, 20.0, 20.0, 16.0, "up")
    hole_d, _ = _polygon_ring_d_pt(dart_pts, want_positive_area=False)
    svg_p = _write_svg(tmp_dir, "t03_acute_20.svg", _wrap_svg(_cut_layer_xml("L00_Acute20", f"{hole_d} {_outer_rect_d_pt(60, 60)}")))
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep.passed
    _assert_finding(rep, "VM_SWIVEL_ACUTE_FAIL", severity="ERROR", near_xy_mm=(30.0, 20.0), tol_mm=0.6)


def test_04_swivel_acute_warn_31deg(tmp_dir: Path) -> None:
    """31-deg chevron dart at (40, 25) -> PASS (0 errors) with VM_SWIVEL_ACUTE_WARN (WARN)."""
    dart_pts = _isosceles_dart_pts(40.0, 25.0, 31.0, 14.0, "up")
    hole_d, _ = _polygon_ring_d_pt(dart_pts, want_positive_area=False)
    svg_p = _write_svg(tmp_dir, "t04_acute_31.svg", _wrap_svg(_cut_layer_xml("L00_Acute31", f"{hole_d} {_outer_rect_d_pt(60, 60)}")))
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert rep.passed and rep.error_count == 0, f"31-deg warn should not fail: {rep.findings}"
    _assert_finding(rep, "VM_SWIVEL_ACUTE_WARN", severity="WARN", near_xy_mm=(40.0, 25.0), tol_mm=0.6)


def test_05_seam_on_sharp_corner(tmp_dir: Path) -> None:
    """M..Z plunge/closure seam directly on 45-deg corner (30, 20) -> VM_SEAM_ON_SHARP_CORNER (WARN)."""
    # Directly start M at the 45-deg apex (30.0, 20.0) instead of mid-edge; negative area traversal
    p0 = (30.0, 20.0)
    half_rad = math.radians(22.5)
    h = 14.0 * math.cos(half_rad)
    hb = 14.0 * math.sin(half_rad)
    p1 = (30.0 - hb, 20.0 + h)
    p2 = (30.0 + hb, 20.0 + h)
    hole_d = (
        f"M {_fmt_pt(p0[0])} {_fmt_pt(p0[1])} "
        f"L {_fmt_pt(p1[0])} {_fmt_pt(p1[1])} "
        f"L {_fmt_pt(p2[0])} {_fmt_pt(p2[1])} Z"
    )
    svg_p = _write_svg(tmp_dir, "t05_corner_seam.svg", _wrap_svg(_cut_layer_xml("L00_Seam", f"{hole_d} {_outer_rect_d_pt(60, 60)}")))
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    _assert_finding(rep, "VM_SEAM_ON_SHARP_CORNER", severity="WARN", near_xy_mm=(30.0, 20.0), tol_mm=0.6)


def test_06_tight_drag_loop_spiral(tmp_dir: Path) -> None:
    """Closed R=0.22 mm cubic circle at (25, 25) -> FAIL with VM_DRAG_LOOP_TIGHT (ERROR)."""
    hole_d, _ = _circle_ring_d_pt(25.0, 25.0, 0.22, want_positive_area=False)
    svg_p = _write_svg(tmp_dir, "t06_tight_loop.svg", _wrap_svg(_cut_layer_xml("L00_TightLoop", f"{hole_d} {_outer_rect_d_pt(60, 60)}")))
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep.passed
    _assert_finding(rep, "VM_DRAG_LOOP_TIGHT", severity="ERROR", near_xy_mm=(25.0, 25.0), tol_mm=0.6)


def test_07_micro_stab_segment(tmp_dir: Path) -> None:
    """Sub-0.25 mm cut primitive (0.12 mm micro-stab along hole edge) -> FAIL with VM_MICRO_STAB (ERROR)."""
    # Negative-area 20x20 hole [20..40] with an explicit 0.12 mm micro-segment at (25.0, 40.0) -> (25.12, 40.0)
    hole_d = (
        f"M {_fmt_pt(30.0)} {_fmt_pt(40.0)} "
        f"L {_fmt_pt(40.0)} {_fmt_pt(40.0)} "
        f"L {_fmt_pt(40.0)} {_fmt_pt(20.0)} "
        f"L {_fmt_pt(20.0)} {_fmt_pt(20.0)} "
        f"L {_fmt_pt(20.0)} {_fmt_pt(40.0)} "
        f"L {_fmt_pt(25.0)} {_fmt_pt(40.0)} "
        f"L {_fmt_pt(25.12)} {_fmt_pt(40.0)} Z"
    )
    svg_p = _write_svg(tmp_dir, "t07_micro_stab.svg", _wrap_svg(_cut_layer_xml("L00_MicroStab", f"{hole_d} {_outer_rect_d_pt(60, 60)}")))
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep.passed
    _assert_finding(rep, "VM_MICRO_STAB", severity="ERROR")


def test_08_zero_length_segment(tmp_dir: Path) -> None:
    """Redundant zero-length L segment at (20, 20) -> FAIL with VM_ZERO_LENGTH_SEG (ERROR)."""
    hole_d = (
        f"M {_fmt_pt(30.0)} {_fmt_pt(40.0)} "
        f"L {_fmt_pt(40.0)} {_fmt_pt(40.0)} "
        f"L {_fmt_pt(40.0)} {_fmt_pt(20.0)} "
        f"L {_fmt_pt(20.0)} {_fmt_pt(20.0)} "
        f"L {_fmt_pt(20.0)} {_fmt_pt(20.0)} "
        f"L {_fmt_pt(20.0)} {_fmt_pt(40.0)} Z"
    )
    svg_p = _write_svg(tmp_dir, "t08_zero_seg.svg", _wrap_svg(_cut_layer_xml("L00_ZeroSeg", f"{hole_d} {_outer_rect_d_pt(60, 60)}")))
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep.passed
    _assert_finding(rep, "VM_ZERO_LENGTH_SEG", severity="ERROR", near_xy_mm=(20.0, 20.0), tol_mm=0.6)


def test_09_open_cut_subpath_vs_open_pen_draw(tmp_dir: Path) -> None:
    """Unclosed Basic Cut path (10 mm gap) -> FAIL VM_OPEN_CUT_SUBPATH; open Pen Draw path -> EXEMPT/PASS."""
    open_cut_d = (
        f"M {_fmt_pt(20.0)} {_fmt_pt(20.0)} "
        f"L {_fmt_pt(40.0)} {_fmt_pt(20.0)} "
        f"L {_fmt_pt(40.0)} {_fmt_pt(40.0)} "
        f"L {_fmt_pt(20.0)} {_fmt_pt(40.0)} "
        f"L {_fmt_pt(20.0)} {_fmt_pt(30.0)}"
    )
    svg_cut = _write_svg(tmp_dir, "t09_open_cut.svg", _wrap_svg(_cut_layer_xml("L00_OpenCut", f"{open_cut_d} {_outer_rect_d_pt(60, 60)}")))
    rep_cut = _sim(svg_cut, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep_cut.passed
    _assert_finding(rep_cut, "VM_OPEN_CUT_SUBPATH", severity="ERROR")

    # Open Pen Draw line (no Z) inside valid AttachedGraphic -> strictly exempt and PASS
    pen_open_d = f"M {_fmt_pt(10.0)} {_fmt_pt(30.0)} L {_fmt_pt(50.0)} {_fmt_pt(30.0)}"
    svg_pen = _write_svg(
        tmp_dir,
        "t09_open_pen.svg",
        _wrap_svg(_pen_group_xml("L00_OpenPen", _outer_rect_d_pt(60, 60), pen_open_d, attached=True)),
    )
    rep_pen = _sim(svg_pen, target_w_mm=60.0, target_h_mm=60.0, expect_pen=1)
    assert rep_pen.passed and rep_pen.error_count == 0, f"Open pen stroke wrongly failed: {rep_pen.findings}"
    assert not _find_by_code(rep_pen, "VM_OPEN_CUT_SUBPATH")


def test_10_cut_order_separate_path_outer_first(tmp_dir: Path) -> None:
    """Separate <path> elements cutting outer perimeter BEFORE inner hole -> FAIL VM_CUT_ORDER_SEPARATE_OUTER_FIRST."""
    outer_d = _outer_rect_d_pt(60.0, 60.0)
    hole_d, _ = _rect_hole_d_pt(20.0, 20.0, 20.0, 20.0)
    body = (
        '  <g id="L00_SepOuterFirst">\n'
        f'    <path fill="#F6F1E3" fill-rule="nonzero" d="{outer_d}" '
        f'cricut:layerName="{_cricut_attr_val("L00_Outer")}" cricut:layerOutputType="{_cricut_attr_val("Cut")}"/>\n'
        f'    <path fill="#F6F1E3" fill-rule="nonzero" d="{hole_d}" '
        f'cricut:layerName="{_cricut_attr_val("L00_Inner")}" cricut:layerOutputType="{_cricut_attr_val("Cut")}"/>\n'
        "  </g>"
    )
    svg_p = _write_svg(tmp_dir, "t10_sep_outer_first.svg", _wrap_svg(body))
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep.passed
    _assert_finding(rep, "VM_CUT_ORDER_SEPARATE_OUTER_FIRST", severity="ERROR")


def test_11_cut_order_compound_outer_first(tmp_dir: Path) -> None:
    """Compound <path> outer-before-inner -> WARN by default, ERROR under strict_cut_order=True."""
    outer_d = _outer_rect_d_pt(60.0, 60.0)
    hole_d, _ = _rect_hole_d_pt(20.0, 20.0, 20.0, 20.0)
    svg_p = _write_svg(
        tmp_dir,
        "t11_comp_outer_first.svg",
        _wrap_svg(_cut_layer_xml("L00_CompOuterFirst", f"{outer_d} {hole_d}")),
    )
    rep_warn = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0, strict_cut_order=False)
    _assert_finding(rep_warn, "VM_CUT_ORDER_COMPOUND_OUTER_FIRST", severity="WARN")

    rep_strict = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0, strict_cut_order=True)
    assert not rep_strict.passed
    _assert_finding(rep_strict, "VM_CUT_ORDER_COMPOUND_OUTER_FIRST", severity="ERROR")


def test_12_double_cut_overlapping_kerf(tmp_dir: Path) -> None:
    """Two parallel cuts 0.10 mm apart over 12 mm run -> FAIL VM_KERF_DOUBLE_CUT (ERROR)."""
    h1, _ = _rect_hole_d_pt(15.0, 20.0, 12.0, 12.0)
    h2, _ = _rect_hole_d_pt(27.10, 20.0, 12.0, 12.0)
    svg_p = _write_svg(
        tmp_dir,
        "t12_double_cut.svg",
        _wrap_svg(_cut_layer_xml("L00_DoubleCut", f"{h1} {h2} {_outer_rect_d_pt(60, 60)}")),
    )
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep.passed
    _assert_finding(rep, "VM_KERF_DOUBLE_CUT", severity="ERROR")


def test_13_confetti_severe_and_pinhole_exempt(tmp_dir: Path) -> None:
    """1.8 mm corner registration pinhole -> EXEMPT/PASS; center 0.7x0.7 mm chad -> FAIL VM_CONFETTI_SEVERE."""
    pin_d, _ = _circle_ring_d_pt(4.0, 4.0, 0.90, want_positive_area=False)
    # Part A: Corner registration pinhole alone must PASS cleanly
    svg_pin_only = _write_svg(
        tmp_dir,
        "t13_pinhole_only.svg",
        _wrap_svg(_cut_layer_xml("L00_PinholeOnly", f"{pin_d} {_outer_rect_d_pt(60, 60)}")),
    )
    rep_pin = _sim(svg_pin_only, target_w_mm=60.0, target_h_mm=60.0)
    assert rep_pin.passed and rep_pin.error_count == 0, f"Valid 1.8 mm pinhole wrongly failed: {rep_pin.findings}"
    assert not _find_by_code(rep_pin, "VM_CONFETTI_SEVERE")
    assert not _find_by_code(rep_pin, "VM_CONFETTI_WASTE")

    # Part B: Add center 0.7x0.7 mm (0.49 mm^2) confetti chad at (30, 30) -> FAIL only at center
    chad_d, _ = _rect_hole_d_pt(29.65, 29.65, 0.70, 0.70)
    svg_both = _write_svg(
        tmp_dir,
        "t13_confetti_and_pinhole.svg",
        _wrap_svg(_cut_layer_xml("L00_Confetti", f"{pin_d} {chad_d} {_outer_rect_d_pt(60, 60)}")),
    )
    rep_both = _sim(svg_both, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep_both.passed
    _assert_finding(rep_both, "VM_CONFETTI_SEVERE", severity="ERROR", near_xy_mm=(30.0, 30.0), tol_mm=0.75)
    # Confirm corner pinhole was NOT flagged as confetti
    for f in _find_by_code(rep_both, "VM_CONFETTI_SEVERE") + _find_by_code(rep_both, "VM_CONFETTI_WASTE"):
        if f.x_mm is not None and f.y_mm is not None:
            assert math.hypot(float(f.x_mm) - 4.0, float(f.y_mm) - 4.0) > 5.0, f"Corner pinhole wrongly flagged: {f}"


def test_14_sliver_hazard(tmp_dir: Path) -> None:
    """0.40 x 8.0 mm interior razor slot (3.20 mm^2, non-confetti) -> FAIL VM_SLIVER_HAZARD (ERROR)."""
    slit_d, _ = _rect_hole_d_pt(29.80, 26.0, 0.40, 8.0)
    svg_p = _write_svg(
        tmp_dir,
        "t14_sliver.svg",
        _wrap_svg(_cut_layer_xml("L00_Sliver", f"{slit_d} {_outer_rect_d_pt(60, 60)}")),
    )
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep.passed
    _assert_finding(rep, "VM_SLIVER_HAZARD", severity="ERROR")


def test_15_peel_neck_fracture_070mm(tmp_dir: Path) -> None:
    """0.70 mm cardstock bridge between two interior windows -> FAIL VM_PEEL_NECK_FAIL (ERROR)."""
    h1, _ = _rect_hole_d_pt(14.0, 21.0, 14.0, 18.0)
    h2, _ = _rect_hole_d_pt(28.70, 21.0, 14.0, 18.0)
    svg_p = _write_svg(
        tmp_dir,
        "t15_peel_neck.svg",
        _wrap_svg(_cut_layer_xml("L00_PeelNeck", f"{h1} {h2} {_outer_rect_d_pt(60, 60)}")),
    )
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep.passed
    _assert_finding(rep, "VM_PEEL_NECK_FAIL", severity="ERROR")


def test_16_evenodd_same_winding_trap(tmp_dir: Path) -> None:
    """fill-rule='evenodd' with same-sign outer & inner winding -> FAIL VM_WINDING_EVENODD_TRAP (ERROR)."""
    hole_same_sign, _ = _polygon_ring_d_pt(
        [(20.0, 20.0), (40.0, 20.0), (40.0, 40.0), (20.0, 40.0)],
        want_positive_area=True,
    )
    outer_pos = _outer_rect_d_pt(60.0, 60.0, want_positive_area=True)
    svg_p = _write_svg(
        tmp_dir,
        "t16_evenodd_trap.svg",
        _wrap_svg(_cut_layer_xml("L00_EvenOdd", f"{hole_same_sign} {outer_pos}", fill_rule="evenodd")),
    )
    rep = _sim(svg_p, target_w_mm=60.0, target_h_mm=60.0)
    assert not rep.passed
    _assert_finding(rep, "VM_WINDING_EVENODD_TRAP", severity="ERROR")


def test_17_design_space_traps_and_pen_contracts(tmp_dir: Path) -> None:
    """Bad pen nibs (0.349/0.501 mm), unofficial hex, unattached pen, clipPath, mat scatter, & pen edge drift."""
    outer_d = _outer_rect_d_pt(60.0, 60.0)
    pen_center = f"M {_fmt_pt(15.0)} {_fmt_pt(30.0)} L {_fmt_pt(45.0)} {_fmt_pt(30.0)}"

    # (a) Non-0.40 mm nib widths (0.99 -> 0.349 mm, 1.42 -> 0.501 mm) -> VM_PEN_NIB_MISMATCH
    for bad_sw, tag in (("0.99", "thin"), ("1.42", "thick")):
        svg_nib = _write_svg(
            tmp_dir,
            f"t17_nib_{tag}.svg",
            _wrap_svg(_pen_group_xml("L00_BadNib", outer_d, pen_center, stroke_width=bad_sw, attached=True)),
        )
        rep_nib = _sim(svg_nib, target_w_mm=60.0, target_h_mm=60.0, expect_pen=1)
        assert not rep_nib.passed
        _assert_finding(rep_nib, "VM_PEN_NIB_MISMATCH", severity="ERROR")

    # (b) Unofficial non-catalog hex #123456 -> VM_PEN_COLOR_UNOFFICIAL
    svg_col = _write_svg(
        tmp_dir,
        "t17_bad_color.svg",
        _wrap_svg(_pen_group_xml("L00_BadColor", outer_d, pen_center, pen_hex="#123456", attached=True)),
    )
    rep_col = _sim(svg_col, target_w_mm=60.0, target_h_mm=60.0, expect_pen=1)
    assert not rep_col.passed
    _assert_finding(rep_col, "VM_PEN_COLOR_UNOFFICIAL", severity="ERROR")

    # (c) Unmerged <path> siblings + <clipPath> + unattached bad pen -> all 5 contract errors
    box_a, _ = _polygon_ring_d_pt([(2.0, 2.0), (26.0, 2.0), (26.0, 58.0), (2.0, 58.0)], want_positive_area=True)
    box_b, _ = _polygon_ring_d_pt([(34.0, 2.0), (58.0, 2.0), (58.0, 58.0), (34.0, 58.0)], want_positive_area=True)
    scatter_body = (
        '  <g id="L00_Scatter_Cut">\n'
        f'    <path fill="#F6F1E3" fill-rule="nonzero" d="{box_a}" '
        f'cricut:layerName="{_cricut_attr_val("L00_A")}" cricut:layerOutputType="{_cricut_attr_val("Cut")}"/>\n'
        f'    <path fill="#F6F1E3" fill-rule="nonzero" d="{box_b}" '
        f'cricut:layerName="{_cricut_attr_val("L00_B")}" cricut:layerOutputType="{_cricut_attr_val("Cut")}"/>\n'
        "  </g>\n"
        '  <g id="L00_Scatter_Pen_123456" data-operation="draw" data-host-layer="L00_Scatter_Cut">\n'
        f'    <path fill="none" stroke="#123456" stroke-width="2.00" d="{pen_center}" '
        f'cricut:layerName="{_cricut_attr_val("L00_Scatter_Pen_123456")}" '
        f'cricut:layerOutputType="{_cricut_attr_val("Draw")}"/>\n'
        "  </g>"
    )
    clip_defs = '<defs><clipPath id="badClip"><rect x="0" y="0" width="100" height="100"/></clipPath></defs>'
    svg_combo = _write_svg(tmp_dir, "t17_combo_traps.svg", _wrap_svg(scatter_body, extra_defs=clip_defs))
    rep_combo = _sim(svg_combo, target_w_mm=60.0, target_h_mm=60.0, allow_multipiece_layers=[0])
    assert not rep_combo.passed
    for code in (
        "VM_MAT_SCATTER_RISK",
        "VM_UNSUPPORTED_SVG_TRAP",
        "VM_PEN_NIB_MISMATCH",
        "VM_PEN_COLOR_UNOFFICIAL",
        "VM_PEN_UNATTACHED",
    ):
        _assert_finding(rep_combo, code, severity="ERROR")

    # (d) Valid attached #000101 0.40 mm pen line 0.20 mm from cut border -> VM_PEN_EDGE_DRIFT_WARN
    pen_edge_d = f"M {_fmt_pt(10.0)} {_fmt_pt(0.20)} L {_fmt_pt(50.0)} {_fmt_pt(0.20)}"
    svg_drift = _write_svg(
        tmp_dir,
        "t17_pen_drift.svg",
        _wrap_svg(_pen_group_xml("L00_PenDrift", outer_d, pen_edge_d, attached=True)),
    )
    rep_drift = _sim(svg_drift, target_w_mm=60.0, target_h_mm=60.0, expect_pen=1)
    _assert_finding(rep_drift, "VM_PEN_EDGE_DRIFT_WARN", severity="WARN")


def test_18_envelope_exceeded_headroom_and_wasm_parity(tmp_dir: Path) -> None:
    """Oversized 220x280 mm envelope -> VM_ENVELOPE_EXCEEDED; tight 593.9 pt mat -> VM_WASM_MAT_HEADROOM_TIGHT."""
    # (a) Exceeds Joy Xtra 208.13 x 271.63 mm cut envelope
    big_d = _outer_rect_d_pt(220.0, 280.0)
    svg_big = _write_svg(
        tmp_dir,
        "t18_oversized.svg",
        _wrap_svg(_cut_layer_xml("L00_Oversized", big_d), w_mm=220.0, h_mm=280.0),
    )
    rep_big = _sim(svg_big, target_w_mm=220.0, target_h_mm=280.0)
    assert not rep_big.passed
    _assert_finding(rep_big, "VM_ENVELOPE_EXCEEDED", severity="ERROR")

    # (b) Mocked CriCanvas.wasm row with 593.9 pt roller headroom pinch (replicating aes_11)
    clean_d = _outer_rect_d_pt(127.0, 177.8)
    svg_tight = _write_svg(
        tmp_dir,
        "t18_headroom.svg",
        _wrap_svg(_cut_layer_xml("L00_TightPack", clean_d), w_mm=127.0, h_mm=177.8),
    )
    tight_wasm_row = {
        "pass": True,
        "scale_err_mm": 0.0,
        "layers": 1,
        "mats": 1,
        "mat_items": 1,
        "ghost_layer_count": 0,
        "pen": 0,
        "pen_paired": 0,
        "pen_attached_on_mat": 0,
        "malformed_pen": 0,
        "geom_w_pt": round(127.0 * PT_PER_MM, 2),
        "geom_h_pt": round(177.8 * PT_PER_MM, 2),
        "max_mat_w_pt": 593.9,
        "max_mat_h_pt": 718.3,
        "native_validation_errors": [],
    }
    rep_tight = _sim(svg_tight, target_w_mm=127.0, target_h_mm=177.8, wasm_row=tight_wasm_row)
    _assert_finding(rep_tight, "VM_WASM_MAT_HEADROOM_TIGHT", severity="WARN")

    # (c) Mocked failing CriCanvas.wasm parity row catches dropped layer & scale drift
    bad_wasm_row = {
        "pass": False,
        "scale_err_mm": 0.42,
        "layers": 0,
        "mats": 0,
        "mat_items": 0,
        "ghost_layer_count": 1,
        "pen": 0,
        "pen_paired": 0,
        "pen_attached_on_mat": 0,
        "malformed_pen": 0,
        "geom_w_pt": 0.0,
        "geom_h_pt": 0.0,
    }
    rep_bad_wasm = _sim(svg_tight, target_w_mm=127.0, target_h_mm=177.8, wasm_row=bad_wasm_row)
    assert not rep_bad_wasm.passed
    _assert_finding(rep_bad_wasm, "VM_WASM_FAILED", severity="ERROR")
    _assert_finding(rep_bad_wasm, "VM_WASM_SCALE_ERR", severity="ERROR")
    _assert_finding(rep_bad_wasm, "VM_WASM_LAYER_DROPPED", severity="ERROR")


def test_19_monochrome_led_svg_visibility_and_mat_packing(tmp_dir: Path) -> None:
    """Monochrome LED stacks never emit blank identical-fill zero-stroke SVGs (5x7 ramp + 4x4 hairline)."""
    ppm = 5.0
    # 5x7 (127 x 177.8 mm, fit_normal == 1) -> distinct warm-ivory backlit fill ramp (#FAF7F0 -> #9B8056)
    w57, h57 = 127.0, 177.8
    W57, H57 = int(round(w57 * ppm)), int(round(h57 * ppm))
    m0 = np.ones((H57, W57), dtype=bool)
    m1 = np.ones((H57, W57), dtype=bool)
    m1[100:H57 - 100, 90:W57 - 90] = False
    m2 = np.ones((H57, W57), dtype=bool)
    m2[60:H57 - 60, 55:W57 - 55] = False
    svg_57 = tmp_dir / "t19_led_5x7.svg"
    cricut_exporter.compile_svg(
        [m0, m1, m2],
        ["#FAF7F0", "#FAF7F0", "#FAF7F0"],
        ["L00_Base_Warm_Ivory", "L01_LED_Warm_Ivory", "L02_LED_Warm_Ivory"],
        ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"],
        [],
        ppm,
        w57,
        h57,
        tmp_dir / "t19_led_5x7_raw.svg",
        svg_57,
    )
    root_57 = ET.fromstring(svg_57.read_text(encoding="utf-8"))
    paths_57 = [el for el in root_57.iter() if el.tag.endswith("path")]
    fills_57 = [el.attrib.get("fill", "").upper() for el in paths_57]
    orig_fills_57 = [
        el.attrib.get(f"{{{CRICUT_SVG_NS}}}layerFillColorOriginal", "").strip("'\"").upper()
        for el in paths_57
    ]
    assert len(paths_57) == 3, f"Expected 3 cut paths in 5x7 LED SVG, got {len(paths_57)}"
    assert fills_57[0] == "#FAF7F0" and fills_57[-1] == "#9B8056", f"Unexpected 5x7 LED ramp endpoints: {fills_57}"
    assert len(set(fills_57)) == 3, f"5x7 LED SVG must not emit identical blank fills: {fills_57}"
    assert orig_fills_57 == fills_57, f"cricut:layerFillColorOriginal out of sync with fill: {orig_fills_57} vs {fills_57}"
    wasm_57 = run_wasm_single(str(svg_57), expect_pen=0, target_w_mm=w57, target_h_mm=h57)
    assert wasm_57.get("pass") is True and float(wasm_57.get("scale_err_mm", 99.0)) <= 0.05, f"5x7 LED WASM failed: {wasm_57}"
    assert int(wasm_57.get("mats", 0)) == 3 and int(wasm_57.get("pen", -1)) == 0 and int(wasm_57.get("mfg_draw_packages", -1)) == 0
    rep_57 = _sim(svg_57, target_w_mm=w57, target_h_mm=h57, expect_pen=0, wasm_row=wasm_57)
    assert rep_57.passed and rep_57.error_count == 0, f"5x7 LED VM failed: {rep_57.findings}"

    # 4x4 (101.6 x 101.6 mm, fit_normal == 4) -> preserves uniform #FAF7F0 fill for 4-up mat packing + hairline stroke
    w44, h44 = 101.6, 101.6
    W44, H44 = int(round(w44 * ppm)), int(round(h44 * ppm))
    c0 = np.ones((H44, W44), dtype=bool)
    c1 = np.ones((H44, W44), dtype=bool)
    c1[75:H44 - 75, 75:W44 - 75] = False
    c2 = np.ones((H44, W44), dtype=bool)
    c2[50:H44 - 50, 50:W44 - 50] = False
    svg_44 = tmp_dir / "t19_led_4x4.svg"
    cricut_exporter.compile_svg(
        [c0, c1, c2],
        ["#FAF7F0", "#FAF7F0", "#FAF7F0"],
        ["L00_Base_Warm_Ivory", "L01_LED_Warm_Ivory", "L02_LED_Warm_Ivory"],
        ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"],
        [],
        ppm,
        w44,
        h44,
        tmp_dir / "t19_led_4x4_raw.svg",
        svg_44,
    )
    root_44 = ET.fromstring(svg_44.read_text(encoding="utf-8"))
    paths_44 = [el for el in root_44.iter() if el.tag.endswith("path")]
    fills_44 = [el.attrib.get("fill", "").upper() for el in paths_44]
    strokes_44 = [el.attrib.get("stroke", "").upper() for el in paths_44]
    assert fills_44 == ["#FAF7F0", "#FAF7F0", "#FAF7F0"], f"4x4 LED SVG must preserve uniform fill for mat packing: {fills_44}"
    assert all(s == "#9C8E75" for s in strokes_44), f"4x4 LED SVG must carry hairline preview stroke: {strokes_44}"
    wasm_44 = run_wasm_single(str(svg_44), expect_pen=0, target_w_mm=w44, target_h_mm=h44)
    assert wasm_44.get("pass") is True and float(wasm_44.get("scale_err_mm", 99.0)) <= 0.05, f"4x4 LED WASM failed: {wasm_44}"
    assert int(wasm_44.get("mats", 0)) == 1, f"4x4 3-layer monochrome LED should pack onto 1 mat, got {wasm_44.get('mats')}"
    assert int(wasm_44.get("pen", -1)) == 0 and int(wasm_44.get("mfg_draw_packages", -1)) == 0
    rep_44 = _sim(svg_44, target_w_mm=w44, target_h_mm=h44, expect_pen=0, wasm_row=wasm_44)
    assert rep_44.passed and rep_44.error_count == 0, f"4x4 LED VM failed: {rep_44.findings}"

    # Contact sheet uses dark charcoal backdrop (42, 46, 54) for high-luminance (L* > 85) cardstock cutouts
    cs_path = tmp_dir / "t19_led_contact_sheet.png"
    render_layer_contact_sheet([m0, m1], ["#FAF7F0", "#FAF7F0"], ["BASE_SHEET", "FOAM_TAPE"], cs_path)
    cs_arr = np.array(Image.open(cs_path).convert("RGB"))
    dark_px = int(np.all(cs_arr == np.array([42, 46, 54], dtype=np.uint8), axis=2).sum())
    assert dark_px > 500, f"Expected dark charcoal backdrop in L*>85 contact sheet void, got {dark_px} px"


TORTURE_TESTS: Tuple[Tuple[str, Callable[[Path], None]], ...] = (
    ("01_clean_reference_passes", test_01_clean_reference_passes),
    ("02_clean_calibration_coupon_passes", test_02_clean_calibration_coupon_passes),
    ("03_swivel_acute_fail_20deg", test_03_swivel_acute_fail_20deg),
    ("04_swivel_acute_warn_31deg", test_04_swivel_acute_warn_31deg),
    ("05_seam_on_sharp_corner", test_05_seam_on_sharp_corner),
    ("06_tight_drag_loop_spiral", test_06_tight_drag_loop_spiral),
    ("07_micro_stab_segment", test_07_micro_stab_segment),
    ("08_zero_length_segment", test_08_zero_length_segment),
    ("09_open_cut_subpath_vs_open_pen_draw", test_09_open_cut_subpath_vs_open_pen_draw),
    ("10_cut_order_separate_path_outer_first", test_10_cut_order_separate_path_outer_first),
    ("11_cut_order_compound_outer_first", test_11_cut_order_compound_outer_first),
    ("12_double_cut_overlapping_kerf", test_12_double_cut_overlapping_kerf),
    ("13_confetti_severe_and_pinhole_exempt", test_13_confetti_severe_and_pinhole_exempt),
    ("14_sliver_hazard", test_14_sliver_hazard),
    ("15_peel_neck_fracture_070mm", test_15_peel_neck_fracture_070mm),
    ("16_evenodd_same_winding_trap", test_16_evenodd_same_winding_trap),
    ("17_design_space_traps_and_pen_contracts", test_17_design_space_traps_and_pen_contracts),
    ("18_envelope_exceeded_headroom_and_wasm_parity", test_18_envelope_exceeded_headroom_and_wasm_parity),
    ("19_monochrome_led_svg_visibility_and_mat_packing", test_19_monochrome_led_svg_visibility_and_mat_packing),
)


def run_torture_suite() -> Tuple[int, int, List[Dict[str, Any]]]:
    """Execute all 18 single-defect adversarial torture tests in an isolated TemporaryDirectory."""
    passed = 0
    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="virtual_cricut_vm_") as td:
        tmp_dir = Path(td)
        for name, fn in TORTURE_TESTS:
            t0 = time.perf_counter()
            try:
                fn(tmp_dir)
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                passed += 1
                results.append({"name": name, "status": "PASS", "elapsed_ms": dt_ms, "error": None})
                print(f"  [PASS] {name:46s} ({dt_ms:6.1f} ms)")
            except Exception as exc:
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                results.append({"name": name, "status": "FAIL", "elapsed_ms": dt_ms, "error": str(exc)})
                print(f"  [FAIL] {name:46s} ({dt_ms:6.1f} ms) -> {exc}")
    return passed, len(TORTURE_TESTS), results


# ---------------------------------------------------------------------------
# 15-Champion + Pen-Fixture Regression Sweep
# ---------------------------------------------------------------------------

def _discover_champions_from_results_jsons(
    results_paths: Sequence[Path],
    projects_dir: Path,
) -> List[Path]:
    """Resolve project directories listed in five_prompt/diverse_stress/aesthetic_experiment results JSONs."""
    seen = set()
    dirs: List[Path] = []
    for rp in results_paths:
        if not rp.is_file():
            continue
        payload = json.loads(rp.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("results", [])
        for row in rows:
            if not isinstance(row, dict):
                continue
            pid = str(row.get("project_id") or "").strip()
            if not pid or pid in seen:
                continue
            pdir = projects_dir / pid
            if (pdir / "cricut_joy_xtra.svg").is_file():
                seen.add(pid)
                dirs.append(pdir)
    return dirs


def discover_active_champions(
    projects_dir: Path = DEFAULT_PROJECTS_DIR,
    *,
    results_jsons: Optional[Sequence[Path]] = None,
    include_pen_fixtures: bool = False,
) -> List[Path]:
    """Auto-discover the 15 latest PASS champions in projects/ (or explicit results JSONs) + optional pen builds."""
    if results_jsons:
        dirs = _discover_champions_from_results_jsons(results_jsons, projects_dir)
    else:
        dirs = []
        for pfx in CHAMPION_PREFIXES:
            cands: List[Tuple[float, Path]] = []
            for d in sorted(projects_dir.glob(f"{pfx}*")):
                mf = d / "manifest.json"
                svg = d / "cricut_joy_xtra.svg"
                if not mf.is_file() or not svg.is_file():
                    continue
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if data.get("qa_overall") == "PASS":
                    cands.append((mf.stat().st_mtime, d))
            if cands:
                cands.sort(key=lambda item: item[0], reverse=True)
                dirs.append(cands[0][1])

    if include_pen_fixtures:
        seen = {d.name for d in dirs}
        pen_cands: List[Tuple[float, Path]] = []
        for mf in sorted(projects_dir.glob("*/manifest.json")):
            d = mf.parent
            if d.name in seen or not (d / "cricut_joy_xtra.svg").is_file():
                continue
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("qa_overall") == "PASS" and int(data.get("pen_layers") or 0) > 0:
                pen_cands.append((mf.stat().st_mtime, d))
        pen_cands.sort(key=lambda item: item[0], reverse=True)
        for _mt, pd in pen_cands[:5]:
            dirs.append(pd)
    return dirs


def _extract_manifest_vm_params(project_dir: Path) -> Dict[str, Any]:
    """Extract target dims, pen count, multipiece layers, and pinned banner tail from manifest.json."""
    mf = project_dir / "manifest.json"
    if not mf.is_file():
        return {"target_w_mm": None, "target_h_mm": None, "expect_pen": None, "allow_multipiece_layers": [], "pinned_tail": 0, "mode": "unknown"}
    data = json.loads(mf.read_text(encoding="utf-8"))
    spec = data.get("spec") if isinstance(data.get("spec"), dict) else {}
    mp_set = set()
    for item in (data.get("multipiece_layers") or []):
        if isinstance(item, dict) and item.get("layer_idx") is not None:
            mp_set.add(int(item["layer_idx"]))
    for sw in (data.get("swatches") or []):
        if isinstance(sw, dict) and sw.get("is_multipiece_applique") and sw.get("layer_idx") is not None:
            mp_set.add(int(sw["layer_idx"]))
    mode = str(spec.get("mode") or "unknown")
    has_text = bool(str(spec.get("custom_text") or "").strip())
    pinned_tail = 1 if (mode in ("diecut_cake_topper", "diecut_ornament") and has_text) else 0
    tw = data.get("compiled_w_mm") or spec.get("w_mm")
    th = data.get("compiled_h_mm") or spec.get("h_mm")
    return {
        "target_w_mm": float(tw) if tw is not None else None,
        "target_h_mm": float(th) if th is not None else None,
        "expect_pen": int(data.get("pen_layers") or 0),
        "allow_multipiece_layers": sorted(mp_set),
        "pinned_tail": pinned_tail,
        "mode": mode,
    }


def _summarize_finding_counts(findings: Iterable[VirtualCutFinding]) -> str:
    counts: Dict[str, int] = {}
    for f in findings:
        counts[f.code] = counts.get(f.code, 0) + 1
    if not counts:
        return "none"
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    return ", ".join(f"{k}={v}" for k, v in top)


def run_champion_sweep(
    projects_dir: Path = DEFAULT_PROJECTS_DIR,
    *,
    results_jsons: Optional[Sequence[Path]] = None,
    include_pen_fixtures: bool = False,
    use_wasm: bool = True,
    strict_cut_order: bool = False,
) -> List[Dict[str, Any]]:
    """Run VirtualCricutVM across all discovered active champions and print a fixed-width scorecard."""
    champ_dirs = discover_active_champions(
        projects_dir,
        results_jsons=results_jsons,
        include_pen_fixtures=include_pen_fixtures,
    )
    rows: List[Dict[str, Any]] = []
    hdr = f"{'#':>2s}  {'Project ID':34s} {'Mode':18s} {'Pass':4s} {'Err':>3s} {'Wrn':>4s} {'Ops':>6s} {'ms':>7s}  Top Findings"
    print("\n" + hdr)
    print("-" * len(hdr))
    for idx, pdir in enumerate(champ_dirs, start=1):
        svg_path = pdir / "cricut_joy_xtra.svg"
        params = _extract_manifest_vm_params(pdir)
        rep = _sim(
            svg_path,
            target_w_mm=params["target_w_mm"],
            target_h_mm=params["target_h_mm"],
            expect_pen=params["expect_pen"],
            wasm_audit_fn=run_wasm_single if use_wasm else None,
            allow_multipiece_layers=params["allow_multipiece_layers"],
            pinned_tail=params["pinned_tail"],
            strict_cut_order=strict_cut_order,
        )
        summary_str = _summarize_finding_counts(rep.findings)
        status_txt = "PASS" if rep.passed else "FAIL"
        print(
            f"{idx:2d}  {pdir.name[:34]:34s} {params['mode'][:18]:18s} {status_txt:4s} "
            f"{rep.error_count:3d} {rep.warn_count:4d} {rep.bytecode_op_count:6d} {rep.elapsed_ms:7.1f}  {summary_str}"
        )
        rows.append({
            "index": idx,
            "project_id": pdir.name,
            "mode": params["mode"],
            "svg_path": str(svg_path),
            "params": params,
            "report": rep.to_dict(),
        })
    n_pass = sum(1 for r in rows if r["report"]["passed"])
    print(f"\nChampion Sweep Summary: {n_pass}/{len(rows)} PASS (use_wasm={use_wasm}, strict_cut_order={strict_cut_order})")
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 18-case VirtualCricutVM adversarial torture suite and optional 15-champion regression sweep."
    )
    parser.add_argument(
        "--sweep-champions",
        "--champions",
        dest="sweep_champions",
        action="store_true",
        help="Also sweep all 15 active champions in projects/ through VirtualCricutVM.",
    )
    parser.add_argument(
        "--only-champions",
        action="store_true",
        help="Skip the 18 synthetic torture tests and run only the champion regression sweep.",
    )
    parser.add_argument(
        "--with-pen-fixtures",
        action="store_true",
        help="Include up to 5 latest PASS pen-enabled projects in the champion sweep.",
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        nargs="+",
        default=None,
        help="Optional explicit results JSON file(s) listing champion project_ids to sweep.",
    )
    parser.add_argument(
        "--projects-dir",
        type=Path,
        default=DEFAULT_PROJECTS_DIR,
        help=f"Directory containing compiled project folders (default: {DEFAULT_PROJECTS_DIR}).",
    )
    parser.add_argument(
        "--no-wasm",
        action="store_true",
        help="Run champion sweep in offline pure-Python mode without invoking CriCanvas.wasm.",
    )
    parser.add_argument(
        "--strict-cut-order",
        action="store_true",
        help="Escalate compound outer-before-inner subpaths to ERROR during champion sweep.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path for full JSON test and champion sweep telemetry.",
    )
    args = parser.parse_args(argv)

    payload: Dict[str, Any] = {}
    exit_code = 0

    if not args.only_champions:
        print("Running 18-Case VirtualCricutVM Adversarial Torture Suite...")
        n_pass, n_total, torture_rows = run_torture_suite()
        print(f"\nTorture Suite Result: {n_pass}/{n_total} PASS")
        payload["torture_suite"] = {
            "passed": n_pass,
            "total": n_total,
            "all_passed": n_pass == n_total,
            "tests": torture_rows,
        }
        if n_pass != n_total:
            exit_code = 1

    if args.sweep_champions or args.only_champions:
        champ_rows = run_champion_sweep(
            args.projects_dir,
            results_jsons=args.results_json,
            include_pen_fixtures=bool(args.with_pen_fixtures),
            use_wasm=not bool(args.no_wasm),
            strict_cut_order=bool(args.strict_cut_order),
        )
        payload["champion_sweep"] = champ_rows

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {args.json_out.resolve()}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
