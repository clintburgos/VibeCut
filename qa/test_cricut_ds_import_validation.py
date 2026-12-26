"""Acceptance & failure-injection suite for Cricut Design Space SVG import ordering, grouping & validation."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Sequence
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import JOY_XTRA_FINE_PEN_WIDTH_PT, PT_PER_MM
from concepts import cricut_exporter, quality_gate
from engine.cricut_bridge import CRICUT_SVG_NS, ensure_cricut_svg_schema
from engine.heirloom_and_inlay import inject_heirloom_l00_backplate
from qa.wasm_runner import run_wasm_single
from vendor.py.exact_frame_fit_v2 import compile_exact_scale_svg_v2
from vendor.py.svg_compiler import compile_stack_to_svg_v8
from vendor.py.svg_design_space_validator import validate_svg_design_space_import

_AUDIT_MJS = ROOT / "qa" / "wasm" / "audit_joy_xtra.mjs"


def _run_audit_mjs(svg_path: Path, *, expect_pen: int = 0, extra_args: Sequence[str] = ()) -> Dict[str, Any]:
    cmd = ["node", str(_AUDIT_MJS), "--single", str(svg_path), str(int(expect_pen)), *extra_args]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=60, check=False)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"audit_joy_xtra.mjs produced no output (rc={proc.returncode}): {proc.stderr}"
    return json.loads(lines[-1])


def _make_layered_masks(w_mm: float, h_mm: float, ppm: float = 5.0, n_layers: int = 4) -> List[np.ndarray]:
    """Generate n_layers concentric shadowbox masks (L00 solid base + L01..L{n-1} open windows)."""
    W = int(round(w_mm * ppm))
    H = int(round(h_mm * ppm))
    masks: List[np.ndarray] = [np.ones((H, W), dtype=bool)]
    for k in range(1, n_layers):
        m = np.ones((H, W), dtype=bool)
        # Increasing aperture from back to front so frames remain strong and distinct
        margin_mm = max(12.0, 28.0 - k * 4.5)
        mx = int(round(margin_mm * ppm))
        my = int(round(margin_mm * ppm))
        if my < H - my and mx < W - mx:
            m[my : H - my, mx : W - mx] = False
        masks.append(m)
    return masks


def _top_level_group_ids(svg_text: str) -> List[str]:
    root = ET.fromstring(svg_text)
    ids: List[str] = []
    for child in root:
        tag = child.tag.rsplit("}", 1)[-1].lower()
        if tag == "g":
            ids.append(child.attrib.get("id", ""))
    return ids


# ---------------------------------------------------------------------------
# 1. All 21 Existing hardware_gauntlet/**/*.svg Files
# ---------------------------------------------------------------------------

def test_hardware_gauntlet_21_svgs() -> None:
    svgs = sorted((ROOT / "hardware_gauntlet").rglob("*.svg"))
    assert len(svgs) == 21, f"Expected 21 SVGs in hardware_gauntlet/, found {len(svgs)}: {[p.name for p in svgs]}"

    for svg_path in svgs:
        ds_rep = validate_svg_design_space_import(svg_path, require_cricut_attrs=True)
        assert ds_rep["ok"] is True and ds_rep["error_count"] == 0, (
            f"{svg_path.name} failed validate_svg_design_space_import: {ds_rep['issues']}"
        )

        pen_count = sum(len(lyr.get("pen_ids") or []) for lyr in ds_rep.get("layers", []))
        wasm_row = _run_audit_mjs(svg_path, expect_pen=pen_count)
        assert wasm_row.get("pass") is True, f"{svg_path.name} failed audit_joy_xtra.mjs: {wasm_row}"
        assert wasm_row.get("layer_order_ok") is True, f"{svg_path.name} layer_order_ok=False: {wasm_row}"
        assert int(wasm_row.get("layer_mixing_count", 99)) == 0, f"{svg_path.name} layer mixing: {wasm_row}"
        assert float(wasm_row.get("scale_err_mm", 99.0)) <= 0.05, f"{svg_path.name} scale_err_mm: {wasm_row}"

        vm_rep = quality_gate.simulate_virtual_cricut(
            svg_path,
            expect_pen=pen_count,
            run_wasm=False,
            wasm_row=wasm_row,
        )
        assert vm_rep.error_count == 0, (
            f"{svg_path.name} failed VirtualCricutVM ({vm_rep.error_count} errors): "
            f"{[f for f in vm_rep.findings if f.severity == 'ERROR']}"
        )

    print("[PASS] 1. All 21 hardware_gauntlet/**/*.svg files pass DS validator, audit_joy_xtra.mjs, and VirtualCricutVM")


# ---------------------------------------------------------------------------
# 2. Freshly Compiled SVGs Across Key Modes & Contracts
# ---------------------------------------------------------------------------

def test_fresh_compiled_unlocked_shadowbox(tmp_dir: Path) -> None:
    w_mm, h_mm, ppm = 127.0, 177.8, 5.0
    masks = _make_layered_masks(w_mm, h_mm, ppm=ppm, n_layers=4)
    # Deliberately supply colliding raw hexes with palette_locked=False
    colors = ["#1B2A4A", "#F6F1E3", "#1D7344", "#F6F1E3"]
    names = ["L00_Base_Navy", "L01_Mid_Ivory", "L02_Hero_Pine", "L03_Greeting_Stencil_Text"]
    bondings = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE"]

    out_svg = tmp_dir / "unlocked_4l.svg"
    res = cricut_exporter.compile_svg(
        masks,
        colors,
        names,
        bondings,
        [],
        ppm,
        w_mm,
        h_mm,
        tmp_dir / "unlocked_4l_raw.svg",
        out_svg,
        palette_locked=False,
    )
    assert res["mfg"]["design_space_import"]["ok"] is True

    svg_text = out_svg.read_text(encoding="utf-8")
    dom_ids = _top_level_group_ids(svg_text)
    assert dom_ids == names, f"Expected ascending XML DOM IDs {names}, got {dom_ids}"

    ds_rep = validate_svg_design_space_import(out_svg, require_cricut_attrs=True, palette_locked=False)
    assert ds_rep["ok"] is True and ds_rep["duplicate_cut_hexes"] == {}, ds_rep

    wasm_row = _run_audit_mjs(out_svg, expect_pen=0)
    assert wasm_row["pass"] is True
    assert wasm_row["layer_order_ok"] is True
    assert wasm_row["layer_mixing_count"] == 0
    assert wasm_row["panel_layer_names"] == list(reversed(names)), wasm_row["panel_layer_names"]
    assert wasm_row["mats"] == 4, f"Expected 4 separate mats for unlocked 4-layer stack, got {wasm_row['mats']}"

    print("[PASS] 2a. Multi-layer unlocked shadowbox preserves ascending XML / descending Panel order & 0 layer mixing")


def test_fresh_compiled_palette_locked_shadowbox(tmp_dir: Path) -> None:
    w_mm, h_mm, ppm = 127.0, 177.8, 5.0
    masks = _make_layered_masks(w_mm, h_mm, ppm=ppm, n_layers=4)
    allowed = ["#C8232C", "#1D7344", "#FFFFFF"]
    # Repeat #C8232C across 2 layers while palette_locked=True
    colors = ["#1D7344", "#C8232C", "#FFFFFF", "#C8232C"]
    names = ["L00_Base_Green", "L01_Mid_Red", "L02_Hero_White", "L03_Top_Red"]
    bondings = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE"]

    out_svg = tmp_dir / "locked_4l.svg"
    res = cricut_exporter.compile_svg(
        masks,
        colors,
        names,
        bondings,
        [],
        ppm,
        w_mm,
        h_mm,
        tmp_dir / "locked_4l_raw.svg",
        out_svg,
        palette_locked=True,
    )
    assert res["mfg"]["design_space_import"]["ok"] is True

    svg_text = out_svg.read_text(encoding="utf-8")
    assert 'data-palette-locked="1"' in svg_text
    root = ET.fromstring(svg_text)
    fills = [el.attrib.get("fill", "").upper() for el in root.iter() if el.tag.endswith("path")]
    assert fills == colors, f"palette_locked=True must preserve exact swatches {colors} without 1-LSB nudging, got {fills}"

    ds_rep = validate_svg_design_space_import(out_svg, require_cricut_attrs=True, palette_locked=True)
    assert ds_rep["ok"] is True, ds_rep

    wasm_row = _run_audit_mjs(out_svg, expect_pen=0)
    assert wasm_row["pass"] is True and wasm_row["palette_locked"] is True
    assert wasm_row["layer_order_ok"] is True and wasm_row["layer_mixing_count"] == 0
    assert float(wasm_row["scale_err_mm"]) <= 0.05

    placements = [
        {"layer_idx": i, "bonding": bondings[i], "foam_area_pct": 18.0 if bondings[i] == "FOAM_TAPE" else 0.0}
        for i in range(4)
    ]
    cert_res = quality_gate.certify(
        out_svg,
        placements,
        1,
        w_mm,
        h_mm,
        4,
        0,
        wasm_audit_fn=run_wasm_single,
        masks=masks,
        ppm=ppm,
        wasm_row=wasm_row,
        colors=colors,
        palette_locked=True,
        custom_palette=allowed,
    )
    qa = cert_res["qa"]
    assert qa["overall"] == "PASS", f"QualityGate failed locked palette shadowbox: {qa}"
    assert qa["metrics"]["design_space_import"]["ok"] is True
    assert qa["metrics"]["palette_lock_violations"] == []

    print("[PASS] 2b. palette_locked=True 3-swatch shadowbox preserves exact hexes & passes DS + WASM + QualityGate")


def test_fresh_compiled_pengroup_and_heirloom_l00(tmp_dir: Path) -> None:
    w_mm, h_mm, ppm = 140.0, 190.0, 5.0
    masks = _make_layered_masks(w_mm, h_mm, ppm=ppm, n_layers=3)
    colors = ["#F6F1E3", "#9EB39B", "#1E4D3B"]
    names = ["L00_Base_Warm_Ivory", "L01_Mid_Sage", "L02_Hero_Pine"]
    bondings = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"]
    pen_draw_paths = [
        {
            "host_layer_idx": 2,
            "color": "#000101",
            "polylines_mm": [[(35.0, 12.0), (105.0, 12.0)]],
        }
    ]

    out_svg = tmp_dir / "pengroup_3l.svg"
    cricut_exporter.compile_svg(
        masks,
        colors,
        names,
        bondings,
        pen_draw_paths,
        ppm,
        w_mm,
        h_mm,
        tmp_dir / "pengroup_3l_raw.svg",
        out_svg,
    )
    svg_pen_text = out_svg.read_text(encoding="utf-8")
    cut_pos = svg_pen_text.find('id="L02_Hero_Pine_Cut"')
    pen_pos = svg_pen_text.find('id="L02_Hero_Pine_Pen_')
    assert 0 <= cut_pos < pen_pos, "Inside _PenGroup, *_Cut must precede *_Pen_* in XML"

    wasm_pen = _run_audit_mjs(out_svg, expect_pen=1)
    assert wasm_pen["pass"] is True and wasm_pen["pen_before_cut_ok"] is True
    assert wasm_pen["pen_attached_on_mat"] >= 1

    # Also test inject_heirloom_l00_backplate on L00
    aug_svg_text, heirloom_meta = inject_heirloom_l00_backplate(
        svg_pen_text,
        dedication_text="FOR MAYA 2026",
        keepsake_pocket=True,
        pen_hex="#000101",
    )
    assert heirloom_meta["applied"] is True
    l00_cut_pos = aug_svg_text.find('id="L00_Base_Warm_Ivory_Cut"')
    l00_pen_pos = aug_svg_text.find('id="L00_Base_Warm_Ivory_Pen_')
    assert 0 <= l00_cut_pos < l00_pen_pos, "Heirloom L00 *_Cut must precede *_Pen_* in XML"

    heirloom_svg = tmp_dir / "heirloom_pengroup.svg"
    heirloom_svg.write_text(aug_svg_text, encoding="utf-8")

    ds_h = validate_svg_design_space_import(heirloom_svg, require_cricut_attrs=True)
    assert ds_h["ok"] is True, ds_h

    wasm_h = _run_audit_mjs(heirloom_svg, expect_pen=2)
    assert wasm_h["pass"] is True and wasm_h["pen_before_cut_ok"] is True
    assert wasm_h["pen_attached_on_mat"] == 2
    assert wasm_h["layer_order_ok"] is True

    vm_h = quality_gate.simulate_virtual_cricut(
        heirloom_svg,
        target_w_mm=w_mm,
        target_h_mm=h_mm,
        expect_pen=2,
        run_wasm=False,
        wasm_row=wasm_h,
    )
    assert vm_h.error_count == 0, [f for f in vm_h.findings if f.severity == "ERROR"]

    print("[PASS] 2c. _PenGroup + Heirloom L00 backplate emit *_Cut before *_Pen_* and attach on same mat")


def test_fresh_compiled_extra_cut_paths_sequential_ids(tmp_dir: Path) -> None:
    w_mm, h_mm, ppm = 127.0, 177.8, 5.0
    masks = _make_layered_masks(w_mm, h_mm, ppm=ppm, n_layers=3)
    colors = ["#F6F1E3", "#9EB39B", "#1E4D3B"]
    names = ["L00_Base_Ivory", "L01_Mid_Sage", "L02_Top_Pine"]

    w_pt = w_mm * PT_PER_MM
    h_pt = h_mm * PT_PER_MM
    gusset_d = f"M 20.0 20.0 L 90.0 20.0 L 90.0 70.0 L 20.0 70.0 Z"
    extra_cut = f'  <g id="T6_Gusset_Left"><path fill="#D8C7A8" fill-rule="nonzero" d="{gusset_d}"/></g>'

    out_svg = tmp_dir / "extra_cut_t6.svg"
    compile_stack_to_svg_v8(
        masks,
        colors,
        names,
        ppm,
        str(out_svg),
        extra_cut_paths=[extra_cut],
        pack_same_color_mats=False,
        target_w_mm=w_mm,
        target_h_mm=h_mm,
    )
    svg_text = out_svg.read_text(encoding="utf-8")
    dom_ids = _top_level_group_ids(svg_text)
    assert len(dom_ids) == 4, dom_ids
    assert dom_ids[:3] == names
    assert dom_ids[3].startswith("L03_"), f"extra_cut_paths must get sequential L03_ ID, got {dom_ids}"

    ds_rep = validate_svg_design_space_import(out_svg, require_cricut_attrs=True)
    assert ds_rep["ok"] is True, ds_rep
    wasm_row = _run_audit_mjs(out_svg, expect_pen=0)
    assert wasm_row["pass"] is True and wasm_row["layer_order_ok"] is True
    assert wasm_row["panel_layer_names"] == list(reversed(dom_ids))

    # Also verify compile_exact_scale_svg_v2 rescales cleanly with sequential IDs
    stack_res = {
        "masks": masks,
        "colors": colors,
        "layer_names": names,
        "ppm": ppm,
        "bondings": ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"],
        "palette_locked": False,
    }
    exact_svg = tmp_dir / "exact_v2.svg"
    compile_exact_scale_svg_v2(stack_res, str(exact_svg), w_mm, h_mm)
    ds_ex = validate_svg_design_space_import(exact_svg, require_cricut_attrs=True)
    assert ds_ex["ok"] is True, ds_ex

    print("[PASS] 2d. extra_cut_paths / T6 gussets receive sequential L{N:02d}_ IDs and compile_exact_scale_svg_v2 passes")


def test_fresh_compiled_4x4_compact_monochrome_led(tmp_dir: Path) -> None:
    w44, h44, ppm = 101.6, 101.6, 5.0
    masks = _make_layered_masks(w44, h44, ppm=ppm, n_layers=3)
    colors = ["#FAF7F0", "#FAF7F0", "#FAF7F0"]
    names = ["L00_Base_Warm_Ivory", "L01_LED_Warm_Ivory", "L02_LED_Warm_Ivory"]
    bondings = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"]

    out_svg = tmp_dir / "led_4x4_mono.svg"
    cricut_exporter.compile_svg(
        masks,
        colors,
        names,
        bondings,
        [],
        ppm,
        w44,
        h44,
        tmp_dir / "led_4x4_mono_raw.svg",
        out_svg,
        palette_locked=False,
    )
    ds_rep = validate_svg_design_space_import(out_svg, require_cricut_attrs=True, palette_locked=False)
    assert ds_rep["ok"] is True, ds_rep

    wasm_row = _run_audit_mjs(out_svg, expect_pen=0, extra_args=[f"{w44:.3f}", f"{h44:.3f}"])
    assert wasm_row["pass"] is True
    assert wasm_row["is_compact_mono"] is True
    assert wasm_row["mats"] == 1, f"4x4 3-layer monochrome LED must pack onto 1 mat, got {wasm_row['mats']}"
    assert wasm_row["layer_mixing_count"] == 0
    assert wasm_row["layer_order_ok"] is True

    print("[PASS] 2e. 4x4 compact monochrome LED preserves 1-mat packing & passes DS + WASM")


# ---------------------------------------------------------------------------
# 3. Negative / Failure-Injection Tests & ensure_cricut_svg_schema Repair
# ---------------------------------------------------------------------------

def _build_valid_3l_svg_text(*, w_mm: float = 127.0, h_mm: float = 177.8, include_pen: bool = False) -> str:
    w_pt = w_mm * PT_PER_MM
    h_pt = h_mm * PT_PER_MM
    d_rect = f"M 0.000 0.000 L {w_pt:.3f} 0.000 L {w_pt:.3f} {h_pt:.3f} L 0.000 {h_pt:.3f} Z"
    l00 = (
        f'  <g id="L00_Base" cricut:displayName="\'L00_Base\'">\n'
        f'    <path fill="#1B2A4A" fill-rule="nonzero" d="{d_rect}" '
        f'cricut:layerName="\'L00_Base\'" cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#1B2A4A\'"/>\n'
        f"  </g>"
    )
    l01 = (
        f'  <g id="L01_Mid" cricut:displayName="\'L01_Mid\'">\n'
        f'    <path fill="#F6F1E3" fill-rule="nonzero" d="{d_rect}" '
        f'cricut:layerName="\'L01_Mid\'" cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#F6F1E3\'"/>\n'
        f"  </g>"
    )
    if include_pen:
        l02 = (
            f'  <g id="L02_Top_PenGroup" cricut:displayName="\'L02_Top_PenGroup\'" '
            f'cricut:graphicContainerSubtypeName="\'AttachedGraphic\'">\n'
            f'    <g id="L02_Top_Cut" cricut:displayName="\'L02_Top_Cut\'">\n'
            f'      <path fill="#1D7344" fill-rule="nonzero" d="{d_rect}" '
            f'cricut:layerName="\'L02_Top_Cut\'" cricut:layerOutputType="\'Cut\'" '
            f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#1D7344\'"/>\n'
            f"    </g>\n"
            f'    <g id="L02_Top_Pen_000101" cricut:displayName="\'L02_Top_Pen_000101\'" '
            f'data-operation="draw" data-host-layer="L02_Top_Cut">\n'
            f'      <path fill="none" stroke="#000101" stroke-width="{JOY_XTRA_FINE_PEN_WIDTH_PT}" '
            f'd="M 20.0 20.0 L 80.0 20.0" '
            f'cricut:layerName="\'L02_Top_Pen_000101\'" cricut:layerOutputType="\'Draw\'" '
            f'cricut:originalOutputType="\'Draw\'" cricut:layerFillColorOriginal="\'#000101\'"/>\n'
            f"    </g>\n"
            f"  </g>"
        )
    else:
        l02 = (
            f'  <g id="L02_Top" cricut:displayName="\'L02_Top\'">\n'
            f'    <path fill="#1D7344" fill-rule="nonzero" d="{d_rect}" '
            f'cricut:layerName="\'L02_Top\'" cricut:layerOutputType="\'Cut\'" '
            f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#1D7344\'"/>\n'
            f"  </g>"
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:cricut="{CRICUT_SVG_NS}" '
        f'width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">\n'
        f"{l00}\n{l01}\n{l02}\n</svg>\n"
    )


def test_negative_failure_injections_and_schema_repair(tmp_dir: Path) -> None:
    base = _build_valid_3l_svg_text(include_pen=False)
    w_pt = 127.0 * PT_PER_MM
    h_pt = 177.8 * PT_PER_MM
    d_rect = f"M 0.000 0.000 L {w_pt:.3f} 0.000 L {w_pt:.3f} {h_pt:.3f} L 0.000 {h_pt:.3f} Z"

    # 1) DS_LAYER_ORDER_INVALID: swapped L02 before L01
    swapped_svg = re.sub(
        r"(<g id=\"L01_Mid\".*?</g>)\s*(<g id=\"L02_Top\".*?</g>)",
        r"\2\n  \1",
        base,
        flags=re.DOTALL,
    )
    rep_order = validate_svg_design_space_import(swapped_svg, require_cricut_attrs=True)
    assert rep_order["ok"] is False
    assert any(i["code"] == "DS_LAYER_ORDER_INVALID" for i in rep_order["issues"]), rep_order

    # 2) DS_MULTIPATH_CUT_GROUP: 2 <path> elements inside one leaf cut <g>
    multipath_svg = base.replace(
        '<path fill="#F6F1E3"',
        f'<path fill="#F6F1E3" d="{d_rect}" cricut:layerName="\'L01_Extra\'" cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#F6F1E3\'"/>\n    <path fill="#F6F1E3"',
        1,
    )
    rep_multi = validate_svg_design_space_import(multipath_svg, require_cricut_attrs=True)
    assert rep_multi["ok"] is False
    assert any(i["code"] == "DS_MULTIPATH_CUT_GROUP" for i in rep_multi["issues"]), rep_multi

    # 3) DS_PEN_BEFORE_CUT_ORDER: *_Pen_* emitted before *_Cut inside *_PenGroup
    pen_base = _build_valid_3l_svg_text(include_pen=True)
    pen_inverted = re.sub(
        r"(<g id=\"L02_Top_Cut\".*?</g>)\s*(<g id=\"L02_Top_Pen_000101\".*?</g>)",
        r"\2\n    \1",
        pen_base,
        flags=re.DOTALL,
    )
    rep_pen = validate_svg_design_space_import(pen_inverted, require_cricut_attrs=True)
    assert rep_pen["ok"] is False
    assert any(i["code"] == "DS_PEN_BEFORE_CUT_ORDER" for i in rep_pen["issues"]), rep_pen

    # 4) DS_SAME_COLOR_LAYER_MIXING: unlocked multi-color duplicate fill hexes
    dup_color_svg = base.replace("#1D7344", "#F6F1E3")
    rep_mix = validate_svg_design_space_import(dup_color_svg, require_cricut_attrs=True, palette_locked=False)
    assert rep_mix["ok"] is False
    assert any(i["code"] == "DS_SAME_COLOR_LAYER_MIXING" for i in rep_mix["issues"]), rep_mix

    # 5) DS_UNGROUPED_ROOT_SHAPE: bare <path> under <svg>
    ungrouped_svg = base.replace("</svg>", f'  <path fill="#223344" d="{d_rect}"/>\n</svg>')
    rep_ungrp = validate_svg_design_space_import(ungrouped_svg, require_cricut_attrs=True)
    assert rep_ungrp["ok"] is False
    assert any(i["code"] == "DS_UNGROUPED_ROOT_SHAPE" for i in rep_ungrp["issues"]), rep_ungrp

    # 6) DS_MISSING_CRICUT_ATTRS: missing cricut:layer* / cricut:displayName when require_cricut_attrs=True
    missing_attrs_svg = re.sub(r'\s*cricut:(?:displayName|layerName|layerOutputType|originalOutputType|layerFillColorOriginal)="[^"]*"', "", base)
    rep_attrs = validate_svg_design_space_import(missing_attrs_svg, require_cricut_attrs=True)
    assert rep_attrs["ok"] is False
    assert any(i["code"] == "DS_MISSING_CRICUT_ATTRS" for i in rep_attrs["issues"]), rep_attrs

    # Verify VirtualCricutVM surfaces DS_* failures as VM_DS_* ERROR findings
    bad_p = tmp_dir / "bad_order.svg"
    bad_p.write_text(swapped_svg, encoding="utf-8")
    vm_bad = quality_gate.simulate_virtual_cricut(bad_p, target_w_mm=127.0, target_h_mm=177.8, run_wasm=False)
    assert not vm_bad.passed
    assert any(f.code == "VM_DS_LAYER_ORDER_INVALID" and f.severity == "ERROR" for f in vm_bad.findings), vm_bad.findings

    # 7) ensure_cricut_svg_schema repair test: normalizes *_PenGroup child order & missing attributes
    broken_pen_attrs = re.sub(
        r'\s*cricut:[\w-]+="[^"]*"',
        "",
        pen_inverted,
    )
    broken_pen_attrs = broken_pen_attrs.replace(f' xmlns:cricut="{CRICUT_SVG_NS}"', "")
    repaired = ensure_cricut_svg_schema(broken_pen_attrs)
    rep_repaired = validate_svg_design_space_import(repaired, require_cricut_attrs=True)
    assert rep_repaired["ok"] is True, f"ensure_cricut_svg_schema failed to repair SVG: {rep_repaired['issues']}"
    assert repaired.find('id="L02_Top_Cut"') < repaired.find('id="L02_Top_Pen_000101"')

    print("[PASS] 3. All 6 negative failure-injection codes + VirtualCricutVM mapping + ensure_cricut_svg_schema repair verified")


def test_r1_boundary_differential_and_idempotency(tmp_dir: Path) -> None:
    """Boundary/differential regression tests for L09->L10->L11, adjacent PenGroups, hex case, and schema idempotency."""
    w_mm, h_mm, ppm = 127.0, 177.8, 4.0
    w_pt, h_pt = w_mm * PT_PER_MM, h_mm * PT_PER_MM
    d_rect = f"M 0.000 0.000 L {w_pt:.3f} 0.000 L {w_pt:.3f} {h_pt:.3f} L 0.000 {h_pt:.3f} Z"

    # 1) 12 layers (L00..L11) with lowercase/uppercase hex collision (#f6f1e3 vs #F6F1E3)
    masks_12 = _make_layered_masks(w_mm, h_mm, ppm=ppm, n_layers=12)
    colors_12 = [
        "#1B2A4A", "#f6f1e3", "#1D7344", "#F6F1E3",
        "#884422", "#335577", "#AA3344", "#226655",
        "#998877", "#554433", "#778899", "#DDEEFF",
    ]
    names_12 = [f"L{i:02d}_Layer" for i in range(12)]
    bondings_12 = ["BASE_SHEET"] + ["FOAM_TAPE"] * 11
    out_12 = tmp_dir / "layers_12.svg"
    cricut_exporter.compile_svg(
        masks_12,
        colors_12,
        names_12,
        bondings_12,
        [],
        ppm,
        w_mm,
        h_mm,
        tmp_dir / "layers_12_raw.svg",
        out_12,
        palette_locked=False,
    )
    ds_12 = validate_svg_design_space_import(out_12, require_cricut_attrs=True, palette_locked=False)
    assert ds_12["ok"] is True and ds_12["duplicate_cut_hexes"] == {}, ds_12
    wasm_12 = _run_audit_mjs(out_12, expect_pen=0)
    assert wasm_12["pass"] is True and wasm_12["layer_order_ok"] is True
    assert wasm_12["panel_layer_names"] == list(reversed(names_12))

    # 2) Adjacent *_PenGroup + sandwiched Pen1/Cut/Pen2 repaired idempotently by ensure_cricut_svg_schema
    raw_adj = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" '
        f'viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">\n'
        f'  <g id="L00_Base"><path fill="#1B2A4A" fill-rule="nonzero" d="{d_rect}"/></g>\n'
        f'  <g id="L01_Mid_PenGroup">\n'
        f'    <g id="L01_Mid_Pen_000101" data-operation="draw" data-host-layer="L01_Mid_Cut">\n'
        f'      <path fill="none" stroke="#000101" stroke-width="{JOY_XTRA_FINE_PEN_WIDTH_PT}" d="M 10.0 10.0 L 50.0 10.0"/>\n'
        f'    </g>\n'
        f'    <g id="L01_Mid_Cut"><path fill="#9EB39B" fill-rule="nonzero" d="{d_rect}"/></g>\n'
        f'    <g id="L01_Mid_Pen_FF0000" data-operation="draw" data-host-layer="L01_Mid_Cut">\n'
        f'      <path fill="none" stroke="#FF0000" stroke-width="{JOY_XTRA_FINE_PEN_WIDTH_PT}" d="M 10.0 20.0 L 50.0 20.0"/>\n'
        f'    </g>\n'
        f'  </g>\n'
        f'  <g id="L02_Top_PenGroup">\n'
        f'    <g id="L02_Top_Pen_000101" data-operation="draw" data-host-layer="L02_Top_Cut">\n'
        f'      <path fill="none" stroke="#000101" stroke-width="{JOY_XTRA_FINE_PEN_WIDTH_PT}" d="M 10.0 30.0 L 50.0 30.0"/>\n'
        f'    </g>\n'
        f'    <g id="L02_Top_Cut"><path fill="#1D7344" fill-rule="nonzero" d="{d_rect}"/></g>\n'
        f'  </g>\n'
        f'</svg>\n'
    )
    rep1 = ensure_cricut_svg_schema(raw_adj)
    rep2 = ensure_cricut_svg_schema(rep1)
    assert rep1 == rep2, "ensure_cricut_svg_schema must be idempotent"
    adj_p = tmp_dir / "adj_repaired.svg"
    adj_p.write_text(rep1, encoding="utf-8")
    ds_adj = validate_svg_design_space_import(adj_p, require_cricut_attrs=True)
    assert ds_adj["ok"] is True, ds_adj
    wasm_adj = _run_audit_mjs(adj_p, expect_pen=3)
    assert wasm_adj["pass"] is True and wasm_adj["pen_before_cut_ok"] is True

    # 3) Lowercase vs uppercase raw hex collision (#f6f1e3 vs #F6F1E3) must be caught
    base = _build_valid_3l_svg_text(include_pen=False)
    case_dup = base.replace('fill="#1B2A4A"', 'fill="#f6f1e3"').replace(
        "cricut:layerFillColorOriginal=\"'#1B2A4A'\"",
        "cricut:layerFillColorOriginal=\"'#f6f1e3'\"",
    )
    ds_case = validate_svg_design_space_import(case_dup, require_cricut_attrs=True, palette_locked=False)
    assert ds_case["ok"] is False
    assert any(i["code"] == "DS_SAME_COLOR_LAYER_MIXING" for i in ds_case["issues"]), ds_case

    # 4) Nested <g> inside cut <g> and duplicate IDs must be rejected
    nested_svg = base.replace(
        '<g id="L01_Mid" cricut:displayName="\'L01_Mid\'">',
        '<g id="L01_Mid" cricut:displayName="\'L01_Mid\'"><g id="L01_Nested">',
    ).replace(
        "  </g>\n  <g id=\"L02_Top\"",
        "  </g></g>\n  <g id=\"L02_Top\"",
    )
    ds_nested = validate_svg_design_space_import(nested_svg, require_cricut_attrs=True)
    assert ds_nested["ok"] is False
    assert any(i["code"] == "DS_MULTIPATH_CUT_GROUP" for i in ds_nested["issues"]), ds_nested

    dup_id_svg = base.replace('id="L02_Top"', 'id="L01_Mid"')
    ds_dup = validate_svg_design_space_import(dup_id_svg, require_cricut_attrs=True)
    assert ds_dup["ok"] is False
    assert any(i["code"] == "DS_DUPLICATE_LAYER_ID" for i in ds_dup["issues"]), ds_dup

    print("[PASS] 4. R1 boundary differential checks & schema idempotency verified")


def main() -> None:
    test_hardware_gauntlet_21_svgs()
    with tempfile.TemporaryDirectory(prefix="vibecut_ds_val_") as td:
        tmp_dir = Path(td)
        test_fresh_compiled_unlocked_shadowbox(tmp_dir)
        test_fresh_compiled_palette_locked_shadowbox(tmp_dir)
        test_fresh_compiled_pengroup_and_heirloom_l00(tmp_dir)
        test_fresh_compiled_extra_cut_paths_sequential_ids(tmp_dir)
        test_fresh_compiled_4x4_compact_monochrome_led(tmp_dir)
        test_negative_failure_injections_and_schema_repair(tmp_dir)
        test_r1_boundary_differential_and_idempotency(tmp_dir)
    print("\nALL CRICUT DESIGN SPACE IMPORT VALIDATION TESTS PASSED.")


if __name__ == "__main__":
    main()
