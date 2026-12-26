"""Standalone QA certification suite for Squad Alpha Stash Shield, 20x20 mm Test Coupon, and US Letter Trim Guide."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concepts import quality_gate  # noqa: E402
from contracts import (  # noqa: E402
    GLITTER_MIN_PEEL_NECK_MM,
    MM_PER_PT,
    SIZE_PRESETS_MM,
    VALID_PAPER_FINISHES,
)
from engine.stash_test_coupon import (  # noqa: E402
    compile_test_cut_coupon_svg,
    compute_us_letter_trim_guide,
)
from qa.wasm_runner import run_wasm_single  # noqa: E402


def _extract_subpaths_pts(path_d: str) -> list[list[tuple[float, float]]]:
    """Extract on-curve points per closed M..Z subpath from an SVG path d string."""
    tokens = re.findall(r"[MLCZ]|[-+]?\d*\.?\d+", path_d)
    subpaths: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "M":
            cur = [(float(tokens[idx + 1]), float(tokens[idx + 2]))]
            idx += 3
        elif tok == "L":
            cur.append((float(tokens[idx + 1]), float(tokens[idx + 2])))
            idx += 3
        elif tok == "C":
            cur.append((float(tokens[idx + 5]), float(tokens[idx + 6])))
            idx += 7
        elif tok == "Z":
            if cur:
                subpaths.append(cur)
                cur = []
            idx += 1
        else:
            raise AssertionError(f"Unexpected SVG path token: {tok!r}")
    return subpaths


def _signed_area(pts: list[tuple[float, float]]) -> float:
    """Compute signed shoelace polygon area across ordered on-curve vertices."""
    acc = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def test_js_syntax_and_dom_contract() -> None:
    """Verify node --check syntax and exercise buildTrimDiagramSvg + renderStashShieldCard in Node VM."""
    js_path = ROOT / "web" / "squad_stash_coupon.js"
    assert js_path.is_file(), f"Missing JS file: {js_path}"

    chk = subprocess.run(
        ["node", "--check", str(js_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert chk.returncode == 0, f"node --check failed:\n{chk.stderr or chk.stdout}"

    guide_4in = compute_us_letter_trim_guide(
        101.6,
        101.6,
        layers=8,
        swatches=[
            {"hex": "#D4AF37", "finish": "glitter", "count": 2},
            {"hex": "#1B2A4A", "finish": "matte", "count": 2},
        ],
    )
    _, meta_glitter = compile_test_cut_coupon_svg(min_neck_mm=1.15, paper_finish="glitter", swatch_hex="#D4AF37")

    node_harness = """
const fs = require("fs");
const vm = require("vm");
const jsPath = process.argv[1];
const payload = JSON.parse(process.argv[2]);
const code = fs.readFileSync(jsPath, "utf8");

// 1. Guard check when window is undefined
const headlessCtx = {};
vm.runInNewContext(code, headlessCtx);
if (headlessCtx.VibeCutSquads) {
  throw new Error("Expected browser guard to no-op when window is undefined");
}

// 2. Simulated DOM environment
const listeners = {};
const containerEl = {
  innerHTML: "",
  classList: {
    _set: new Set(["workbench-card"]),
    contains(c) { return this._set.has(c); },
    add(c) { this._set.add(c); }
  },
  querySelector(sel) {
    if (sel.includes("download-coupon-svg")) {
      return { addEventListener(ev, fn) { listeners.download = fn; } };
    }
    if (sel.includes("run-coupon-preview")) {
      return { addEventListener(ev, fn) { listeners.preview = fn; } };
    }
    return null;
  }
};
const documentMock = {
  head: { appendChild() {} },
  getElementById() { return null; },
  createElement() { return { id: "", textContent: "" }; }
};
const windowMock = {};
vm.runInNewContext(code, { window: windowMock, document: documentMock, Number, Math, String, Boolean });

const api = windowMock.VibeCutSquads && windowMock.VibeCutSquads.stashCoupon;
if (!api || typeof api.buildTrimDiagramSvg !== "function" || typeof api.renderStashShieldCard !== "function") {
  throw new Error("Missing window.VibeCutSquads.stashCoupon exports");
}

const svg = api.buildTrimDiagramSvg(payload.guide);
if (!svg.startsWith("<svg") || !svg.includes("6.35 MM") || !svg.includes("20x20 COUPON") || !svg.includes("2-UP NEST")) {
  throw new Error("Trim diagram SVG missing expected annotations");
}

let dlCount = 0;
let prevCount = 0;
const handle = api.renderStashShieldCard(containerEl, payload, {
  onDownloadCouponSvg(info) { dlCount += (info.finish === "glitter" ? 1 : 0); },
  onRunCouponPreview(info) { prevCount += (info.minNeckMm >= 1.35 ? 1 : 0); }
});
if (!containerEl.innerHTML.includes("1.35 MM GLITTER TEST BRIDGE")) {
  throw new Error("Missing 1.35 MM GLITTER TEST BRIDGE readout in rendered card");
}
listeners.download();
listeners.preview();
if (dlCount !== 1 || prevCount !== 1) {
  throw new Error("Callbacks did not fire accurately");
}
handle.destroy();
console.log(JSON.stringify({ ok: true, dlCount, prevCount }));
"""
    dom_run = subprocess.run(
        ["node", "-e", node_harness, str(js_path), json.dumps({"guide": guide_4in, "couponMeta": meta_glitter})],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert dom_run.returncode == 0, f"JS DOM contract harness failed:\n{dom_run.stderr or dom_run.stdout}"
    parsed = json.loads(dom_run.stdout.strip().splitlines()[-1])
    assert parsed["ok"] is True
    print("[PASS] web/squad_stash_coupon.js passed node --check and DOM/CSP contract checks.")


def test_architecture_gate() -> None:
    """Verify all 7 qa/check_architecture.py rules remain 100% green."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "qa" / "check_architecture.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"qa/check_architecture.py failed:\n{proc.stdout}\n{proc.stderr}"
    print("[PASS] qa/check_architecture.py passed all 7 isolation checks.")


def test_coupon_svg_wasm_and_virtual_vm_across_finishes() -> None:
    """Certify 20x20 mm test-cut coupon SVG across all 5 paper finishes via CriCanvas.wasm, VirtualCricutVM & QualityGate."""
    swatch_by_finish = {
        "matte": "#C8232C",
        "glitter": "#D4AF37",
        "shimmer": "#E8DFC8",
        "metallic_foil": "#B87D14",
        "vellum": "#F6F1E3",
    }
    with tempfile.TemporaryDirectory(prefix="squad_alpha_stash_") as tmp_dir:
        tmp_root = Path(tmp_dir)

        for finish in VALID_PAPER_FINISHES:
            swatch_hex = swatch_by_finish[finish]
            svg_xml, meta = compile_test_cut_coupon_svg(
                min_neck_mm=1.15,
                paper_finish=finish,
                swatch_hex=swatch_hex,
            )
            expected_neck = GLITTER_MIN_PEEL_NECK_MM if finish == "glitter" else 1.15
            assert math.isclose(meta["effective_neck_mm"], expected_neck, abs_tol=1e-6), meta
            assert meta["layer_id"] == "L00_TestCoupon"
            assert meta["inner_holes_first"] is True
            assert meta["expected_pieces"] == 1
            assert meta["swivel_corner_deg"] == 90.0
            assert meta["bezier_arch_count"] == 2
            if finish == "glitter":
                assert meta["bridge_label"] == "1.35 MM GLITTER TEST BRIDGE"

            # Inspect XML structure, winding, cubic arches, 90-degree corners, and physical bridge width
            root = ET.fromstring(svg_xml)
            assert root.attrib["width"] == "20.0000mm"
            assert root.attrib["height"] == "20.0000mm"
            groups = [el for el in root if el.tag.endswith("g")]
            assert len(groups) == 1 and groups[0].attrib.get("id") == "L00_TestCoupon"
            paths = [el for el in groups[0] if el.tag.endswith("path")]
            assert len(paths) == 1, "Must emit single compound <path> to prevent Design Space mat scatter"
            path_el = paths[0]
            assert path_el.attrib.get("fill-rule") == "nonzero"
            path_d = path_el.attrib["d"]
            assert path_d.count("C ") == 4, "Expected 4 quarter-circle cubic Bezier segments across 2 symmetric arches"

            subpaths = _extract_subpaths_pts(path_d)
            assert len(subpaths) == 3, f"Expected 2 inner apertures + 1 outer perimeter, got {len(subpaths)}"
            area_h1 = _signed_area(subpaths[0])
            area_h2 = _signed_area(subpaths[1])
            area_outer = _signed_area(subpaths[2])
            assert area_h1 < 0.0 and area_h2 < 0.0, "Inner holes must have negative signed area (CCW in Y-down)"
            assert area_outer > 0.0, "Outer perimeter must have positive signed area (CW in Y-down)"

            h1_max_x_mm = max(pt[0] for pt in subpaths[0]) * MM_PER_PT
            h2_min_x_mm = min(pt[0] for pt in subpaths[1]) * MM_PER_PT
            measured_bridge_mm = h2_min_x_mm - h1_max_x_mm
            assert abs(measured_bridge_mm - expected_neck) <= 0.001, (
                f"Measured bridge {measured_bridge_mm:.5f} mm != expected {expected_neck:.5f} mm"
            )

            svg_file = tmp_root / f"test_cut_coupon_{finish}.svg"
            svg_file.write_text(svg_xml, encoding="utf-8")

            # 1. CriCanvas.wasm Joy Xtra scale & cut-order audit
            wasm_row = run_wasm_single(str(svg_file), expect_pen=0, target_w_mm=20.0, target_h_mm=20.0)
            assert wasm_row.get("pass") is True, f"CriCanvas.wasm failed for {finish}: {wasm_row}"
            scale_err = float(wasm_row.get("scale_err_mm", 999.0))
            assert scale_err <= 0.005, f"Scale error {scale_err} > 0.005 mm for {finish}"
            assert scale_err == 0.0, f"Expected 0.000 mm scale error for {finish}, got {scale_err}"
            assert int(wasm_row.get("ghost_layer_count", 99)) == 0
            assert int(wasm_row.get("mfg_cut_order_outer_before_inner_holes", 99)) == 0
            assert float(wasm_row.get("mfg_cut_order_inner_first_pct", 0.0)) == 100.0

            # 2. VirtualCricutVM strict kinematic, sheet-physics, confetti, and cut-order audit
            vm_report = quality_gate.simulate_virtual_cricut(
                svg_file,
                target_w_mm=20.0,
                target_h_mm=20.0,
                expect_pen=0,
                wasm_row=wasm_row,
                run_wasm=False,
                allow_multipiece_layers=[],
                strict_cut_order=True,
                strict_warnings=True,
            )
            assert vm_report.passed is True, f"VirtualCricutVM failed for {finish}: {vm_report.issues}"
            assert vm_report.error_count == 0, f"Expected 0 VM errors for {finish}, got {vm_report.issues}"
            assert vm_report.warn_count == 0, f"Expected 0 VM warnings for {finish}, got {vm_report.issues}"
            assert int(vm_report.metrics.get("outer_before_inner_count", 99)) == 0
            assert int(vm_report.metrics.get("confetti_severe_count", 99)) == 0
            assert int(vm_report.metrics.get("confetti_warn_count", 99)) == 0
            assert int(vm_report.metrics.get("unexpected_island_count", 99)) == 0

            # 3. 10-point physical QualityGate certification (including 1.35 mm glitter peel audit)
            qa_res = quality_gate.certify(
                svg_path=svg_file,
                placements=[{"bonding": "FLAT_GLUE", "paper_finish": finish}],
                maxP=1,
                target_w_mm=20.0,
                target_h_mm=20.0,
                layers=1,
                expect_pen=0,
                wasm_row=wasm_row,
                colors=[swatch_hex],
                min_neck_mm=expected_neck,
                run_virtual_vm=True,
                palette_finishes={swatch_hex: finish},
            )
            qa_dict = qa_res["qa"]
            checks = qa_dict["checks"]
            assert qa_dict.get("overall") == "PASS", (
                f"QualityGate overall != PASS for {finish}: overall={qa_dict.get('overall')} checks={checks}"
            )
            for gate_key in (
                "1_wasm_fit",
                "2_exact_scale",
                "3_single_piece",
                "4_svg_payload",
                "5_blade_hardened",
                "8_cut_time_budget",
                "10_peel_integrity",
            ):
                assert checks.get(gate_key) is True, (
                    f"QualityGate check {gate_key} failed for {finish}: {checks} metrics={qa_dict.get('metrics')}"
                )
            assert not qa_res.get("failing_layer_fragments"), (
                f"Unexpected failing fragments for {finish}: {qa_res.get('failing_layer_fragments')}"
            )
            print(
                f"[PASS] Coupon finish={finish:<13} bridge={measured_bridge_mm:.3f}mm "
                f"wasm_scale_err={scale_err:.3f}mm vm_errors={vm_report.error_count} pieces=1"
            )

        # Boundary clamp checks for min_neck_mm floor & ceiling
        _, m_floor_matte = compile_test_cut_coupon_svg(min_neck_mm=0.40, paper_finish="matte")
        assert math.isclose(m_floor_matte["effective_neck_mm"], 1.00, abs_tol=1e-6)
        _, m_floor_glitter = compile_test_cut_coupon_svg(min_neck_mm=0.40, paper_finish="glitter")
        assert math.isclose(m_floor_glitter["effective_neck_mm"], 1.35, abs_tol=1e-6)
        _, m_ceil = compile_test_cut_coupon_svg(min_neck_mm=9.50, paper_finish="shimmer")
        assert math.isclose(m_ceil["effective_neck_mm"], 4.00, abs_tol=1e-6)


def test_us_letter_trim_guide_across_presets() -> None:
    """Verify US Letter guillotine trim, scrap offcut dimensions, coupon fit, and 2-up nesting across 4in, 5x7, 6in, 8x8."""
    shared_swatches = [
        {"hex": "#1B2A4A", "finish": "matte", "count": 2},
        {"hex": "#C8232C", "finish": "matte", "count": 2},
        {"hex": "#D4AF37", "finish": "glitter", "count": 2},
        {"hex": "#F6F1E3", "finish": "vellum", "count": 2},
    ]

    for preset_key in ("4in", "5x7", "6in", "8x8"):
        w_mm, h_mm = SIZE_PRESETS_MM[preset_key]
        guide = compute_us_letter_trim_guide(w_mm, h_mm, layers=8, swatches=shared_swatches)

        assert guide["preset_id"] == preset_key
        assert guide["fits_joy_xtra"] is True
        assert guide["fits_trimmed_us_letter"] is True
        assert guide["fits_untrimmed_us_letter"] is True
        assert guide["requires_guillotine_trim"] is True
        assert math.isclose(guide["guillotine_trim_mm"], 6.35, abs_tol=1e-3)
        assert math.isclose(guide["guillotine_trim_in"], 0.25, abs_tol=1e-3)
        assert math.isclose(guide["working_sheet_w_mm"], 209.55, abs_tol=1e-2)
        assert math.isclose(guide["working_sheet_h_mm"], 279.40, abs_tol=1e-2)

        # Coupon must fit in free offcut scrap across all 4 standard presets (zero extra sheets wasted)
        assert guide["coupon_fits_in_scrap"] is True, f"Coupon failed to fit scrap on {preset_key}: {guide}"
        assert guide["extra_sheets_wasted"] == 0
        assert guide["zero_extra_sheets_wasted"] is True
        cp = guide["coupon_placement"]
        assert cp["fits"] is True
        assert cp["w_mm"] == 20.0 and cp["h_mm"] == 20.0
        assert cp["x_mm"] + cp["w_mm"] <= guide["working_sheet_w_mm"] - guide["roller_margin_mm"] + 1e-6

        # Verify 2-up nesting behavior
        if preset_key == "4in":
            assert guide["can_nest_2up"] is True
            assert cp["fits_with_2up"] is True
            assert guide["sheets_required_1up"] == 8
            assert guide["sheets_required_nested"] == 4
            assert guide["sheets_saved_by_2up"] == 4
        else:
            assert guide["can_nest_2up"] is False
            assert guide["sheets_required_nested"] == 8
            assert guide["sheets_saved_by_2up"] == 0

        print(
            f"[PASS] US Letter guide preset={preset_key:<4} ({w_mm:.1f}x{h_mm:.1f}mm) "
            f"trim={guide['guillotine_trim_mm']:.2f}mm right_scrap={guide['right_scrap_strip']['width_mm']:.2f}mm "
            f"bottom_scrap={guide['bottom_scrap_strip']['height_mm']:.2f}mm "
            f"2up={guide['can_nest_2up']} extra_sheets_wasted={guide['extra_sheets_wasted']}"
        )

    # Edge case 1: Super-wide card (207.0 x 240.0 mm) fits Joy Xtra only on untrimmed 8.5x11" sheet
    wide_guide = compute_us_letter_trim_guide(207.0, 240.0, layers=6)
    assert wide_guide["fits_joy_xtra"] is True
    assert wide_guide["fits_trimmed_us_letter"] is False
    assert wide_guide["fits_untrimmed_us_letter"] is True
    assert wide_guide["requires_guillotine_trim"] is False
    assert wide_guide["trim_mode"] == "untrimmed_full_width"
    assert wide_guide["coupon_fits_in_scrap"] is True

    # Edge case 2: Landscape 7x5 in auto-rotates to 5x7 portrait feed
    rot_guide = compute_us_letter_trim_guide(177.8, 127.0, layers=6)
    assert rot_guide["fits_joy_xtra"] is True
    assert rot_guide["preset_id"] == "5x7"


def main() -> int:
    test_architecture_gate()
    test_js_syntax_and_dom_contract()
    test_coupon_svg_wasm_and_virtual_vm_across_finishes()
    test_us_letter_trim_guide_across_presets()
    print("\nALL SQUAD ALPHA STASH SHIELD & TEST-CUT COUPON GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
