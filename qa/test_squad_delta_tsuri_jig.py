"""Standalone Squad Delta verification suite for Tsuri bridge stress heatmaps, 90-degree registration jigs, and CriCanvas.wasm 0.000 mm scale calibration."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import JOY_XTRA_MAX_H_MM, JOY_XTRA_MAX_W_MM, PT_PER_MM, SIZE_PRESETS_MM
from engine.tsuri_heatmap_and_jig import (
    analyze_svg_tsuri_bridge_heatmap,
    compile_corner_registration_jig_svg,
)


def _pt(mm: float) -> float:
    return mm * PT_PER_MM


def _rect_cw_d(x_mm: float, y_mm: float, w_mm: float, h_mm: float) -> str:
    x0, y0 = _pt(x_mm), _pt(y_mm)
    x1, y1 = _pt(x_mm + w_mm), _pt(y_mm + h_mm)
    return f"M {x0:.4f} {y0:.4f} L {x1:.4f} {y0:.4f} L {x1:.4f} {y1:.4f} L {x0:.4f} {y1:.4f} Z"


def _rect_ccw_hole_d(x_mm: float, y_mm: float, w_mm: float, h_mm: float) -> str:
    x0, y0 = _pt(x_mm), _pt(y_mm)
    x1, y1 = _pt(x_mm + w_mm), _pt(y_mm + h_mm)
    return f"M {x0:.4f} {y0:.4f} L {x0:.4f} {y1:.4f} L {x1:.4f} {y1:.4f} L {x1:.4f} {y0:.4f} Z"


def _bridged_dumbbell_cw_d(bridge_w_mm: float) -> str:
    """Build a single closed 1-piece dumbbell polygon (two 35x80 mm lobes joined by a central bridge_w_mm x 14 mm Tsuri bridge)."""
    half_b = 0.5 * bridge_w_mm
    yc = 60.0
    pts_mm = [
        (10.0, 20.0),
        (45.0, 20.0),
        (45.0, yc - half_b),
        (75.0, yc - half_b),
        (75.0, 20.0),
        (110.0, 20.0),
        (110.0, 100.0),
        (75.0, 100.0),
        (75.0, yc + half_b),
        (45.0, yc + half_b),
        (45.0, 100.0),
        (10.0, 100.0),
    ]
    segs = [f"M {_pt(pts_mm[0][0]):.4f} {_pt(pts_mm[0][1]):.4f}"]
    for xm, ym in pts_mm[1:]:
        segs.append(f"L {_pt(xm):.4f} {_pt(ym):.4f}")
    segs.append("Z")
    return " ".join(segs)


def test_frontend_js_syntax_and_dom_contract() -> None:
    js_path = ROOT / "web" / "squad_tsuri_jig.js"
    assert js_path.is_file(), f"Missing frontend module: {js_path}"

    chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
    assert chk.returncode == 0, f"node --check failed:\n{chk.stderr}"

    # Verify SSR window===undefined safety AND mock-DOM controller rendering without external deps
    probe_script = """
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8');

// 1) SSR / headless guard when window is undefined
vm.runInNewContext(code, {});

// 2) Minimal DOM harness verifying exported API and rendered Swiss caliper DOM nodes
function makeEl(tag) {
  return {
    tagName: String(tag).toUpperCase(),
    id: '',
    className: '',
    textContent: '',
    title: '',
    type: '',
    tabIndex: 0,
    style: {},
    dataset: {},
    attrs: {},
    children: [],
    listeners: {},
    get firstChild() { return this.children[0] || null; },
    appendChild(ch) { this.children.push(ch); return ch; },
    removeChild(ch) {
      const i = this.children.indexOf(ch);
      if (i >= 0) this.children.splice(i, 1);
      return ch;
    },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    addEventListener(ev, fn) { this.listeners[ev] = fn; },
    classList: {
      _set: new Set(),
      add(c) { this._set.add(c); },
      remove(c) { this._set.delete(c); },
      contains(c) { return this._set.has(c); }
    }
  };
}
const head = makeEl('head');
const body = makeEl('body');
const doc = {
  head,
  body,
  getElementById(id) { return head.children.find((c) => c.id === id) || null; },
  createElement(t) { return makeEl(t); },
  createElementNS(_ns, t) { return makeEl(t); },
};
const win = { document: doc };
vm.runInNewContext(code, { window: win, document: doc, setTimeout });

if (!win.VibeCutSquads || !win.VibeCutSquads.tsuriJig) {
  throw new Error('Missing window.VibeCutSquads.tsuriJig');
}
const api = win.VibeCutSquads.tsuriJig;
if (typeof api.renderTsuriHeatmapOverlay !== 'function' || typeof api.renderTsuriAndJigCard !== 'function') {
  throw new Error('Missing required tsuriJig methods');
}

const sampleHeatmap = {
  overall_min_neck_mm: 1.22,
  target_min_neck_mm: 1.0,
  zero_confetti_verified: true,
  single_piece_verified: true,
  anti_scam_verdict: 'CERTIFIED_PHYSICAL_STRATA',
  layers: [{
    layer_id: 'L01_BridgeSheet',
    fill_hex: '#1B2A4A',
    piece_count: 1,
    confetti_count: 0,
    min_neck_mm: 1.22,
    single_piece_verified: true,
    zero_confetti_verified: true,
    hotspots: [[500, 500]],
    hotspot_details: [{ x_1000: 500, y_1000: 500, neck_mm: 1.22, kind: 'bridge_saddle', severity: 'CAUTION' }]
  }]
};
const sampleJig = {
  jig_w_mm: 140.5,
  jig_h_mm: 155.5,
  arm_span_w_mm: 122.5,
  arm_span_h_mm: 137.5,
  bumper_rail_w_mm: 18.0,
  recommended_wall_riser_copies: 5
};

const overlay = makeEl('div');
api.renderTsuriHeatmapOverlay(overlay, sampleHeatmap, 0);
if (overlay.children.length !== 1) throw new Error('Expected overlay root rendered');

const cardHost = makeEl('div');
let dlClicked = false;
api.renderTsuriAndJigCard(cardHost, sampleHeatmap, sampleJig, {
  onDownloadJig: () => { dlClicked = true; }
});
function collectText(node) {
  let out = node.textContent || '';
  for (const ch of (node.children || [])) out += ' ' + collectText(ch);
  return out;
}
function findBtn(node) {
  if (node.tagName === 'BUTTON') return node;
  for (const ch of (node.children || [])) {
    const f = findBtn(ch);
    if (f) return f;
  }
  return null;
}
const allText = collectText(cardHost);
if (!allText.includes('0 CONFETTI · 1-PIECE VERIFIED')) {
  throw new Error('Missing verified anti-confetti seal: ' + allText);
}
if (!allText.includes('Download 1:1 Corner Stacking Jig (SVG)')) {
  throw new Error('Missing download button text');
}
const btn = findBtn(cardHost);
btn.listeners.click();
if (!dlClicked) throw new Error('Download callback did not fire');
console.log('JS_CONTRACT_OK');
"""
    probe = subprocess.run(["node", "-e", probe_script, str(js_path)], capture_output=True, text=True)
    assert probe.returncode == 0 and "JS_CONTRACT_OK" in probe.stdout, (
        f"Frontend JS contract probe failed:\nSTDOUT: {probe.stdout}\nSTDERR: {probe.stderr}"
    )
    print("[PASS] node --check & window.VibeCutSquads.tsuriJig DOM/SSR contract verified.")


def test_tsuri_bridge_heatmap_physics_and_anti_scam() -> None:
    w_mm, h_mm = 120.0, 120.0
    w_pt, h_pt = _pt(w_mm), _pt(h_mm)

    # 1) Certified 1.20 mm bridged SVG (plus solid 90-deg backing, 1.25 mm evenodd frame, and skipped _Pen draw layer)
    solid_d = _rect_cw_d(5.0, 5.0, 110.0, 110.0)
    bridge_120_d = _bridged_dumbbell_cw_d(1.20)
    frame_125_d = f"{_rect_ccw_hole_d(11.25, 11.25, 97.5, 97.5)} {_rect_cw_d(10.0, 10.0, 100.0, 100.0)}"
    pen_d = f"M {_pt(20.0):.4f} {_pt(20.0):.4f} L {_pt(100.0):.4f} {_pt(100.0):.4f}"

    certified_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:cricut="http://developer.cricut.com/schemas/svg/v1" width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">
  <g id="L00_SolidBacking"><path fill="#1B2A4A" d="{solid_d}"/></g>
  <g id="L01_Bridged_PenGroup">
    <g id="L01_Bridged_Cut"><path fill="#C9551E" d="{bridge_120_d}"/></g>
    <g id="L01_Bridged_Pen_000101" data-operation="draw"><path fill="none" stroke="#000101" stroke-width="1.1338582677165354pt" d="{pen_d}"/></g>
  </g>
  <g id="L02_WindowFrame"><path fill="#FAF7F0" fill-rule="evenodd" d="{frame_125_d}"/></g>
</svg>"""

    hm_ok = analyze_svg_tsuri_bridge_heatmap(certified_svg, target_min_neck_mm=1.0)
    assert hm_ok["layer_count"] == 3, f"Expected 3 cut layers (_Pen skipped), got {hm_ok['layer_count']}"
    assert hm_ok["zero_confetti_verified"] is True, f"Expected zero confetti: {hm_ok}"
    assert hm_ok["single_piece_verified"] is True, f"Expected single piece: {hm_ok}"
    assert hm_ok["anti_scam_verdict"] == "CERTIFIED_PHYSICAL_STRATA", f"Unexpected verdict: {hm_ok}"

    l0, l1, l2 = hm_ok["layers"]
    # Solid rectangle with 90-degree convex corners must NOT report corner zero-distance false positives!
    assert l0["min_neck_mm"] >= 90.0, f"Convex 90-deg corner false positive on solid rectangle: {l0}"
    assert l0["piece_count"] == 1 and l0["confetti_count"] == 0

    # 1.20 mm interior bridge must be measured within +-0.25 mm and pinned near center [500, 500]
    assert abs(l1["min_neck_mm"] - 1.20) <= 0.25, f"Expected ~1.20 mm neck, got {l1['min_neck_mm']}"
    assert len(l1["hotspots"]) >= 1, f"Expected hotspot on 1.20 mm bridge: {l1}"
    hx, hy = l1["hotspots"][0]
    assert abs(hx - 500) <= 80 and abs(hy - 500) <= 80, f"Expected bridge hotspot near [500, 500], got {[hx, hy]}"

    # 1.25 mm evenodd aperture frame wall must also be measured accurately within +-0.25 mm
    assert abs(l2["min_neck_mm"] - 1.25) <= 0.25, f"Expected ~1.25 mm frame wall, got {l2['min_neck_mm']}"
    assert abs(hm_ok["overall_min_neck_mm"] - 1.20) <= 0.25

    # 1b) 45-degree diagonal 1.20 mm bridge + cubic Bezier arch must also measure within +-0.25 mm
    diag_half = 0.60 * math.sqrt(2.0)
    diag_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">
  <g id="L00_DiagBridge"><path fill="#1B2A4A" d="M {_pt(10):.4f} {_pt(10):.4f} L {_pt(50):.4f} {_pt(10):.4f} L {_pt(50):.4f} {_pt(50 - diag_half):.4f} L {_pt(70 + diag_half):.4f} {_pt(70):.4f} L {_pt(110):.4f} {_pt(70):.4f} L {_pt(110):.4f} {_pt(110):.4f} L {_pt(70):.4f} {_pt(110):.4f} L {_pt(70):.4f} {_pt(70 + diag_half):.4f} L {_pt(50 - diag_half):.4f} {_pt(50):.4f} L {_pt(10):.4f} {_pt(50):.4f} Z"/></g>
</svg>"""
    hm_diag = analyze_svg_tsuri_bridge_heatmap(diag_svg, target_min_neck_mm=1.0)
    assert hm_diag["anti_scam_verdict"] == "CERTIFIED_PHYSICAL_STRATA", f"Diag bridge failed: {hm_diag}"
    assert abs(hm_diag["overall_min_neck_mm"] - 1.20) <= 0.25, (
        f"Expected ~1.20 mm on 45-deg bridge, got {hm_diag['overall_min_neck_mm']}"
    )

    # 2) Broken AI-Scam SVG: detached multi-piece islands + microscopic <2.0 mm^2 confetti + fragile 0.60 mm tear neck
    thin_060_d = _bridged_dumbbell_cw_d(0.60)
    multi_piece_and_confetti_d = " ".join([
        _rect_cw_d(10.0, 10.0, 35.0, 35.0),   # Piece 1 (1225 mm^2)
        _rect_cw_d(70.0, 70.0, 35.0, 35.0),   # Piece 2 (1225 mm^2 -> detached!)
        _rect_cw_d(60.0, 18.0, 0.90, 0.90),   # Confetti shard 1 (0.81 mm^2 < 2.0 mm^2)
        _rect_cw_d(18.0, 75.0, 1.10, 1.10),   # Confetti shard 2 (1.21 mm^2 < 2.0 mm^2)
        _rect_cw_d(92.0, 24.0, 0.08, 0.08),   # Sub-pixel dust crumb (0.0064 mm^2 < 2.0 mm^2)
    ])
    scam_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">
  <g id="L00_FragileNeck"><path fill="#2F1B12" d="{thin_060_d}"/></g>
  <g id="L01_ConfettiScam"><path fill="#C49E72" d="{multi_piece_and_confetti_d}"/></g>
</svg>"""

    hm_bad = analyze_svg_tsuri_bridge_heatmap(scam_svg, target_min_neck_mm=1.0)
    assert hm_bad["zero_confetti_verified"] is False, f"Failed to flag confetti shards: {hm_bad}"
    assert hm_bad["single_piece_verified"] is False, f"Failed to flag multi-piece breakup: {hm_bad}"
    assert hm_bad["anti_scam_verdict"] == "NEEDS_REINFORCEMENT", f"Expected NEEDS_REINFORCEMENT: {hm_bad}"
    assert abs(hm_bad["layers"][0]["min_neck_mm"] - 0.60) <= 0.25, f"Expected ~0.60 mm neck: {hm_bad['layers'][0]}"
    assert hm_bad["layers"][1]["piece_count"] == 2, f"Expected 2 main pieces: {hm_bad['layers'][1]}"
    assert hm_bad["layers"][1]["confetti_count"] >= 3, f"Expected >=3 confetti shards: {hm_bad['layers'][1]}"

    # 3) 10-layer 5x7 performance budget (< 180 ms)
    w57, h57 = SIZE_PRESETS_MM["5x7"]
    ten_layers = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w57:.4f}mm" height="{h57:.4f}mm" viewBox="0 0 {_pt(w57):.4f} {_pt(h57):.4f}">'
    ]
    for idx in range(10):
        ins = 4.0 + idx * 2.0
        hole = _rect_ccw_hole_d(ins + 3.0, ins + 3.0, w57 - 2 * (ins + 3.0), h57 - 2 * (ins + 3.0))
        outer = _rect_cw_d(ins, ins, w57 - 2 * ins, h57 - 2 * ins)
        ten_layers.append(f'  <g id="L{idx:02d}_Frame"><path fill="#1B2A4A" fill-rule="evenodd" d="{hole} {outer}"/></g>')
    ten_layers.append("</svg>")
    hm_10 = analyze_svg_tsuri_bridge_heatmap("\n".join(ten_layers), target_min_neck_mm=1.0)
    assert hm_10["layer_count"] == 10
    assert hm_10["elapsed_ms"] < 180.0, f"10-layer SVG took {hm_10['elapsed_ms']:.2f} ms (budget < 180 ms)"
    print(
        f"[PASS] Tsuri physics verified: 1.20 mm bridge -> {l1['min_neck_mm']:.2f} mm, "
        f"0.60 mm fragile -> {hm_bad['layers'][0]['min_neck_mm']:.2f} mm, "
        f"confetti={hm_bad['layers'][1]['confetti_count']}, 10-layer={hm_10['elapsed_ms']:.1f} ms."
    )


def test_corner_registration_jig_cad_and_wasm_audit() -> None:
    wasm_script = ROOT / "qa" / "wasm" / "audit_joy_xtra.mjs"
    assert wasm_script.is_file(), f"Missing CriCanvas.wasm auditor: {wasm_script}"

    preset_order = ("4in", "5x7", "6in", "8x8")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for preset in preset_order:
            card_w_mm, card_h_mm = SIZE_PRESETS_MM[preset]
            svg_text, meta = compile_corner_registration_jig_svg(card_w_mm, card_h_mm, layer_count=8)

            for req_group in ('<g id="L00_BaseTray">', '<g id="L01_CornerBumperWall">', '<g id="L02_TopCapRail">'):
                assert req_group in svg_text, f"{preset}: missing {req_group}"

            jig_w_mm = meta["jig_w_mm"]
            jig_h_mm = meta["jig_h_mm"]
            assert 115.0 <= meta["arm_span_w_mm"] <= 145.0, f"{preset}: arm_span_w_mm out of range: {meta}"
            assert 115.0 <= meta["arm_span_h_mm"] <= 145.0, f"{preset}: arm_span_h_mm out of range: {meta}"
            assert math.isclose(meta["bumper_rail_w_mm"], 18.0, abs_tol=1e-6)
            assert jig_w_mm <= 200.0 and jig_w_mm <= JOY_XTRA_MAX_W_MM, f"{preset}: width {jig_w_mm} exceeds Joy Xtra"
            assert jig_h_mm <= 260.0 and jig_h_mm <= JOY_XTRA_MAX_H_MM, f"{preset}: height {jig_h_mm} exceeds Joy Xtra"

            # Verify our own Tsuri physics gate certifies all 3 jig strata
            jig_hm = analyze_svg_tsuri_bridge_heatmap(svg_text, target_min_neck_mm=1.0)
            assert jig_hm["anti_scam_verdict"] == "CERTIFIED_PHYSICAL_STRATA", f"{preset}: jig failed Tsuri gate: {jig_hm}"
            assert jig_hm["overall_min_neck_mm"] >= 3.0, f"{preset}: expected robust >=3.0 mm jig webs: {jig_hm}"

            # Run native CriCanvas.wasm audit_joy_xtra.mjs
            svg_file = tmp_root / f"registration_jig_{preset}.svg"
            svg_file.write_text(svg_text, encoding="utf-8")
            proc = subprocess.run(
                [
                    "node",
                    str(wasm_script),
                    "--single",
                    str(svg_file),
                    "0",
                    f"{jig_w_mm:.3f}",
                    f"{jig_h_mm:.3f}",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, (
                f"{preset}: CriCanvas.wasm audit failed (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )
            audit = json.loads(proc.stdout.strip().splitlines()[-1])
            assert audit["pass"] is True, f"{preset}: audit pass != True: {audit}"
            assert audit["layers"] == 3, f"{preset}: expected 3 cut layers: {audit}"
            assert audit["ghost_layer_count"] == 0, f"{preset}: ghost layers found: {audit}"
            assert audit["scale_err_mm"] <= 0.005, f"{preset}: scale_err_mm={audit['scale_err_mm']} > 0.005"
            assert audit["mfg_cut_order_outer_before_inner_holes"] == 0, (
                f"{preset}: inner pinholes were not cut before outer perimeter: {audit}"
            )
            assert audit["mfg_cut_order_inner_first_pct"] == 100, (
                f"{preset}: expected 100% inner-first cut order: {audit}"
            )
            print(
                f"[PASS] {preset} ({card_w_mm}x{card_h_mm} mm) -> Jig {jig_w_mm}x{jig_h_mm} mm | "
                f"CriCanvas.wasm scale_err_mm={audit['scale_err_mm']:.3f} mm | "
                f"inner_first={audit['mfg_cut_order_inner_first_pct']}% | mats={audit['mats']}"
            )


def main() -> None:
    test_frontend_js_syntax_and_dom_contract()
    test_tsuri_bridge_heatmap_physics_and_anti_scam()
    test_corner_registration_jig_cad_and_wasm_audit()
    print("ALL SQUAD DELTA TSURI & 90-DEGREE REGISTRATION JIG CHECKS PASSED.")


if __name__ == "__main__":
    main()
