"""Standalone verification suite for Squad Beta: L00 heirloom colophon, 4-corner keepsake pocket, and personal story silhouette inlays."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import (
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    JOY_XTRA_FINE_PENS,
    PT_PER_MM,
    VALID_PERSONAL_INLAY_MOTIFS,
)
from engine.heirloom_and_inlay import (
    _lookup_glyph_strokes,
    _split_svg_subpaths_and_sample_mm,
    apply_personal_inlay_to_mask,
    inject_heirloom_l00_backplate,
    list_personal_inlay_motifs,
)


def _make_compiled_joy_xtra_svg(w_mm: float = 140.0, h_mm: float = 190.0, with_pinholes: bool = True) -> str:
    """Build a realistic 1:1 compiled Joy Xtra 3-layer SVG with CW outer contours and optional CCW registration pinholes."""
    w_pt = w_mm * PT_PER_MM
    h_pt = h_mm * PT_PER_MM

    def _rect_cw_d(x0_mm: float, y0_mm: float, x1_mm: float, y1_mm: float) -> str:
        mx = 0.5 * (x0_mm + x1_mm) * PT_PER_MM
        ax0, ay0 = x0_mm * PT_PER_MM, y0_mm * PT_PER_MM
        ax1, ay1 = x1_mm * PT_PER_MM, y1_mm * PT_PER_MM
        return (
            f"M {mx:.3f} {ay0:.3f} L {ax1:.3f} {ay0:.3f} L {ax1:.3f} {ay1:.3f} "
            f"L {ax0:.3f} {ay1:.3f} L {ax0:.3f} {ay0:.3f} L {mx:.3f} {ay0:.3f} Z"
        )

    def _circle_ccw_hole_d(cx_mm: float, cy_mm: float, r_mm: float) -> str:
        k = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0
        cx, cy = cx_mm * PT_PER_MM, cy_mm * PT_PER_MM
        r = r_mm * PT_PER_MM
        kr = k * r
        return (
            f"M {cx:.3f} {cy - r:.3f} "
            f"C {cx - kr:.3f} {cy - r:.3f} {cx - r:.3f} {cy - kr:.3f} {cx - r:.3f} {cy:.3f} "
            f"C {cx - r:.3f} {cy + kr:.3f} {cx - kr:.3f} {cy + r:.3f} {cx:.3f} {cy + r:.3f} "
            f"C {cx + kr:.3f} {cy + r:.3f} {cx + r:.3f} {cy + kr:.3f} {cx + r:.3f} {cy:.3f} "
            f"C {cx + r:.3f} {cy - kr:.3f} {cx + kr:.3f} {cy - r:.3f} {cx:.3f} {cy - r:.3f} Z"
        )

    pinholes = []
    if with_pinholes:
        pinholes = [
            _circle_ccw_hole_d(3.6, 3.6, 0.95),
            _circle_ccw_hole_d(w_mm - 3.6, h_mm - 3.6, 0.95),
        ]
    l00_d = " ".join(pinholes + [_rect_cw_d(0.0, 0.0, w_mm, h_mm)])
    l01_inner_ccw = (
        f"M {0.5 * w_pt:.3f} {18.0 * PT_PER_MM:.3f} "
        f"L {18.0 * PT_PER_MM:.3f} {18.0 * PT_PER_MM:.3f} "
        f"L {18.0 * PT_PER_MM:.3f} {(h_mm - 18.0) * PT_PER_MM:.3f} "
        f"L {(w_mm - 18.0) * PT_PER_MM:.3f} {(h_mm - 18.0) * PT_PER_MM:.3f} "
        f"L {(w_mm - 18.0) * PT_PER_MM:.3f} {18.0 * PT_PER_MM:.3f} Z"
    )
    l01_d = " ".join(pinholes + [l01_inner_ccw, _rect_cw_d(0.0, 0.0, w_mm, h_mm)])
    l02_inner_ccw = (
        f"M {0.5 * w_pt:.3f} {12.0 * PT_PER_MM:.3f} "
        f"L {12.0 * PT_PER_MM:.3f} {12.0 * PT_PER_MM:.3f} "
        f"L {12.0 * PT_PER_MM:.3f} {(h_mm - 12.0) * PT_PER_MM:.3f} "
        f"L {(w_mm - 12.0) * PT_PER_MM:.3f} {(h_mm - 12.0) * PT_PER_MM:.3f} "
        f"L {(w_mm - 12.0) * PT_PER_MM:.3f} {12.0 * PT_PER_MM:.3f} Z"
    )
    l02_d = " ".join(pinholes + [l02_inner_ccw, _rect_cw_d(0.0, 0.0, w_mm, h_mm)])

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:cricut="http://developer.cricut.com/schemas/svg/v1" '
        f'width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" '
        f'viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">\n'
        f'  <g id="L00_Base_Warm_Ivory">\n'
        f'    <path fill="#F6F1E3" fill-rule="nonzero" d="{l00_d}" '
        f'cricut:layerName="\'L00_Base_Warm_Ivory\'" cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#F6F1E3\'"/>\n'
        f"  </g>\n"
        f'  <g id="L01_Mid_Sage">\n'
        f'    <path fill="#9EB39B" fill-rule="nonzero" d="{l01_d}" '
        f'cricut:layerName="\'L01_Mid_Sage\'" cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#9EB39B\'"/>\n'
        f"  </g>\n"
        f'  <g id="L02_Top_Forest_Pine">\n'
        f'    <path fill="#1E4D3B" fill-rule="nonzero" d="{l02_d}" '
        f'cricut:layerName="\'L02_Top_Forest_Pine\'" cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#1E4D3B\'"/>\n'
        f"  </g>\n"
        f"</svg>\n"
    )


def test_js_syntax_and_dom_controller() -> None:
    """Verify web/squad_heirloom_inlay.js passes node --check, guards SSR, and renders all 6 motif tiles + live diagram."""
    js_path = ROOT / "web" / "squad_heirloom_inlay.js"
    assert js_path.is_file(), f"Missing JS file: {js_path}"

    chk = subprocess.run(["node", "--check", str(js_path)], cwd=str(ROOT), capture_output=True, text=True)
    assert chk.returncode == 0, f"node --check failed:\n{chk.stderr}"

    ssr = subprocess.run(["node", str(js_path)], cwd=str(ROOT), capture_output=True, text=True)
    assert ssr.returncode == 0, f"SSR windowless execution failed:\n{ssr.stderr}"

    harness = r"""
    const fs = require("fs");
    class MiniEl {
      constructor(tag) {
        this.tagName = String(tag).toUpperCase();
        this.nodeType = 1;
        this.className = "";
        this.id = "";
        this.type = "";
        this.value = "";
        this.checked = false;
        this.textContent = "";
        this._innerHTML = "";
        this.attrs = {};
        this.children = [];
        this.parentNode = null;
        this.listeners = {};
        this.classList = {
          _set: new Set(),
          add: (c) => this.classList._set.add(c),
          remove: (c) => this.classList._set.delete(c),
          contains: (c) => this.classList._set.has(c),
        };
      }
      set innerHTML(v) {
        this._innerHTML = String(v);
        this.children = [];
        const re = /<(div|span|input|h3|label)\b([^>]*)>/g;
        let m;
        while ((m = re.exec(this._innerHTML)) !== null) {
          const attrs = m[2];
          const rm = attrs.match(/data-role="([^"]+)"/);
          const idm = attrs.match(/\bid="([^"]+)"/);
          if (rm) {
            const child = new MiniEl(m[1]);
            child.attrs["data-role"] = rm[1];
            if (idm) child.id = idm[1];
            child.parentNode = this;
            this.children.push(child);
          }
        }
      }
      get innerHTML() { return this._innerHTML; }
      setAttribute(k, v) { this.attrs[k] = String(v); }
      getAttribute(k) { return this.attrs[k] || null; }
      focus() {}
      appendChild(ch) { ch.parentNode = this; this.children.push(ch); return ch; }
      removeChild(ch) { this.children = this.children.filter((x) => x !== ch); ch.parentNode = null; }
      addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
      dispatchEvent(ev) { ((this.listeners[ev.type]) || []).forEach((fn) => fn(ev)); }
      querySelector(sel) {
        const m = sel.match(/^\[data-role="([^"]+)"\]$/);
        const target = m ? m[1] : null;
        if (!target) return null;
        const visit = (node) => {
          if (node.attrs && node.attrs["data-role"] === target) return node;
          for (const ch of node.children || []) {
            const hit = visit(ch);
            if (hit) return hit;
          }
          return null;
        };
        return visit(this);
      }
    }
    global.CustomEvent = class { constructor(t, init) { this.type = t; this.detail = init && init.detail; } };
    global.document = {
      head: new MiniEl("head"),
      getElementById: () => null,
      querySelector: () => null,
      createElement: (t) => new MiniEl(t),
    };
    global.window = global;
    const src = fs.readFileSync(process.argv[1], "utf8");
    eval(src);

    const api = window.VibeCutSquads && window.VibeCutSquads.heirloomInlay;
    if (!api) throw new Error("Missing window.VibeCutSquads.heirloomInlay");
    if (typeof api.renderHeirloomAndInlayPanel !== "function") throw new Error("Missing renderHeirloomAndInlayPanel");
    if (typeof api.getMotifPreviewSvg !== "function") throw new Error("Missing getMotifPreviewSvg");

    const ids = ["none", "family_dog", "sleeping_cat", "memorial_cardinal", "nursery_moon", "pine_crest"];
    for (const id of ids) {
      const svg = api.getMotifPreviewSvg(id);
      if (!svg.startsWith("<svg") || !svg.includes('width="38"') || !svg.includes("<path")) {
        throw new Error("Bad preview SVG for " + id);
      }
    }

    const events = [];
    const mount1 = new MiniEl("div");
    const mount2 = new MiniEl("div");
    const ctrl1 = api.renderHeirloomAndInlayPanel(mount1, {
      spec: { personal_inlay_motif: "family_dog", heirloom_dedication: "FOR MAYA", heirloom_keepsake_pocket: true },
      onChange: (patch, st) => events.push({ patch, st }),
    });
    const ctrl2 = api.renderHeirloomAndInlayPanel(mount2, {});
    const inp1 = ctrl1.querySelector('[data-role="dedication-input"]');
    const inp2 = ctrl2.querySelector('[data-role="dedication-input"]');
    if (!inp1.id || inp1.id === inp2.id) throw new Error("Duplicate DOM input IDs across dual panel mounts");

    const grid = ctrl1.querySelector('[data-role="motif-grid"]');
    if (!grid || grid.children.length !== 6) throw new Error("Expected 6 motif tiles");
    const bp = ctrl1.querySelector('[data-role="blueprint-wrap"]');
    if (!bp.innerHTML.includes("FOR MAYA") || !bp.innerHTML.includes("rotate(-45")) {
      throw new Error("Blueprint diagram missing live dedication or 45-deg tuck slots");
    }
    grid.children[3].listeners.click[0]();
    if (events.length !== 1 || events[0].st.personal_inlay_motif !== "memorial_cardinal") {
      throw new Error("Tile click did not emit memorial_cardinal state update");
    }
    grid.children[3].listeners.keydown[0]({ key: "ArrowRight", preventDefault() {} });
    if (ctrl1.getState().personal_inlay_motif !== "nursery_moon") {
      throw new Error("Keyboard ArrowRight navigation failed");
    }
    console.log("JS_DOM_HARNESS_OK");
    """
    dom_run = subprocess.run(["node", "-e", harness, str(js_path)], cwd=str(ROOT), capture_output=True, text=True)
    assert dom_run.returncode == 0 and "JS_DOM_HARNESS_OK" in dom_run.stdout, (
        f"JS DOM harness failed:\nstdout={dom_run.stdout}\nstderr={dom_run.stderr}"
    )
    print("[PASS] Check 1: web/squad_heirloom_inlay.js syntax, SSR guard, 6 motif tiles, keyboard nav & live L00 diagram verified.")


def test_ascii_engraving_coordinates_and_invariants() -> None:
    """Verify all printable ASCII characters (0x21..0x7E) render non-empty finite coordinates with >= 4.0 mm cut inset."""
    base_svg = _make_compiled_joy_xtra_svg(140.0, 190.0)
    official_pen_hexes = {hx for _, hx in JOY_XTRA_FINE_PENS}

    for code in range(33, 127):
        ch = chr(code)
        glyph = _lookup_glyph_strokes(ch)
        assert glyph is not None and len(glyph) >= 1, f"Empty glyph strokes for ASCII {code} ({ch!r})"
        for stroke in glyph:
            assert len(stroke) >= 2, f"Degenerate <2-point stroke in ASCII {code} ({ch!r})"
            for gx, gy in stroke:
                assert math.isfinite(gx) and math.isfinite(gy), f"Non-finite glyph coord in {ch!r}"

        aug_svg, meta = inject_heirloom_l00_backplate(
            base_svg,
            dedication_text=ch,
            keepsake_pocket=False,
            pen_hex="#111111",
        )
        assert meta["dedication_applied"] is True
        assert meta["pen_hex"] in official_pen_hexes
        assert meta["pen_stroke_width_pt"] == JOY_XTRA_FINE_PEN_WIDTH_PT
        assert meta["min_pen_cut_clearance_mm"] is not None and meta["min_pen_cut_clearance_mm"] >= 4.0, (
            f"ASCII {ch!r} clearance {meta['min_pen_cut_clearance_mm']} < 4.0 mm"
        )

        pen_m = re.search(r'<path\b[^>]*cricut:layerOutputType="\'Draw\'"[^>]*/>', aug_svg)
        cut_m = re.search(r'<g id="L00_Base_Warm_Ivory_Cut">\s*<path\b[^>]*/>', aug_svg)
        assert pen_m is not None and cut_m is not None, f"Missing pen or cut path for ASCII {ch!r}"
        assert cut_m.start() < pen_m.start(), "L00 Cut <path> must appear BEFORE Pen Draw <path> in XML DOM!"

        d_match = re.search(r'\bd="([^"]+)"', pen_m.group(0))
        assert d_match is not None and d_match.group(1).strip()
        nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d_match.group(1))]
        assert len(nums) >= 8 and len(nums) % 2 == 0
        assert all(math.isfinite(v) for v in nums)
        xs = nums[0::2]
        ys = nums[1::2]
        assert (max(xs) - min(xs)) > 1.0 and (max(ys) - min(ys)) > 1.0

    # Verify full 48-character multi-word dedication + idempotent re-invocation (zero slot/pen duplication!)
    ded_48 = "FOR MAYA & LEO - DEC 25 2026 / HEIRLOOM NO. 01!"
    assert len(ded_48) <= 48
    aug_pass1, meta_48 = inject_heirloom_l00_backplate(base_svg, dedication_text=ded_48, keepsake_pocket=True)
    aug_pass2, meta_pass2 = inject_heirloom_l00_backplate(
        aug_pass1, dedication_text="UPDATED - JAN 01 2027", keepsake_pocket=True
    )
    orig_head = re.search(r"<svg\b[^>]*>", base_svg).group(0)
    aug_head = re.search(r"<svg\b[^>]*>", aug_pass2).group(0)
    assert orig_head == aug_head, f"Root <svg> header mutated: {orig_head!r} != {aug_head!r}"
    assert meta_48["min_pen_cut_clearance_mm"] >= 4.0 and meta_pass2["min_pen_cut_clearance_mm"] >= 4.0
    assert len(re.findall(r'data-heirloom-colophon="1"', aug_pass2)) == 1
    cut_m2 = re.search(r'<g id="L00_Base_Warm_Ivory_Cut">\s*(<path\b[^>]*/>)', aug_pass2)
    subs_pass2 = _split_svg_subpaths_and_sample_mm(re.search(r'\bd="([^"]+)"', cut_m2.group(1)).group(1))
    assert len(subs_pass2) == 7, f"Idempotent re-invocation must keep 7 subpaths (4 slots + 2 pinholes + 1 outer), got {len(subs_pass2)}"

    print(
        f"[PASS] Check 2: All 94 printable ASCII glyphs, 48-char colophon & idempotency verified "
        f"(min_pen_cut_clearance_mm={meta_48['min_pen_cut_clearance_mm']:.2f} mm >= 4.0 mm)."
    )


def test_keepsake_pocket_single_piece_and_cut_order() -> None:
    """Verify keepsake_pocket=True prepends 4 smooth 45-deg capsule holes before outer contour and keeps L00 as 1 piece."""
    base_svg = _make_compiled_joy_xtra_svg(140.0, 190.0, with_pinholes=True)
    aug_svg, meta = inject_heirloom_l00_backplate(base_svg, dedication_text=None, keepsake_pocket=True)
    assert meta["keepsake_pocket_applied"] is True
    assert meta["keepsake_slot_count"] == 4
    assert meta["min_slot_edge_margin_mm"] is not None and meta["min_slot_edge_margin_mm"] >= 10.0

    l00_m = re.search(r'<g id="L00_Base_Warm_Ivory">\s*(.*?)\s*</g>', aug_svg, flags=re.DOTALL)
    assert l00_m is not None
    paths_in_l00 = re.findall(r"<path\b[^>]*/>", l00_m.group(1))
    assert len(paths_in_l00) == 1

    d_str = re.search(r'\bd="([^"]+)"', paths_in_l00[0]).group(1)
    subs = _split_svg_subpaths_and_sample_mm(d_str)
    assert len(subs) == 7, f"Expected 7 subpaths (4 slots + 2 pinholes + 1 outer), got {len(subs)}"

    outer_sub_d, outer_ring_mm, outer_area = subs[-1]
    assert outer_area > 20000.0, "Outer perimeter subpath must be LAST and have positive CW area"

    outer_poly = Polygon(outer_ring_mm)
    hole_polys = []
    for idx, (sub_d, ring_mm, s_area) in enumerate(subs[:-1]):
        assert s_area < 0.0, f"Inner hole subpath #{idx} must have opposite negative winding, got {s_area}"
        hp = Polygon(ring_mm)
        assert hp.is_valid and not hp.is_empty
        assert outer_poly.contains(hp), f"Inner hole #{idx} is not strictly contained inside L00 outer perimeter"
        hole_polys.append(hp)
        if idx < 4:
            assert abs(hp.area - 37.164) < 0.35, f"Capsule #{idx} area {hp.area:.3f} mm^2 != ~37.164 mm^2"
            assert "C " in sub_d

    sheet_geom = outer_poly
    for hp in hole_polys:
        sheet_geom = sheet_geom.difference(hp)
    assert sheet_geom.geom_type == "Polygon", f"L00 split into multiple pieces: {sheet_geom.geom_type}"
    assert len(sheet_geom.interiors) == 6

    for idx in range(4):
        d_outer = outer_poly.exterior.distance(hole_polys[idx])
        assert d_outer >= 10.0, f"Capsule #{idx} outer margin {d_outer:.2f} mm < 10.0 mm"
    for i in range(len(hole_polys)):
        for j in range(i + 1, len(hole_polys)):
            neck = hole_polys[i].distance(hole_polys[j])
            assert neck >= 1.2, f"Hole pair ({i}, {j}) peel neck {neck:.2f} mm < 1.2 mm"

    # Also test curved circular ornament L00 (cubic Bezier circle of diameter 120 mm) to verify signed 2D containment!
    r_mm = 60.0
    k = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0
    c_pt = r_mm * PT_PER_MM
    kr_pt = k * c_pt
    circle_cw_d = (
        f"M {c_pt:.3f} 0.000 "
        f"C {c_pt + kr_pt:.3f} 0.000 {2 * c_pt:.3f} {c_pt - kr_pt:.3f} {2 * c_pt:.3f} {c_pt:.3f} "
        f"C {2 * c_pt:.3f} {c_pt + kr_pt:.3f} {c_pt + kr_pt:.3f} {2 * c_pt:.3f} {c_pt:.3f} {2 * c_pt:.3f} "
        f"C {c_pt - kr_pt:.3f} {2 * c_pt:.3f} 0.000 {c_pt + kr_pt:.3f} 0.000 {c_pt:.3f} "
        f"C 0.000 {c_pt - kr_pt:.3f} {c_pt - kr_pt:.3f} 0.000 {c_pt:.3f} 0.000 Z"
    )
    round_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="120.0000mm" height="120.0000mm" '
        f'viewBox="0 0 {2 * c_pt:.4f} {2 * c_pt:.4f}">'
        f'<g id="L00_Base_Ivory"><path fill="#F6F1E3" d="{circle_cw_d}"/></g></svg>'
    )
    _, round_meta = inject_heirloom_l00_backplate(round_svg, dedication_text="ROUND ORNAMENT", keepsake_pocket=True)
    assert round_meta["min_slot_edge_margin_mm"] >= 10.0 and round_meta["min_pen_cut_clearance_mm"] >= 4.0

    print(
        f"[PASS] Check 3: Keepsake pocket preserves L00 as 1 connected piece on rectangular & circular silhouettes "
        f"(min_outer_margin={meta['min_slot_edge_margin_mm']:.2f} mm >= 10.0 mm)."
    )


def test_cricanvas_wasm_audit() -> None:
    """Verify node qa/wasm/audit_joy_xtra.mjs passes with 0.000 mm scale error, 0.4 mm Draw nib, and 100% inner-first cut order."""
    wasm_script = ROOT / "qa" / "wasm" / "audit_joy_xtra.mjs"
    assert wasm_script.is_file(), f"Missing WASM auditor: {wasm_script}"

    w_mm, h_mm = 140.0, 190.0
    base_svg = _make_compiled_joy_xtra_svg(w_mm, h_mm, with_pinholes=True)

    cases = [
        ("pen_only", "FOR MAYA - DEC 25 2026", False, "#000101", 1),
        ("pocket_only", None, True, "#000101", 0),
        ("combined_heirloom", "FOR MAYA - DEC 25 2026", True, "#4A3222", 1),
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        tdir = Path(tmp_dir)
        for label, ded, pocket, phex, expect_pen in cases:
            aug_svg, _ = inject_heirloom_l00_backplate(
                base_svg,
                dedication_text=ded,
                keepsake_pocket=pocket,
                pen_hex=phex,
            )
            svg_file = tdir / f"l00_{label}.svg"
            svg_file.write_text(aug_svg, encoding="utf-8")

            proc = subprocess.run(
                [
                    "node",
                    str(wasm_script),
                    "--single",
                    str(svg_file),
                    str(expect_pen),
                    f"{w_mm:.3f}",
                    f"{h_mm:.3f}",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            assert proc.returncode == 0 and lines, (
                f"CriCanvas.wasm failed on {label} (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
            )
            res = json.loads(lines[-1])
            assert res["pass"] is True, f"WASM pass != True on {label}: {res}"
            assert res["scale_err_mm"] == 0.0, f"Expected 0.000 mm scale error on {label}, got {res['scale_err_mm']}"
            assert res["malformed_pen"] == 0
            assert res["ghost_layer_count"] == 0
            assert res["native_validation_error_count"] == 0
            assert res["mfg_draw_nib_mismatches"] == 0
            if expect_pen > 0:
                assert res["pen"] == 1 and res["pen_paired"] == 1 and res["pen_attached_on_mat"] == 1
                assert res["mfg_draw_packages"] == 1
                assert res["mfg_draw_nib_sizes_mm"] == [0.4]
            if pocket:
                assert res["mfg_cut_order_outer_before_inner_holes"] == 0
                assert res["mfg_cut_order_inner_first_pct"] == 100.0
            if label == "combined_heirloom":
                print(
                    "[PASS] Check 4: CriCanvas.wasm live audit passed -> "
                    + json.dumps(
                        {
                            "pass": res["pass"],
                            "machine": res["machine"],
                            "scale_err_mm": res["scale_err_mm"],
                            "layers": res["layers"],
                            "pen": res["pen"],
                            "pen_paired": res["pen_paired"],
                            "pen_attached_on_mat": res["pen_attached_on_mat"],
                            "mfg_draw_nib_sizes_mm": res["mfg_draw_nib_sizes_mm"],
                            "mfg_cut_order_inner_first_pct": res["mfg_cut_order_inner_first_pct"],
                        }
                    )
                )


def _build_framed_foreground_mask(w_mm: float = 130.0, h_mm: float = 170.0, ppm: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build a realistic boolean framed mat foreground mask with two 1.8 mm corner registration pinholes."""
    w = int(round(w_mm * ppm))
    h = int(round(h_mm * ppm))
    border = int(round(13.0 * ppm))
    mask = np.ones((h, w), dtype=bool)
    mask[border : h - border, border : w - border] = False

    off = int(round(3.6 * ppm))
    rad = max(2, int(round(0.9 * ppm)))
    u8_pin = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(u8_pin, (off, off), rad, 255, thickness=-1)
    cv2.circle(u8_pin, (w - 1 - off, h - 1 - off), rad, 255, thickness=-1)
    pin_mask = u8_pin > 0
    mask[pin_mask] = False
    return mask, pin_mask


def _build_sloped_ground_sill_mask_u8(w_mm: float = 120.0, h_mm: float = 150.0, ppm: float = 5.0) -> np.ndarray:
    """Build a uint8 (0/255) bottom-grounded scenic horizon sill mask with a gentle rolling slope."""
    w = int(round(w_mm * ppm))
    h = int(round(h_mm * ppm))
    mask = np.zeros((h, w), dtype=np.uint8)
    for x in range(w):
        y_hill = int(round(0.72 * h + 1.4 * ppm * math.sin(2.0 * math.pi * x / float(w))))
        mask[y_hill:, x] = 255
    return mask


def _build_circular_ring_ornament_u8_01(diam_mm: float = 95.0, ppm: float = 5.0) -> np.ndarray:
    """Build a floating uint8 {0, 1} circular ring ornament with empty outer margin."""
    n = int(round((diam_mm + 16.0) * ppm))
    c = n // 2
    img = np.zeros((n, n), dtype=np.uint8)
    cv2.circle(img, (c, c), int(round(0.5 * diam_mm * ppm)), 1, thickness=-1)
    cv2.circle(img, (c, c), int(round(0.32 * diam_mm * ppm)), 0, thickness=-1)
    return img


def test_personal_silhouette_inlay_motifs() -> None:
    """Verify all 5 personal inlay motifs preserve cc_after == 1, dtype, pinholes, and >= 1.25 mm bridge thickness."""
    catalog = list_personal_inlay_motifs()
    assert tuple(m["id"] for m in catalog) == VALID_PERSONAL_INLAY_MOTIFS
    for entry in catalog:
        assert entry["svg_path"].startswith("M ") and entry["short_label"]

    ppm = 5.0
    framed_bool, pinholes = _build_framed_foreground_mask(ppm=ppm)
    sill_u8 = _build_sloped_ground_sill_mask_u8(ppm=ppm)
    ring_01 = _build_circular_ring_ornament_u8_01(ppm=ppm)

    noop_b, noop_meta = apply_personal_inlay_to_mask(framed_bool, "none", ppm=ppm)
    assert noop_b.dtype == np.bool_ and np.array_equal(noop_b, framed_bool) and noop_meta["applied"] is False
    noop_u, _ = apply_personal_inlay_to_mask(sill_u8, "none", ppm=ppm)
    assert noop_u.dtype == np.uint8 and np.array_equal(noop_u, sill_u8)

    r_125 = max(1, int(round(0.5 * 1.25 * ppm)))
    r_140 = max(1, int(round(0.5 * 1.40 * ppm)))
    k_125 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_125 + 1, 2 * r_125 + 1))
    k_140 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_140 + 1, 2 * r_140 + 1))

    active_motifs = ("family_dog", "sleeping_cat", "memorial_cardinal", "nursery_moon", "pine_crest")
    summary_metrics = {}
    for motif_id in active_motifs:
        for mask_name, base_mask in (("framed_bool", framed_bool), ("sill_u8", sill_u8), ("ring_01", ring_01)):
            out_mask, meta = apply_personal_inlay_to_mask(base_mask, motif_id, ppm=ppm)
            assert out_mask.shape == base_mask.shape
            assert out_mask.dtype == base_mask.dtype
            if mask_name == "sill_u8":
                assert set(np.unique(out_mask).tolist()).issubset({0, 255})
            elif mask_name == "ring_01":
                assert set(np.unique(out_mask).tolist()).issubset({0, 1})

            assert meta["applied"] is True
            assert meta["cc_before"] == 1 and meta["cc_after"] == 1, f"{motif_id} on {mask_name}: {meta}"
            assert meta["added_area_mm2"] >= 45.0, f"{motif_id} area too small: {meta['added_area_mm2']} mm^2"
            assert meta["min_feature_thickness_mm"] >= 1.25, (
                f"{motif_id} on {mask_name} min_feature_thickness_mm={meta['min_feature_thickness_mm']} < 1.25"
            )
            assert meta["base_ligament_mm"] >= 1.40, (
                f"{motif_id} on {mask_name} base_ligament_mm={meta['base_ligament_mm']} < 1.40"
            )

            out_b = out_mask > 0
            base_b = base_mask > 0
            if mask_name == "framed_bool":
                assert not out_b[pinholes].any(), f"{motif_id} occluded registration pinholes!"

            cc_check = int(cv2.connectedComponents(out_b.astype(np.uint8), connectivity=8)[0] - 1)
            assert cc_check == 1, f"{motif_id} produced {cc_check} foreground components!"

            added_b = out_b & (~base_b)
            opened_125 = cv2.morphologyEx(out_b.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_125) > 0
            opened_140 = cv2.morphologyEx(out_b.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_140) > 0
            cc_125 = int(cv2.connectedComponents(opened_125.astype(np.uint8), connectivity=8)[0] - 1)
            cc_140 = int(cv2.connectedComponents(opened_140.astype(np.uint8), connectivity=8)[0] - 1)
            assert cc_125 == 1 and cc_140 == 1, (
                f"{motif_id} on {mask_name} split under morphological opening (cc_125={cc_125}, cc_140={cc_140})"
            )
            retained_ratio = float((opened_125 & added_b).sum()) / float(max(1, int(added_b.sum())))
            assert retained_ratio >= 0.96, (
                f"{motif_id} on {mask_name} had thin <1.25 mm features eroded (retained={retained_ratio:.3f})"
            )
            if mask_name == "framed_bool":
                summary_metrics[motif_id] = (
                    meta["cc_after"],
                    meta["min_feature_thickness_mm"],
                    meta["base_ligament_mm"],
                    meta["added_area_mm2"],
                )

    # Also verify multi-component mask (cc_before == 2 -> cc_after == 2) and high-res ppm=10.0
    two_cc = sill_u8.copy()
    cv2.circle(two_cc, (90, 90), 22, 255, thickness=-1)
    _, meta_2cc = apply_personal_inlay_to_mask(two_cc, "family_dog", ppm=5.0)
    assert meta_2cc["cc_before"] == 2 and meta_2cc["cc_after"] == 2
    hi_framed, _ = _build_framed_foreground_mask(w_mm=100.0, h_mm=130.0, ppm=10.0)
    _, meta_10 = apply_personal_inlay_to_mask(hi_framed, "pine_crest", ppm=10.0)
    assert meta_10["cc_after"] == 1 and meta_10["min_feature_thickness_mm"] >= 1.25

    print(f"[PASS] Check 5: All 5 personal inlay motifs certified (cc==1, >=1.25 mm features): {summary_metrics}")


def test_architecture_hygiene() -> None:
    """Verify qa/check_architecture.py passes with zero violations."""
    venv_py = ROOT / ".venv" / "bin" / "python3"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    proc = subprocess.run(
        [py_exe, str(ROOT / "qa" / "check_architecture.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"check_architecture.py failed:\n{proc.stdout}\n{proc.stderr}"
    print("[PASS] Check 6: qa/check_architecture.py passed cleanly.")


def main() -> int:
    test_js_syntax_and_dom_controller()
    test_ascii_engraving_coordinates_and_invariants()
    test_keepsake_pocket_single_piece_and_cut_order()
    test_cricanvas_wasm_audit()
    test_personal_silhouette_inlay_motifs()
    test_architecture_hygiene()
    print("ALL SQUAD BETA HEIRLOOM & PERSONAL INLAY TESTS PASSED (6/6).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
