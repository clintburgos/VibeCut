"""Standalone verification suite for Squad Gamma: Gentle-Hands ergonomics, Kitchen-Table time budget, JS UI, and CriCanvas.wasm."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concepts import assembly_guide, cricut_exporter, quality_gate
from contracts import (
    CARDSTOCK_72_SWATCHES,
    CraftSpec,
    GENTLE_HANDS_MAX_LAYERS,
    GENTLE_HANDS_MIN_DELTA_L_STAR,
    GENTLE_HANDS_MIN_PEEL_NECK_MM,
    MIN_LAYERS,
    SCALE_ERR_MAX_MM,
    validate_and_normalize_spec,
)
from engine.ergonomics_and_time_budget import (
    apply_ergonomic_and_time_constraints,
    compute_kitchen_table_time_budget,
    evaluate_gentle_hands_ergonomics,
    hex_to_cie_l_star,
    srgb_to_cie_l_star,
)
from qa.wasm_runner import run_wasm_single


def test_js_syntax_and_dom_controller() -> None:
    """Verify node --check passes and the IIFE works safely in headless Node and mock DOM."""
    js_path = ROOT / "web" / "squad_ergonomics_time.js"
    assert js_path.is_file(), f"Missing {js_path}"
    src = js_path.read_text(encoding="utf-8")
    assert "fetch(" not in src and "https://" not in src and "http://" not in src, (
        "web/squad_ergonomics_time.js must contain zero external network/CDN calls under MCP CSP"
    )

    chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
    assert chk.returncode == 0, f"node --check failed: {chk.stderr}"

    # 1. Headless Node guard (`typeof window === "undefined"`) must exit cleanly.
    headless = subprocess.run(
        ["node", "-e", f"require({json.dumps(str(js_path))}); console.log('HEADLESS_OK');"],
        capture_output=True,
        text=True,
    )
    assert headless.returncode == 0 and "HEADLESS_OK" in headless.stdout, headless.stderr

    # 2. Mock minimal browser DOM in Node to verify VibeCutSquads.ergonomicsTime rendering & interactions.
    dom_probe = f"""
    const fs = require("fs");
    function makeEl(tag) {{
      return {{
        tagName: String(tag).toUpperCase(),
        nodeType: 1,
        id: "",
        className: "",
        textContent: "",
        style: {{}},
        dataset: {{}},
        attrs: {{}},
        children: [],
        listeners: {{}},
        set innerHTML(v) {{ if (v === "") this.children = []; }},
        get innerHTML() {{ return ""; }},
        setAttribute(k, v) {{ this.attrs[k] = String(v); }},
        appendChild(ch) {{ this.children.push(ch); return ch; }},
        addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
      }};
    }}
    const headEl = makeEl("head");
    const hostEl = makeEl("div");
    global.window = {{}};
    global.document = {{
      head: headEl,
      getElementById(id) {{ return headEl.children.find((c) => c.id === id) || null; }},
      querySelector(sel) {{ return sel === "#ergo-slot" ? hostEl : null; }},
      createElement(tag) {{ return makeEl(tag); }},
      createTextNode(txt) {{ return {{ nodeType: 3, textContent: String(txt) }}; }},
    }};
    require({json.dumps(str(js_path))});
    const api = global.window.VibeCutSquads && global.window.VibeCutSquads.ergonomicsTime;
    if (!api || typeof api.renderErgonomicsAndTimePanel !== "function") {{
      throw new Error("Missing window.VibeCutSquads.ergonomicsTime.renderErgonomicsAndTimePanel");
    }}
    const patches = [];
    const res = api.renderErgonomicsAndTimePanel(hostEl, {{
      spec: {{ ergonomic_preset: "gentle_hands", time_budget_min: 30, max_layers: 7 }},
      swatches: [
        {{ layer_idx: 0, swatch_name: "Slate Pewter", swatch_hex: "#6F7882" }},
        {{ layer_idx: 1, swatch_name: "Pewter Mist", swatch_hex: "#929BA3" }},
      ],
      onPatchSpec(p) {{ patches.push(p); }},
    }});
    function collectText(node) {{
      let out = node.textContent || "";
      for (const ch of (node.children || [])) out += " " + collectText(ch);
      return out;
    }}
    const allText = collectText(hostEl);
    console.log(JSON.stringify({{
      score: res.ergonomics.ergonomic_score,
      swaps: res.ergonomics.swap_recommendations.length,
      totalMin: res.timeBudget.total_evening_min,
      hasStandard: allText.includes("STANDARD PRECISION"),
      hasGentle: allText.includes("GENTLE HANDS"),
      hasClock: allText.includes("NO CAP") && allText.includes("30 MIN") && allText.includes("45 MIN") && allText.includes("60 MIN"),
      hasMeter: allText.includes("SETUP 3.5M") && allText.includes("JOY XTRA CUT") && allText.includes("FOAM STACK"),
      hasSwapBtn: allText.includes("1-CLICK SWAP"),
    }}));
    """
    dom_run = subprocess.run(["node", "-e", dom_probe], capture_output=True, text=True)
    assert dom_run.returncode == 0, f"DOM probe failed: {dom_run.stderr}"
    payload = json.loads(dom_run.stdout.strip())
    assert payload["hasStandard"] and payload["hasGentle"], payload
    assert payload["hasClock"] and payload["hasMeter"] and payload["hasSwapBtn"], payload
    assert payload["swaps"] == 1, payload


def test_apply_ergonomic_and_time_constraints_matrix() -> None:
    """Verify CraftSpec normalization across all presets and 30/45/60-min evening budgets."""
    expected_caps = {
        ("standard", None): 14,
        ("standard", 30): 7,
        ("standard", 45): 9,
        ("standard", 60): 11,
        ("gentle_hands", None): 8,
        ("gentle_hands", 30): 7,
        ("gentle_hands", 45): 8,
        ("gentle_hands", 60): 8,
    }
    for (preset, budget), expected_layers in expected_caps.items():
        raw_spec = CraftSpec(
            prompt="Layered woodland owl in moonlit pine arch",
            mode="shadowbox_framed",
            max_layers=14,
            allow_multipiece_applique=True,
            lettering_mode="applique_letters",
            custom_text="GOODNIGHT",
            ergonomic_preset=preset,
            time_budget_min=budget,
        )
        norm_spec, summary = apply_ergonomic_and_time_constraints(raw_spec)
        # Must remain 100% idempotent with canonical validate_and_normalize_spec!
        revalidated = validate_and_normalize_spec(norm_spec)
        assert norm_spec == revalidated
        assert norm_spec.max_layers == expected_layers, (preset, budget, norm_spec.max_layers)
        assert summary["effective_max_layers"] == expected_layers

        if preset == "gentle_hands":
            assert norm_spec.allow_multipiece_applique is False
            assert norm_spec.lettering_mode == "stencil_cutout"
            assert summary["target_min_neck_mm"] == GENTLE_HANDS_MIN_PEEL_NECK_MM == 1.60
            assert summary["multipiece_disabled"] is True
            assert summary["lettering_coerced_to_stencil"] is True
            assert norm_spec.max_layers <= GENTLE_HANDS_MAX_LAYERS
        else:
            assert norm_spec.allow_multipiece_applique is True
            assert norm_spec.lettering_mode == "applique_letters"

    # Verify floor at MIN_LAYERS = 6 and hyphenated slug tolerance.
    low_spec, low_sum = apply_ergonomic_and_time_constraints(
        CraftSpec(prompt="Simple pine tree", max_layers=MIN_LAYERS, ergonomic_preset="gentle-hands", time_budget_min=30)
    )
    assert low_spec.ergonomic_preset == "gentle_hands"
    assert low_spec.max_layers == MIN_LAYERS
    assert low_sum["layers_clamped"] is False


def test_evaluate_gentle_hands_ergonomics_contrast_and_swaps() -> None:
    """Verify CIE L* accuracy, muddy-pair Colorplan swap generation, score ordering, and bench rituals."""
    assert round(srgb_to_cie_l_star(0, 0, 0), 4) == 0.0
    assert round(srgb_to_cie_l_star(255, 255, 255), 4) == 100.0
    assert hex_to_cie_l_star("#17191C") < 12.0
    assert hex_to_cie_l_star("#F6F1E3") > 93.0

    high_contrast_stack: List[Dict[str, object]] = [
        {"layer_idx": 0, "swatch_name": "Midnight Navy", "swatch_hex": "#1B2A4A"},
        {"layer_idx": 1, "swatch_name": "Warm Ivory", "swatch_hex": "#F6F1E3"},
        {"layer_idx": 2, "swatch_name": "Forest Pine", "swatch_hex": "#1B432C"},
        {"layer_idx": 3, "swatch_name": "Buttercream", "swatch_hex": "#F7E49C"},
        {"layer_idx": 4, "swatch_name": "Crimson", "swatch_hex": "#C8232C"},
        {"layer_idx": 5, "swatch_name": "Cream Parchment", "swatch_hex": "#EFE3C8"},
    ]
    hi_eval = evaluate_gentle_hands_ergonomics(
        high_contrast_stack,
        min_neck_mm=1.65,
        multipiece_count=0,
        preset="gentle_hands",
    )
    assert hi_eval["passes_gentle_hands"] is True
    assert hi_eval["ergonomic_score"] == 100
    assert hi_eval["muddy_pair_count"] == 0
    assert hi_eval["min_adjacent_delta_l_star"] >= GENTLE_HANDS_MIN_DELTA_L_STAR
    assert hi_eval["swap_recommendations"] == []
    ritual_titles = hi_eval["bench_ritual_titles"]
    assert "Pin-Pen / Zero-Tweezer" in ritual_titles
    assert "6mm Dry Tape-Runner" in ritual_titles
    assert "Warm-Light 2700K/Squint Check" in ritual_titles

    # Muddy low-contrast stack (adjacent ΔL* < 15.0) + thin neck + multipiece islands.
    muddy_stack: List[Dict[str, object]] = [
        {"layer_idx": 0, "swatch_name": "Slate Pewter", "swatch_hex": "#6F7882"},
        {"layer_idx": 1, "swatch_name": "Pewter Mist", "swatch_hex": "#929BA3"},
        {"layer_idx": 2, "swatch_name": "Dove Grey", "swatch_hex": "#AEB5BC"},
        {"layer_idx": 3, "swatch_name": "Pale Sage", "swatch_hex": "#B8CCB4"},
    ]
    lo_eval = evaluate_gentle_hands_ergonomics(
        muddy_stack,
        min_neck_mm=1.15,
        multipiece_count=2,
        preset="gentle_hands",
    )
    assert lo_eval["passes_gentle_hands"] is False
    assert lo_eval["muddy_pair_count"] == 3
    assert lo_eval["checks"]["peel_neck_ok"] is False
    assert lo_eval["checks"]["zero_tweezer_single_piece_ok"] is False
    assert lo_eval["ergonomic_score"] < 45 < hi_eval["ergonomic_score"]
    assert len(lo_eval["swap_recommendations"]) >= 1

    catalog_hexes = {hx.upper() for _name, hx in CARDSTOCK_72_SWATCHES}
    overrides = lo_eval["recommended_layer_color_overrides"]
    repaired_stack = []
    for row in muddy_stack:
        idx = int(row["layer_idx"])
        new_hx = overrides.get(idx, str(row["swatch_hex"]))
        assert new_hx.upper() in catalog_hexes
        repaired_stack.append({"layer_idx": idx, "swatch_hex": new_hx})

    repaired_eval = evaluate_gentle_hands_ergonomics(
        repaired_stack,
        min_neck_mm=1.60,
        multipiece_count=0,
        preset="gentle_hands",
    )
    assert repaired_eval["muddy_pair_count"] == 0, repaired_eval["adjacent_pairs"]
    assert repaired_eval["passes_gentle_hands"] is True
    assert repaired_eval["ergonomic_score"] == 100


def test_compute_kitchen_table_time_budget_math_and_monotonicity() -> None:
    """Verify exact minute decomposition, monotonicity, and over-budget time-saving remedies."""
    base = compute_kitchen_table_time_budget(
        est_cut_min=8.4,
        layers=7,
        mats=5,
        budget_min=30,
        multipiece_layers=0,
    )
    assert base["setup_packaway_min"] == 3.5
    assert base["machine_cut_and_mat_min"] == round(8.4 + 5 * 0.6, 1) == 11.4
    assert base["foam_assembly_min"] == round(6 * 1.35, 1) == 8.1
    assert base["total_evening_min"] == 23.0
    assert base["fits_budget"] is True
    assert base["headroom_min"] == 7.0
    assert base["suggestions"] == []

    # Strict monotonicity across layers (6..14), mats, cut minutes, and multipiece layers.
    prev_total = 0.0
    for n_layers in range(6, 15):
        cur = compute_kitchen_table_time_budget(
            est_cut_min=5.0 + n_layers * 0.9,
            layers=n_layers,
            mats=n_layers - 1,
            budget_min=45,
            multipiece_layers=0,
        )
        assert cur["total_evening_min"] > prev_total
        prev_total = cur["total_evening_min"]

    with_mp = compute_kitchen_table_time_budget(14.0, layers=11, mats=9, budget_min=30, multipiece_layers=2)
    without_mp = compute_kitchen_table_time_budget(14.0, layers=11, mats=9, budget_min=30, multipiece_layers=0)
    assert with_mp["total_evening_min"] > without_mp["total_evening_min"]
    assert with_mp["fits_budget"] is False
    assert with_mp["headroom_min"] < 0.0
    assert len(with_mp["suggestions"]) >= 2
    joined = " ".join(with_mp["suggestions"])
    assert "Gentle-Hands" in joined and "max_layers" in joined


def test_gentle_hands_cricanvas_wasm_certification() -> Dict[str, object]:
    """Compile a 6-layer Gentle-Hands shadowbox and certify 10/10 QA + 0.000 mm CriCanvas.wasm scale."""
    spec, spec_summary = apply_ergonomic_and_time_constraints(
        CraftSpec(
            prompt="Gentle-Hands high-contrast pine hearth arch",
            mode="shadowbox_framed",
            w_mm=127.0,
            h_mm=177.8,
            max_layers=6,
            allow_multipiece_applique=True,
            lettering_mode="applique_letters",
            ergonomic_preset="gentle_hands",
            time_budget_min=30,
        )
    )
    assert spec.allow_multipiece_applique is False
    assert spec_summary["target_min_neck_mm"] == 1.60

    ppm = 5.0
    w_mm, h_mm = spec.w_mm, spec.h_mm
    w_px, h_px = int(round(w_mm * ppm)), int(round(h_mm * ppm))
    colors = ["#1B2A4A", "#F6F1E3", "#1B432C", "#F7E49C", "#C8232C", "#EFE3C8"]
    insets_mm = [None, 38.0, 32.0, 26.0, 20.0, 14.0]
    masks = []
    for ins in insets_mm:
        mask = np.ones((h_px, w_px), dtype=bool)
        if ins is not None:
            pad = int(round(ins * ppm))
            mask[pad : h_px - pad, pad : w_px - pad] = False
        masks.append(mask)
    bondings = ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(masks) - 1)

    with tempfile.TemporaryDirectory(prefix="vibecut_gamma_") as work_str:
        work_dir = Path(work_str)
        placements, eff_bondings, swatches, colors_72, layer_names = assembly_guide.plan_foam(
            masks, colors, bondings, ppm=ppm, preserve_colors=True, has_frame=True
        )
        comp = cricut_exporter.compile_svg(
            masks=masks,
            colors=colors_72,
            layer_names=layer_names,
            bondings=eff_bondings,
            pen_draw_paths=[],
            ppm=ppm,
            target_w_mm=w_mm,
            target_h_mm=h_mm,
            raw_svg_path=work_dir / "_raw.svg",
            hard_svg_path=work_dir / "cricut_joy_xtra.svg",
        )
        cut_adv = cricut_exporter.advise_cut(Path(comp["svg_path"]), colors_72, w_mm, h_mm)
        cert = quality_gate.certify(
            svg_path=Path(comp["svg_path"]),
            placements=placements,
            maxP=quality_gate.count_max_pieces(masks),
            target_w_mm=w_mm,
            target_h_mm=h_mm,
            layers=len(masks),
            expect_pen=0,
            wasm_audit_fn=run_wasm_single,
            masks=masks,
            pen_draw_paths=[],
            ppm=ppm,
            colors=colors_72,
            min_neck_mm=GENTLE_HANDS_MIN_PEEL_NECK_MM,
            frame_tail=1,
            mode=spec.mode,
            max_layers=spec.max_layers,
            allow_multipiece_applique=spec.allow_multipiece_applique,
            run_virtual_vm=True,
        )

    assert cert["qa"]["checks"]["10_peel_integrity"] is True, cert["qa"]
    assert int(cert["qa"]["metrics"].get("peel_fractures", 0)) == 0, cert["qa"]["metrics"]
    certified_neck_mm = float(
        cert["qa"]["metrics"].get("min_peel_neck_mm", GENTLE_HANDS_MIN_PEEL_NECK_MM)
    )
    ergo = evaluate_gentle_hands_ergonomics(
        swatches,
        min_neck_mm=certified_neck_mm,
        multipiece_count=0,
        preset=spec.ergonomic_preset,
    )
    evening = compute_kitchen_table_time_budget(
        est_cut_min=float(cut_adv["est_cut_min"]),
        layers=len(masks),
        mats=int(cut_adv["mats"]),
        budget_min=spec.time_budget_min,
        multipiece_layers=0,
    )

    assert cert["wasm"]["pass"] is True, cert["wasm"]
    assert float(cert["wasm"]["scale_err_mm"]) <= SCALE_ERR_MAX_MM
    assert cert["qa"]["overall"] == "PASS" and cert["qa"]["score"] == "10/10", cert["qa"]
    assert cert["qa"]["metrics"]["virtual_cricut_vm"]["passed"] is True
    assert ergo["passes_gentle_hands"] is True and ergo["ergonomic_score"] == 100
    assert evening["fits_budget"] is True
    return {
        "wasm": cert["wasm"],
        "qa_score": cert["qa"]["score"],
        "min_peel_neck_mm": certified_neck_mm,
        "ergonomic_score": ergo["ergonomic_score"],
        "total_evening_min": evening["total_evening_min"],
    }


def main() -> None:
    test_js_syntax_and_dom_controller()
    print("[PASS] 1/5 web/squad_ergonomics_time.js syntax, CSP purity, and DOM controller verified")

    test_apply_ergonomic_and_time_constraints_matrix()
    print("[PASS] 2/5 apply_ergonomic_and_time_constraints verified across standard/gentle_hands x None/30/45/60m")

    test_evaluate_gentle_hands_ergonomics_contrast_and_swaps()
    print("[PASS] 3/5 evaluate_gentle_hands_ergonomics CIE L* contrast, Colorplan swaps, and bench rituals verified")

    test_compute_kitchen_table_time_budget_math_and_monotonicity()
    print("[PASS] 4/5 compute_kitchen_table_time_budget decomposition, monotonicity, and budget remedies verified")

    wasm_summary = test_gentle_hands_cricanvas_wasm_certification()
    print(
        "[PASS] 5/5 CriCanvas.wasm Gentle-Hands certification passed: "
        f"qa={wasm_summary['qa_score']}, wasm_pass={wasm_summary['wasm']['pass']}, "
        f"scale_err_mm={wasm_summary['wasm']['scale_err_mm']:.3f}, "
        f"min_neck_mm={wasm_summary['min_peel_neck_mm']}, "
        f"ergo_score={wasm_summary['ergonomic_score']}/100, "
        f"evening_min={wasm_summary['total_evening_min']}m"
    )
    print("SQUAD GAMMA ERGONOMICS & TIME BUDGET SUITE: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
