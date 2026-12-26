#!/usr/bin/env python3
"""Deterministic property-based & adversarial fuzz suite for VibeCut Maker-Suite engines, SVGs, jigs, HTTP & MCP.

Targets:
  1. Stash Shield & Sacrificial 20x20 mm Test-Cut Coupon (`engine/stash_test_coupon.py`) + CriCanvas.wasm.
  2. Heirloom L00 Backplate, 0.40 mm Joy Pen Colophon, Keepsake Pocket & Personal Inlays (`engine/heirloom_and_inlay.py`).
  3. Gentle-Hands Ergonomics, Locked-Palette Swap Isolation & Evening Time-Budget Clock (`engine/ergonomics_and_time_budget.py`).
  4. Tsuri Bridge Stress Heatmap (<0.5s) & 90-deg Corner Stacking Jig (`engine/tsuri_heatmap_and_jig.py`) + CriCanvas.wasm.
  5. End-to-End `engine/maker_suite.py` Bundle/ZIP Materialization, FastAPI HTTP & JSON-RPC MCP <=1 MiB Endpoints.

Usage:
    .venv/bin/python3 -u qa/fuzz_maker_suite.py --quick
    .venv/bin/python3 -u qa/fuzz_maker_suite.py --soak
    .venv/bin/python3 -u qa/fuzz_maker_suite.py --soak --seed 20261226
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET
import zipfile

import cv2
from fastapi.testclient import TestClient
import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import (  # noqa: E402
    CARDSTOCK_72_SWATCHES,
    CraftSpec,
    GENTLE_HANDS_MAX_LAYERS,
    GENTLE_HANDS_MIN_DELTA_L_STAR,
    GENTLE_HANDS_MIN_PEEL_NECK_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    JOY_XTRA_FINE_PENS,
    JOY_XTRA_HARD_W_MM,
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    JOY_XTRA_ROLLER_MARGIN_MM,
    MAX_HEIRLOOM_DEDICATION_LEN,
    MIN_LAYERS,
    MM_PER_PT,
    PT_PER_MM,
    SCALE_ERR_MAX_MM,
    SIZE_PRESETS_MM,
    US_LETTER_H_MM,
    US_LETTER_W_MM,
    VALID_PAPER_FINISHES,
    VALID_PERSONAL_INLAY_MOTIFS,
    VM_PEEL_NECK_FAIL_MM,
    validate_and_normalize_spec,
)
from engine.ergonomics_and_time_budget import (  # noqa: E402
    apply_ergonomic_and_time_constraints,
    compute_kitchen_table_time_budget,
    evaluate_gentle_hands_ergonomics,
)
from engine.heirloom_and_inlay import (  # noqa: E402
    _lookup_glyph_strokes,
    _split_svg_subpaths_and_sample_mm,
    apply_personal_inlay_to_mask,
    inject_heirloom_l00_backplate,
    list_personal_inlay_motifs,
)
from engine.maker_suite import (  # noqa: E402
    apply_personal_inlay_to_ctx_masks,
    build_maker_suite_preview,
    materialize_project_maker_suite,
    parse_maker_suite_nl_patch,
)
from engine.stash_test_coupon import (  # noqa: E402
    compile_test_cut_coupon_svg,
    compute_us_letter_trim_guide,
)
from engine.tsuri_heatmap_and_jig import (  # noqa: E402
    analyze_masks_tsuri_bridge_heatmap,
    analyze_svg_tsuri_bridge_heatmap,
    compile_corner_registration_jig_svg,
)
import mcp_server.vibecut_mcp as mcp_mod  # noqa: E402
from qa.wasm_runner import run_wasm_single  # noqa: E402
import server.app as srv_mod  # noqa: E402

OFFICIAL_PEN_HEXES = frozenset(hx.upper() for _, hx in JOY_XTRA_FINE_PENS)
SWATCH_HEX_POOL: Tuple[str, ...] = tuple(hx.upper() for _, hx in CARDSTOCK_72_SWATCHES)
ACTIVE_INLAY_MOTIFS: Tuple[str, ...] = tuple(m for m in VALID_PERSONAL_INLAY_MOTIFS if m != "none")
MAX_MCP_RESULT_BYTES = 1_048_576

XML_HOSTILE_STRINGS: Tuple[str, ...] = (
    '"/></svg><script>window.__pwn=1</script>',
    "& < > \" ' &amp; &lt; &gt;",
    "' onload='alert(1)' data-x=\"<foreignObject>\"",
    "]]></g><script>evil()</script><!--",
    "<img src=x onerror=alert(1)>",
    "Glitter & \"Foil\" <80lb> 'Gold'",
)

ADVERSARIAL_DEDICATIONS: Tuple[str, ...] = (
    "",
    "   \t\n\r   ",
    "\x00\x01\x02\x07\x08\x0b\x0c\x0e\x1b\x1f\x7f",
    "A",
    '"/></svg><script>alert(1)</script>',
    "For Cafe\u0301 Noe\u0308l & Rene\u0301e — 2026!",
    "🎄✨❤️ FOR MAYA & LEO 🐶🐱",
    "שלום עולם مرحبا FOR MOM 2026",
    "LINE1\nLINE2\tLINE3\r\nLINE4",
    "".join(chr(c) for c in range(33, 81)),
    "".join(chr(c) for c in range(81, 127)),
    "W" * 500,
    "FOR FAMILY " * 45,
    "&<>\"'\\/~`!@#$%^*()_+-=[]{}|:;,.?",
)

_NUM_TOKEN_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[Nn][Aa][Nn]|[-+]?[Ii][Nn][Ff](?:inity)?")


def _assert_well_formed_finite_svg(svg_xml: str, context: str) -> ET.Element:
    """Parse SVG XML strictly, reject <script>/<foreignObject> or double-escaped entities, and verify finite path numbers."""
    assert isinstance(svg_xml, str) and svg_xml.strip(), f"{context}: empty SVG string"
    assert "&amp;amp;" not in svg_xml, f"{context}: double-escaped XML entity in SVG"
    try:
        root = ET.fromstring(svg_xml)
    except ET.ParseError as exc:
        raise AssertionError(f"{context}: malformed XML SVG: {exc}\n{svg_xml[:500]}") from exc

    for elem in root.iter():
        local = elem.tag.rsplit("}", 1)[-1].lower() if isinstance(elem.tag, str) else ""
        assert local not in ("script", "foreignobject", "iframe"), f"{context}: forbidden tag <{local}> in SVG"
        for attr_k, attr_v in elem.attrib.items():
            low_k = attr_k.lower()
            assert not low_k.startswith("on"), f"{context}: inline event handler {attr_k} in SVG"
            if low_k.endswith("d") and (attr_k == "d" or attr_k.endswith("}d")):
                assert "nan" not in attr_v.lower() and "inf" not in attr_v.lower(), (
                    f"{context}: NaN/Inf token in path d: {attr_v[:120]}"
                )
                for tok in _NUM_TOKEN_RE.findall(attr_v):
                    val = float(tok)
                    assert math.isfinite(val), f"{context}: non-finite path coordinate {tok!r}"
    return root


def _strict_json_loads(raw_json: str, context: str) -> Any:
    """Parse RFC-8259 JSON strictly, failing immediately on non-standard NaN or Infinity tokens."""
    def _forbid_const(tok: str) -> Any:
        raise AssertionError(f"{context}: illegal non-RFC-8259 JSON token {tok!r}")

    return json.loads(raw_json, parse_constant=_forbid_const)


def _make_base_joy_xtra_svg(
    w_mm: float,
    h_mm: float,
    *,
    l00_id: str = "L00_Base_Warm_Ivory",
    single_quotes: bool = False,
    with_pinholes: bool = True,
    extra_cut_stroke: str = "",
    existing_unsnapped_pen: bool = False,
) -> str:
    """Synthesize a 1:1 Joy Xtra multi-layer SVG for Heirloom L00 and Tsuri fuzzing."""
    w_pt = w_mm * PT_PER_MM
    h_pt = h_mm * PT_PER_MM

    def _rect_cw_d(x0_mm: float, y0_mm: float, x1_mm: float, y1_mm: float) -> str:
        mx = 0.5 * (x0_mm + x1_mm) * PT_PER_MM
        ax0, ay0 = x0_mm * PT_PER_MM, y0_mm * PT_PER_MM
        ax1, ay1 = x1_mm * PT_PER_MM, y1_mm * PT_PER_MM
        return (
            f"M {mx:.4f} {ay0:.4f} L {ax1:.4f} {ay0:.4f} L {ax1:.4f} {ay1:.4f} "
            f"L {ax0:.4f} {ay1:.4f} L {ax0:.4f} {ay0:.4f} L {mx:.4f} {ay0:.4f} Z"
        )

    def _circle_ccw_d(cx_mm: float, cy_mm: float, r_mm: float) -> str:
        k = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0
        cx, cy = cx_mm * PT_PER_MM, cy_mm * PT_PER_MM
        r = r_mm * PT_PER_MM
        kr = k * r
        return (
            f"M {cx:.4f} {cy - r:.4f} "
            f"C {cx - kr:.4f} {cy - r:.4f} {cx - r:.4f} {cy - kr:.4f} {cx - r:.4f} {cy:.4f} "
            f"C {cx - r:.4f} {cy + kr:.4f} {cx - kr:.4f} {cy + r:.4f} {cx:.4f} {cy + r:.4f} "
            f"C {cx + kr:.4f} {cy + r:.4f} {cx + r:.4f} {cy + kr:.4f} {cx + r:.4f} {cy:.4f} "
            f"C {cx + r:.4f} {cy - kr:.4f} {cx + kr:.4f} {cy - r:.4f} {cx:.4f} {cy - r:.4f} Z"
        )

    pinholes: List[str] = []
    if with_pinholes and min(w_mm, h_mm) >= 32.0:
        pinholes = [
            _circle_ccw_d(3.6, 3.6, 0.95),
            _circle_ccw_d(w_mm - 3.6, h_mm - 3.6, 0.95),
        ]
    l00_d = " ".join(pinholes + [_rect_cw_d(0.0, 0.0, w_mm, h_mm)])
    ins = min(14.0, 0.18 * min(w_mm, h_mm))
    l01_hole = (
        f"M {0.5 * w_pt:.4f} {ins * PT_PER_MM:.4f} "
        f"L {ins * PT_PER_MM:.4f} {ins * PT_PER_MM:.4f} "
        f"L {ins * PT_PER_MM:.4f} {(h_mm - ins) * PT_PER_MM:.4f} "
        f"L {(w_mm - ins) * PT_PER_MM:.4f} {(h_mm - ins) * PT_PER_MM:.4f} "
        f"L {(w_mm - ins) * PT_PER_MM:.4f} {ins * PT_PER_MM:.4f} Z"
    )
    l01_d = " ".join(pinholes + [l01_hole, _rect_cw_d(0.0, 0.0, w_mm, h_mm)])

    q = "'" if single_quotes else '"'
    esc_id = (
        l00_id.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )
    stroke_attr = ""
    if extra_cut_stroke:
        esc_st = (
            extra_cut_stroke.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )
        stroke_attr = f' stroke="{esc_st}"'

    if existing_unsnapped_pen:
        cx_p = 0.5 * w_pt
        cy_p = 0.25 * h_pt
        l00_group = (
            f'  <g id="{esc_id}_PenGroup">\n'
            f'    <g id="{esc_id}_Cut">'
            f'<path fill="#F6F1E3"{stroke_attr} fill-rule="nonzero" d="{l00_d}"/>'
            f"</g>\n"
            f'    <g id="{esc_id}_Pen_123456" data-operation="draw">'
            f'<path fill="none" stroke="#123456" stroke-width="2.0pt" d="M {cx_p - 12:.3f} {cy_p:.3f} L {cx_p + 12:.3f} {cy_p:.3f}"/>'
            f"</g>\n"
            f"  </g>\n"
        )
    else:
        l00_group = (
            f"  <g id={q}{esc_id}{q}>\n"
            f'    <path fill="#F6F1E3"{stroke_attr} fill-rule="nonzero" d="{l00_d}"/>\n'
            f"  </g>\n"
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:cricut="http://developer.cricut.com/schemas/svg/v1" '
        f'width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" '
        f'viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">\n'
        f"{l00_group}"
        f'  <g id="L01_Frame_Navy">\n'
        f'    <path fill="#1B2A4A" fill-rule="nonzero" d="{l01_d}" '
        f'cricut:layerName="\'L01_Frame_Navy\'" cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#1B2A4A\'"/>\n'
        f"  </g>\n"
        f"</svg>\n"
    )


def _masks_to_joy_xtra_svg(masks: Sequence[np.ndarray], w_mm: float, h_mm: float) -> str:
    """Vectorize a boolean mask stack into a 1:1 Joy Xtra SVG for SVG-path Tsuri parity fuzzing."""
    w_pt, h_pt = w_mm * PT_PER_MM, h_mm * PT_PER_MM
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" '
        f'viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">'
    ]
    for idx, mask in enumerate(masks):
        arr = (np.asarray(mask) > 0).astype(np.uint8)
        mh, mw = arr.shape
        sx, sy = w_pt / max(1, mw), h_pt / max(1, mh)
        cnts, _ = cv2.findContours(arr, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        d_parts: List[str] = []
        for cnt in cnts or []:
            if len(cnt) < 3:
                continue
            pts = cnt[:, 0, :]
            segs = [f"M {pts[0, 0] * sx:.3f} {pts[0, 1] * sy:.3f}"]
            segs.extend(f"L {p[0] * sx:.3f} {p[1] * sy:.3f}" for p in pts[1:])
            segs.append("Z")
            d_parts.append(" ".join(segs))
        hx = SWATCH_HEX_POOL[idx % len(SWATCH_HEX_POOL)]
        lines.append(
            f'  <g id="L{idx:02d}_Fuzz"><path fill="{hx}" fill-rule="evenodd" d="{" ".join(d_parts)}"/></g>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def _run_wasm_batch_parallel(
    jobs: Sequence[Tuple[str, str, int, float, float]],
    work_dir: Path,
) -> None:
    """Audit a batch of (tag, svg_xml, expect_pen, w_mm, h_mm) jobs in parallel via CriCanvas.wasm."""
    if not jobs:
        return

    def _audit_one(idx_job: Tuple[int, Tuple[str, str, int, float, float]]) -> Tuple[str, Dict[str, Any], float, float, int]:
        idx, (tag, svg_xml, expect_pen, w_mm, h_mm) = idx_job
        svg_path = work_dir / f"wasm_fuzz_{idx:04d}.svg"
        svg_path.write_text(svg_xml, encoding="utf-8")
        res = run_wasm_single(str(svg_path), expect_pen=expect_pen, target_w_mm=w_mm, target_h_mm=h_mm)
        return tag, res, w_mm, h_mm, expect_pen

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_audit_one, enumerate(jobs)))

    for tag, res, w_mm, h_mm, expect_pen in results:
        assert res.get("pass") is True, f"{tag}: CriCanvas.wasm failed ({w_mm}x{h_mm}mm): {res}"
        scale_err = float(res.get("scale_err_mm", 999.0))
        assert 0.0 <= scale_err <= SCALE_ERR_MAX_MM, f"{tag}: scale_err_mm={scale_err} > {SCALE_ERR_MAX_MM}: {res}"
        assert int(res.get("ghost_layer_count", 99)) == 0, f"{tag}: ghost layers detected: {res}"
        assert int(res.get("malformed_pen", 99)) == 0, f"{tag}: malformed pen layer: {res}"
        assert int(res.get("mfg_cut_order_outer_before_inner_holes", 99)) == 0, (
            f"{tag}: outer contour cut before inner holes: {res}"
        )
        assert float(res.get("mfg_cut_order_inner_first_pct", 0.0)) == 100.0, (
            f"{tag}: inner_first_pct != 100%: {res}"
        )
        assert w_mm <= JOY_XTRA_MAX_W_MM + 1e-6 and h_mm <= JOY_XTRA_MAX_H_MM + 1e-6, (
            f"{tag}: overflowed Joy Xtra envelope ({w_mm}x{h_mm})"
        )
        if expect_pen > 0:
            assert int(res.get("pen", 0)) >= expect_pen, f"{tag}: missing pen layer: {res}"
            assert int(res.get("pen_paired", 0)) == int(res.get("pen", -1)), f"{tag}: unpaired pen: {res}"
            assert int(res.get("pen_attached_on_mat", 0)) == int(res.get("pen", -1)), f"{tag}: unattached pen: {res}"
            assert int(res.get("mfg_draw_nib_mismatches", 99)) == 0, f"{tag}: nib mismatch: {res}"
            for nib in res.get("mfg_draw_nib_sizes_mm") or []:
                assert abs(float(nib) - 0.4) <= 1e-4, f"{tag}: expected 0.40 mm nib, got {nib}"


# ---------------------------------------------------------------------------
# Target 1: Stash Shield & 20x20 mm Test-Cut Coupon Fuzzing
# ---------------------------------------------------------------------------
def fuzz_target_1_stash_and_coupon(rng: random.Random, n_cases: int, wasm_dir: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cases_run = 0
    wasm_jobs: List[Tuple[str, str, int, float, float]] = []

    finish_aliases = ("matte", "glitter", "shimmer", "metallic_foil", "vellum", "sparkling", "foil", "pearlescent", "  GLITTER  ", "")
    corrupt_finishes: Tuple[Any, ...] = ("sandpaper", '"/></svg><script>', "&<>'\"", 123, True, ["matte"], {"f": "matte"})
    corrupt_necks: Tuple[Any, ...] = (0.0, -0.01, -50.0, float("nan"), float("inf"), float("-inf"), True, False, None, "bad", [])
    corrupt_hexes: Tuple[Any, ...] = ("#12345", "#GGGGGG", "#C8232C\n<script>", '"><script>', 123456, True, ["#", "0"])

    for bad_fin in corrupt_finishes:
        try:
            compile_test_cut_coupon_svg(min_neck_mm=1.2, paper_finish=bad_fin, swatch_hex="#C8232C")
            raise AssertionError(f"Expected ValueError for corrupt finish {bad_fin!r}")
        except ValueError:
            cases_run += 1

    for bad_neck in corrupt_necks:
        try:
            compile_test_cut_coupon_svg(min_neck_mm=bad_neck, paper_finish="matte", swatch_hex="#C8232C")
            raise AssertionError(f"Expected ValueError for corrupt min_neck_mm {bad_neck!r}")
        except ValueError:
            cases_run += 1

    for bad_hx in corrupt_hexes:
        try:
            compile_test_cut_coupon_svg(min_neck_mm=1.2, paper_finish="matte", swatch_hex=bad_hx)
            raise AssertionError(f"Expected ValueError for corrupt swatch_hex {bad_hx!r}")
        except ValueError:
            cases_run += 1

    for bad_dims in (
        (0.0, 100.0, 8),
        (100.0, -5.0, 8),
        (float("nan"), 120.0, 8),
        (120.0, float("inf"), 8),
        (True, 100.0, 8),
        (100.0, False, 8),
        (None, 100.0, 8),
        (100.0, 100.0, 0),
        (100.0, 100.0, -4),
        (100.0, 100.0, True),
        (100.0, 100.0, float("inf")),
        (100.0, 100.0, float("nan")),
    ):
        try:
            compute_us_letter_trim_guide(*bad_dims)
            raise AssertionError(f"Expected ValueError for corrupt trim dims {bad_dims!r}")
        except ValueError:
            cases_run += 1

    try:
        compute_us_letter_trim_guide(127.0, 177.8, layers=8, swatches="not_a_list")  # type: ignore[arg-type]
        raise AssertionError("Expected ValueError for non-list swatches")
    except ValueError:
        cases_run += 1

    # Boundary dimension pairs + seeded random sweep
    dim_Pool: List[Tuple[float, float]] = [
        (10.0, 10.0),
        (10.0, JOY_XTRA_MAX_H_MM),
        (JOY_XTRA_MAX_W_MM, 10.0),
        (JOY_XTRA_MAX_W_MM, JOY_XTRA_MAX_H_MM),
        (203.20, 203.20),
        (203.21, 203.20),
        (101.6, 215.9),
        (215.9, 101.6),
        (177.8, 127.0),
        (208.14, 200.0),
        (200.0, 271.64),
        (350.0, 15.0),
    ]
    for idx in range(n_cases):
        fin_in = finish_aliases[idx % len(finish_aliases)] if idx < len(finish_aliases) else rng.choice(finish_aliases)
        raw_neck = rng.choice([0.15, 0.85, 1.0, 1.15, 1.35, 1.60, 2.45, 4.0, 12.5]) if idx % 3 == 0 else rng.uniform(0.05, 8.0)
        hx_in = rng.choice(SWATCH_HEX_POOL) if idx % 4 != 0 else rng.choice(["", "  #d4962a ", "#1b2a4a"])
        svg_xml, meta = compile_test_cut_coupon_svg(min_neck_mm=raw_neck, paper_finish=fin_in, swatch_hex=hx_in)
        root = _assert_well_formed_finite_svg(svg_xml, f"coupon[{idx}]")
        assert root.attrib.get("width") == "20.0000mm" and root.attrib.get("height") == "20.0000mm"
        expected_floor = GLITTER_MIN_PEEL_NECK_MM if meta["paper_finish"] == "glitter" else VM_PEEL_NECK_FAIL_MM
        expected_eff = round(max(expected_floor, min(4.0, raw_neck)), 4)
        assert math.isclose(meta["effective_neck_mm"], expected_eff, abs_tol=1e-4)
        assert meta["inner_holes_first"] is True and meta["expected_pieces"] == 1

        if len(wasm_jobs) < (6 if n_cases <= 30 else 16):
            wasm_jobs.append((f"coupon_{idx}_{meta['paper_finish']}", svg_xml, 0, 20.0, 20.0))

        # US Letter trim & scrap calculation with XML-hostile swatch names/materials
        if idx < len(dim_Pool):
            w_mm, h_mm = dim_Pool[idx]
        else:
            w_mm = rng.uniform(10.0, 225.0)
            h_mm = rng.uniform(10.0, 290.0)
        layers = (idx % 16) + 1
        hostile_swatches: List[Dict[str, Any]] = []
        for s_i in range(rng.randint(0, layers + 2)):
            hostile_swatches.append({
                "hex": rng.choice(SWATCH_HEX_POOL) if s_i % 5 != 4 else XML_HOSTILE_STRINGS[s_i % len(XML_HOSTILE_STRINGS)],
                "name": XML_HOSTILE_STRINGS[s_i % len(XML_HOSTILE_STRINGS)],
                "material": XML_HOSTILE_STRINGS[(s_i + 1) % len(XML_HOSTILE_STRINGS)],
                "finish": rng.choice((*VALID_PAPER_FINISHES, XML_HOSTILE_STRINGS[0])),
                "count": rng.choice([1, 2, 3, True, "bad", float("inf")]),
            })
        guide = compute_us_letter_trim_guide(w_mm, h_mm, layers=layers, swatches=hostile_swatches)
        _strict_json_loads(json.dumps(guide, allow_nan=False), f"trim_guide[{idx}]")

        pw, ph = guide["placed_w_mm"], guide["placed_h_mm"]
        if guide["fits_joy_xtra"]:
            assert pw <= JOY_XTRA_MAX_W_MM + 0.02 and ph <= JOY_XTRA_MAX_H_MM + 0.02
            if guide["requires_guillotine_trim"]:
                assert math.isclose(guide["guillotine_trim_mm"], round(US_LETTER_W_MM - JOY_XTRA_HARD_W_MM, 2), abs_tol=1e-2)
                assert math.isclose(guide["working_sheet_w_mm"], JOY_XTRA_HARD_W_MM, abs_tol=1e-2)
            else:
                assert guide["guillotine_trim_mm"] == 0.0
                assert math.isclose(guide["working_sheet_w_mm"], US_LETTER_W_MM, abs_tol=1e-2)
            assert math.isclose(guide["working_sheet_h_mm"], US_LETTER_H_MM, abs_tol=1e-2)

            cp = guide["coupon_placement"]
            if guide["coupon_fits_in_scrap"]:
                assert guide["extra_sheets_wasted"] == 0 and guide["zero_extra_sheets_wasted"] is True
                margin = JOY_XTRA_ROLLER_MARGIN_MM
                assert cp["x_mm"] >= margin - 1e-6
                assert cp["y_mm"] >= margin - 1e-6
                assert cp["x_mm"] + 20.0 <= guide["working_sheet_w_mm"] - margin + 1e-3
                assert cp["y_mm"] + 20.0 <= guide["working_sheet_h_mm"] - margin + 1e-3
                # Disjointness with >= 2.0 mm clearance from main card [margin, margin + placed_w] x [margin, margin + placed_h]
                disjoint_x = cp["x_mm"] >= (margin + guide["placed_w_mm"] + 2.0 - 0.05)
                disjoint_y = cp["y_mm"] >= (margin + guide["placed_h_mm"] + 2.0 - 0.05)
                assert disjoint_x or disjoint_y, f"Coupon overlaps main card: {guide}"
            else:
                assert guide["extra_sheets_wasted"] == 1 and guide["zero_extra_sheets_wasted"] is False

            assert guide["sheets_saved_by_2up"] == guide["sheets_required_1up"] - guide["sheets_required_nested"]
            if not guide["can_nest_2up"]:
                assert guide["sheets_saved_by_2up"] == 0
        else:
            assert guide["trim_mode"] == "exceeds_joy_xtra"
            assert guide["max_up_per_sheet"] == 0
        cases_run += 1

    _run_wasm_batch_parallel(wasm_jobs, wasm_dir)
    return {"cases": cases_run, "wasm_audits": len(wasm_jobs), "elapsed_s": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------------------
# Target 2: Heirloom Backplate, 0.40 mm Pen Dedication, Keepsake Pocket & Personal Inlays
# ---------------------------------------------------------------------------
def fuzz_target_2_heirloom_and_inlays(rng: random.Random, n_cases: int, wasm_dir: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cases_run = 0
    wasm_jobs: List[Tuple[str, str, int, float, float]] = []

    catalog = list_personal_inlay_motifs()
    assert tuple(m["id"] for m in catalog) == VALID_PERSONAL_INLAY_MOTIFS

    # 2a. Verify all 94 printable ASCII glyphs (0x21..0x7E) individually & in random chunks
    base_140 = _make_base_joy_xtra_svg(140.0, 190.0)
    for code in range(33, 127):
        ch = chr(code)
        glyph = _lookup_glyph_strokes(ch)
        assert glyph is not None and len(glyph) >= 1
        aug_svg, meta = inject_heirloom_l00_backplate(base_140, dedication_text=ch, keepsake_pocket=False, pen_hex="#123456")
        root = _assert_well_formed_finite_svg(aug_svg, f"ascii_glyph[{code}]")
        assert meta["dedication_applied"] is True
        assert meta["pen_hex"] in OFFICIAL_PEN_HEXES
        assert meta["pen_stroke_width_pt"] == JOY_XTRA_FINE_PEN_WIDTH_PT
        assert meta["min_pen_cut_clearance_mm"] is not None and meta["min_pen_cut_clearance_mm"] >= 4.0
        for el in root.iter():
            if el.tag.endswith("path") and el.attrib.get("fill") == "none":
                assert el.attrib.get("stroke") in OFFICIAL_PEN_HEXES
                assert el.attrib.get("stroke-width") == JOY_XTRA_FINE_PEN_WIDTH_PT
        cases_run += 1

    # 2b. Malformed XML must raise ValueError even when dedication="" and keepsake_pocket=False
    for bad_svg in ("", "not xml", "<svg><g id='L00_Base'><path d='M 0 0 L 10 10 Z'></svg>", "<svg width='-10mm' height='20mm'><g id='L00'><path d='M0 0L1 0L1 1Z'/></g></svg>"):
        try:
            inject_heirloom_l00_backplate(bad_svg, dedication_text="", keepsake_pocket=False)
            raise AssertionError(f"Expected ValueError on malformed SVG {bad_svg!r}")
        except ValueError:
            cases_run += 1

    # 2c. Fuzz dedication strings, XML breakout attributes, single quotes, entities, pocket sizes & WASM fit
    valid_dims_for_pocket = [
        SIZE_PRESETS_MM["4in"],
        SIZE_PRESETS_MM["5x7"],
        SIZE_PRESETS_MM["6in"],
        SIZE_PRESETS_MM["8x8"],
        (JOY_XTRA_MAX_W_MM, JOY_XTRA_MAX_H_MM),
        (110.0, 215.9),
        (195.0, 120.0),
    ]
    l00_ids = (
        "L00_Base_Ivory",
        "L00_Mom&Dad_Box",
        'L00_"Heirloom">Backplate',
        "L00_SingleQuote'Test",
    )
    extra_strokes = ("", "#1B2A4A", '"><script>alert(1)</script>')

    for idx in range(n_cases):
        w_mm, h_mm = valid_dims_for_pocket[idx % len(valid_dims_for_pocket)] if idx < len(valid_dims_for_pocket) else (
            round(rng.uniform(100.0, JOY_XTRA_MAX_W_MM), 2),
            round(rng.uniform(100.0, JOY_XTRA_MAX_H_MM), 2),
        )
        raw_ded = ADVERSARIAL_DEDICATIONS[idx % len(ADVERSARIAL_DEDICATIONS)] if idx < len(ADVERSARIAL_DEDICATIONS) else (
            "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 &<>\"'/!-:;.,?🎄✨\t\n\x00\u0301") for _ in range(rng.randint(0, 220)))
        )
        want_pocket = (idx % 3 != 1)
        rand_pen = f"#{rng.randint(0, 0xFFFFFF):06X}" if idx % 2 == 0 else rng.choice(XML_HOSTILE_STRINGS)
        base_svg = _make_base_joy_xtra_svg(
            w_mm,
            h_mm,
            l00_id=l00_ids[idx % len(l00_ids)],
            single_quotes=(idx % 2 == 1),
            with_pinholes=(idx % 4 != 3),
            extra_cut_stroke=extra_strokes[idx % len(extra_strokes)],
            existing_unsnapped_pen=(idx % 5 == 4),
        )
        aug_svg, meta = inject_heirloom_l00_backplate(
            base_svg,
            dedication_text=raw_ded,
            keepsake_pocket=want_pocket,
            pen_hex=rand_pen,
        )
        root = _assert_well_formed_finite_svg(aug_svg, f"heirloom[{idx}]")
        assert meta["pen_hex"] in OFFICIAL_PEN_HEXES
        assert meta["pen_stroke_width_pt"] == JOY_XTRA_FINE_PEN_WIDTH_PT
        if meta["dedication_text"] is not None:
            assert 1 <= len(meta["dedication_text"]) <= MAX_HEIRLOOM_DEDICATION_LEN

        # Inspect every Draw path and Cut path inside L00
        draw_seen = 0
        l00_cut_d: Optional[str] = None
        first_draw_pos = -1
        l00_cut_pos = -1
        for pos_i, el in enumerate(root.iter()):
            if not isinstance(el.tag, str) or not el.tag.endswith("path"):
                continue
            out_type = ""
            for ak, av in el.attrib.items():
                if ak.lower().endswith("layeroutputtype"):
                    out_type = av.strip("'\"").lower()
            if out_type == "draw" or el.attrib.get("fill") == "none":
                draw_seen += 1
                if first_draw_pos < 0:
                    first_draw_pos = pos_i
                assert el.attrib.get("stroke") in OFFICIAL_PEN_HEXES, f"Unsnapped pen hex: {el.attrib}"
                assert el.attrib.get("stroke-width") == JOY_XTRA_FINE_PEN_WIDTH_PT, f"Pen stroke drift: {el.attrib}"
            elif l00_cut_d is None:
                l00_cut_d = el.attrib.get("d", "")
                l00_cut_pos = pos_i

        if meta["dedication_applied"]:
            assert draw_seen >= 1
            assert 0 <= l00_cut_pos < first_draw_pos, "L00 Cut path must precede Joy Pen Draw path in XML DOM"
            assert meta["min_pen_cut_clearance_mm"] >= 4.0

        if meta["keepsake_pocket_applied"]:
            assert l00_cut_d is not None
            subs = _split_svg_subpaths_and_sample_mm(l00_cut_d)
            assert meta["keepsake_slot_count"] == 4
            assert meta["min_slot_edge_margin_mm"] >= 10.0
            _, outer_ring, outer_area = subs[-1]
            assert outer_area > 0.0, "Outer L00 perimeter must be last and CW"
            sheet_poly = Polygon(outer_ring).buffer(0)
            for _, h_ring, h_area in subs[:-1]:
                assert h_area < 0.0, "Inner holes must precede outer contour with opposite CCW winding"
                hp = Polygon(h_ring).buffer(0)
                assert sheet_poly.contains(hp)
                sheet_poly = sheet_poly.difference(hp)
            assert sheet_poly.geom_type == "Polygon", f"Keepsake pocket fractured L00 into {sheet_poly.geom_type}"

        # Idempotency check on every 6th iteration
        if idx % 6 == 0 and (meta["dedication_applied"] or meta["keepsake_pocket_applied"]):
            aug2, meta2 = inject_heirloom_l00_backplate(
                aug_svg,
                dedication_text="IDEMPOTENT RECHECK 2026",
                keepsake_pocket=want_pocket,
                pen_hex="#4E3629",
            )
            _assert_well_formed_finite_svg(aug2, f"heirloom_idempotent[{idx}]")
            assert aug2.count('data-heirloom-colophon="1"') == 1
            if want_pocket:
                assert meta2["keepsake_slot_count"] == 4

        # Queue clean CriCanvas.wasm audits (without deliberate test-stroke attributes on L00 cut path)
        if extra_strokes[idx % len(extra_strokes)] == "" and not (idx % 5 == 4) and len(wasm_jobs) < (6 if n_cases <= 30 else 18):
            exp_pen = 1 if meta["dedication_applied"] else 0
            wasm_jobs.append((f"heirloom_{idx}_{w_mm}x{h_mm}", aug_svg, exp_pen, w_mm, h_mm))
        cases_run += 1

    # 2d. Fuzz all 5 personal inlay motifs across diverse mask topologies, dtypes, and scales
    inlay_trials = max(15, n_cases // 2)
    for idx in range(inlay_trials):
        motif = ACTIVE_INLAY_MOTIFS[idx % len(ACTIVE_INLAY_MOTIFS)]
        ppm = rng.choice([4.0, 5.0, 6.0, 7.5])
        w_mm = rng.uniform(95.0, JOY_XTRA_MAX_W_MM)
        h_mm = rng.uniform(95.0, JOY_XTRA_MAX_H_MM)
        w_px = int(round(w_mm * ppm))
        h_px = int(round(h_mm * ppm))
        topo = idx % 5

        pin_guard = np.zeros((h_px, w_px), dtype=bool)
        if topo == 0:
            # Framed aperture with corner registration pinholes
            b_px = max(8, int(round(12.5 * ppm)))
            base_b = np.ones((h_px, w_px), dtype=bool)
            base_b[b_px : h_px - b_px, b_px : w_px - b_px] = False
            off = int(round(3.6 * ppm))
            rad = max(2, int(round(0.9 * ppm)))
            u8_p = np.zeros((h_px, w_px), dtype=np.uint8)
            cv2.circle(u8_p, (off, off), rad, 255, -1)
            cv2.circle(u8_p, (w_px - 1 - off, h_px - 1 - off), rad, 255, -1)
            pin_guard = u8_p > 0
            base_b[pin_guard] = False
        elif topo == 1:
            # Rolling horizon ground sill
            xs = np.arange(w_px, dtype=np.float64)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            amp = rng.uniform(0.5, 2.0) * ppm
            sill_y = np.rint(0.68 * h_px + amp * np.sin(2.0 * math.pi * xs / max(1.0, float(w_px)) + phase)).astype(np.int32)
            yy = np.arange(h_px, dtype=np.int32)[:, None]
            base_b = yy >= sill_y[None, :]
        elif topo == 2:
            # Floating circular ornament ring
            u8_r = np.zeros((h_px, w_px), dtype=np.uint8)
            r_out = int(round(0.42 * min(w_px, h_px)))
            r_in = int(round(0.27 * min(w_px, h_px)))
            cv2.circle(u8_r, (w_px // 2, h_px // 2), r_out, 255, -1)
            cv2.circle(u8_r, (w_px // 2, h_px // 2), r_in, 0, -1)
            base_b = u8_r > 0
        elif topo == 3:
            # Solid full-bleed sheet (triggers carved_window alcove fallback!)
            base_b = np.ones((h_px, w_px), dtype=bool)
        else:
            # Float32 mask containing NaN & Inf noise pixels in empty sky
            base_f = np.zeros((h_px, w_px), dtype=np.float32)
            base_f[int(0.70 * h_px) :, :] = 1.0
            base_f[1, 1] = np.nan
            base_f[2, 2] = np.inf
            out_f, meta_f = apply_personal_inlay_to_mask(base_f, motif, ppm=ppm)
            assert out_f.shape == base_f.shape and out_f.dtype == np.float32
            assert meta_f["applied"] is True and meta_f["cc_before"] == 1 and meta_f["cc_after"] == 1
            assert meta_f["min_feature_thickness_mm"] >= 1.25 and meta_f["base_ligament_mm"] >= 1.40
            cases_run += 1
            continue

        dtype_mode = idx % 3
        if dtype_mode == 0:
            in_mask: Any = base_b
        elif dtype_mode == 1:
            in_mask = base_b.astype(np.uint8) * 255
        else:
            in_mask = base_b.astype(np.uint8)

        out_mask, meta_i = apply_personal_inlay_to_mask(in_mask, motif, ppm=ppm)
        assert out_mask.shape == in_mask.shape and out_mask.dtype == in_mask.dtype
        assert meta_i["applied"] is True
        assert meta_i["cc_before"] == 1 and meta_i["cc_after"] == 1, f"Single-piece broken for {motif}: {meta_i}"
        assert meta_i["min_feature_thickness_mm"] >= 1.25, f"Thin feature in {motif}: {meta_i}"
        assert meta_i["base_ligament_mm"] >= 1.40, f"Weak ligament in {motif}: {meta_i}"
        out_b = np.asarray(out_mask) > 0
        if pin_guard.any():
            assert not out_b[pin_guard].any(), f"{motif} occluded registration pinholes"
        cc_verify = int(cv2.connectedComponents(out_b.astype(np.uint8), connectivity=8)[0] - 1)
        assert cc_verify == 1, f"Expected 1 piece after inlay weld, got {cc_verify}"
        cases_run += 1

    # Degenerate inlay inputs (empty mask, 1D array, bool ppm, invalid motif)
    empty_out, empty_tele = apply_personal_inlay_to_mask(np.zeros((60, 60), dtype=bool), "family_dog", ppm=5.0)
    assert not empty_out.any() and empty_tele["applied"] is False
    for bad_call in (
        (np.zeros((10,), dtype=bool), "family_dog", 5.0),
        (np.ones((80, 80), dtype=bool), "invalid_dragon", 5.0),
        (np.ones((80, 80), dtype=bool), "family_dog", True),
        (np.ones((80, 80), dtype=bool), "family_dog", -2.0),
        (np.ones((80, 80), dtype=bool), "family_dog", float("nan")),
    ):
        try:
            apply_personal_inlay_to_mask(*bad_call)
            raise AssertionError(f"Expected ValueError on {bad_call}")
        except ValueError:
            cases_run += 1

    _run_wasm_batch_parallel(wasm_jobs, wasm_dir)
    return {"cases": cases_run, "wasm_audits": len(wasm_jobs), "elapsed_s": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------------------
# Target 3: Gentle-Hands Ergonomics, Locked Palettes & Evening Time-Budget Monotonicity
# ---------------------------------------------------------------------------
def fuzz_target_3_ergonomics_and_time_budget(rng: random.Random, n_cases: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cases_run = 0

    # 3a. Strict monotonicity across ALL 1..120 minute budgets and 1..16 layers
    prev_cap = 0
    for b_min in range(1, 121):
        tb_res = compute_kitchen_table_time_budget(est_cut_min=8.0, layers=8, mats=6, budget_min=b_min)
        cap = tb_res["recommended_max_layers"]
        assert cap is not None and MIN_LAYERS <= cap <= 16
        assert cap >= prev_cap, f"Non-monotonic budget cap: budget {b_min} -> {cap} < {prev_cap}"
        prev_cap = cap
        cases_run += 1

    for n_l in range(MIN_LAYERS, 17):
        for preset in ("standard", "gentle_hands"):
            sp_none, _ = apply_ergonomic_and_time_constraints(
                CraftSpec(prompt="Monotonic owl", max_layers=n_l, ergonomic_preset=preset, time_budget_min=None)
            )
            sp_60, _ = apply_ergonomic_and_time_constraints(
                CraftSpec(prompt="Monotonic owl", max_layers=n_l, ergonomic_preset=preset, time_budget_min=60)
            )
            sp_45, _ = apply_ergonomic_and_time_constraints(
                CraftSpec(prompt="Monotonic owl", max_layers=n_l, ergonomic_preset=preset, time_budget_min=45)
            )
            sp_30, _ = apply_ergonomic_and_time_constraints(
                CraftSpec(prompt="Monotonic owl", max_layers=n_l, ergonomic_preset=preset, time_budget_min=30)
            )
            assert sp_30.max_layers <= sp_45.max_layers <= sp_60.max_layers <= sp_none.max_layers
            if preset == "gentle_hands":
                assert sp_none.max_layers <= GENTLE_HANDS_MAX_LAYERS
                assert sp_none.allow_multipiece_applique is False
                assert sp_none.lettering_mode == "stencil_cutout"
            assert validate_and_normalize_spec(sp_30) == sp_30
        cases_run += 1

    # 3b. Fuzz 1..16 layers, 1..120 min budgets, locked palettes (2..6 swatches + glitter finishes)
    for idx in range(n_cases):
        n_layers = (idx % 16) + 1
        n_owned = (idx % 5) + 2  # 2..6 custom swatches
        if idx % 3 == 0:
            # Deliberately muddy close-L* palette to stress locked-palette swap isolation!
            muddy_candidates = ("#6F7882", "#929BA3", "#AEB5BC", "#779F8A", "#8FAE8B", "#6C8EAD")
            owned_palette = list(muddy_candidates[:n_owned])
        else:
            owned_palette = rng.sample(SWATCH_HEX_POOL, k=n_owned)
        owned_set = set(owned_palette)
        finishes = {
            hx: ("glitter" if j == 0 else rng.choice(VALID_PAPER_FINISHES))
            for j, hx in enumerate(owned_palette)
        }
        swatches = [
            {
                "layer_idx": l_i,
                "swatch_name": f"Swatch_{l_i}&<>",
                "swatch_hex": owned_palette[l_i % len(owned_palette)],
                "finish": finishes[owned_palette[l_i % len(owned_palette)]],
            }
            for l_i in range(n_layers)
        ]
        neck = rng.uniform(0.5, 2.5)
        mp_cnt = rng.randint(0, 3)

        # Locked evaluation MUST NEVER recommend any swatch outside owned_set!
        ergo_locked = evaluate_gentle_hands_ergonomics(
            swatches,
            min_neck_mm=neck,
            multipiece_count=mp_cnt,
            preset="gentle_hands",
            palette_locked=True,
            allowed_palette=owned_palette,
        )
        assert ergo_locked["palette_locked"] is True
        assert 0 <= ergo_locked["ergonomic_score"] <= 100
        for rec in ergo_locked["swap_recommendations"]:
            assert rec["recommended_hex"] in owned_set, (
                f"palette_locked=True leaked unowned swatch {rec['recommended_hex']} outside {owned_set}"
            )
            assert rec["projected_delta_l_star"] >= GENTLE_HANDS_MIN_DELTA_L_STAR
        for ov_hx in ergo_locked["recommended_layer_color_overrides"].values():
            assert ov_hx in owned_set, f"Override leaked unowned swatch {ov_hx} outside {owned_set}"

        # Also verify end-to-end via build_maker_suite_preview with palette_locked=True + glitter finishes
        spec_locked = CraftSpec(
            prompt="Locked glitter custom palette test",
            max_layers=max(MIN_LAYERS, min(16, n_layers)),
            custom_palette=owned_palette,
            palette_locked=True,
            palette_finishes=finishes,
            ergonomic_preset="gentle_hands",
            time_budget_min=rng.choice([None, 30, 45, 60]),
        )
        prev = build_maker_suite_preview(spec_locked, swatches=swatches)
        for rec in prev["ergonomics"]["swap_recommendations"]:
            assert rec["recommended_hex"] in owned_set, f"Preview violated palette_locked: {rec}"
        for ov_hx in prev["ergonomics"]["recommended_layer_color_overrides"].values():
            assert ov_hx in owned_set, f"Preview override violated palette_locked: {ov_hx}"
        assert prev["test_coupon"]["paper_finish"] == "glitter"
        assert prev["test_coupon"]["effective_neck_mm"] >= GENTLE_HANDS_MIN_PEEL_NECK_MM

        # Time-budget monotonicity check on random pairs (cut1 <= cut2, l1 <= l2, m1 <= m2, mp1 <= mp2)
        b1 = rng.randint(1, 120)
        b2 = rng.randint(b1, 120)
        cut_a = round(rng.uniform(0.5, 25.0), 2)
        cut_b = round(cut_a + rng.uniform(0.0, 10.0), 2)
        la = rng.randint(1, 16)
        lb = rng.randint(la, 16)
        ma = rng.randint(1, la)
        mb = rng.randint(ma, lb + 2)
        mpa = rng.randint(0, 2)
        mpb = rng.randint(mpa, 4)
        t_a = compute_kitchen_table_time_budget(cut_a, layers=la, mats=ma, budget_min=b2, multipiece_layers=mpa)
        t_b = compute_kitchen_table_time_budget(cut_b, layers=lb, mats=mb, budget_min=b1, multipiece_layers=mpb)
        assert t_a["total_evening_min"] <= t_b["total_evening_min"]
        assert t_b["recommended_max_layers"] <= t_a["recommended_max_layers"]
        cases_run += 1

    # 3c. Degenerate / corrupt inputs raise ValueError cleanly (never TypeError/OverflowError)
    for bad_sw in (
        [{"layer_idx": True, "swatch_hex": "#1B2A4A"}],
        [{"layer_idx": float("inf"), "swatch_hex": "#1B2A4A"}],
        [{"layer_idx": 0, "swatch_hex": 123}],
        [{"layer_idx": 0, "swatch_hex": "not_hex"}],
        "not_a_list",
    ):
        try:
            evaluate_gentle_hands_ergonomics(bad_sw)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for bad swatches {bad_sw!r}")
        except ValueError:
            cases_run += 1

    for bad_tb in (
        (True, 6, 4, 30, 0),
        (-1.0, 6, 4, 30, 0),
        (float("nan"), 6, 4, 30, 0),
        (5.0, -1, 4, 30, 0),
        (5.0, 6, True, 30, 0),
        (5.0, 6, 4, 0, 0),
        (5.0, 6, 4, -30, 0),
        (5.0, 6, 4, False, 0),
        (5.0, 6, 4, float("inf"), 0),
    ):
        try:
            compute_kitchen_table_time_budget(*bad_tb)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for bad time budget args {bad_tb!r}")
        except ValueError:
            cases_run += 1

    for bad_spec_dict in (
        {"prompt": "owl", "max_layers": True},
        {"prompt": "owl", "max_layers": float("inf")},
        {"prompt": "owl", "w_mm": True},
        {"prompt": "owl", "w_mm": "not_a_float"},
        {"prompt": "owl", "time_budget_min": True},
        {"prompt": "", "w_mm": 127.0},
    ):
        try:
            apply_ergonomic_and_time_constraints(bad_spec_dict)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for bad spec dict {bad_spec_dict!r}")
        except ValueError:
            cases_run += 1

    return {"cases": cases_run, "elapsed_s": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------------------
# Target 4: Tsuri Bridge Stress Heatmap (<0.5s) & 90-deg Corner Stacking Jig
# ---------------------------------------------------------------------------
def _assert_heatmap_invariants(hm: Dict[str, Any], wall_s: float, context: str) -> None:
    assert wall_s < 0.5, f"{context}: heatmap took {wall_s * 1000:.1f} ms >= 500 ms budget!"
    assert float(hm["elapsed_ms"]) < 500.0, f"{context}: reported elapsed_ms={hm['elapsed_ms']} >= 500 ms"
    _strict_json_loads(json.dumps(hm, allow_nan=False), context)
    assert math.isfinite(float(hm["overall_min_neck_mm"])) and float(hm["overall_min_neck_mm"]) >= 0.0
    for lrep in hm["layers"]:
        assert math.isfinite(float(lrep["min_neck_mm"])) and float(lrep["min_neck_mm"]) >= 0.0
        for pt in lrep["hotspots"]:
            assert len(pt) == 2 and all(isinstance(v, int) and 0 <= v <= 1000 for v in pt), (
                f"{context}: out-of-range hotspot pin {pt}"
            )
        for hd in lrep["hotspot_details"]:
            assert 0 <= int(hd["x_1000"]) <= 1000 and 0 <= int(hd["y_1000"]) <= 1000
            assert math.isfinite(float(hd["neck_mm"])) and float(hd["neck_mm"]) >= 0.0


def fuzz_target_4_tsuri_and_jig(rng: random.Random, n_cases: int, wasm_dir: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cases_run = 0
    wasm_jobs: List[Tuple[str, str, int, float, float]] = []

    # 4a. Mismatched mask shapes & invalid inputs MUST raise ValueError cleanly
    for bad_masks_call in (
        ([np.ones((60, 60), dtype=bool), np.ones((60, 61), dtype=bool)], 127.0, 177.8),
        ([np.ones((80, 100), dtype=bool), np.ones((100, 80), dtype=bool)], 127.0, 177.8),
        ([np.ones((20, 20, 3), dtype=bool)], 127.0, 177.8),
        ([np.zeros((0, 20), dtype=bool)], 127.0, 177.8),
        ([np.ones((40, 40), dtype=bool)], -10.0, 100.0),
        ([np.ones((40, 40), dtype=bool)], float("nan"), 100.0),
        ([np.ones((40, 40), dtype=bool)], True, 100.0),
    ):
        try:
            analyze_masks_tsuri_bridge_heatmap(*bad_masks_call)
            raise AssertionError(f"Expected ValueError for {bad_masks_call[1:]}")
        except ValueError:
            cases_run += 1

    # 4b. Canonical adversarial boolean mask stacks (empty, full, 1px islands, 0.2mm hair-bridge, 16L 8x8", 4x8.5", 5x7")
    canonical_stacks: List[Tuple[str, List[np.ndarray], float, float]] = []

    # 1. Empty all-False stack
    canonical_stacks.append(("all_false_4L", [np.zeros((300, 250), dtype=bool) for _ in range(4)], 125.0, 150.0))
    # 2. Full all-True stack
    canonical_stacks.append(("all_true_4L", [np.ones((300, 250), dtype=bool) for _ in range(4)], 125.0, 150.0))
    # 3. 1-pixel islands (16 layers x 400 1px islands = 6,400 islands)
    m_1px = np.zeros((500, 500), dtype=bool)
    m_1px[10::25, 10::25] = True
    canonical_stacks.append(("1px_islands_16L", [m_1px for _ in range(16)], 100.0, 100.0))
    # 4. 0.2 mm hair-bridge (1 pixel wide at 5.0 ppm joining two lobes)
    m_hair = np.zeros((400, 400), dtype=bool)
    m_hair[60:340, 30:175] = True
    m_hair[60:340, 225:370] = True
    m_hair[200:201, 175:225] = True
    canonical_stacks.append(("hair_bridge_02mm", [m_hair], 80.0, 80.0))
    # 5. 16-layer 8x8" (203.2 x 203.2 mm) stepped aperture + cross-bridge stack
    h8, w8 = int(round(203.2 * 5.0)), int(round(203.2 * 5.0))
    stack_16_8x8: List[np.ndarray] = []
    for i in range(16):
        m = np.ones((h8, w8), dtype=bool)
        ins = 18 + i * 16
        m[ins : h8 - ins, ins : w8 - ins] = False
        bw = max(1, (i % 5) + 1)
        m[h8 // 2 - bw : h8 // 2 + bw, ins : w8 - ins] = True
        stack_16_8x8.append(m)
    canonical_stacks.append(("16L_8x8_in", stack_16_8x8, 203.2, 203.2))
    # 6. Non-square 4"x8.5" (101.6 x 215.9 mm) & 5x7" (127.0 x 177.8 mm)
    h485, w485 = int(round(215.9 * 5.0)), int(round(101.6 * 5.0))
    m_485 = np.ones((h485, w485), dtype=bool)
    m_485[35 : h485 - 35, 35 : w485 - 35] = False
    canonical_stacks.append(("8L_4x85_in", [m_485 for _ in range(8)], 101.6, 215.9))
    h57, w57 = int(round(177.8 * 5.0)), int(round(127.0 * 5.0))
    m_57 = np.ones((h57, w57), dtype=bool)
    m_57[40 : h57 - 40, 40 : w57 - 40] = False
    canonical_stacks.append(("8L_5x7_in", [m_57 for _ in range(8)], 127.0, 177.8))

    for label, st_masks, sw_mm, sh_mm in canonical_stacks:
        ts = time.perf_counter()
        hm_m = analyze_masks_tsuri_bridge_heatmap(st_masks, w_mm=sw_mm, h_mm=sh_mm, target_min_neck_mm=1.0)
        _assert_heatmap_invariants(hm_m, time.perf_counter() - ts, f"mask_hm[{label}]")
        if label == "all_false_4L":
            assert hm_m["overall_min_neck_mm"] == 0.0 and hm_m["anti_scam_verdict"] == "NEEDS_REINFORCEMENT"
        elif label == "all_true_4L":
            assert hm_m["single_piece_verified"] is True and hm_m["overall_min_neck_mm"] >= 90.0
        elif label == "1px_islands_16L":
            assert hm_m["total_confetti_count"] == 6400 and hm_m["zero_confetti_verified"] is False
        elif label == "hair_bridge_02mm":
            assert hm_m["overall_min_neck_mm"] <= 0.45 and hm_m["anti_scam_verdict"] == "NEEDS_REINFORCEMENT"

        # Also test vectorized SVG path through analyze_svg_tsuri_bridge_heatmap (<0.5s!)
        if label != "1px_islands_16L":
            svg_st = _masks_to_joy_xtra_svg(st_masks, sw_mm, sh_mm)
            ts2 = time.perf_counter()
            hm_s = analyze_svg_tsuri_bridge_heatmap(svg_st, target_min_neck_mm=1.0)
            _assert_heatmap_invariants(hm_s, time.perf_counter() - ts2, f"svg_hm[{label}]")
        cases_run += 1

    # Out-of-bounds huge SVG coordinates (-1e9..1e9) + negative/zero SVG dimension rejections
    huge_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120mm" height="120mm" viewBox="0 0 340.1575 340.1575">'
        '<g id="L00"><path fill="#1B2A4A" d="M -1e9 -1e9 L 1e9 -1e9 L 1e9 1e9 L -1e9 1e9 Z"/></g></svg>'
    )
    ts_h = time.perf_counter()
    hm_huge = analyze_svg_tsuri_bridge_heatmap(huge_svg, target_min_neck_mm=1.0)
    _assert_heatmap_invariants(hm_huge, time.perf_counter() - ts_h, "huge_coords_svg")
    cases_run += 1

    for bad_dim_svg in (
        '<svg xmlns="http://www.w3.org/2000/svg" width="-50mm" height="100mm" viewBox="0 0 100 100"><g id="L00"><path fill="#112233" d="M0 0L10 0L10 10Z"/></g></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="0mm" height="100mm"><g id="L00"><path fill="#112233" d="M0 0L10 0L10 10Z"/></g></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 0 100"><g id="L00"><path fill="#112233" d="M0 0L10 0L10 10Z"/></g></svg>',
    ):
        try:
            analyze_svg_tsuri_bridge_heatmap(bad_dim_svg, target_min_neck_mm=1.0)
            raise AssertionError(f"Expected ValueError for negative/zero SVG dims: {bad_dim_svg}")
        except ValueError:
            cases_run += 1

    # 4c. Random synthetic boolean mask stacks & 90-degree Corner Stacking Jig fuzzing + CriCanvas.wasm!
    for bad_jig in (
        (0.0, 120.0, 8),
        (120.0, -5.0, 8),
        (float("nan"), 120.0, 8),
        (120.0, float("inf"), 8),
        (True, 120.0, 8),
        (120.0, 120.0, 0),
        (120.0, 120.0, -2),
        (120.0, 120.0, True),
        (120.0, 120.0, float("inf")),
    ):
        try:
            compile_corner_registration_jig_svg(*bad_jig)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for corrupt jig args {bad_jig!r}")
        except ValueError:
            cases_run += 1

    jig_required_dims: List[Tuple[float, float, int]] = [
        (203.2, 203.2, 16),                  # 8x8" max preset + 16 layers!
        (101.6, 215.9, 10),                  # 4"x8.5" tall narrow
        (215.9, 101.6, 8),                   # landscape 8.5"x4"
        (127.0, 177.8, 8),                   # 5x7"
        (152.4, 152.4, 12),                  # 6x6"
        (101.6, 101.6, 6),                   # 4x4"
        (10.0, 10.0, 1),                     # min 10x10 mm
        (JOY_XTRA_MAX_W_MM, JOY_XTRA_MAX_H_MM, 16),  # Joy Xtra ceiling 208.13 x 271.63 mm
    ]

    for idx in range(n_cases):
        # Random boolean mask stack heatmap
        n_l = rng.randint(1, 8 if idx % 4 != 0 else 16)
        mw_mm = round(rng.uniform(40.0, JOY_XTRA_MAX_W_MM), 2)
        mh_mm = round(rng.uniform(40.0, JOY_XTRA_MAX_H_MM), 2)
        ppm_m = 4.0 if n_l > 10 else 5.0
        hp = max(16, int(round(mh_mm * ppm_m)))
        wp = max(16, int(round(mw_mm * ppm_m)))
        rand_stack: List[np.ndarray] = []
        for l_i in range(n_l):
            kind = (idx + l_i) % 5
            if kind == 0:
                m = np.zeros((hp, wp), dtype=bool)
            elif kind == 1:
                m = np.ones((hp, wp), dtype=bool)
            elif kind == 2:
                m = np.ones((hp, wp), dtype=bool)
                b_px = max(1, rng.randint(1, max(2, min(hp, wp) // 5)))
                m[b_px : hp - b_px, b_px : wp - b_px] = False
            elif kind == 3:
                m = np.zeros((hp, wp), dtype=bool)
                m[hp // 4 : 3 * hp // 4, 2 : wp // 2 - 4] = True
                m[hp // 4 : 3 * hp // 4, wp // 2 + 4 : wp - 2] = True
                bw = rng.randint(1, 6)
                m[hp // 2 - bw : hp // 2 + bw, wp // 2 - 4 : wp // 2 + 4] = True
            else:
                m = np.zeros((hp, wp), dtype=bool)
                for _ in range(rng.randint(1, 25)):
                    yy = rng.randint(0, hp - 1)
                    xx = rng.randint(0, wp - 1)
                    sz = rng.randint(1, 3)
                    m[yy : min(hp, yy + sz), xx : min(wp, xx + sz)] = True
            rand_stack.append(m)

        ts_r = time.perf_counter()
        hm_r = analyze_masks_tsuri_bridge_heatmap(rand_stack, w_mm=mw_mm, h_mm=mh_mm, target_min_neck_mm=1.0)
        _assert_heatmap_invariants(hm_r, time.perf_counter() - ts_r, f"rand_mask_hm[{idx}]")

        # 90-degree Corner Stacking Jig compilation & Joy Xtra 208.13 x 271.63 mm verification
        if idx < len(jig_required_dims):
            cw_mm, ch_mm, j_layers = jig_required_dims[idx]
        else:
            cw_mm = round(rng.uniform(10.0, 260.0), 2)
            ch_mm = round(rng.uniform(10.0, 300.0), 2)
            j_layers = rng.randint(1, 16)

        jig_svg, jig_meta = compile_corner_registration_jig_svg(cw_mm, ch_mm, layer_count=j_layers)
        _assert_well_formed_finite_svg(jig_svg, f"jig[{idx}]")
        _strict_json_loads(json.dumps(jig_meta, allow_nan=False), f"jig_meta[{idx}]")

        jw, jh = float(jig_meta["jig_w_mm"]), float(jig_meta["jig_h_mm"])
        assert jw <= JOY_XTRA_MAX_W_MM and jh <= JOY_XTRA_MAX_H_MM, (
            f"Jig ({jw}x{jh} mm) overflowed Joy Xtra ({JOY_XTRA_MAX_W_MM}x{JOY_XTRA_MAX_H_MM} mm) for card {cw_mm}x{ch_mm}!"
        )
        assert jig_meta["fits_joy_xtra"] is True
        assert jig_meta["cut_order_inner_first"] is True

        if idx < len(jig_required_dims):
            ts_j = time.perf_counter()
            hm_jig = analyze_svg_tsuri_bridge_heatmap(jig_svg, target_min_neck_mm=1.0)
            _assert_heatmap_invariants(hm_jig, time.perf_counter() - ts_j, f"jig_tsuri[{idx}]")
            assert hm_jig["anti_scam_verdict"] == "CERTIFIED_PHYSICAL_STRATA"
            assert hm_jig["overall_min_neck_mm"] >= 3.0

        if len(wasm_jobs) < (6 if n_cases <= 30 else 18):
            wasm_jobs.append((f"jig_{idx}_{cw_mm}x{ch_mm}", jig_svg, 0, jw, jh))
        cases_run += 1

    _run_wasm_batch_parallel(wasm_jobs, wasm_dir)
    return {"cases": cases_run, "wasm_audits": len(wasm_jobs), "elapsed_s": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------------------
# Target 5: End-to-End maker_suite.py Bundle/ZIP, FastAPI HTTP & MCP <=1 MiB Fuzzing
# ---------------------------------------------------------------------------
def fuzz_target_5_e2e_bundle_http_and_mcp(rng: random.Random, n_cases: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cases_run = 0

    with tempfile.TemporaryDirectory(prefix="vibecut_fuzz_ms_") as work_str:
        base_dir = Path(work_str)
        orig_srv_pdir = srv_mod.PROJECTS_DIR
        orig_mcp_pdir = mcp_mod.PROJECTS_DIR
        orig_mcp_data = mcp_mod.DATA_DIR
        srv_mod.PROJECTS_DIR = base_dir
        mcp_mod.PROJECTS_DIR = base_dir
        mcp_mod.DATA_DIR = base_dir / ".vibecut_mcp_data"
        try:
            # 5a. End-to-end materialize_project_maker_suite + bundle.zip atomic refresh + candidate fallback
            p_good = base_dir / "proj_good_8x8"
            p_good.mkdir()
            svg_8x8 = _make_base_joy_xtra_svg(203.2, 203.2)
            (p_good / "cricut_joy_xtra.svg").write_text(svg_8x8, encoding="utf-8")
            with zipfile.ZipFile(p_good / "bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("cricut_joy_xtra.svg", svg_8x8)
                zf.writestr("CRICUT_INSTRUCTIONS.txt", "1:1 Joy Xtra bundle")

            locked_swatches = [
                {"layer_idx": 0, "swatch_name": "Slate", "swatch_hex": "#6F7882", "finish": "glitter"},
                {"layer_idx": 1, "swatch_name": "Pewter", "swatch_hex": "#929BA3", "finish": "matte"},
            ]
            spec_8x8 = CraftSpec(
                prompt="8x8 heirloom shadow box",
                w_mm=203.2,
                h_mm=203.2,
                max_layers=6,
                custom_palette=["#6F7882", "#929BA3"],
                palette_locked=True,
                palette_finishes={"#6F7882": "glitter", "#929BA3": "matte"},
                ergonomic_preset="gentle_hands",
                time_budget_min=45,
                heirloom_dedication="FOR MAYA & LEO 2026",
                heirloom_keepsake_pocket=True,
                personal_inlay_motif="family_dog",
            )
            mat_res = materialize_project_maker_suite(
                p_good,
                "proj_good_8x8",
                spec_8x8,
                swatches=locked_swatches,
                compiled_w_mm=203.2,
                compiled_h_mm=203.2,
                est_cut_min=11.2,
                mats=2,
                pen_layers=0,
                wasm_audit_fn=run_wasm_single,
            )
            assert mat_res["pen_layers"] == 1
            assert mat_res["maker_suite"]["heirloom"]["backplate_telemetry"]["applied"] is True
            assert mat_res["maker_suite"]["ergonomics"]["swap_recommendations"] == []
            assert (p_good / "test_cut_coupon.svg").is_file()
            assert (p_good / "registration_jig.svg").is_file()
            assert (p_good / "tsuri_heatmap.json").is_file()
            with zipfile.ZipFile(p_good / "bundle.zip", "r") as zf:
                names = set(zf.namelist())
                assert {"cricut_joy_xtra.svg", "test_cut_coupon.svg", "registration_jig.svg", "CRICUT_INSTRUCTIONS.txt"}.issubset(names)
                assert "data-heirloom-colophon" in zf.read("cricut_joy_xtra.svg").decode("utf-8")
            (p_good / "manifest.json").write_text(
                json.dumps({
                    "project_id": "proj_good_8x8",
                    "version": 1,
                    "stage": "built",
                    "qa_overall": "PASS",
                    "qa_score": "10/10",
                    "wasm_pass": True,
                    "compiled_w_mm": 203.2,
                    "compiled_h_mm": 203.2,
                    "swatches": locked_swatches,
                    "spec": spec_8x8.to_dict(),
                    "maker_suite": mat_res["maker_suite"],
                    "files": {
                        "cricut_svg": "cricut_joy_xtra.svg",
                        "bundle_zip": "bundle.zip",
                        "test_cut_coupon": "test_cut_coupon.svg",
                        "registration_jig": "registration_jig.svg",
                        "tsuri_heatmap": "tsuri_heatmap.json",
                    },
                }),
                encoding="utf-8",
            )
            cases_run += 1

            # Verify apply_personal_inlay_to_ctx_masks skips degenerate foreground layer and welds onto next eligible layer
            tiny_fg = np.zeros((300, 300), dtype=bool)
            tiny_fg[10:12, 10:12] = True
            good_fg = np.zeros((300, 300), dtype=bool)
            good_fg[210:, :] = True
            ctx_test: Dict[str, Any] = {
                "spec": spec_8x8,
                "ppm": 5.0,
                "masks": [np.ones((300, 300), dtype=bool), good_fg, tiny_fg],
            }
            inlay_ctx_tele = apply_personal_inlay_to_ctx_masks(ctx_test)
            assert inlay_ctx_tele is not None and inlay_ctx_tele["applied"] is True and inlay_ctx_tele["layer_idx"] == 1
            ctx_tiny_only: Dict[str, Any] = {"spec": spec_8x8, "ppm": 5.0, "masks": [tiny_fg]}
            inlay_skip_tele = apply_personal_inlay_to_ctx_masks(ctx_tiny_only)
            assert inlay_skip_tele is not None and inlay_skip_tele["applied"] is False
            cases_run += 2

            # Seed adversarial projects on disk (corrupt JSON, tiny ornament with pocket+dedication, corrupt SVG, corrupt ZIP, >1.1 MiB files)
            p_tiny = base_dir / "proj_tiny_55mm"
            p_tiny.mkdir()
            (p_tiny / "cricut_joy_xtra.svg").write_text(_make_base_joy_xtra_svg(55.0, 55.0, with_pinholes=False), encoding="utf-8")
            (p_tiny / "bundle.zip").write_bytes(b"TRUNCATED_CORRUPT_ZIP_BYTES")
            (p_tiny / "manifest.json").write_text(
                json.dumps({
                    "project_id": "proj_tiny_55mm",
                    "files": {"cricut_svg": "cricut_joy_xtra.svg", "bundle_zip": "bundle.zip"},
                    "compiled_w_mm": 55.0,
                    "compiled_h_mm": 55.0,
                    "est_cut_min": "not_a_number",
                    "mats": -99,
                    "pen_layers": True,
                    "swatches": ["bad_entry", {"swatch_hex": "INVALID"}],
                    "spec": {
                        "prompt": "Tiny ornament",
                        "w_mm": 55.0,
                        "h_mm": 55.0,
                        "heirloom_dedication": "TINY",
                        "heirloom_keepsake_pocket": True,
                    },
                }),
                encoding="utf-8",
            )

            p_corrupt = base_dir / "proj_corrupt_man"
            p_corrupt.mkdir()
            (p_corrupt / "manifest.json").write_text("{corrupt_json_manifest", encoding="utf-8")

            p_badsvg = base_dir / "proj_corrupt_svg"
            p_badsvg.mkdir()
            (p_badsvg / "cricut_joy_xtra.svg").write_text("<svg><unclosed_tag", encoding="utf-8")
            (p_badsvg / "manifest.json").write_text(
                json.dumps({"project_id": "proj_corrupt_svg", "files": {"cricut_svg": "cricut_joy_xtra.svg"}, "spec": {"prompt": "Bad"}}),
                encoding="utf-8",
            )

            p_oversize = base_dir / "proj_oversize_1mb"
            p_oversize.mkdir()
            (p_oversize / "cricut_joy_xtra.svg").write_text("<svg>" + ("M 0 0 " * 200_000) + "</svg>", encoding="utf-8")
            (p_oversize / "tsuri_heatmap.json").write_text(json.dumps({"blob": "X" * 1_150_000}), encoding="utf-8")
            (p_oversize / "manifest.json").write_text(
                json.dumps({
                    "project_id": "proj_oversize_1mb",
                    "files": {"cricut_svg": "cricut_joy_xtra.svg", "tsuri_heatmap": "tsuri_heatmap.json"},
                    "spec": {"prompt": "Oversize payload test"},
                    "huge_extra": "Y" * 1_150_000,
                }),
                encoding="utf-8",
            )

            client = TestClient(srv_mod.app, raise_server_exceptions=False)

            # 5b. HTTP fuzzing on POST /api/maker-suite/preview and GET /api/projects/{id}/maker-suite
            raw_malformed_bodies = (
                b"",
                b"{malformed",
                b"null",
                b"[]",
                b"12345",
                b'{"spec": {"w_mm": NaN}}',
                b'{"spec": {"h_mm": Infinity}}',
            )
            for raw_b in raw_malformed_bodies:
                resp = client.post("/api/maker-suite/preview", content=raw_b, headers={"Content-Type": "application/json"})
                assert resp.status_code < 500, f"HTTP 500 on raw body {raw_b!r}: {resp.status_code} {resp.text}"
                cases_run += 1

            traversal_and_edge_ids = (
                "proj_good_8x8",
                "proj_tiny_55mm",
                "proj_corrupt_man",
                "proj_corrupt_svg",
                "proj_oversize_1mb",
                "proj_missing_404",
                "../../etc/passwd",
                "..%2F..%2Fetc%2Fpasswd",
                ".locks",
                "proj_bad$chars!",
                "a",
                "p" * 90,
            )
            for pid in traversal_and_edge_ids:
                resp = client.get(f"/api/projects/{pid}/maker-suite")
                assert resp.status_code < 500, f"HTTP 500 on GET maker-suite for {pid!r}: {resp.status_code} {resp.text}"
                _strict_json_loads(resp.text, f"GET maker-suite[{pid}]")
                if pid == "proj_tiny_55mm":
                    assert resp.status_code == 200
                    body = resp.json()
                    # Keepsake pocket couldn't fit 55x55mm, so dedication-only fallback applied with zero tmp zip leaks!
                    assert body["maker_suite"]["heirloom"]["backplate_telemetry"]["dedication_applied"] is True
                    assert body["maker_suite"]["heirloom"]["backplate_telemetry"]["keepsake_pocket_applied"] is False
                    assert not (p_tiny / "bundle.maker.tmp.zip").exists()
                cases_run += 1

            fuzz_atoms: Tuple[Any, ...] = (
                None,
                True,
                False,
                0,
                -1,
                999999,
                1.5,
                "nan",
                "inf",
                "-inf",
                "",
                "   ",
                XML_HOSTILE_STRINGS[0],
                [],
                [1, 2, "bad"],
                {},
                {"bad": "obj"},
            )
            spec_keys = (
                "prompt",
                "mode",
                "size_preset",
                "w_mm",
                "h_mm",
                "max_layers",
                "ergonomic_preset",
                "time_budget_min",
                "heirloom_dedication",
                "heirloom_keepsake_pocket",
                "personal_inlay_motif",
                "custom_palette",
                "palette_locked",
                "palette_finishes",
                "zone_foam_mm",
                "swarm_personas",
                "max_orchestration_rounds",
                "custom_text",
            )

            for idx in range(n_cases):
                # Mutate HTTP preview JSON payload
                if idx % 4 == 0:
                    # Valid randomized Maker-Suite preview request
                    pal = rng.sample(SWATCH_HEX_POOL, k=rng.randint(2, 5))
                    payload: Any = {
                        "spec": {
                            "prompt": f"Fuzz lantern {idx} & <craft>",
                            "size_preset": rng.choice(tuple(SIZE_PRESETS_MM.keys())),
                            "max_layers": rng.randint(6, 16),
                            "ergonomic_preset": rng.choice(["standard", "gentle_hands"]),
                            "time_budget_min": rng.choice([None, 30, 45, 60]),
                            "heirloom_dedication": rng.choice(["FOR MAYA", "Cafe\u0301 2026", None]),
                            "heirloom_keepsake_pocket": rng.choice([True, False]),
                            "personal_inlay_motif": rng.choice(VALID_PERSONAL_INLAY_MOTIFS),
                            "custom_palette": pal,
                            "palette_locked": True,
                            "palette_finishes": {pal[0]: "glitter"},
                        },
                        "include_svgs": (idx % 8 == 0),
                    }
                else:
                    mut_spec: Dict[str, Any] = {}
                    for _ in range(rng.randint(1, 5)):
                        mut_spec[rng.choice(spec_keys)] = rng.choice(fuzz_atoms)
                    payload = {
                        "spec": mut_spec if idx % 9 != 1 else rng.choice(fuzz_atoms),
                        "swatches": rng.choice([None, [], [{"swatch_hex": "#1B2A4A"}], "bad", [123]]),
                        "est_cut_min": rng.choice([None, 8.5, -2.0, True, "nan", "inf", []]),
                        "mats": rng.choice([None, 4, -1, True, False, "bad", {}]),
                        "include_svgs": rng.choice([False, True, "yes", 1, None]),
                    }

                resp = client.post("/api/maker-suite/preview", json=payload)
                assert resp.status_code < 500, f"HTTP 500 on preview[{idx}] {payload!r}: {resp.status_code} {resp.text}"
                parsed_http = _strict_json_loads(resp.text, f"HTTP preview[{idx}]")
                if resp.status_code == 200 and payload.get("include_svgs") is True:
                    _assert_well_formed_finite_svg(parsed_http["maker_suite"]["test_coupon"]["svg_text"], f"http_coupon[{idx}]")
                    _assert_well_formed_finite_svg(parsed_http["maker_suite"]["registration_jig"]["svg_text"], f"http_jig[{idx}]")

                # NL parser fuzzing
                nl_patch, _ = parse_maker_suite_nl_patch(
                    rng.choice([
                        "enable gentle hands with a 30 minute budget and family_dog inlay",
                        'add dedication saying "FOR GRANDMA & GRANDPA 2026" and keepsake pocket',
                        XML_HOSTILE_STRINGS[idx % len(XML_HOSTILE_STRINGS)],
                        "".join(chr(rng.randint(0, 127)) for _ in range(120)),
                    ])
                )
                assert isinstance(nl_patch, dict)

                # 5c. MCP JSON-RPC fuzzing across vibecut_app_get_state, vibecut_app_read_artifact & studio actions
                mcp_tool = rng.choice([
                    "vibecut_app_get_state",
                    "vibecut_app_read_artifact",
                    "vibecut_app_studio_action",
                    "vibecut_create_or_update_draft",
                    "vibecut_submit_visual_audit",
                ])
                fuzz_float_vals = (None, True, False, -5, 0, 120, float("nan"), float("inf"), float("-inf"), "bad", [])
                if mcp_tool == "vibecut_app_get_state":
                    mcp_args: Any = {
                        "action": rng.choice(["all", "health", "samples", "projects", "swatches", "project", "readiness", "maker_suite", "unknown", True, None]),
                        "project_id": rng.choice(traversal_and_edge_ids + (None, 123, True)),  # type: ignore[operator]
                    }
                elif mcp_tool == "vibecut_app_read_artifact":
                    mcp_args = {
                        "kind": rng.choice(["project", "sample", "evil", None]),
                        "project_id": rng.choice(("proj_good_8x8", "proj_oversize_1mb", "proj_missing_404", "../../etc/passwd", None, True)),
                        "filename": rng.choice((
                            "test_cut_coupon.svg",
                            "registration_jig.svg",
                            "tsuri_heatmap.json",
                            "cricut_joy_xtra.svg",
                            "bundle.zip",
                            "manifest.json",
                            "../../etc/passwd",
                            "state_meta.json",
                            None,
                            123,
                        )),
                        "sample_filename": rng.choice(("../secret.png", "nonexistent.png", None)),
                        "mode": rng.choice(("data_uri", "text", "json", "base64", "unknown", None)),
                        "offset": rng.choice(fuzz_float_vals),
                        "chunk_bytes": rng.choice(fuzz_float_vals),
                    }
                elif mcp_tool == "vibecut_app_studio_action":
                    mcp_args = {
                        "action": rng.choice(("maker_suite_preview", "unknown_action", None, 99)),
                        "payload": payload if isinstance(payload, dict) else {"spec": rng.choice(fuzz_float_vals)},
                    }
                elif mcp_tool == "vibecut_create_or_update_draft":
                    mcp_args = {
                        "project_id": rng.choice((f"proj_draft_{idx:04d}", "../bad_id", "bad", None)),
                        "prompt": rng.choice(("Layered pine arch", "", None, 123)),
                        "w_mm": rng.choice(fuzz_float_vals),
                        "max_layers": rng.choice(fuzz_float_vals),
                        "ergonomic_preset": rng.choice(("standard", "gentle_hands", "invalid", True)),
                        "time_budget_min": rng.choice((None, 30, 45, 60, 15, True, float("nan"))),
                        "heirloom_dedication": rng.choice(("FOR MAYA", XML_HOSTILE_STRINGS[0], None, 123)),
                    }
                else:
                    mcp_args = {
                        "project_id": rng.choice(("proj_good_8x8", "../bad", "proj_missing", None)),
                        "blind_eye": {
                            "visual_craft_score": rng.choice((9.2, 2.5, float("nan"), float("inf"), True, "bad")),
                            "extra_nan": float("nan"),
                        },
                        "aesthetic_judge": {
                            "aesthetic_score": rng.choice((8.8, float("-inf"), None)),
                        },
                    }

                rpc_resp = mcp_mod.handle_jsonrpc_message({
                    "jsonrpc": "2.0",
                    "id": idx + 1,
                    "method": "tools/call",
                    "params": {"name": mcp_tool, "arguments": mcp_args},
                })
                assert isinstance(rpc_resp, dict) and "result" in rpc_resp, f"Unexpected JSON-RPC response: {rpc_resp}"
                encoded_res = json.dumps(rpc_resp["result"], separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
                assert len(encoded_res) <= MAX_MCP_RESULT_BYTES, (
                    f"MCP CallToolResult exceeded 1 MiB ({len(encoded_res)} bytes) on {mcp_tool}"
                )
                _strict_json_loads(encoded_res.decode("utf-8"), f"MCP[{idx}:{mcp_tool}]")
                cases_run += 1
        finally:
            srv_mod.PROJECTS_DIR = orig_srv_pdir
            mcp_mod.PROJECTS_DIR = orig_mcp_pdir
            mcp_mod.DATA_DIR = orig_mcp_data

    return {"cases": cases_run, "elapsed_s": round(time.perf_counter() - t0, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Maker-Suite Backend, SVG, Jig, HTTP & MCP Adversarial Fuzz Suite.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--quick", action="store_true", help="Fast deterministic CI fuzz pass (< 35s).")
    mode_grp.add_argument("--soak", action="store_true", help="Deep deterministic soak campaign (300+ cases).")
    parser.add_argument("--seed", type=int, default=20261226, help="Deterministic PRNG seed.")
    parser.add_argument("--iterations", type=int, default=None, help="Optional per-target iteration override.")
    args = parser.parse_args()

    is_soak = bool(args.soak) or not bool(args.quick)
    if args.quick:
        is_soak = False
    per_target = args.iterations if args.iterations is not None else (85 if is_soak else 16)
    mode_name = "SOAK" if is_soak else "QUICK"

    rng = random.Random(args.seed)
    t_start = time.perf_counter()
    print(f"[fuzz_maker_suite] Starting {mode_name} campaign (seed={args.seed}, per_target={per_target})...")

    with tempfile.TemporaryDirectory(prefix="vibecut_wasm_fuzz_") as wasm_tmp_str:
        wasm_dir = Path(wasm_tmp_str)
        r1 = fuzz_target_1_stash_and_coupon(rng, per_target, wasm_dir)
        print(f"  [PASS] Target 1 (Stash Shield & 20x20mm Test Coupon): {r1}")

        r2 = fuzz_target_2_heirloom_and_inlays(rng, per_target, wasm_dir)
        print(f"  [PASS] Target 2 (Heirloom L00, 0.40mm Pen, Pocket & Inlays): {r2}")

        r3 = fuzz_target_3_ergonomics_and_time_budget(rng, per_target)
        print(f"  [PASS] Target 3 (Gentle-Hands Ergonomics, Locked Palette & Time Clock): {r3}")

        r4 = fuzz_target_4_tsuri_and_jig(rng, per_target, wasm_dir)
        print(f"  [PASS] Target 4 (Tsuri Heatmap <0.5s & 90-deg Corner Stacking Jig): {r4}")

        r5 = fuzz_target_5_e2e_bundle_http_and_mcp(rng, per_target)
        print(f"  [PASS] Target 5 (E2E Bundle/ZIP, FastAPI HTTP & MCP <=1 MiB): {r5}")

    total_cases = r1["cases"] + r2["cases"] + r3["cases"] + r4["cases"] + r5["cases"]
    total_wasm = r1["wasm_audits"] + r2["wasm_audits"] + r4["wasm_audits"]
    elapsed = time.perf_counter() - t_start

    if is_soak:
        assert total_cases >= 300, f"Expected >= 300 soak cases, ran {total_cases}"
    else:
        assert elapsed < 35.0, f"--quick exceeded 35s budget ({elapsed:.2f}s)"

    print(
        f"[fuzz_maker_suite] ALL 5 TARGETS PASSED ({mode_name}): "
        f"total_cases={total_cases}, wasm_audits={total_wasm}, seed={args.seed}, elapsed={elapsed:.2f}s."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
