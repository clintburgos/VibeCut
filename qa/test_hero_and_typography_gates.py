"""Permanent severe-defect regression suite for Hero Object Guarantee, Stencil Typography, and Cut Readiness."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concepts import cricut_exporter, layer_stack, quality_gate
from contracts import (
    CraftSpec,
    PT_PER_MM,
    REQUIRED_BUNDLE_FILES,
    SevereDefect,
    SevereQualityDefectError,
    read_svg_compiled_dims_mm,
)
from syncs import studio_syncs

PROJECTS_DIR = ROOT / "projects"


def _make_base_stack(
    w_mm: float,
    h_mm: float,
    *,
    ppm: float = 5.0,
    framed: bool = True,
) -> Tuple[List[np.ndarray], List[str], List[str]]:
    """Build a clean synthetic base stack (framed shadowbox or die-cut silhouette) for stencil banner testing."""
    W = int(round(w_mm * ppm))
    H = int(round(h_mm * ppm))
    if framed:
        m0 = np.ones((H, W), dtype=bool)
        m1 = np.ones((H, W), dtype=bool)
        m2 = np.ones((H, W), dtype=bool)
        m2[: int(0.45 * H), :] = False
        return [m0, m1, m2], ["#1B2A4A", "#2B6E7D", "#EFE3C8"], ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"]
    m0 = np.zeros((H, W), dtype=bool)
    cv2.circle(m0.view(np.uint8), (W // 2, int(0.45 * H)), int(0.32 * min(W, H)), 1, -1)
    m1 = np.zeros((H, W), dtype=bool)
    cv2.circle(m1.view(np.uint8), (W // 2, int(0.45 * H)), int(0.24 * min(W, H)), 1, -1)
    return [m0, m1], ["#1B2A4A", "#EFE3C8"], ["BASE_SHEET", "FOAM_TAPE"]


def _build_and_compile_stencil_case(
    tdp: Path,
    case_tag: str,
    text: str,
    mode: str,
    w_mm: float,
    h_mm: float,
) -> Dict[str, Any]:
    """Weld a 1-piece-per-sheet stencil plaque onto a stack and compile it to an exact-scale Joy Xtra SVG."""
    framed = mode == "shadowbox_framed"
    masks, colors, bondings = _make_base_stack(w_mm, h_mm, ppm=5.0, framed=framed)
    b_res = layer_stack.weld_banner(
        masks,
        colors,
        bondings,
        5.0,
        w_mm,
        h_mm,
        text,
        mode=mode,
        frame_shape="arch" if framed else None,
        pad_px=25 if framed else 0,
    )
    m_out = b_res["masks"]
    c_out = b_res["colors"]
    b_out = b_res["bondings"]
    ppm_out = float(b_res["ppm"])
    tw = float(b_res["target_w_mm"])
    th = float(b_res["target_h_mm"])
    p_idx = int(b_res["plaque_layer_idx"])
    t_idx = int(b_res["text_layer_idx"])

    lnames = [f"L{i:02d}_Layer" for i in range(len(m_out))]
    lnames[p_idx] = f"L{p_idx:02d}_Greeting_Plaque"
    lnames[t_idx] = str(b_res["text_layer_name"])

    vec_d: List[Any] = [""] * len(m_out)
    if b_res.get("letters_d_pt"):
        vec_d[t_idx] = b_res["letters_d_pt"]

    svg_p = tdp / f"{case_tag}.svg"
    raw_p = tdp / f"{case_tag}_raw.svg"
    comp = cricut_exporter.compile_svg(
        m_out,
        c_out,
        lnames,
        b_out,
        [],
        ppm_out,
        tw,
        th,
        raw_p,
        svg_p,
        vector_layer_paths_pt=vec_d,
        text_layer_indices=[t_idx],
    )
    return {
        "b_res": b_res,
        "masks": m_out,
        "colors": c_out,
        "bondings": b_out,
        "layer_names": lnames,
        "ppm": ppm_out,
        "w_mm": tw,
        "h_mm": th,
        "plaque_idx": p_idx,
        "text_idx": t_idx,
        "svg_path": Path(comp["svg_path"]),
        "svg_text": Path(comp["svg_path"]).read_text(encoding="utf-8"),
    }


def _svg_dims_from_disk(pdir: Path) -> Tuple[float, float]:
    """Read exact compiled (w_mm, h_mm) from SVG header with manifest fallback."""
    svg_p = pdir / "cricut_joy_xtra.svg"
    dims = read_svg_compiled_dims_mm(svg_p)
    if dims is not None:
        return dims
    man = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    spec = man.get("spec") or {}
    return float(man.get("compiled_w_mm") or spec.get("w_mm", 127.0)), float(
        man.get("compiled_h_mm") or spec.get("h_mm", 177.8)
    )


def _dummy_passing_placements(n_layers: int, bondings: List[str]) -> List[Dict[str, Any]]:
    """Build clean zero-defect placement rows for synthetic Gate 12 certify() checks."""
    out: List[Dict[str, Any]] = []
    for i in range(n_layers):
        bond = str(bondings[i]) if i < len(bondings) else "FOAM_TAPE"
        out.append({
            "layer_idx": i,
            "bonding": bond,
            "strips": [],
            "pads": [],
            "dots": [],
            "foam_over_air_px": 0,
            "edge_bleed_px": 0,
            "exposed_edge_violations": 0,
            "footprint_pieces": 1,
            "total_pieces": 1,
            "spacer_layers": 1 if bond == "FOAM_TAPE" else 0,
        })
    return out


def _dummy_passing_wasm_row(svg_p: Path, n_layers: int) -> Dict[str, Any]:
    """Return a clean passing WASM row so certify() isolates Gate 12 severe-defect failures."""
    return {
        "id": svg_p.stem,
        "layers": n_layers,
        "mats": n_layers,
        "pen": 0,
        "scale_err_mm": 0.0,
        "svg_kb": round(svg_p.stat().st_size / 1024.0, 1),
        "pass": True,
    }


# ---------------------------------------------------------------------------
# 1. Existing Legacy Broken SVGs on Disk (skip cleanly if absent)
# ---------------------------------------------------------------------------

def test_1_legacy_broken_svgs_on_disk() -> None:
    """Verify Gate 11 & Gate 12 catch all 3 known broken legacy SVGs on disk."""
    checked = 0

    # 1A: str_10_castle_birthday_c_11a97c ("HAPPY 7TH!") -> missing '!' dot (9/10)
    p_castle = PROJECTS_DIR / "str_10_castle_birthday_c_11a97c"
    if (p_castle / "cricut_joy_xtra.svg").is_file():
        w_mm, h_mm = _svg_dims_from_disk(p_castle)
        svg_txt = (p_castle / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
        res = quality_gate.audit_typography_punctuation_integrity("HAPPY 7TH!", [], svg_txt, w_mm, h_mm)
        codes = {d["code"] for d in res.get("severe_defects") or []}
        assert res["passed"] is False, f"Expected HAPPY 7TH! legacy SVG to FAIL Gate 12, got {res}"
        assert res["svg_outer_cc"] == 9 and res["expected_outer_cc"] == 10, (
            f"Expected 9/10 outer glyph CCs on castle legacy SVG, got {res['svg_outer_cc']}/{res['expected_outer_cc']}"
        )
        assert "SEVERE_MISSING_GLYPH_COMPONENT" in codes, f"Missing SEVERE_MISSING_GLYPH_COMPONENT: {codes}"
        assert any(d.get("char") == "!" for d in (res.get("dot_pairs_missing") or [])), (
            f"Expected missing '!' dot pair on castle legacy SVG, got {res.get('dot_pairs_missing')}"
        )
        checked += 1
        print("  [PASS] 1A str_10_castle_birthday_c_11a97c ('HAPPY 7TH!'): caught 9/10 SEVERE_MISSING_GLYPH_COMPONENT")
    else:
        print("  [SKIP] 1A str_10_castle_birthday_c_11a97c absent on disk")

    # 1B: aes_15_retro_camper_coas_b5c556 ("ROAD TRIP") -> collapsed counters (2/6 holes)
    p_camper = PROJECTS_DIR / "aes_15_retro_camper_coas_b5c556"
    if (p_camper / "cricut_joy_xtra.svg").is_file():
        w_mm, h_mm = _svg_dims_from_disk(p_camper)
        svg_txt = (p_camper / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
        res = quality_gate.audit_typography_punctuation_integrity("ROAD TRIP", [], svg_txt, w_mm, h_mm)
        codes = {d["code"] for d in res.get("severe_defects") or []}
        assert res["passed"] is False, f"Expected ROAD TRIP legacy SVG to FAIL Gate 12, got {res}"
        assert res["svg_holes"] == 2 and res["expected_counter_holes"] == 6, (
            f"Expected 2/6 counter holes on camper legacy SVG, got {res['svg_holes']}/{res['expected_counter_holes']}"
        )
        assert "SEVERE_GLYPH_COUNTER_COLLAPSE" in codes, f"Missing SEVERE_GLYPH_COUNTER_COLLAPSE: {codes}"
        checked += 1
        print("  [PASS] 1B aes_15_retro_camper_coas_b5c556 ('ROAD TRIP'): caught 2/6 SEVERE_GLYPH_COUNTER_COLLAPSE")
    else:
        print("  [SKIP] 1B aes_15_retro_camper_coas_b5c556 absent on disk")

    # 1C: hol_20_merry_christmas_b_ba0f7a ("MERRY CHRISTMAS") -> BOTH Gate 12 fusion AND Gate 11 hero defects
    p_xmas = PROJECTS_DIR / "hol_20_merry_christmas_b_ba0f7a"
    if (p_xmas / "cricut_joy_xtra.svg").is_file():
        w_mm, h_mm = _svg_dims_from_disk(p_xmas)
        svg_txt = (p_xmas / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
        t_res = quality_gate.audit_typography_punctuation_integrity("MERRY CHRISTMAS", [], svg_txt, w_mm, h_mm)
        t_codes = {d["code"] for d in t_res.get("severe_defects") or []}
        assert t_res["passed"] is False, f"Expected MERRY CHRISTMAS legacy SVG to FAIL Gate 12, got {t_res}"
        assert "SEVERE_GLYPH_FUSION" in t_codes, f"Missing SEVERE_GLYPH_FUSION on hol_20: {t_codes}"

        plan = (
            json.loads((p_xmas / "adaptation_plan.json").read_text(encoding="utf-8"))
            if (p_xmas / "adaptation_plan.json").is_file()
            else None
        )
        ad_rgb = (
            cv2.cvtColor(cv2.imread(str(p_xmas / "adapted.png")), cv2.COLOR_BGR2RGB)
            if (p_xmas / "adapted.png").is_file()
            else None
        )
        h_res = quality_gate.audit_hero_object_guarantee(
            svg_txt, w_mm, h_mm, ad_rgb, plan, mode="shadowbox_framed"
        )
        h_codes = {d["code"] for d in h_res.get("severe_defects") or []}
        assert h_res["passed"] is False, f"Expected hol_20 legacy SVG to FAIL Gate 11, got {h_res}"
        for req_code in (
            "SEVERE_HERO_MISSING_OR_OCCLUDED",
            "SEVERE_HERO_GLOOPY_SHAPE",
            "SEVERE_SWATCH_DROPPED",
        ):
            assert req_code in h_codes, f"Missing {req_code} on hol_20 Gate 11; got {sorted(h_codes)}"
        checked += 1
        print(
            "  [PASS] 1C hol_20_merry_christmas_b_ba0f7a ('MERRY CHRISTMAS'): "
            f"caught Gate 12 {sorted(t_codes)} + Gate 11 {sorted(h_codes)}"
        )
    else:
        print("  [SKIP] 1C hol_20_merry_christmas_b_ba0f7a absent on disk")

    print(f"[PASS] Test 1 legacy broken SVGs checked ({checked}/3 present on disk)")


# ---------------------------------------------------------------------------
# 2. New 1-Piece-Per-Sheet stencil_cutout Plaques (7 Corpus Strings)
# ---------------------------------------------------------------------------

def test_2_new_stencil_cutout_plaques() -> None:
    """Verify all 7 required stencil_cutout plaque strings pass single-piece, contrast, Gate 12, and VirtualCricutVM (0 err, 0 warn)."""
    cases = [
        ("road_trip", "ROAD TRIP", "diecut_cake_topper", 120.0, 120.0),
        ("happy_7th", "HAPPY 7TH!", "diecut_cake_topper", 130.0, 130.0),
        ("its_7", "IT'S 7!", "diecut_cake_topper", 130.0, 130.0),
        ("merry_xmas", "MERRY CHRISTMAS", "shadowbox_framed", 127.0, 177.8),
        ("merry_xmas_bang", "MERRY CHRISTMAS!", "shadowbox_framed", 127.0, 177.8),
        ("lower_punct", "i j : ;", "shadowbox_framed", 127.0, 177.8),
        ("digits_bang", "04689!", "diecut_cake_topper", 130.0, 130.0),
    ]
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for tag, txt, mode, w_mm, h_mm in cases:
            built = _build_and_compile_stencil_case(tdp, tag, txt, mode, w_mm, h_mm)
            b_res = built["b_res"]
            masks = built["masks"]
            colors = built["colors"]
            p_idx = built["plaque_idx"]
            t_idx = built["text_idx"]

            assert b_res.get("text_style") == "stencil_cutout", f"{txt!r}: expected stencil_cutout, got {b_res.get('text_style')}"

            bg_cc = quality_gate.count_layer_pieces(masks[p_idx])
            fg_cc = quality_gate.count_layer_pieces(masks[t_idx])
            bg_l = layer_stack._hex_cie_lab(colors[p_idx])[0]
            fg_l = layer_stack._hex_cie_lab(colors[t_idx])[0]
            de = layer_stack._hex_delta_e(colors[p_idx], colors[t_idx])

            assert bg_cc == 1, f"{txt!r}: L_plaque_bg must be 1 piece, got {bg_cc}"
            assert bg_l <= 45.0, f"{txt!r}: L_plaque_bg must be dark (L* <= 45), got L*={bg_l:.1f} ({colors[p_idx]})"
            assert fg_cc == 1, f"{txt!r}: L_plaque_fg must be 1 single piece (zero loose bits!), got {fg_cc}"
            assert fg_l >= 72.0, f"{txt!r}: L_plaque_fg must be light, got L*={fg_l:.1f} ({colors[t_idx]})"
            assert de >= 38.0, f"{txt!r}: stencil plaque contrast ΔE must be >= 38, got {de:.1f}"

            has_lower = any(ch.islower() for ch in txt)
            t_aud = quality_gate.audit_typography_punctuation_integrity(
                txt,
                masks,
                built["svg_text"],
                built["w_mm"],
                built["h_mm"],
                text_layer_idx=t_idx,
                banner_uppercase=(not has_lower),
                expected_mask_holes=b_res.get("expected_text_apertures"),
                text_style="stencil_cutout",
            )
            assert t_aud["passed"] is True, f"{txt!r}: Gate 12 FAILED: {t_aud['severe_defects']}"
            assert t_aud["text_style"] == "stencil_cutout", f"{txt!r}: wrong style {t_aud['text_style']}"
            assert t_aud["svg_outer_cc"] == 1, f"{txt!r}: SVG stencil outer pieces must be 1, got {t_aud['svg_outer_cc']}"
            assert not (t_aud.get("dot_pairs_missing") or []), f"{txt!r}: missing dot pairs {t_aud.get('dot_pairs_missing')}"

            vm = quality_gate.simulate_virtual_cricut(
                built["svg_path"],
                target_w_mm=built["w_mm"],
                target_h_mm=built["h_mm"],
                expect_pen=0,
                run_wasm=False,
                text_layer_indices=[t_idx],
                expected_text=txt,
            )
            assert vm.passed is True and vm.error_count == 0 and vm.warn_count == 0, (
                f"{txt!r}: VirtualCricutVM failed (passed={vm.passed}, errs={vm.error_count}, warns={vm.warn_count}): "
                f"{vm.findings}"
            )
            print(
                f"  [PASS] 2 {txt!r:18s} ({mode:18s}): bg=1pc(L*={bg_l:.1f}) fg=1pc(ΔE={de:.1f}) "
                f"Gate12={t_aud['svg_holes']}/{t_aud['expected_outer_cc']} VM=0err/0warn"
            )
    print("[PASS] Test 2 all 7 stencil_cutout plaques passed single-piece, contrast, Gate 12, and VirtualCricutVM")


# ---------------------------------------------------------------------------
# 3. Negative Severe-Defect Triggers
# ---------------------------------------------------------------------------

def _replace_layer_path_d(svg_text: str, layer_idx: int, new_d: str) -> str:
    """Replace the `<path d="...">` attribute of the `layer_idx`-th cut `<g>` group in an SVG."""
    root = ET.fromstring(svg_text)
    cut_paths: List[ET.Element] = []
    for g in root.iter():
        tag = g.tag.split("}")[-1] if "}" in g.tag else g.tag
        if tag != "g":
            continue
        gid = str(g.attrib.get("id") or "")
        if not gid.startswith("L") or "_Pen_" in gid or gid.endswith("_PenGroup"):
            continue
        for ch in list(g):
            ctag = ch.tag.split("}")[-1] if "}" in ch.tag else ch.tag
            if ctag == "path" and ch.attrib.get("d"):
                cut_paths.append(ch)
                break
    assert 0 <= layer_idx < len(cut_paths), f"Layer idx {layer_idx} out of range (found {len(cut_paths)})"
    cut_paths[layer_idx].attrib["d"] = new_d
    return ET.tostring(root, encoding="unicode")


def _extract_layer_path_d(svg_text: str, layer_idx: int) -> str:
    root = ET.fromstring(svg_text)
    cut_paths: List[ET.Element] = []
    for g in root.iter():
        tag = g.tag.split("}")[-1] if "}" in g.tag else g.tag
        if tag != "g":
            continue
        gid = str(g.attrib.get("id") or "")
        if not gid.startswith("L") or "_Pen_" in gid or gid.endswith("_PenGroup"):
            continue
        for ch in list(g):
            ctag = ch.tag.split("}")[-1] if "}" in ch.tag else ch.tag
            if ctag == "path" and ch.attrib.get("d"):
                cut_paths.append(ch)
                break
    return str(cut_paths[layer_idx].attrib.get("d") or "")


def _split_subpaths(d_str: str) -> List[str]:
    return [tok.strip() for tok in re.split(r"(?=[Mm])", d_str.strip()) if tok.strip()]


def _subpath_bbox_area_pt2(sub_d: str) -> float:
    nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", sub_d)]
    if len(nums) < 4:
        return 0.0
    xs, ys = nums[0::2], nums[1::2]
    return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))


def test_3_negative_severe_defect_triggers() -> None:
    """Verify every negative severe-defect trigger emits the exact code, flips overall=FAIL, and raises SevereQualityDefectError."""
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)

        # 3A: Plugging the '!' dot aperture on HAPPY 7TH! -> SEVERE_MISSING_GLYPH_COMPONENT + FAIL + raise
        h7 = _build_and_compile_stencil_case(tdp, "neg_h7", "HAPPY 7TH!", "diecut_cake_topper", 130.0, 130.0)
        t_idx = h7["text_idx"]
        orig_d = _extract_layer_path_d(h7["svg_text"], t_idx)
        subs = _split_subpaths(orig_d)
        # Smallest subpath by bbox area is the '!' dot aperture; remove it to simulate plugging the dot
        smallest_i = min(range(len(subs)), key=lambda i: _subpath_bbox_area_pt2(subs[i]))
        plugged_d = " ".join(s for i, s in enumerate(subs) if i != smallest_i)
        plugged_svg_p = tdp / "neg_h7_plugged.svg"
        plugged_svg_p.write_text(_replace_layer_path_d(h7["svg_text"], t_idx, plugged_d), encoding="utf-8")

        n_l = len(h7["masks"])
        cert = quality_gate.certify(
            plugged_svg_p,
            _dummy_passing_placements(n_l, h7["bondings"]),
            maxP=1,
            target_w_mm=h7["w_mm"],
            target_h_mm=h7["h_mm"],
            layers=n_l,
            expect_pen=0,
            wasm_row=_dummy_passing_wasm_row(plugged_svg_p, n_l),
            masks=h7["masks"],
            ppm=h7["ppm"],
            pinned_tail=2,
            colors=h7["colors"],
            mode="diecut_cake_topper",
            custom_text="HAPPY 7TH!",
            text_layer_idx=t_idx,
            text_style="stencil_cutout",
            expected_text_apertures=h7["b_res"]["expected_text_apertures"],
        )
        qa_3a = cert["qa"]
        codes_3a = {d["code"] for d in (qa_3a.get("severe_defects") or [])}
        assert "SEVERE_MISSING_GLYPH_COMPONENT" in codes_3a, f"3A expected SEVERE_MISSING_GLYPH_COMPONENT, got {codes_3a}"
        assert qa_3a["checks"].get("12_typography_punctuation_integrity") is False
        assert qa_3a["overall"] == "FAIL", f"3A expected qa overall=FAIL, got {qa_3a['overall']}"
        raised_3a = False
        try:
            quality_gate.assert_certified_or_raise(qa_3a)
        except SevereQualityDefectError as exc:
            raised_3a = True
            assert any(d.get("code") == "SEVERE_MISSING_GLYPH_COMPONENT" for d in exc.severe_defects)
        assert raised_3a, "3A assert_certified_or_raise did not raise SevereQualityDefectError!"
        print("  [PASS] 3A Plugged '!' dot aperture -> SEVERE_MISSING_GLYPH_COMPONENT + qa.overall=FAIL + SevereQualityDefectError")

        # 3B: Detaching an 'O' counter island -> SEVERE_TYPOGRAPHY_LOOSE_BITS
        rt = _build_and_compile_stencil_case(tdp, "neg_rt", "ROAD TRIP", "diecut_cake_topper", 120.0, 120.0)
        rt_tidx = rt["text_idx"]
        rt_orig_d = _extract_layer_path_d(rt["svg_text"], rt_tidx)
        # Append a detached 3.5x3.5 mm island outside the plaque (simulating a detached 'O' counter bit -> outer_count=2)
        x_pt, y_pt, s_pt = 4.0 * PT_PER_MM, 4.0 * PT_PER_MM, 3.5 * PT_PER_MM
        loose_island_d = (
            f"M {x_pt:.2f} {y_pt:.2f} L {x_pt + s_pt:.2f} {y_pt:.2f} "
            f"L {x_pt + s_pt:.2f} {y_pt + s_pt:.2f} L {x_pt:.2f} {y_pt + s_pt:.2f} Z"
        )
        detached_svg = _replace_layer_path_d(rt["svg_text"], rt_tidx, f"{rt_orig_d} {loose_island_d}")
        res_3b = quality_gate.audit_typography_punctuation_integrity(
            "ROAD TRIP",
            rt["masks"],
            detached_svg,
            rt["w_mm"],
            rt["h_mm"],
            text_layer_idx=rt_tidx,
            text_style="stencil_cutout",
        )
        codes_3b = {d["code"] for d in (res_3b.get("severe_defects") or [])}
        assert res_3b["passed"] is False, f"3B expected FAIL on detached island, got {res_3b}"
        assert "SEVERE_TYPOGRAPHY_LOOSE_BITS" in codes_3b, f"3B expected SEVERE_TYPOGRAPHY_LOOSE_BITS, got {codes_3b}"
        print("  [PASS] 3B Detached 'O' counter island -> SEVERE_TYPOGRAPHY_LOOSE_BITS")

        # 3C: Low-contrast stencil backing -> SEVERE_HERO_LOW_CONTRAST
        bg_hex = rt["colors"][rt["plaque_idx"]].upper()
        # Swap dark backing fill to pale cream (#F0EAE0, ΔE < 5 against Warm Ivory stencil front)
        low_c_svg = re.sub(
            re.escape(bg_hex),
            "#F0EAE0",
            rt["svg_text"],
            flags=re.IGNORECASE,
        )
        res_3c = quality_gate.audit_typography_punctuation_integrity(
            "ROAD TRIP",
            rt["masks"],
            low_c_svg,
            rt["w_mm"],
            rt["h_mm"],
            text_layer_idx=rt_tidx,
            text_style="stencil_cutout",
        )
        codes_3c = {d["code"] for d in (res_3c.get("severe_defects") or [])}
        assert res_3c["passed"] is False, f"3C expected FAIL on low-contrast stencil backing, got {res_3c}"
        assert "SEVERE_HERO_LOW_CONTRAST" in codes_3c, f"3C expected SEVERE_HERO_LOW_CONTRAST, got {codes_3c}"
        print(
            f"  [PASS] 3C Low-contrast stencil backing (ΔE={res_3c.get('backing_contrast_de')}) -> SEVERE_HERO_LOW_CONTRAST"
        )

        # 3D: Mocked VLM unrecognizable/gloopy hero + punctuation mismatch -> merge_perceptual_severe_defects forces FAIL
        qa_3d: Dict[str, Any] = {
            "overall": "PASS",
            "score": "10/10",
            "checks": {
                "1_wasm_fit": True,
                "2_exact_scale": True,
                "3_single_piece": True,
                "4_svg_payload": True,
                "5_blade_hardened": True,
                "6_foam_zero_defect": True,
                "7_pen_attached": True,
                "8_cut_time_budget": True,
                "9_palette_swatches": True,
                "10_peel_integrity": True,
                "11_hero_object_guarantee": True,
                "12_typography_punctuation_integrity": True,
            },
            "metrics": {},
            "severe_defects": [],
        }
        mocked_pa: Dict[str, Any] = {
            "overall": "FAIL",
            "fatal_aesthetic_flaw": True,
            "severe_defects": [
                SevereDefect(
                    code="SEVERE_HERO_UNRECOGNIZABLE_VLM",
                    category="vlm_recognition",
                    target="christmas_bauble",
                    message="Blind-Eye VLM reported hero bauble looks unrecognizable and gloopy.",
                ).to_dict(),
                SevereDefect(
                    code="SEVERE_TYPOGRAPHY_MISMATCH_VLM",
                    category="typography",
                    target="HAPPY 7TH!",
                    message="Blind-Eye VLM read 'HAPPY 7TH' (missing '!' exclamation mark).",
                ).to_dict(),
            ],
            "metrics": {
                "aesthetic_judge": {
                    "mode": "live_aesthetic_judge",
                    "passed": False,
                    "fatal_aesthetic_flaw": True,
                    "aesthetic_score": 4.2,
                }
            },
        }
        merged_qa = quality_gate.merge_perceptual_severe_defects(qa_3d, mocked_pa)
        codes_3d = {d["code"] for d in (merged_qa.get("severe_defects") or [])}
        assert merged_qa["overall"] == "FAIL", f"3D expected qa['overall']=='FAIL', got {merged_qa['overall']}"
        assert merged_qa["checks"]["11_hero_object_guarantee"] is False
        assert merged_qa["checks"]["12_typography_punctuation_integrity"] is False
        assert "SEVERE_HERO_UNRECOGNIZABLE_VLM" in codes_3d
        assert "SEVERE_TYPOGRAPHY_MISMATCH_VLM" in codes_3d
        raised_3d = False
        try:
            quality_gate.assert_certified_or_raise(merged_qa)
        except SevereQualityDefectError:
            raised_3d = True
        assert raised_3d, "3D assert_certified_or_raise must raise SevereQualityDefectError after VLM merge!"
        print("  [PASS] 3D Mocked VLM unrecognizable/gloopy hero + punctuation mismatch -> merge forces qa.overall=FAIL")

    print("[PASS] Test 3 all negative severe-defect triggers verified")


# ---------------------------------------------------------------------------
# 4. Server Readiness Guard (FastAPI TestClient)
# ---------------------------------------------------------------------------

def test_4_server_readiness_guard() -> None:
    """Confirm FastAPI /readiness reports ready_to_cut=False and POST /cricut/send returns 409 Conflict on hol_20."""
    p_xmas = PROJECTS_DIR / "hol_20_merry_christmas_b_ba0f7a"
    if not (p_xmas / "manifest.json").is_file():
        print("  [SKIP] Test 4 hol_20_merry_christmas_b_ba0f7a absent on disk")
        return

    from fastapi.testclient import TestClient
    from server.app import app

    client = TestClient(app)
    r_ready = client.get("/api/projects/hol_20_merry_christmas_b_ba0f7a/readiness")
    assert r_ready.status_code == 200, f"Expected 200 from /readiness, got {r_ready.status_code}: {r_ready.text}"
    body_ready = r_ready.json()
    assert body_ready.get("ready_to_cut") is False, f"Expected ready_to_cut=False, got {body_ready}"
    assert len(body_ready.get("severe_defects") or []) > 0, f"Expected non-empty severe_defects, got {body_ready}"

    r_send = client.post("/api/projects/hol_20_merry_christmas_b_ba0f7a/cricut/send", json={})
    assert r_send.status_code == 409, f"Expected 409 Conflict from POST /cricut/send, got {r_send.status_code}: {r_send.text}"
    body_send = r_send.json()
    assert body_send.get("ready_to_cut") is False
    assert len(body_send.get("severe_defects") or []) > 0
    print(
        f"[PASS] Test 4 Server readiness guard verified: hol_20 ready_to_cut=False "
        f"({len(body_ready['severe_defects'])} severe defects) & POST /cricut/send -> 409 Conflict"
    )


# ---------------------------------------------------------------------------
# 5. Studio Syncs Metadata Wiring & CRICUT_INSTRUCTIONS.txt Orientation Notes
# ---------------------------------------------------------------------------

def test_5_syncs_and_instructions_wiring() -> None:
    """Verify studio_syncs preserves stencil text metadata into ctx/layer_names and package_zip writes orientation & plaque notes."""
    masks, colors, bondings = _make_base_stack(127.0, 177.8, ppm=5.0, framed=True)
    sp = CraftSpec(
        prompt="Christmas tree shadowbox",
        mode="shadowbox_framed",
        w_mm=127.0,
        h_mm=177.8,
        frame_shape="arch",
        custom_text="MERRY CHRISTMAS!",
    )
    ctx: Dict[str, Any] = {
        "spec": sp,
        "masks": masks,
        "colors": colors,
        "bondings": bondings,
        "desired_bondings": list(bondings),
        "ppm": 5.0,
        "target_w_mm": 127.0,
        "target_h_mm": 177.8,
        "pad_px": 25,
        "pen_draw_paths": [],
    }
    ev = studio_syncs._on_weld_shadowbox_banner(ctx)
    assert ev == "FramedBanner.ready"
    assert ctx.get("text_style") == "stencil_cutout"
    assert ctx.get("text_layer_idx") == len(ctx["masks"]) - 1
    assert ctx.get("plaque_layer_idx") == len(ctx["masks"]) - 2
    assert "Stencil" in str(ctx.get("text_layer_name") or "")
    assert int(ctx.get("expected_text_apertures") or 0) >= 16
    assert int(ctx.get("expected_text_holes") or 0) >= 16

    ev_foam = studio_syncs._on_plan_foam(ctx)
    assert ev_foam == "AssemblyGuide.planned"
    t_idx = int(ctx["text_layer_idx"])
    assert "Stencil" in str(ctx["layer_names"][t_idx]), (
        f"Expected stencil tag preserved in layer_names[{t_idx}], got {ctx['layer_names'][t_idx]!r}"
    )

    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        for fname in REQUIRED_BUNDLE_FILES:
            if fname == "cricut_joy_xtra.svg":
                (pdir / fname).write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="127.00mm" height="177.80mm" viewBox="0 0 360 504">'
                    f'<g id="{ctx["layer_names"][t_idx]}"><path d="M 0 0 L 100 0 L 100 100 Z"/></g></svg>',
                    encoding="utf-8",
                )
            elif fname != "CRICUT_INSTRUCTIONS.txt":
                (pdir / fname).write_bytes(b"stub")
        swatches = [
            {"layer_idx": 0, "swatch_name": "Navy", "swatch_hex": "#28374E", "bonding": "BASE_SHEET", "spacer_layers": 0},
            {"layer_idx": 1, "swatch_name": "Warm Ivory", "swatch_hex": "#F6F1E3", "bonding": "FLAT_GLUE", "spacer_layers": 0},
        ]
        cricut_exporter.package_zip(
            pdir,
            "test_stencil_instr",
            sp.to_dict(),
            layers=2,
            mats=2,
            pen_layers=0,
            est_cut_min=4.2,
            est_cost_usd=1.95,
            qa_score="10/10",
            qa_overall="PASS",
            swatches=swatches,
            text_style="stencil_cutout",
        )
        instr = (pdir / "CRICUT_INSTRUCTIONS.txt").read_text(encoding="utf-8")
        assert (
            "- Design Space Layer Order: The Canvas Layers Panel displays front-to-back (top layer -> L00), "
            "and Make It groups mats alphabetically by hex color. Always assemble back-to-front (L00 -> top layer)."
        ) in instr, f"Missing Design Space Layer Order note in CRICUT_INSTRUCTIONS.txt:\n{instr}"
        assert (
            "- Text Plaque: 2 single-piece sheets (solid dark backing + single-piece light stencil cutout front; "
            "zero loose letters — align edges and glue flat)."
        ) in instr, f"Missing stencil Text Plaque note in CRICUT_INSTRUCTIONS.txt:\n{instr}"
        assert "Loose Letters" not in instr, f"Stencil plaque should not emit Loose Letters note:\n{instr}"
    print("[PASS] Test 5 studio_syncs metadata wiring & CRICUT_INSTRUCTIONS.txt notes verified")


# ---------------------------------------------------------------------------
# 6. Orchestrator adjust_layer_count Guard & Gate 11 Mid-Ground Foreground Overlap
# ---------------------------------------------------------------------------

def test_6_orchestrator_adjust_layer_guard_and_gate11_midground_overlap() -> None:
    """Verify orchestrator blocks unsafe adjust_layer_count drops (L01/walls/heroes) & Gate 11 honors z>tz overlap."""
    from engine.orchestrator import _should_reject_adjust_layer_count
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee

    H, W = 200, 200
    m0 = np.ones((H, W), dtype=bool)
    m1_wall = np.ones((H, W), dtype=bool)
    m1_wall[70:140, 70:130] = False  # Deep Ocean Blue side walls around fireplace opening
    m2_brick = np.zeros((H, W), dtype=bool)
    m2_brick[10:190, 40:160] = True
    m2_brick[80:140, 75:125] = False
    m3_hero = np.zeros((H, W), dtype=bool)
    m3_hero[60:110, 60:140] = True
    m4_dup_tiny = np.zeros((H, W), dtype=bool)
    m4_dup_tiny[20:32, 20:32] = True  # <0.5% redundant duplicate-color speck
    m5_frame = np.ones((H, W), dtype=bool)
    m5_frame[20:180, 20:180] = False

    base_masks = [m0, m1_wall, m2_brick, m3_hero, m4_dup_tiny, m5_frame]
    base_colors = ["#F2A922", "#154360", "#C95D3E", "#4E2B18", "#4E2B18", "#F6F1E3"]
    base_bondings = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE", "FOAM_TAPE"]
    ctx: Dict[str, Any] = {
        "masks": base_masks,
        "colors": base_colors,
        "bondings": base_bondings,
        "pad_px": 10,
        "adaptation_plan": {
            "focal_heroes": [{"name": "wooden_mantel", "target_z_idx": 3}],
            "layer_roles": [
                {"z_idx": 0, "swatch_hex": "#F2A922"},
                {"z_idx": 1, "swatch_hex": "#154360"},
                {"z_idx": 2, "swatch_hex": "#C95D3E"},
                {"z_idx": 3, "swatch_hex": "#4E2B18"},
            ],
        },
    }

    def _drop_res(drop_i: int) -> Dict[str, Any]:
        return {
            "masks": [m for k, m in enumerate(base_masks) if k != drop_i],
            "colors": [c for k, c in enumerate(base_colors) if k != drop_i],
            "bondings": [b for k, b in enumerate(base_bondings) if k != drop_i],
            "mutations": [{"tool": "adjust_layer_count", "params": {"delta": -1}}],
            "autonomy_applied": [f"adjust_layer_count(dropped_L{drop_i:02d})"],
        }

    # 6A. Dropping L01 structural wall (#154360) must be VETOED
    rej_l1, reason_l1 = _should_reject_adjust_layer_count(ctx, _drop_res(1))
    assert rej_l1 is True and "protected_L01" in reason_l1, f"Expected L01 drop vetoed, got {rej_l1}, {reason_l1}"

    # 6B. Dropping significant backdrop/brick wall L02 must be VETOED
    rej_l2, reason_l2 = _should_reject_adjust_layer_count(ctx, _drop_res(2))
    assert rej_l2 is True, f"Expected major wall L02 drop vetoed, got {rej_l2}, {reason_l2}"

    # 6C. Dropping essential hero layer L03 must be VETOED
    rej_l3, reason_l3 = _should_reject_adjust_layer_count(ctx, _drop_res(3))
    assert rej_l3 is True, f"Expected hero L03 drop vetoed, got {rej_l3}, {reason_l3}"

    # 6D. Dropping tiny redundant duplicate L04 (<2% area) is ALLOWED
    rej_l4, reason_l4 = _should_reject_adjust_layer_count(ctx, _drop_res(4))
    assert rej_l4 is False, f"Tiny redundant duplicate L04 should be allowed, got {rej_l4}, {reason_l4}"

    # 6E. Gate 11 mid-ground hero overlap (`z > tz` clouds + `z=0` open archway)
    w_mm, h_mm = 100.0, 100.0
    s_pt = PT_PER_MM
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    # Gatehouse (z=1) at x=[25..75], y=[25..75] (50x50mm=2500mm2) with open doorway (z=0) at x=[41..59], y=[45..75] (~21.6%)
    # and higher-z foreground marigold clouds (z=2) overlapping bottom x=[15..85], y=[63..85]
    gate_d = (
        f"M {25 * s_pt:.2f} {25 * s_pt:.2f} L {75 * s_pt:.2f} {25 * s_pt:.2f} "
        f"L {75 * s_pt:.2f} {75 * s_pt:.2f} L {59 * s_pt:.2f} {75 * s_pt:.2f} "
        f"L {59 * s_pt:.2f} {45 * s_pt:.2f} L {41 * s_pt:.2f} {45 * s_pt:.2f} "
        f"L {41 * s_pt:.2f} {75 * s_pt:.2f} L {25 * s_pt:.2f} {75 * s_pt:.2f} Z"
    )
    svg_ok = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Cream" fill="#F7E49C"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Foam_Gatehouse" fill="#779F8A"><path d="{gate_d}"/></g>'
        f'<g id="L02_Foam_Clouds" fill="#F2A922"><path d="{_rect(15 * s_pt, 63 * s_pt, 85 * s_pt, 85 * s_pt)}"/></g>'
        "</svg>"
    )
    AH, AW = 400, 400
    ad_ok = np.full((AH, AW, 3), (255, 255, 255), dtype=np.uint8)
    ad_ok[100:300, 100:300] = (119, 159, 138)    # #779F8A Soft Eucalyptus gatehouse (z=1)
    ad_ok[180:300, 164:236] = (247, 228, 156)    # #F7E49C Buttercream open doorway (z=0)
    ad_ok[252:340, 60:340] = (242, 169, 34)      # #F2A922 Marigold foreground clouds (z=2 > tz=1)
    plan_mg = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#F7E49C"},
            {"z_idx": 1, "swatch_hex": "#779F8A"},
            {"z_idx": 2, "swatch_hex": "#F2A922"},
        ],
        "focal_heroes": [{"name": "central_arched_gatehouse_rampart", "target_z_idx": 1, "bbox_1000": [250, 250, 750, 750]}],
    }
    res_mg_ok = audit_hero_object_guarantee(svg_ok, w_mm, h_mm, ad_ok, plan_mg, mode="diecut_cake_topper")
    assert res_mg_ok["passed"] is True, f"Mid-ground hero with valid z>tz overlap & z=0 doorway failed Gate 11: {res_mg_ok}"
    assert float(res_mg_ok["heroes"][0]["recessed_hole_frac"]) <= 0.18

    # Negative check 1: Unintended sunken z=0 hole carved where adapted_rgb had solid gatehouse -> MUST FAIL
    gate_hole_d = _rect(25 * s_pt, 25 * s_pt, 45 * s_pt, 75 * s_pt)  # Left sliver only; >50% sunken to z=0
    svg_sunken = svg_ok.replace(gate_d, gate_hole_d)
    res_mg_sunk = audit_hero_object_guarantee(svg_sunken, w_mm, h_mm, ad_ok, plan_mg, mode="diecut_cake_topper")
    assert res_mg_sunk["passed"] is False and any(
        d.get("code") == "SEVERE_HERO_MISSING_OR_OCCLUDED" for d in (res_mg_sunk.get("severe_defects") or [])
    ), f"Sunken mid-ground hero escaped Gate 11: {res_mg_sunk}"

    # Negative check 2: Foreground clouds NOT in adapted_rgb bury the gatehouse in SVG -> MUST FAIL
    ad_no_clouds = np.full((AH, AW, 3), (255, 255, 255), dtype=np.uint8)
    ad_no_clouds[100:300, 100:300] = (119, 159, 138)
    ad_no_clouds[180:300, 164:236] = (247, 228, 156)
    svg_buried = svg_ok.replace(
        f'<g id="L02_Foam_Clouds" fill="#F2A922"><path d="{_rect(15 * s_pt, 63 * s_pt, 85 * s_pt, 85 * s_pt)}"/></g>',
        f'<g id="L02_Foam_Clouds" fill="#F2A922"><path d="{_rect(15 * s_pt, 40 * s_pt, 85 * s_pt, 85 * s_pt)}"/></g>',
    )
    res_mg_buried = audit_hero_object_guarantee(svg_buried, w_mm, h_mm, ad_no_clouds, plan_mg, mode="diecut_cake_topper")
    assert res_mg_buried["passed"] is False, f"Unintended foreground burial escaped Gate 11: {res_mg_buried}"

    print("[PASS] Test 6 orchestrator adjust_layer_count guard & Gate 11 mid-ground overlap verified")


# ---------------------------------------------------------------------------
# 7. Gate 11 Shifted SVG Index & Contracts Section 9.1 Finishes / Palette Lock
# ---------------------------------------------------------------------------

def test_7_shifted_svg_hero_index_and_contracts_section9_1() -> None:
    """Verify Gate 11 resolves shifted SVG hero layer indices (aes_13) & contracts.py Section 9.1 constants/parser."""
    from contracts import (
        CRICUT_FINISH_MATERIAL_MAP,
        GLITTER_MIN_PEEL_NECK_MM,
        VALID_PAPER_FINISHES,
        parse_limited_palette_and_finishes,
        validate_and_normalize_spec,
    )
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee

    # 7A. Shifted SVG layer index (plan target_z_idx=4 Espresso Bark pushed to SVG L05 after duplicated L04 Terracotta)
    w_mm, h_mm = 100.0, 100.0
    s_pt = PT_PER_MM
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    svg_shifted = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Cream" fill="#F4ECE0"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Foam_Ochre" fill="#D69B3A"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L02_Foam_Sage" fill="#6F8F76"><path d="{_rect(0, 60 * s_pt, vw, vh)}"/></g>'
        f'<g id="L03_Foam_Terracotta" fill="#B85233"><path d="{_rect(0, 70 * s_pt, vw, vh)}"/></g>'
        f'<g id="L04_FlatGlue_Terracotta_Dup" fill="#B85233"><path d="{_rect(25 * s_pt, 25 * s_pt, 55 * s_pt, 55 * s_pt)}"/></g>'
        f'<g id="L05_FlatGlue_Espresso_Balloon" fill="#3B2820"><path d="{_rect(25 * s_pt, 25 * s_pt, 55 * s_pt, 55 * s_pt)}"/></g>'
        "</svg>"
    )
    AH, AW = 400, 400
    ad_sh = np.full((AH, AW, 3), (214, 155, 58), dtype=np.uint8)
    ad_sh[240:400, :] = (111, 143, 118)
    ad_sh[280:400, :] = (184, 82, 51)
    ad_sh[100:220, 100:220] = (59, 40, 32)  # #3B2820 Espresso Bark balloon (plan z_idx=4)
    plan_sh = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#F4ECE0"},
            {"z_idx": 1, "swatch_hex": "#D69B3A"},
            {"z_idx": 2, "swatch_hex": "#6F8F76"},
            {"z_idx": 3, "swatch_hex": "#B85233"},
            {"z_idx": 4, "swatch_hex": "#3B2820"},
        ],
        "focal_heroes": [{"name": "primary_hot_air_balloon", "target_z_idx": 4, "bbox_1000": [250, 250, 550, 550]}],
    }
    res_sh = audit_hero_object_guarantee(svg_shifted, w_mm, h_mm, ad_sh, plan_sh, mode="shadowbox_framed")
    assert res_sh["passed"] is True, f"Shifted SVG layer hero triggered false burial: {res_sh}"

    # Verify aes_13_canyon_hot_air_ba_854496 on disk if present also passes Gate 11 without unintended_fg_burial
    p_aes13 = PROJECTS_DIR / "aes_13_canyon_hot_air_ba_854496"
    if (p_aes13 / "cricut_joy_xtra.svg").is_file() and (p_aes13 / "adapted.png").is_file():
        w13, h13 = _svg_dims_from_disk(p_aes13)
        svg13 = (p_aes13 / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
        plan13 = json.loads((p_aes13 / "adaptation_plan.json").read_text(encoding="utf-8"))
        ad13 = cv2.cvtColor(cv2.imread(str(p_aes13 / "adapted.png")), cv2.COLOR_BGR2RGB)
        res13 = audit_hero_object_guarantee(svg13, w13, h13, ad13, plan13, mode="shadowbox_framed")
        assert res13["passed"] is True, f"aes_13_854496 Gate 11 expected PASS, got {res13}"

    # 7B. Contracts Section 9.1 constants, CraftSpec extensions & pure-stdlib NL parser
    assert VALID_PAPER_FINISHES == ("matte", "glitter", "shimmer", "metallic_foil", "vellum")
    assert GLITTER_MIN_PEEL_NECK_MM == 1.35
    assert CRICUT_FINISH_MATERIAL_MAP["glitter"] == "Glitter Cardstock"
    assert CRICUT_FINISH_MATERIAL_MAP["shimmer"] == "Shimmer Paper / Glitter Cardstock (Light)"
    assert CRICUT_FINISH_MATERIAL_MAP["metallic_foil"] == "Foil Poster Board / Metallic Cardstock"
    assert CRICUT_FINISH_MATERIAL_MAP["vellum"] == "Vellum"
    assert CRICUT_FINISH_MATERIAL_MAP["matte"] == "Medium Cardstock (80 lb)"

    p1 = parse_limited_palette_and_finishes(
        "a Christmas tree & star shadow box using only glitter red, forest green, and sparkling white"
    )
    assert p1["palette_locked"] is True
    assert p1["custom_palette"] == ["#C8232C", "#1B432C", "#FFFFFF"]
    assert p1["palette_finishes"] == {"#C8232C": "glitter", "#1B432C": "matte", "#FFFFFF": "shimmer"}

    p2 = parse_limited_palette_and_finishes("glitter red, green, sparkling white, metallic gold")
    assert p2["palette_locked"] is True
    assert p2["custom_palette"] == ["#C8232C", "#1D7344", "#FFFFFF", "#E5B44B"]
    assert p2["palette_finishes"] == {
        "#C8232C": "glitter",
        "#1D7344": "matte",
        "#FFFFFF": "shimmer",
        "#E5B44B": "metallic_foil",
    }

    p_prose = parse_limited_palette_and_finishes("A red cardinal perched on a green holly branch under white snow")
    assert p_prose["palette_locked"] is False

    sp_leg = CraftSpec.from_dict({"prompt": "legacy build"})
    assert sp_leg.palette_locked is False and sp_leg.palette_finishes is None
    sp_norm = validate_and_normalize_spec(
        CraftSpec(
            prompt="Holiday tree",
            custom_palette=["#c8232c", "#1b432c", "#ffffff"],
            palette_locked=True,
            palette_finishes={"#c8232c": "glitter", "#ffffff": "shimmer"},
        )
    )
    assert sp_norm.palette_locked is True
    assert sp_norm.palette_finishes == {"#C8232C": "glitter", "#FFFFFF": "shimmer"}
    sp_rt = CraftSpec.from_dict(sp_norm.to_dict())
    assert sp_rt.palette_locked is True and sp_rt.palette_finishes == sp_norm.palette_finishes

    print("[PASS] Test 7 shifted SVG Gate 11 index & contracts.py Section 9.1 finishes/parser verified")


# ---------------------------------------------------------------------------
# 8. Gate 11 Faithful Cutout-Revealed Cardstock vs True Color Collapse
# ---------------------------------------------------------------------------

def test_8_faithful_cutout_revealed_cardstock_and_true_collapse() -> None:
    """Verify Gate 11 honors cutout-revealed base layers matching adapted_rgb while catching true collapses/holes."""
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee

    w_mm, h_mm = 100.0, 100.0
    s_pt = PT_PER_MM
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    # 8A. Espresso balloon (z=4, #3B2820) with Ochre Gold (L01, #D69B3A) cutout stripe (~24%) matching adapted_rgb
    balloon_outer = _rect(25 * s_pt, 20 * s_pt, 75 * s_pt, 75 * s_pt)
    cutout_stripe = f"M {30 * s_pt:.2f} {35 * s_pt:.2f} L {30 * s_pt:.2f} {53 * s_pt:.2f} L {70 * s_pt:.2f} {53 * s_pt:.2f} L {70 * s_pt:.2f} {35 * s_pt:.2f} Z"
    svg_balloon_ok = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Ivory" fill="#F4ECE0"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Foam_Ochre" fill="#D69B3A"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L02_Foam_Sage" fill="#6F8F76"><path d="{_rect(0, 58 * s_pt, vw, vh)}"/></g>'
        f'<g id="L03_Foam_Terra" fill="#B85233"><path d="{_rect(0, 86 * s_pt, vw, vh)}"/></g>'
        f'<g id="L04_FlatGlue_Balloon" fill="#3B2820" fill-rule="evenodd"><path d="{balloon_outer} {cutout_stripe}"/></g>'
        "</svg>"
    )
    AH, AW = 400, 400
    ad_balloon = np.full((AH, AW, 3), (244, 236, 224), dtype=np.uint8)
    ad_balloon[232:400, :] = (111, 143, 118)
    ad_balloon[344:400, :] = (184, 82, 51)
    ad_balloon[80:300, 100:300] = (59, 40, 32)      # Espresso balloon body
    ad_balloon[140:212, 120:280] = (214, 155, 58)   # Ochre Gold stripe matching L01 cutout (26% of balloon)
    balloon_mask = np.zeros((AH, AW), dtype=bool)
    balloon_mask[80:300, 100:300] = True
    plan_balloon = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#F4ECE0"},
            {"z_idx": 1, "swatch_hex": "#D69B3A"},
            {"z_idx": 2, "swatch_hex": "#6F8F76"},
            {"z_idx": 3, "swatch_hex": "#B85233"},
            {"z_idx": 4, "swatch_hex": "#3B2820"},
        ],
        "focal_heroes": [{"name": "left_patterned_hot_air_balloon", "target_z_idx": 4, "mask": balloon_mask}],
    }
    res_b_ok = audit_hero_object_guarantee(svg_balloon_ok, w_mm, h_mm, ad_balloon, plan_balloon, mode="shadowbox_framed")
    assert res_b_ok["passed"] is True, f"Faithful cutout-revealed balloon failed Gate 11: {res_b_ok}"
    assert float(res_b_ok["heroes"][0]["max_svg_color_share"]) < 0.92
    assert float(res_b_ok["heroes"][0]["recessed_hole_frac"]) <= 0.18

    # 8B. Truly single-color collapsed balloon (SVG fills cutout solid #3B2820) -> MUST trigger SEVERE_HERO_COLOR_COLLAPSE
    svg_balloon_collapsed = svg_balloon_ok.replace(f"{balloon_outer} {cutout_stripe}", balloon_outer)
    res_b_col = audit_hero_object_guarantee(
        svg_balloon_collapsed, w_mm, h_mm, ad_balloon, plan_balloon, mode="shadowbox_framed"
    )
    assert res_b_col["passed"] is False and any(
        d.get("code") == "SEVERE_HERO_COLOR_COLLAPSE" for d in (res_b_col.get("severe_defects") or [])
    ), f"True single-color collapse escaped Gate 11: {res_b_col}"

    # 8C. Camper van (z=3 Warm Ivory over z=2 green backdrop) with L01 navy windows (~30%) matching adapted_rgb
    van_outer = _rect(20 * s_pt, 30 * s_pt, 80 * s_pt, 75 * s_pt)
    win_hole = f"M {28 * s_pt:.2f} {36 * s_pt:.2f} L {28 * s_pt:.2f} {52 * s_pt:.2f} L {72 * s_pt:.2f} {52 * s_pt:.2f} L {72 * s_pt:.2f} {36 * s_pt:.2f} Z"
    svg_van_ok = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Gold" fill="#E5B44B"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Foam_Navy" fill="#154360"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L02_FlatGlue_Palm" fill="#4F9A49"><path d="{_rect(0, 0, vw, 30 * s_pt)} {_rect(0, 75 * s_pt, vw, vh)} {_rect(0, 0, 20 * s_pt, vh)} {_rect(80 * s_pt, 0, vw, vh)}"/></g>'
        f'<g id="L03_FlatGlue_Camper" fill="#F6F1E3" fill-rule="evenodd"><path d="{van_outer} {win_hole}"/></g>'
        "</svg>"
    )
    ad_van = np.full((AH, AW, 3), (79, 154, 73), dtype=np.uint8)
    ad_van[120:300, 80:320] = (246, 241, 227)  # Warm Ivory camper body
    ad_van[144:208, 112:288] = (21, 67, 96)    # Deep Ocean Blue windows (L01)
    van_mask = np.zeros((AH, AW), dtype=bool)
    van_mask[120:300, 80:320] = True
    plan_van = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#E5B44B"},
            {"z_idx": 1, "swatch_hex": "#154360"},
            {"z_idx": 2, "swatch_hex": "#4F9A49"},
            {"z_idx": 3, "swatch_hex": "#F6F1E3"},
        ],
        "focal_heroes": [{"name": "camper_van_full_body", "target_z_idx": 3, "mask": van_mask}],
    }
    res_van_ok = audit_hero_object_guarantee(svg_van_ok, w_mm, h_mm, ad_van, plan_van, mode="shadowbox_framed")
    assert res_van_ok["passed"] is True, f"Camper van with faithful L01 navy windows failed Gate 11: {res_van_ok}"
    assert float(res_van_ok["heroes"][0]["recessed_hole_frac"]) <= 0.18

    # 8D. Unfaithful hole (SVG loses lower half of camper body to L01 where adapted_rgb was Warm Ivory) -> MUST FAIL
    van_half = _rect(20 * s_pt, 30 * s_pt, 80 * s_pt, 50 * s_pt)
    svg_van_hole = svg_van_ok.replace(f"{van_outer} {win_hole}", van_half)
    res_van_bad = audit_hero_object_guarantee(svg_van_hole, w_mm, h_mm, ad_van, plan_van, mode="shadowbox_framed")
    assert res_van_bad["passed"] is False and any(
        d.get("code") == "SEVERE_HERO_MISSING_OR_OCCLUDED" for d in (res_van_bad.get("severe_defects") or [])
    ), f"Unfaithful recessed camper hole escaped Gate 11: {res_van_bad}"

    print("[PASS] Test 8 faithful cutout-revealed cardstock vs true collapse & hole verified")


def test_9_multilayer_hero_local_bg_z_and_rim_contrast() -> None:
    """Verify multi-layer two-tone heroes pass Gate 11 while truly hollow or blended heroes still fail."""
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee

    w_mm, h_mm = 100.0, 100.0
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    # 9A. Multi-layer two-tone camper van:
    # L00=#F2A922 sun/beach, L01=#C95D3E sky, L02=#227C88 teal backdrop,
    # L03=#4E2B18 espresso lower body (52..75mm + 1.5mm peel rim), L04=#F6F1E3 ivory upper cab (32..55mm)
    svg_two_tone = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Marigold" fill="#F2A922"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Foam_Terra" fill="#C95D3E"><path d="{_rect(0, 0, vw, 50 * s_pt)}"/></g>'
        f'<g id="L02_Foam_Teal" fill="#227C88"><path d="{_rect(0, 42 * s_pt, vw, vh)}"/></g>'
        f'<g id="L03_Foam_Espresso" fill="#4E2B18"><path d="{_rect(18.5 * s_pt, 52 * s_pt, 81.5 * s_pt, 76.5 * s_pt)}"/></g>'
        f'<g id="L04_FlatGlue_Ivory" fill="#F6F1E3"><path d="{_rect(20 * s_pt, 32 * s_pt, 80 * s_pt, 55 * s_pt)}"/></g>'
        "</svg>"
    )
    AH, AW = 400, 400
    ad_two = np.full((AH, AW, 3), (201, 93, 62), dtype=np.uint8)
    ad_two[168:400, :] = (34, 124, 136)         # L02 Teal backdrop
    ad_two[128:220, 80:320] = (246, 241, 227)   # L04 Ivory cab
    ad_two[220:300, 80:320] = (78, 43, 24)      # L03 Espresso lower body
    plan_two = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#F2A922"},
            {"z_idx": 1, "swatch_hex": "#C95D3E"},
            {"z_idx": 2, "swatch_hex": "#227C88"},
            {"z_idx": 3, "swatch_hex": "#4E2B18"},
            {"z_idx": 4, "swatch_hex": "#F6F1E3"},
        ],
        "focal_heroes": [
            {"name": "retro_camper_van", "target_z_idx": 4, "bbox_1000": [200, 320, 800, 750]},
        ],
    }
    res_ok = audit_hero_object_guarantee(svg_two_tone, w_mm, h_mm, ad_two, plan_two, mode="shadowbox_framed")
    assert res_ok["passed"] is True, f"Two-tone multi-layer hero failed Gate 11: {res_ok}"
    h_ok = res_ok["heroes"][0]
    assert int(h_ok["local_bg_z"]) <= 2, f"Expected backdrop local_bg_z<=2, got {h_ok}"
    assert float(h_ok["recessed_hole_frac"]) <= 0.18, h_ok
    assert float(h_ok["max_svg_color_share"]) < 0.92, h_ok
    assert float(h_ok["median_rim_de"] or 0.0) >= 24.0, h_ok

    # 9B. Hollow/missing lower body (L03 collapsed to tiny sliver -> lower half exposes L02 backdrop) -> MUST FAIL
    svg_hollow = svg_two_tone.replace(
        _rect(18.5 * s_pt, 52 * s_pt, 81.5 * s_pt, 76.5 * s_pt),
        _rect(20 * s_pt, 52 * s_pt, 25 * s_pt, 56 * s_pt),
    )
    res_hollow = audit_hero_object_guarantee(svg_hollow, w_mm, h_mm, ad_two, plan_two, mode="shadowbox_framed")
    assert res_hollow["passed"] is False and any(
        d.get("code") == "SEVERE_HERO_MISSING_OR_OCCLUDED" for d in (res_hollow.get("severe_defects") or [])
    ), f"Hollow missing lower hero escaped Gate 11: {res_hollow}"

    # 9C. Low-contrast blended hero (#25808C over #227C88 teal backdrop) -> MUST trigger SEVERE_HERO_LOW_CONTRAST
    svg_blend = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Teal" fill="#227C88"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Foam_Teal" fill="#227C88"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L02_Foam_HeroLow" fill="#25808C"><path d="{_rect(18.5 * s_pt, 52 * s_pt, 81.5 * s_pt, 76.5 * s_pt)}"/></g>'
        f'<g id="L03_FlatGlue_HeroTop" fill="#278490"><path d="{_rect(20 * s_pt, 32 * s_pt, 80 * s_pt, 55 * s_pt)}"/></g>'
        "</svg>"
    )
    ad_blend = np.full((AH, AW, 3), (34, 124, 136), dtype=np.uint8)
    ad_blend[128:300, 80:320] = (39, 132, 144)
    blend_mask = np.zeros((AH, AW), dtype=bool)
    blend_mask[128:300, 80:320] = True
    plan_blend = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#227C88"},
            {"z_idx": 1, "swatch_hex": "#227C88"},
            {"z_idx": 2, "swatch_hex": "#25808C"},
            {"z_idx": 3, "swatch_hex": "#278490"},
        ],
        "focal_heroes": [{"name": "blended_van", "target_z_idx": 3, "mask": blend_mask}],
    }
    res_blend = audit_hero_object_guarantee(svg_blend, w_mm, h_mm, ad_blend, plan_blend, mode="shadowbox_framed")
    assert res_blend["passed"] is False and any(
        d.get("code") == "SEVERE_HERO_LOW_CONTRAST" for d in (res_blend.get("severe_defects") or [])
    ), f"Low-contrast blended hero escaped Gate 11: {res_blend}"

    print("[PASS] Test 9 multi-layer hero local_bg_z & rim contrast verified")


def test_10_diecut_alignment_and_outer_hd95() -> None:
    """Verify diecut banner-shifted alignment & outer-silhouette HD95 pass intact multi-layer heroes while failing warped ones."""
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee

    w_mm, h_mm = 100.0, 125.0
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    # Simulated cropped/banner-extended diecut ornament (similar aspect ratio to 400x480 adapted_rgb with white border):
    # Artwork spans y=[5..90], welded banner at y=[92..120].
    # L00=#F2A922 base (includes banner tail), L01=#227C88 teal backdrop,
    # L02=#4E2B18 espresso chassis (solid backing behind van windows), L03=#F6F1E3 ivory cab with 4mm teal window slot.
    cab_outer = _rect(22 * s_pt, 25 * s_pt, 78 * s_pt, 52 * s_pt)
    win_slot = f"M {32 * s_pt:.2f} {30 * s_pt:.2f} L {32 * s_pt:.2f} {42 * s_pt:.2f} L {68 * s_pt:.2f} {42 * s_pt:.2f} L {68 * s_pt:.2f} {30 * s_pt:.2f} Z"
    svg_van = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Gold" fill="#F2A922"><path d="{_rect(5 * s_pt, 5 * s_pt, 95 * s_pt, 120 * s_pt)}"/></g>'
        f'<g id="L01_Foam_Teal" fill="#227C88"><path d="{_rect(8 * s_pt, 8 * s_pt, 92 * s_pt, 88 * s_pt)}"/></g>'
        f'<g id="L02_Foam_Espresso" fill="#4E2B18"><path d="{_rect(22 * s_pt, 48 * s_pt, 78 * s_pt, 72 * s_pt)}"/></g>'
        f'<g id="L03_FlatGlue_Ivory" fill="#F6F1E3" fill-rule="evenodd"><path d="{cab_outer} {win_slot}"/></g>'
        f'<g id="L04_Foam_Banner" fill="#28374E"><path d="{_rect(15 * s_pt, 92 * s_pt, 85 * s_pt, 118 * s_pt)}"/></g>'
        f'<g id="L05_FlatGlue_Banner_Stencil_Text" fill="#F6F1E3"><path d="{_rect(18 * s_pt, 95 * s_pt, 82 * s_pt, 115 * s_pt)}"/></g>'
        "</svg>"
    )
    # Adapted image (400x480, AR=0.833 vs SVG AR=0.800 -> diff=0.033 <= 0.14!) with outer white margin & shifted castle/van
    AH, AW = 480, 400
    ad_van = np.full((AH, AW, 3), 255, dtype=np.uint8)
    ad_van[40:380, 40:360] = (34, 124, 136)       # Teal artwork disc (cropped margin in SVG!)
    ad_van[112:228, 98:302] = (246, 241, 227)    # Ivory cab
    ad_van[132:184, 135:265] = (34, 124, 136)    # Teal window matching backdrop inside cab
    ad_van[208:308, 98:302] = (78, 43, 24)       # Espresso chassis
    plan_van = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#F2A922"},
            {"z_idx": 1, "swatch_hex": "#227C88"},
            {"z_idx": 2, "swatch_hex": "#4E2B18"},
            {"z_idx": 3, "swatch_hex": "#F6F1E3"},
        ],
        "focal_heroes": [
            {"name": "retro_camper_van", "target_z_idx": 3, "bbox_1000": [230, 220, 770, 660]},
        ],
    }
    res_ok = audit_hero_object_guarantee(svg_van, w_mm, h_mm, ad_van, plan_van, mode="diecut_ornament")
    assert res_ok["passed"] is True, f"Aligned two-tone diecut van failed Gate 11: {res_ok}"
    h0 = res_ok["heroes"][0]
    assert float(h0["iou"]) >= 0.68 and float(h0["hd95_mm"]) <= 2.60, h0

    # Warped / truncated outer silhouette (van chopped to narrow vertical strip) -> MUST FAIL SEVERE_HERO_GLOOPY_SHAPE
    svg_warped = svg_van.replace(
        _rect(22 * s_pt, 48 * s_pt, 78 * s_pt, 72 * s_pt),
        _rect(22 * s_pt, 48 * s_pt, 42 * s_pt, 72 * s_pt),
    ).replace(
        f"{cab_outer} {win_slot}",
        _rect(22 * s_pt, 25 * s_pt, 42 * s_pt, 52 * s_pt),
    )
    res_bad = audit_hero_object_guarantee(svg_warped, w_mm, h_mm, ad_van, plan_van, mode="diecut_ornament")
    assert res_bad["passed"] is False and any(
        d.get("code") == "SEVERE_HERO_GLOOPY_SHAPE" for d in (res_bad.get("severe_defects") or [])
    ), f"Truncated warped van escaped Gate 11 Check D: {res_bad}"

    print("[PASS] Test 10 diecut banner-shifted alignment & outer-silhouette HD95 verified")


def test_11_multicolor_bauble_and_unintended_burial() -> None:
    """Verify 3-color multi-layer bauble passes Gate 11 while unadapted higher-z burial still fails."""
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee

    w_mm, h_mm = 100.0, 100.0
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    def _hole_ccw(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x0:.2f} {y1:.2f} L {x1:.2f} {y1:.2f} L {x1:.2f} {y0:.2f} Z"

    # 11A. 3-color ornate bauble:
    # L00 Gold (#E5B44B) shows through L01 Navy (#1B2A4A) cutout band [25..75, 43..57],
    # splitting L02 Warm Ivory (#F6F1E3) into upper [25..43] + lower [57..75] halves,
    # with L03 Crimson (#C8232C) center star [40..60, 40..60] layered on top.
    l01_outer = _rect(0, 0, vw, vh)
    l01_band_hole = _hole_ccw(25 * s_pt, 43 * s_pt, 75 * s_pt, 57 * s_pt)
    l02_top = _rect(25 * s_pt, 25 * s_pt, 75 * s_pt, 43 * s_pt)
    l02_bot = _rect(25 * s_pt, 57 * s_pt, 75 * s_pt, 75 * s_pt)
    l03_star_ok = _rect(40 * s_pt, 40 * s_pt, 60 * s_pt, 60 * s_pt)

    svg_bauble_ok = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Gold" fill="#E5B44B"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Foam_Navy" fill="#1B2A4A" fill-rule="evenodd"><path d="{l01_outer} {l01_band_hole}"/></g>'
        f'<g id="L02_FlatGlue_Ivory" fill="#F6F1E3"><path d="{l02_top} {l02_bot}"/></g>'
        f'<g id="L03_FlatGlue_Crimson" fill="#C8232C"><path d="{l03_star_ok}"/></g>'
        "</svg>"
    )

    AH, AW = 400, 400
    ad_bauble = np.full((AH, AW, 3), (27, 42, 74), dtype=np.uint8)     # L01 Navy backdrop
    ad_bauble[100:300, 100:300] = (246, 241, 227)                      # L02 Warm Ivory bauble body
    ad_bauble[172:228, 100:300] = (229, 180, 75)                       # L00 Gold lattice band
    ad_bauble[160:240, 160:240] = (200, 35, 44)                        # L03 Crimson center star
    bauble_mask = np.zeros((AH, AW), dtype=bool)
    bauble_mask[100:300, 100:300] = True
    plan_bauble = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#E5B44B"},
            {"z_idx": 1, "swatch_hex": "#1B2A4A"},
            {"z_idx": 2, "swatch_hex": "#F6F1E3"},
            {"z_idx": 3, "swatch_hex": "#C8232C"},
        ],
        "focal_heroes": [{"name": "center_round_bauble", "target_z_idx": 2, "mask": bauble_mask}],
    }
    res_ok = audit_hero_object_guarantee(svg_bauble_ok, w_mm, h_mm, ad_bauble, plan_bauble, mode="shadowbox_framed")
    assert res_ok["passed"] is True, f"3-color multi-layer bauble failed Gate 11: {res_ok}"
    h_rep = res_ok["heroes"][0]
    assert float(h_rep["largest_cc_share"]) >= 0.60, f"Split Ivory+Gold+Crimson bauble fractured: {h_rep}"
    assert float(h_rep["recessed_hole_frac"]) <= 0.18, f"Gold cutout band flagged recessed: {h_rep}"
    assert float(h_rep["max_svg_color_share"]) < 0.92, f"Multi-color bauble misclassified as single color: {h_rep}"

    # 11B. Unintended unadapted higher-z burial: L03 Crimson buries 74% of the bauble where adapted_rgb was Ivory/Gold
    l03_burial = _rect(25 * s_pt, 25 * s_pt, 75 * s_pt, 62 * s_pt)
    svg_bauble_buried = svg_bauble_ok.replace(l03_star_ok, l03_burial)
    res_buried = audit_hero_object_guarantee(svg_bauble_buried, w_mm, h_mm, ad_bauble, plan_bauble, mode="shadowbox_framed")
    assert res_buried["passed"] is False and any(
        d.get("code") == "SEVERE_HERO_MISSING_OR_OCCLUDED" for d in (res_buried.get("severe_defects") or [])
    ), f"Unintended higher-z burial escaped Gate 11: {res_buried}"

    print("[PASS] Test 11 3-color multi-layer bauble pass & unintended higher-z burial fail verified")


def test_12_snapshot_restore_disk_parity() -> None:
    """Verify _snapshot_best_state / _restore_best_state preserve adapted.png & adaptation_plan.json disk parity."""
    from PIL import Image
    from contracts import CraftSpec
    from engine.orchestrator import (
        _recompile_certify_and_render,
        _restore_best_state,
        _snapshot_best_state,
    )

    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        ppm = 2.0
        w_mm, h_mm = 100.0, 100.0
        hh, ww = int(round(h_mm * ppm)), int(round(w_mm * ppm))
        m0 = np.ones((hh, ww), dtype=bool)
        m1 = np.ones((hh, ww), dtype=bool)
        m1[40:160, 40:160] = False

        ad_r0 = np.full((128, 128, 3), (246, 241, 227), dtype=np.uint8)
        ad_r0[20:108, 20:108] = (27, 42, 74)
        plan_r0 = {
            "subject_essence": "round_0_arch_card",
            "focal_heroes": [{"name": "hero_r0", "bbox_1000": [150, 150, 850, 850], "target_z_idx": 1}],
            "palette_hex": ["#F6F1E3", "#1B2A4A"],
        }
        sp = CraftSpec(
            prompt="minimal arch test",
            mode="shadowbox_framed",
            w_mm=w_mm,
            h_mm=h_mm,
            frame_shape="none",
        )
        ctx: Dict[str, Any] = {
            "project_id": "test_snap_parity",
            "project_dir": str(pdir),
            "spec": sp,
            "img_rgb": ad_r0.copy(),
            "adapted_rgb": ad_r0.copy(),
            "adaptation_plan": dict(plan_r0),
            "masks": [m0, m1],
            "colors": ["#F6F1E3", "#1B2A4A"],
            "bondings": ["BASE_SHEET", "FOAM_TAPE"],
            "desired_bondings": ["BASE_SHEET", "FOAM_TAPE"],
            "placements": [{"x_mm": 0.0, "y_mm": 0.0}, {"x_mm": 0.0, "y_mm": 0.0}],
            "ppm": ppm,
            "interior_ppm": ppm,
            "target_w_mm": w_mm,
            "target_h_mm": h_mm,
            "pen_draw_paths": [],
            "plaque_layer_idx": 0,
            "layer_names": ["L00_Base_Ivory", "L01_Foam_Navy"],
            "perceptual_audit": {"overall": "PASS", "score": "4/4"},
        }
        _recompile_certify_and_render(ctx)
        assert (pdir / "cricut_joy_xtra.svg").is_file()
        svg_r0 = (pdir / "cricut_joy_xtra.svg").read_bytes()

        # Case A: adapted.png & adaptation_plan.json NOT yet on disk at snapshot time (fresh run before persist_project)
        assert not (pdir / "adapted.png").is_file()
        assert not (pdir / "adaptation_plan.json").is_file()
        snap_r0 = _snapshot_best_state(ctx)

        # Simulate rejected restage overwriting memory AND writing stale Round-2 files to disk
        ad_r2 = np.full((128, 128, 3), (200, 35, 44), dtype=np.uint8)
        plan_r2 = {"subject_essence": "round_2_bad_restage", "focal_heroes": [], "palette_hex": ["#C8232C"]}
        ctx["adapted_rgb"] = ad_r2.copy()
        ctx["adaptation_plan"] = dict(plan_r2)
        ctx["plaque_layer_idx"] = 99
        Image.fromarray(ad_r2).save(pdir / "adapted.png", format="PNG")
        (pdir / "adaptation_plan.json").write_text(json.dumps(plan_r2), encoding="utf-8")
        (pdir / "cricut_joy_xtra.svg").write_text("<svg>stale</svg>", encoding="utf-8")

        _restore_best_state(ctx, snap_r0)
        restored_disk_rgb = np.array(Image.open(pdir / "adapted.png").convert("RGB"))
        restored_disk_plan = json.loads((pdir / "adaptation_plan.json").read_text(encoding="utf-8"))
        assert np.array_equal(restored_disk_rgb, ad_r0), "Restored adapted.png drifted from Round 0 adapted_rgb"
        assert restored_disk_plan == plan_r0, f"Restored adaptation_plan.json drifted: {restored_disk_plan}"
        assert ctx["adaptation_plan"] == plan_r0 and ctx["plaque_layer_idx"] == 0
        assert (pdir / "cricut_joy_xtra.svg").read_bytes() == svg_r0

        # Case B: adapted.png & adaptation_plan.json ALREADY exist on disk at snapshot time -> byte-exact rollback
        r0_png_bytes = (pdir / "adapted.png").read_bytes()
        r0_plan_bytes = (pdir / "adaptation_plan.json").read_bytes()
        snap_disk = _snapshot_best_state(ctx)
        Image.fromarray(ad_r2).save(pdir / "adapted.png", format="PNG")
        (pdir / "adaptation_plan.json").write_text(json.dumps(plan_r2), encoding="utf-8")
        _restore_best_state(ctx, snap_disk)
        assert (pdir / "adapted.png").read_bytes() == r0_png_bytes
        assert (pdir / "adaptation_plan.json").read_bytes() == r0_plan_bytes

    print("[PASS] Test 12 _snapshot_best_state / _restore_best_state adapted.png & adaptation_plan.json disk parity verified")


def test_13_filigree_top_frame_bezel_detection() -> None:
    """Verify filigree top bezel (1 dominant aperture + corner filigree >=12mm^2) strips all 3 frame layers."""
    from vendor.py.hero_typography_audit import (
        _find_top_frame_indices,
        _is_frame_bezel_layer,
        audit_hero_object_guarantee,
        parse_svg_cut_layers_to_polygons,
    )

    w_mm, h_mm = 127.0, 177.8
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    def _hole_ccw(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x0:.2f} {y1:.2f} L {x1:.2f} {y1:.2f} L {x1:.2f} {y0:.2f} Z"

    # Build L00..L06 interior + L07..L09 shadowbox frame stack where L09 has 1 dominant central aperture
    # (15 mm border -> 97 x 147.8 mm = 14,336 mm^2 >= 20% of 22,580.6 mm^2) + 12 corner filigree cutouts (>= 12 mm^2).
    bg_rect = _rect(0, 0, vw, vh)
    hero_x0, hero_y0, hero_x1, hero_y1 = 35.0, 45.0, 92.0, 132.8
    hero_path = _rect(hero_x0 * s_pt, hero_y0 * s_pt, hero_x1 * s_pt, hero_y1 * s_pt)

    frame_outer = _rect(0, 0, vw, vh)
    l07_ap = _hole_ccw(11.0 * s_pt, 11.0 * s_pt, (w_mm - 11.0) * s_pt, (h_mm - 11.0) * s_pt)
    l08_ap = _hole_ccw(13.0 * s_pt, 13.0 * s_pt, (w_mm - 13.0) * s_pt, (h_mm - 13.0) * s_pt)
    l09_ap = _hole_ccw(15.0 * s_pt, 15.0 * s_pt, (w_mm - 15.0) * s_pt, (h_mm - 15.0) * s_pt)

    # 12 corner filigree holes (3 per corner, each ~4.0 x 4.0 mm = 16 mm^2 >= 12 mm^2, <= 0.12 * 14,336 mm^2)
    filigree_holes: List[str] = []
    corners = [
        (3.0, 3.0), (8.0, 3.0), (3.0, 8.0),
        (w_mm - 7.0, 3.0), (w_mm - 12.0, 3.0), (w_mm - 7.0, 8.0),
        (3.0, h_mm - 7.0), (8.0, h_mm - 7.0), (3.0, h_mm - 12.0),
        (w_mm - 7.0, h_mm - 7.0), (w_mm - 12.0, h_mm - 7.0), (w_mm - 7.0, h_mm - 12.0),
    ]
    for fx, fy in corners:
        filigree_holes.append(_hole_ccw(fx * s_pt, fy * s_pt, (fx + 4.0) * s_pt, (fy + 4.0) * s_pt))

    svg_filigree = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Gold" fill="#E5B44B"><path d="{bg_rect}"/></g>'
        f'<g id="L01_Foam_Navy" fill="#1B2A4A"><path d="{bg_rect}"/></g>'
        f'<g id="L02_Foam_Sage" fill="#1D7344"><path d="{_rect(0, 120 * s_pt, vw, vh)}"/></g>'
        f'<g id="L03_Foam_Teal" fill="#227C88"><path d="{_rect(0, 130 * s_pt, vw, vh)}"/></g>'
        f'<g id="L04_FlatGlue_HeroBack" fill="#4E2B18"><path d="{hero_path}"/></g>'
        f'<g id="L05_FlatGlue_HeroMid" fill="#C8232C"><path d="{_rect(40 * s_pt, 50 * s_pt, 87 * s_pt, 125 * s_pt)}"/></g>'
        f'<g id="L06_FlatGlue_HeroTrim" fill="#F6F1E3"><path d="{_rect(50 * s_pt, 60 * s_pt, 77 * s_pt, 95 * s_pt)}"/></g>'
        f'<g id="L07_Foam_Cream_Bezel" fill="#EFE3C8" fill-rule="evenodd"><path d="{frame_outer} {l07_ap}"/></g>'
        f'<g id="L08_Foam_Cream_Bezel" fill="#DDD0B8" fill-rule="evenodd"><path d="{frame_outer} {l08_ap}"/></g>'
        f'<g id="L09_Foam_Cream_Filigree" fill="#EDE4D3" fill-rule="evenodd"><path d="{frame_outer} {l09_ap} {" ".join(filigree_holes)}"/></g>'
        "</svg>"
    )

    parsed = parse_svg_cut_layers_to_polygons(svg_filigree)
    assert len(parsed) == 10
    assert _is_frame_bezel_layer(parsed[9], w_mm, h_mm) is True, "Filigree top bezel L09 was not recognized"
    f_idxs = _find_top_frame_indices(parsed, w_mm, h_mm, mode="shadowbox_framed")
    assert f_idxs == [7, 8, 9], f"Expected [7, 8, 9] frame indices stripped, got {f_idxs}"

    # Negative guard: interior cutaway layer with a second large scene cutout (> 0.12 * dominant_ap) is NOT a bezel
    bad_second_hole = _hole_ccw(25.0 * s_pt, 25.0 * s_pt, 75.0 * s_pt, 85.0 * s_pt)
    bad_svg = svg_filigree.replace(" ".join(filigree_holes), bad_second_hole)
    parsed_bad = parse_svg_cut_layers_to_polygons(bad_svg)
    assert _is_frame_bezel_layer(parsed_bad[9], w_mm, h_mm) is False, "Layer with second large scene hole falsely matched as bezel"

    # Full Gate 11 audit aligns adapted_rgb inside the 5.0 mm frame inset and passes the interior multi-color hero
    pad_mm = 5.0
    int_w = w_mm - 2.0 * pad_mm
    int_h = h_mm - 2.0 * pad_mm
    AH, AW = 600, 420
    ad_rgb = np.full((AH, AW, 3), (27, 42, 74), dtype=np.uint8)
    ad_rgb[int(round((120.0 - pad_mm) / int_h * AH)):, :] = (29, 115, 68)
    hx0 = int(round((hero_x0 - pad_mm) / int_w * AW))
    hx1 = int(round((hero_x1 - pad_mm) / int_w * AW))
    hy0 = int(round((hero_y0 - pad_mm) / int_h * AH))
    hy1 = int(round((hero_y1 - pad_mm) / int_h * AH))
    ad_rgb[hy0:hy1, hx0:hx1] = (78, 43, 24)
    ad_rgb[int(round((50.0 - pad_mm) / int_h * AH)):int(round((125.0 - pad_mm) / int_h * AH)),
           int(round((40.0 - pad_mm) / int_w * AW)):int(round((87.0 - pad_mm) / int_w * AW))] = (200, 35, 44)
    ad_rgb[int(round((60.0 - pad_mm) / int_h * AH)):int(round((95.0 - pad_mm) / int_h * AH)),
           int(round((50.0 - pad_mm) / int_w * AW)):int(round((77.0 - pad_mm) / int_w * AW))] = (246, 241, 227)

    hero_mask = np.zeros((AH, AW), dtype=bool)
    hero_mask[hy0:hy1, hx0:hx1] = True
    plan = {
        "mode": "shadowbox_framed",
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#E5B44B"},
            {"z_idx": 1, "swatch_hex": "#1B2A4A"},
            {"z_idx": 2, "swatch_hex": "#1D7344"},
            {"z_idx": 3, "swatch_hex": "#227C88"},
            {"z_idx": 4, "swatch_hex": "#4E2B18"},
            {"z_idx": 5, "swatch_hex": "#C8232C"},
            {"z_idx": 6, "swatch_hex": "#F6F1E3"},
        ],
        "focal_heroes": [{"name": "nutcracker_hero", "target_z_idx": 4, "mask": hero_mask}],
    }
    res = audit_hero_object_guarantee(svg_filigree, w_mm, h_mm, ad_rgb, plan, mode="shadowbox_framed")
    assert res["passed"] is True, f"Filigree-framed hero failed Gate 11: {res}"
    h_rep = res["heroes"][0]
    assert float(h_rep["iou"]) >= 0.90 and float(h_rep["recessed_hole_frac"]) <= 0.05

    print("[PASS] Test 13 filigree top frame bezel detection & Gate 11 inset alignment verified")


def test_14_rebuild_hybrid_propagates_pinned_tail() -> None:
    """Verify _rebuild_hybrid_stack_from_adapted propagates hyb['banner_layers_pinned'] -> ctx['pinned_tail'] and resets when absent."""
    from concepts import layer_stack
    from contracts import CraftSpec
    from engine.orchestrator import _rebuild_hybrid_stack_from_adapted

    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        ppm = 2.0
        w_mm, h_mm = 100.0, 100.0
        hh, ww = int(round(h_mm * ppm)), int(round(w_mm * ppm))
        m_full = np.ones((hh, ww), dtype=bool)
        m_plaque = np.zeros((hh, ww), dtype=bool)
        m_plaque[145:185, 30:170] = True
        m_text = m_plaque.copy()
        m_text[155:175, 50:150] = False

        sp_txt = CraftSpec(
            prompt="christmas shadowbox",
            mode="shadowbox_framed",
            w_mm=w_mm,
            h_mm=h_mm,
            frame_shape="none",
            custom_text="MERRY CHRISTMAS",
        )
        ad_rgb = np.full((128, 128, 3), (27, 42, 74), dtype=np.uint8)
        ctx: Dict[str, Any] = {
            "project_id": "test_pinned_tail",
            "project_dir": str(pdir),
            "spec": sp_txt,
            "img_rgb": ad_rgb.copy(),
            "adapted_rgb": ad_rgb.copy(),
            "adaptation_plan": {"mode": "shadowbox_framed"},
            "masks": [m_full, m_full],
            "interior_masks": [m_full, m_full],
            "colors": ["#1B2A4A", "#227C88"],
            "bondings": ["BASE_SHEET", "FOAM_TAPE"],
            "desired_bondings": ["BASE_SHEET", "FOAM_TAPE"],
            "ppm": ppm,
            "interior_ppm": ppm,
            "target_w_mm": w_mm,
            "target_h_mm": h_mm,
            "pad_px": 10,
            "pen_draw_paths": [],
            "pinned_tail": 0,
        }

        orig_synth = layer_stack.synthesize_hybrid_planes
        stub_mode = {"pin": 2}

        def _stub_synth(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
            if stub_mode["pin"] == 2:
                return {
                    "masks": [m_full.copy(), m_full.copy(), m_plaque.copy(), m_text.copy()],
                    "colors": ["#1B2A4A", "#227C88", "#A62E2A", "#F6F1E3"],
                    "bondings": ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE"],
                    "pen_draw_paths": [],
                    "banner_layers_pinned": 2,
                    "plaque_layer_idx": 2,
                    "text_layer_idx": 3,
                    "text_style": "stencil_cutout",
                    "text_layer_name": "L03_FlatGlue_Greeting_Stencil_Text",
                }
            return {
                "masks": [m_full.copy(), m_full.copy()],
                "colors": ["#1B2A4A", "#227C88"],
                "bondings": ["BASE_SHEET", "FOAM_TAPE"],
                "pen_draw_paths": [],
            }

        layer_stack.synthesize_hybrid_planes = _stub_synth  # type: ignore[assignment]
        try:
            ok1 = _rebuild_hybrid_stack_from_adapted(ctx, has_frame=False)
            assert ok1 is True
            assert ctx["pinned_tail"] == 2, f"Expected pinned_tail=2 after hybrid rebuild, got {ctx.get('pinned_tail')}"
            assert ctx.get("plaque_layer_idx") == 2 and ctx.get("text_layer_idx") == 3

            # Case B: absent banner_layers_pinned resets stale pinned_tail cleanly back to 0
            stub_mode["pin"] = 0
            ctx["spec"] = CraftSpec(prompt="christmas shadowbox", mode="shadowbox_framed", w_mm=w_mm, h_mm=h_mm, frame_shape="none")
            ok2 = _rebuild_hybrid_stack_from_adapted(ctx, has_frame=False)
            assert ok2 is True
            assert ctx["pinned_tail"] == 0, f"Expected stale pinned_tail reset to 0, got {ctx.get('pinned_tail')}"
            assert ctx.get("text_layer_idx") is None and ctx.get("plaque_layer_idx") is None
        finally:
            layer_stack.synthesize_hybrid_planes = orig_synth  # type: ignore[assignment]

    print("[PASS] Test 14 _rebuild_hybrid_stack_from_adapted pinned_tail propagation & reset verified")


def test_15_shadowbox_pinned_tail_frame_rim_and_checks() -> None:
    """Verify MatFrame rim/placement/visual-sanity checks slice top [-frame_tail:] even when pinned_tail > 0."""
    from concepts import quality_gate

    w_mm, h_mm, ppm = 100.0, 120.0, 4.0
    hh, ww = int(round(h_mm * ppm)), int(round(w_mm * ppm))

    # Build 10-layer shadowbox stack: L00..L04 interior, L05..L06 compact centered banner plaque, L07..L09 MatFrame bezels
    m_full = np.ones((hh, ww), dtype=bool)
    m_plaque = np.zeros((hh, ww), dtype=bool)
    m_plaque[hh - 90:hh - 35, 80:ww - 80] = True  # Does NOT touch outer perimeter rails
    m_frame = np.ones((hh, ww), dtype=bool)
    m_frame[30:hh - 30, 30:ww - 30] = False        # Full outer perimeter rails intact

    svg_masks_10 = [m_full.copy() for _ in range(5)] + [m_plaque.copy(), m_plaque.copy()] + [m_frame.copy() for _ in range(3)]
    assert quality_gate._check_svg_frame_rim_intact(svg_masks_10, frame_tail=3, pinned_tail=2, ppm=ppm) is True, (
        "Valid MatFrame [L07..L09] falsely failed _check_svg_frame_rim_intact when pinned_tail=2"
    )
    # Broken L07 top rail must still fail
    broken_svg_masks = list(svg_masks_10)
    m_broken = m_frame.copy()
    m_broken[:20, :] = False
    broken_svg_masks[7] = m_broken
    assert quality_gate._check_svg_frame_rim_intact(broken_svg_masks, frame_tail=3, pinned_tail=2, ppm=ppm) is False

    # Verify _compute_visual_sanity & certify frame_downgraded_flat_glue slice L07..L09 and L00..L04 properly
    colors_10 = ["#E5B44B", "#1B2A4A", "#1D7344", "#227C88", "#C8232C", "#A62E2A", "#F6F1E3", "#EFE3C8", "#DDD0B8", "#EDE4D3"]
    ad_rgb = np.full((hh, ww, 3), (27, 42, 74), dtype=np.uint8)
    ad_rgb[hh // 2:, :] = (29, 115, 68)
    sanity, n_int = quality_gate._compute_visual_sanity(
        svg_masks_10,
        colors_10,
        source_rgb=ad_rgb,
        pad_px=20,
        pinned_tail=2,
        frame_tail=3,
        ppm=ppm,
        mode="shadowbox_framed",
    )
    assert sanity is not None and n_int == 5, f"Expected n_interior=5 (10 - 3 frame - 2 banner), got {n_int}"

    # Verify _check_svg_frame_rim_intact passes on disk hol_20_merry_christmas_b_7a1cd4 if present
    p_7a1 = ROOT / "projects" / "hol_20_merry_christmas_b_7a1cd4" / "cricut_joy_xtra.svg"
    if p_7a1.is_file():
        _, disk_masks, _ = quality_gate._inspect_svg_layers_at_ppm(p_7a1, ppm=4.0)
        assert len(disk_masks) == 10
        assert quality_gate._check_svg_frame_rim_intact(disk_masks, frame_tail=3, pinned_tail=2, ppm=4.0) is True

    print("[PASS] Test 15 shadowbox pinned_tail=2 + frame_tail=3 rim & visual sanity slicing verified")


def test_16_studio_syncs_decompose_preserves_pinned_tail() -> None:
    """Verify studio_syncs._on_decompose and _on_weld_shadowbox_banner preserve banner_layers_pinned -> ctx['pinned_tail']."""
    from concepts import layer_stack
    from contracts import CraftSpec
    from syncs import studio_syncs

    m = np.ones((100, 100), dtype=bool)
    sp = CraftSpec(
        prompt="christmas shadowbox",
        mode="shadowbox_framed",
        w_mm=100.0,
        h_mm=100.0,
        frame_shape="none",
        custom_text="MERRY CHRISTMAS",
    )
    img = np.full((100, 100, 3), (27, 42, 74), dtype=np.uint8)
    orig_decompose = layer_stack.decompose
    orig_weld = layer_stack.weld_banner
    stub_cfg = {"pinned": 2}

    def _stub_decompose(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        if stub_cfg["pinned"] == 2:
            return {
                "masks": [m.copy(), m.copy(), m.copy(), m.copy()],
                "colors": ["#1B2A4A", "#227C88", "#A62E2A", "#F6F1E3"],
                "bondings": ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE"],
                "ppm": 5.0,
                "target_w_mm": 100.0,
                "target_h_mm": 100.0,
                "banner_layers_pinned": 2,
                "plaque_layer_idx": 2,
                "text_layer_idx": 3,
                "text_style": "stencil_cutout",
            }
        return {
            "masks": [m.copy(), m.copy()],
            "colors": ["#1B2A4A", "#227C88"],
            "bondings": ["BASE_SHEET", "FOAM_TAPE"],
            "ppm": 5.0,
            "target_w_mm": 100.0,
            "target_h_mm": 100.0,
        }

    def _stub_weld(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        return {
            "masks": [m.copy(), m.copy(), m.copy(), m.copy()],
            "colors": ["#1B2A4A", "#227C88", "#A62E2A", "#F6F1E3"],
            "bondings": ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE"],
            "banner_layers_pinned": 2,
            "plaque_layer_idx": 2,
            "text_layer_idx": 3,
            "text_layer_name": "L03_FlatGlue_Greeting_Stencil_Text",
            "text_style": "stencil_cutout",
            "text_piece_count": 1,
            "expected_text_apertures": 14,
            "expected_text_holes": 14,
        }

    layer_stack.decompose = _stub_decompose  # type: ignore[assignment]
    layer_stack.weld_banner = _stub_weld  # type: ignore[assignment]
    try:
        ctx1: Dict[str, Any] = {"spec": sp, "img_rgb": img, "adapted_rgb": img}
        ev1 = studio_syncs._on_decompose(ctx1)
        assert ev1 == "LayerStack.ready"
        assert ctx1["pinned_tail"] == 2, f"_on_decompose wiped banner_layers_pinned: {ctx1.get('pinned_tail')}"
        assert studio_syncs._needs_shadowbox_banner(ctx1) is False, "Should skip double-welding when decompose already pinned banner"

        stub_cfg["pinned"] = 0
        ctx2: Dict[str, Any] = {"spec": sp, "img_rgb": img, "adapted_rgb": img, "pad_px": 25}
        studio_syncs._on_decompose(ctx2)
        assert ctx2["pinned_tail"] == 0
        assert studio_syncs._needs_shadowbox_banner(ctx2) is True
        ev_w = studio_syncs._on_weld_shadowbox_banner(ctx2)
        assert ev_w == "FramedBanner.ready"
        assert ctx2["pinned_tail"] == 2, f"_on_weld_shadowbox_banner wiped pinned_tail: {ctx2.get('pinned_tail')}"
    finally:
        layer_stack.decompose = orig_decompose  # type: ignore[assignment]
        layer_stack.weld_banner = orig_weld  # type: ignore[assignment]

    print("[PASS] Test 16 studio_syncs._on_decompose & _on_weld_shadowbox_banner pinned_tail preservation verified")


def test_17_check_b_rim_contrast_excludes_z0_cutout_self_comparison() -> None:
    """Verify Check B rim contrast does not self-compare z=0 cutout flame inside hero bbox while still catching true low-contrast."""
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee

    w_mm, h_mm = 100.0, 100.0
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    def _hole_ccw(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x0:.2f} {y1:.2f} L {x1:.2f} {y1:.2f} L {x1:.2f} {y0:.2f} Z"

    # 17A. Espresso crossed_logs (L02) touching z=0 Marigold flame cutout (through L01 Navy firebox backdrop)
    l01_navy = f"{_rect(0, 0, vw, vh)} {_hole_ccw(38 * s_pt, 25 * s_pt, 62 * s_pt, 58 * s_pt)}"
    logs_path = _rect(22 * s_pt, 50 * s_pt, 78 * s_pt, 76 * s_pt)
    svg_ok = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Flame" fill="#F2A922"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Foam_Navy" fill="#1B2A4A" fill-rule="evenodd"><path d="{l01_navy}"/></g>'
        f'<g id="L02_FlatGlue_Logs" fill="#4E2B18"><path d="{logs_path}"/></g>'
        "</svg>"
    )
    AH, AW = 400, 400
    ad_ok = np.full((AH, AW, 3), (27, 42, 74), dtype=np.uint8)
    ad_ok[100:232, 152:248] = (242, 169, 34)  # Marigold flame
    ad_ok[200:304, 88:312] = (78, 43, 24)     # Espresso logs
    # Bbox / mask slightly overlaps lower flame edge at y in [180..200] where z=0 Marigold sits
    logs_mask = np.zeros((AH, AW), dtype=bool)
    logs_mask[180:304, 88:312] = True
    plan_ok = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#F2A922"},
            {"z_idx": 1, "swatch_hex": "#1B2A4A"},
            {"z_idx": 2, "swatch_hex": "#4E2B18"},
        ],
        "focal_heroes": [{"name": "crossed_logs", "target_z_idx": 2, "mask": logs_mask}],
    }
    res_ok = audit_hero_object_guarantee(svg_ok, w_mm, h_mm, ad_ok, plan_ok, mode="shadowbox_framed")
    assert res_ok["passed"] is True, f"crossed_logs adjacent to z=0 flame falsely failed Gate 11: {res_ok}"
    h_ok = res_ok["heroes"][0]
    assert float(h_ok["low_contrast_rim_frac"]) <= 0.05, f"False low-contrast self-comparison: {h_ok}"

    # 17B. True low-contrast hero (#282828 Charcoal on #1B2A4A Navy, dE < 24) with interior z=0 Ivory keyhole STILL FAILS
    svg_low = svg_ok.replace('fill="#4E2B18"', 'fill="#282828"').replace(
        logs_path, f"{_rect(22 * s_pt, 50 * s_pt, 78 * s_pt, 76 * s_pt)}"
    )
    ad_low = np.full((AH, AW, 3), (27, 42, 74), dtype=np.uint8)
    ad_low[200:304, 88:312] = (40, 40, 40)
    mask_low = np.zeros((AH, AW), dtype=bool)
    mask_low[200:304, 88:312] = True
    plan_low = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#F2A922"},
            {"z_idx": 1, "swatch_hex": "#1B2A4A"},
            {"z_idx": 2, "swatch_hex": "#282828"},
        ],
        "focal_heroes": [{"name": "charcoal_logs", "target_z_idx": 2, "mask": mask_low}],
    }
    res_low = audit_hero_object_guarantee(svg_low, w_mm, h_mm, ad_low, plan_low, mode="shadowbox_framed")
    assert res_low["passed"] is False and any(
        d.get("code") == "SEVERE_HERO_LOW_CONTRAST" for d in (res_low.get("severe_defects") or [])
    ), f"True low-contrast hero escaped Gate 11: {res_low}"

    print("[PASS] Test 17 Check B z=0 cutout self-comparison fix & true low-contrast fail verified")


def test_18_selective_unoccluded_per_layer_symmetry_audit() -> None:
    """Verify §12.2 unoccluded per-layer SVG symmetry audit: broken petal fails even over backing, occluded intact passes, organic asymmetric passes."""
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee

    w_mm, h_mm = 100.0, 100.0
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt
    AH, AW = 400, 400
    cx_px, cy_px = 200, 200

    def _make_flower_mask(missing_petal_idx: Optional[int] = None) -> np.ndarray:
        m = np.zeros((AH, AW), dtype=np.uint8)
        cv2.circle(m, (cx_px, cy_px), 38, 255, -1)
        for k in range(8):
            if missing_petal_idx is not None and k == missing_petal_idx:
                continue
            ang = k * (2.0 * np.pi / 8.0)
            px = int(round(cx_px + 72.0 * np.cos(ang)))
            py = int(round(cy_px + 72.0 * np.sin(ang)))
            cv2.ellipse(m, (px, py), (38, 13), float(np.degrees(ang)), 0, 360, 255, -1)
        return m > 0

    def _mask_to_svg_rects_or_d(mask_b: np.ndarray) -> str:
        from concepts import layer_stack
        return layer_stack.mask_to_cubic_d_pt(mask_b, w_mm, h_mm, ppm=4.0, min_neck_mm=0.0)

    ad_flower = _make_flower_mask(None)
    broken_flower = _make_flower_mask(missing_petal_idx=3)
    # 18A: 8-petal flower with 1 missing petal on L02 sitting atop solid Gold flower backing L01 (composite overlap!) -> MUST FAIL
    d_base = f"M 0 0 L {vw:.2f} 0 L {vw:.2f} {vh:.2f} L 0 {vh:.2f} Z"
    d_gold_back = _mask_to_svg_rects_or_d(ad_flower)
    d_red_broken = _mask_to_svg_rects_or_d(broken_flower)
    svg_broken = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Navy" fill="#1B2A4A"><path d="{d_base}"/></g>'
        f'<g id="L01_Gold_Flower_Back" fill="#E5B44B"><path d="{d_gold_back}"/></g>'
        f'<g id="L02_Crimson_Poinsettia" fill="#C8232C"><path d="{d_red_broken}"/></g>'
        "</svg>"
    )
    ad_rgb_broken = np.full((AH, AW, 3), (27, 42, 74), dtype=np.uint8)
    ad_rgb_broken[ad_flower] = (200, 35, 44)
    plan_flower = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#1B2A4A"},
            {"z_idx": 1, "swatch_hex": "#E5B44B"},
            {"z_idx": 2, "swatch_hex": "#C8232C"},
        ],
        "focal_heroes": [{"name": "crimson_poinsettia_flower", "target_z_idx": 2, "mask": ad_flower}],
    }
    res_broken = audit_hero_object_guarantee(svg_broken, w_mm, h_mm, ad_rgb_broken, plan_flower, mode="shadowbox_framed")
    assert res_broken["passed"] is False and any(
        d.get("code") == "SEVERE_BROKEN_MOTIF_SYMMETRY" for d in (res_broken.get("severe_defects") or [])
    ), f"Missing petal in composite stack escaped SEVERE_BROKEN_MOTIF_SYMMETRY: {res_broken}"

    # 18B: Intact 8-petal flower occluded on bottom-right by higher-Z holly leaf L03 -> MUST PASS
    holly_m = np.zeros((AH, AW), dtype=np.uint8)
    cv2.circle(holly_m, (255, 255), 38, 255, -1)
    holly_b = holly_m > 0
    d_red_intact = _mask_to_svg_rects_or_d(ad_flower)
    d_holly = _mask_to_svg_rects_or_d(holly_b)
    svg_occluded_intact = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Navy" fill="#1B2A4A"><path d="{d_base}"/></g>'
        f'<g id="L01_Crimson_Poinsettia" fill="#C8232C"><path d="{d_red_intact}"/></g>'
        f'<g id="L02_Green_Holly" fill="#2E6F40"><path d="{d_holly}"/></g>'
        "</svg>"
    )
    ad_rgb_occ = np.full((AH, AW, 3), (27, 42, 74), dtype=np.uint8)
    ad_rgb_occ[ad_flower] = (200, 35, 44)
    ad_rgb_occ[holly_b] = (46, 111, 64)
    plan_occ = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#1B2A4A"},
            {"z_idx": 1, "swatch_hex": "#C8232C"},
            {"z_idx": 2, "swatch_hex": "#2E6F40"},
        ],
        "focal_heroes": [
            {"name": "crimson_poinsettia_flower", "target_z_idx": 1, "mask": ad_flower},
            {"name": "green_holly_cluster", "target_z_idx": 2, "mask": holly_b},
        ],
    }
    res_occ = audit_hero_object_guarantee(svg_occluded_intact, w_mm, h_mm, ad_rgb_occ, plan_occ, mode="shadowbox_framed")
    assert res_occ["passed"] is True, f"Intact 8-petal flower with valid holly overlap failed symmetry check: {res_occ}"

    # 18C: Intentionally asymmetric organic howling wolf / pine silhouette -> symmetry_type=='none' & PASS
    wolf_m = np.zeros((AH, AW), dtype=np.uint8)
    cv2.ellipse(wolf_m, (190, 230), (65, 42), 0, 0, 360, 255, -1)
    cv2.circle(wolf_m, (245, 165), 24, 255, -1)
    cv2.ellipse(wolf_m, (130, 250), (35, 12), -30, 0, 360, 255, -1)
    wolf_b = wolf_m > 0
    d_wolf = _mask_to_svg_rects_or_d(wolf_b)
    svg_wolf = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Moon" fill="#F6F1E3"><path d="{d_base}"/></g>'
        f'<g id="L01_Navy_Wolf" fill="#1B2A4A"><path d="{d_wolf}"/></g>'
        "</svg>"
    )
    ad_wolf = np.full((AH, AW, 3), (246, 241, 227), dtype=np.uint8)
    ad_wolf[wolf_b] = (27, 42, 74)
    plan_wolf = {
        "layer_roles": [{"z_idx": 0, "swatch_hex": "#F6F1E3"}, {"z_idx": 1, "swatch_hex": "#1B2A4A"}],
        "focal_heroes": [{"name": "howling_wolf", "target_z_idx": 1, "mask": wolf_b}],
    }
    res_wolf = audit_hero_object_guarantee(svg_wolf, w_mm, h_mm, ad_wolf, plan_wolf, mode="shadowbox_framed")
    assert res_wolf["passed"] is True and res_wolf["heroes"][0]["symmetry_type"] == "none", (
        f"Asymmetric organic wolf falsely checked for symmetry: {res_wolf}"
    )

    print("[PASS] Test 18 §12.2 selective unoccluded per-layer SVG symmetry audit verified")


def test_19_expressive_fonts_script_bold_and_applique_letters() -> None:
    """Verify §13 expressive font styles, cursive script_bold word topology, and applique_letters Gate 12 handling."""
    from vendor.py.hero_typography_audit import audit_typography_punctuation_integrity

    w_mm, h_mm = 140.0, 50.0
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    def _hole_ccw(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x0:.2f} {y1:.2f} L {x1:.2f} {y1:.2f} L {x1:.2f} {y0:.2f} Z"

    # 19A: Cursive mixed-case script_bold + applique_letters ("Merry Joy!") -> 2 connected word strokes + '!' stem + '!' dot = 4 outer CCs + counter holes, PASS!
    w1_with_rr = (
        f"{_rect(15 * s_pt, 12 * s_pt, 55 * s_pt, 28 * s_pt)} "
        f"{_hole_ccw(28 * s_pt, 15 * s_pt, 33 * s_pt, 20 * s_pt)} "
        f"{_hole_ccw(37 * s_pt, 15 * s_pt, 42 * s_pt, 20 * s_pt)}"
    )
    w2 = _rect(62 * s_pt, 12 * s_pt, 95 * s_pt, 28 * s_pt)
    stem = _rect(100 * s_pt, 12 * s_pt, 104 * s_pt, 24 * s_pt)
    dot = _rect(100 * s_pt, 25.2 * s_pt, 104 * s_pt, 28 * s_pt)
    # Include counter hole inside 'O' of JOY
    w2_with_o = f"{w2} {_hole_ccw(74 * s_pt, 16 * s_pt, 80 * s_pt, 24 * s_pt)}"
    svg_script = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base" fill="#1B2A4A"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Text_Script" fill="#EFE3C8" fill-rule="evenodd">'
        f'<path d="{w1_with_rr}"/><path d="{w2_with_o}"/><path d="{stem}"/><path d="{dot}"/></g>'
        "</svg>"
    )
    res_script = audit_typography_punctuation_integrity(
        "Merry Joy!", [], svg_script, w_mm, h_mm, text_layer_idx=1,
        banner_uppercase=False, font_style="script_bold", lettering_mode="applique_letters",
    )
    assert res_script["passed"] is True and res_script["text_style"] == "loose_letters", (
        f"Valid cursive script_bold applique_letters failed Gate 12: {res_script}"
    )

    # All-caps script_bold (banner_uppercase=True) renders per-character glyphs -> 4 cursive blobs MUST fail SEVERE_GLYPH_FUSION, while 9 glyphs PASS!
    res_script_caps_fused = audit_typography_punctuation_integrity(
        "MERRY JOY!", [], svg_script, w_mm, h_mm, text_layer_idx=1,
        banner_uppercase=True, font_style="script_bold", lettering_mode="applique_letters",
    )
    assert res_script_caps_fused["passed"] is False and any(
        d.get("code") == "SEVERE_GLYPH_FUSION" for d in (res_script_caps_fused.get("severe_defects") or [])
    ), f"Fused all-caps script_bold escaped SEVERE_GLYPH_FUSION: {res_script_caps_fused}"

    caps_glyphs = [
        _rect(10 * s_pt, 12 * s_pt, 18 * s_pt, 28 * s_pt),  # M
        _rect(20 * s_pt, 12 * s_pt, 27 * s_pt, 28 * s_pt),  # E
        f"{_rect(29 * s_pt, 12 * s_pt, 36 * s_pt, 28 * s_pt)} {_hole_ccw(31 * s_pt, 14 * s_pt, 34 * s_pt, 19 * s_pt)}",  # R
        f"{_rect(38 * s_pt, 12 * s_pt, 45 * s_pt, 28 * s_pt)} {_hole_ccw(40 * s_pt, 14 * s_pt, 43 * s_pt, 19 * s_pt)}",  # R
        _rect(47 * s_pt, 12 * s_pt, 54 * s_pt, 28 * s_pt),  # Y
        _rect(60 * s_pt, 12 * s_pt, 67 * s_pt, 28 * s_pt),  # J
        f"{_rect(69 * s_pt, 12 * s_pt, 77 * s_pt, 28 * s_pt)} {_hole_ccw(71 * s_pt, 15 * s_pt, 75 * s_pt, 24 * s_pt)}",  # O
        _rect(79 * s_pt, 12 * s_pt, 86 * s_pt, 28 * s_pt),  # Y
        stem,
        dot,
    ]
    svg_script_caps_ok = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base" fill="#1B2A4A"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Text_Script_Caps" fill="#EFE3C8" fill-rule="evenodd">'
        + "".join(f'<path d="{g}"/>' for g in caps_glyphs)
        + "</g></svg>"
    )
    res_script_caps_ok = audit_typography_punctuation_integrity(
        "MERRY JOY!", [], svg_script_caps_ok, w_mm, h_mm, text_layer_idx=1,
        banner_uppercase=True, font_style="script_bold", lettering_mode="applique_letters",
    )
    assert res_script_caps_ok["passed"] is True, f"Valid all-caps script_bold failed Gate 12: {res_script_caps_ok}"

    # Same cursive word group with non-script clean_sans MUST still trigger SEVERE_GLYPH_FUSION (4 vs 9 expected glyphs)
    res_sans = audit_typography_punctuation_integrity(
        "Merry Joy!", [], svg_script, w_mm, h_mm, text_layer_idx=1,
        banner_uppercase=False, font_style="clean_sans", lettering_mode="applique_letters",
    )
    assert res_sans["passed"] is False and any(
        d.get("code") == "SEVERE_GLYPH_FUSION" for d in (res_sans.get("severe_defects") or [])
    ), f"Fused clean_sans escaped SEVERE_GLYPH_FUSION: {res_sans}"

    # 19B: Real welded shadowbox stencil banners across expressive fonts & glitter finish compile & pass Gate 12
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for fi_idx, (f_style, txt_s, fin_mode) in enumerate((
            ("storybook_display", "HAPPY!", "matte"),
            ("retro_rounded", "ROAD!", "matte"),
            ("script_bold", "NOEL!", "matte"),
            ("classic_serif", "NOEL!", "glitter"),
        )):
            masks, cols, bonds = _make_base_stack(127.0, 177.8, ppm=5.0, framed=True)
            b_res = layer_stack.weld_banner(
                masks, cols, bonds, 5.0, 127.0, 177.8, txt_s,
                mode="shadowbox_framed", frame_shape="arch", pad_px=25,
                font_style=f_style, lettering_mode="stencil_cutout",
                palette_finishes={"#F6F1E3": fin_mode},
            )
            t_idx = int(b_res["text_layer_idx"])
            lnames = [f"L{k:02d}_Layer" for k in range(len(b_res["masks"]))]
            lnames[t_idx] = b_res["text_layer_name"]
            vec_d = [""] * len(b_res["masks"])
            if b_res.get("letters_d_pt"):
                vec_d[t_idx] = str(b_res["letters_d_pt"])
            res_c = cricut_exporter.compile_svg(
                b_res["masks"], b_res["colors"], lnames, b_res["bondings"], [], 5.0, 127.0, 177.8,
                tdp / f"r_{fi_idx}.svg", tdp / f"c_{fi_idx}.svg", vector_layer_paths_pt=vec_d,
                text_layer_indices=[t_idx],
            )
            svg_txt = Path(res_c["svg_path"]).read_text(encoding="utf-8")
            tg = audit_typography_punctuation_integrity(
                txt_s, b_res["masks"], svg_txt, 127.0, 177.8, text_layer_idx=t_idx,
                font_style=f_style, lettering_mode="stencil_cutout",
            )
            assert tg["passed"] is True, f"Font {f_style} ({fin_mode}) failed Gate 12: {tg}"

    print("[PASS] Test 19 §13 expressive fonts, all-caps/cursive script_bold & glitter plaques verified")


def test_20_challenger_12fold_wheel_submotif_rosette_and_wolf_exemption() -> None:
    """Verify Challenger §12-B/C fixes: 12-spoke wheel dropout, L02 internal bauble rosette dropout & mixed wolf exemption."""
    from concepts import layer_stack
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee

    w_mm, h_mm = 100.0, 100.0
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt
    AH, AW = 400, 400
    d_base = f"M 0 0 L {vw:.2f} 0 L {vw:.2f} {vh:.2f} L 0 {vh:.2f} Z"

    def _d(m: np.ndarray) -> str:
        return layer_stack.mask_to_cubic_d_pt(m, w_mm, h_mm, ppm=4.0, min_neck_mm=0.0)

    # 20A: 12-spoke radial wheel missing 1 outer spoke nub MUST fail SEVERE_BROKEN_MOTIF_SYMMETRY
    def _wheel_12(missing_idx: Optional[int] = None) -> np.ndarray:
        m = np.zeros((AH, AW), dtype=np.uint8)
        cv2.circle(m, (200, 200), 62, 255, -1)
        for k in range(12):
            if missing_idx is not None and k == missing_idx:
                continue
            ang = k * (2.0 * np.pi / 12.0)
            px = int(round(200 + 76.0 * np.cos(ang)))
            py = int(round(200 + 76.0 * np.sin(ang)))
            cv2.circle(m, (px, py), 10, 255, -1)
        return m > 0

    ad_wheel = _wheel_12(None)
    br_wheel = _wheel_12(missing_idx=5)
    ad_rgb_w = np.full((AH, AW, 3), (27, 42, 74), dtype=np.uint8)
    ad_rgb_w[ad_wheel] = (229, 180, 75)
    svg_w = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base" fill="#1B2A4A"><path d="{d_base}"/></g>'
        f'<g id="L01_Gold_Wheel" fill="#E5B44B"><path d="{_d(br_wheel)}"/></g>'
        "</svg>"
    )
    res_w = audit_hero_object_guarantee(
        svg_w, w_mm, h_mm, ad_rgb_w,
        {"layer_roles": [{"z_idx": 0, "swatch_hex": "#1B2A4A"}, {"z_idx": 1, "swatch_hex": "#E5B44B"}],
         "focal_heroes": [{"name": "holiday_wheel_medallion", "target_z_idx": 1, "mask": ad_wheel}]},
        mode="shadowbox_framed",
    )
    assert res_w["passed"] is False and any(
        d.get("code") == "SEVERE_BROKEN_MOTIF_SYMMETRY" for d in (res_w.get("severe_defects") or [])
    ), f"12-spoke wheel missing 1 nub escaped SEVERE_BROKEN_MOTIF_SYMMETRY: {res_w}"

    # 20B (§12-C): focal_heroes marks ONLY outer Crimson bauble disks (L01), while multi-piece L02 Gold holds
    # 3 internal radial rosettes and 1 rosette drops a petal -> MUST trigger SEVERE_BROKEN_MOTIF_SYMMETRY on L02!
    def _rosette(cx: int, cy: int, drop_petal: Optional[int] = None) -> np.ndarray:
        m = np.zeros((AH, AW), dtype=np.uint8)
        cv2.circle(m, (cx, cy), 14, 255, -1)
        for k in range(6):
            if drop_petal is not None and k == drop_petal:
                continue
            ang = k * (2.0 * np.pi / 6.0)
            px = int(round(cx + 22.0 * np.cos(ang)))
            py = int(round(cy + 22.0 * np.sin(ang)))
            cv2.ellipse(m, (px, py), (12, 6), float(np.degrees(ang)), 0, 360, 255, -1)
        return m > 0

    b_centers = [(90, 200), (200, 200), (310, 200)]
    bauble_disks = []
    for bx, by in b_centers:
        dm = np.zeros((AH, AW), dtype=np.uint8)
        cv2.circle(dm, (bx, by), 44, 255, -1)
        bauble_disks.append(dm > 0)
    ad_rosettes = _rosette(90, 200) | _rosette(200, 200) | _rosette(310, 200)
    svg_rosettes = _rosette(90, 200) | _rosette(200, 200, drop_petal=2) | _rosette(310, 200)
    all_disks = bauble_disks[0] | bauble_disks[1] | bauble_disks[2]
    ad_rgb_b = np.full((AH, AW, 3), (27, 42, 74), dtype=np.uint8)
    ad_rgb_b[all_disks] = (200, 35, 44)
    ad_rgb_b[ad_rosettes] = (229, 180, 75)
    svg_baubles = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base" fill="#1B2A4A"><path d="{d_base}"/></g>'
        f'<g id="L01_Crimson_Baubles" fill="#C8232C"><path d="{_d(all_disks)}"/></g>'
        f'<g id="L02_Gold_Rosettes" fill="#E5B44B"><path d="{_d(svg_rosettes)}"/></g>'
        "</svg>"
    )
    res_b = audit_hero_object_guarantee(
        svg_baubles, w_mm, h_mm, ad_rgb_b,
        {"layer_roles": [
            {"z_idx": 0, "swatch_hex": "#1B2A4A"},
            {"z_idx": 1, "swatch_hex": "#C8232C"},
            {"z_idx": 2, "swatch_hex": "#E5B44B"},
        ],
         "focal_heroes": [
            {"name": "left_bauble", "role": "ornament", "target_z_idx": 1, "mask": bauble_disks[0]},
            {"name": "center_bauble", "role": "ornament", "target_z_idx": 1, "mask": bauble_disks[1]},
            {"name": "right_bauble", "role": "ornament", "target_z_idx": 1, "mask": bauble_disks[2]},
        ]},
        mode="shadowbox_framed",
    )
    assert res_b["passed"] is False and any(
        d.get("code") == "SEVERE_BROKEN_MOTIF_SYMMETRY" and d.get("layer_idx") == 2
        for d in (res_b.get("severe_defects") or [])
    ), f"Damaged L02 internal bauble rosette escaped §12-C check: {res_b}"

    # 20C: Mixed hero roles (`rosette` before `standing_wolf`) -> hero_role does NOT leak onto standing_wolf -> wolf passes!
    wolf_m = np.zeros((AH, AW), dtype=np.uint8)
    cv2.ellipse(wolf_m, (265, 225), (58, 36), 0, 0, 360, 255, -1)
    cv2.circle(wolf_m, (315, 165), 22, 255, -1)
    cv2.ellipse(wolf_m, (205, 240), (30, 10), -25, 0, 360, 255, -1)
    wolf_b = wolf_m > 0
    small_ros = _rosette(90, 120)
    ad_mix = np.full((AH, AW, 3), (246, 241, 227), dtype=np.uint8)
    ad_mix[small_ros] = (229, 180, 75)
    ad_mix[wolf_b] = (27, 42, 74)
    svg_mix = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Moon" fill="#F6F1E3"><path d="{d_base}"/></g>'
        f'<g id="L01_Gold_Rosette" fill="#E5B44B"><path d="{_d(small_ros)}"/></g>'
        f'<g id="L02_Standing_Wolf" fill="#1B2A4A"><path d="{_d(wolf_b)}"/></g>'
        "</svg>"
    )
    res_mix = audit_hero_object_guarantee(
        svg_mix, w_mm, h_mm, ad_mix,
        {"layer_roles": [
            {"z_idx": 0, "swatch_hex": "#F6F1E3"},
            {"z_idx": 1, "swatch_hex": "#E5B44B"},
            {"z_idx": 2, "swatch_hex": "#1B2A4A"},
        ],
         "focal_heroes": [
            {"name": "top_badge", "role": "rosette", "target_z_idx": 1, "mask": small_ros},
            {"name": "standing_wolf", "role": "animal_silhouette", "target_z_idx": 2, "mask": wolf_b},
        ]},
        mode="shadowbox_framed",
    )
    assert res_mix["passed"] is True, f"standing_wolf mixed-role check failed: {res_mix}"
    wolf_rep = [h for h in res_mix["heroes"] if h["name"] == "standing_wolf"][0]
    assert wolf_rep["symmetry_type"] == "none"

    print("[PASS] Test 20 Challenger 12-spoke wheel, L02 bauble rosette §12-C & wolf exemption verified")


def test_21_layers_resume_peeler_meta_bbox_recovery() -> None:
    """Test 21: resume_from='layers' (no live peeler masks) uses peeler_meta.hero_summaries over stale focal_heroes."""
    from vendor.py.hero_typography_audit import _merge_hero_declarations, audit_hero_object_guarantee

    plan_with_peeler = {
        "focal_heroes": [
            {"name": "right_tiered_bauble", "target_z_idx": 1, "bbox_1000": [390, 568, 643, 711]},
        ],
        "peeler_meta": {
            "hero_summaries": [
                {"name": "right_tiered_bauble", "target_z_idx": 1, "bbox_1000": [401, 602, 720, 929]},
            ],
        },
    }
    merged_no_mask = _merge_hero_declarations(plan_with_peeler["focal_heroes"], plan_with_peeler)
    assert len(merged_no_mask) == 1
    assert merged_no_mask[0]["bbox_1000"] == [401, 602, 720, 929], merged_no_mask

    # Explicit live mask from peeler_result must remain authoritative
    dummy_mask = np.ones((8, 8), dtype=bool)
    merged_with_mask = _merge_hero_declarations(
        [{"name": "right_tiered_bauble", "target_z_idx": 1, "bbox_1000": [390, 568, 643, 711], "mask": dummy_mask}],
        plan_with_peeler,
    )
    assert merged_with_mask[0].get("mask") is dummy_mask
    assert merged_with_mask[0]["bbox_1000"] == [390, 568, 643, 711]

    # Verify on certified R3 projects/hol_20_merry_christmas_b_102205 (simulating resume_from='layers')
    p20 = ROOT / "projects" / "hol_20_merry_christmas_b_102205"
    if (p20 / "cricut_joy_xtra.svg").exists() and (p20 / "adapted.png").exists():
        m20 = json.loads((p20 / "manifest.json").read_text(encoding="utf-8"))
        ap20 = json.loads((p20 / "adaptation_plan.json").read_text(encoding="utf-8"))
        ad20 = cv2.cvtColor(cv2.imread(str(p20 / "adapted.png")), cv2.COLOR_BGR2RGB)
        res20 = audit_hero_object_guarantee(
            (p20 / "cricut_joy_xtra.svg").read_text(encoding="utf-8"),
            float(m20["compiled_w_mm"]),
            float(m20["compiled_h_mm"]),
            ad20,
            ap20,
            focal_heroes=None,
            mode=m20["spec"]["mode"],
        )
        assert res20["passed"] is True, f"hol_20_102205 should pass under peeler_meta recovery: {res20}"
        r_bauble = [h for h in res20["heroes"] if h["name"] == "right_tiered_bauble"][0]
        assert r_bauble["largest_cc_share"] >= 0.90 and r_bauble["iou"] >= 0.85, r_bauble

    # Broken project must still fail Gate 11
    p_bad = ROOT / "projects" / "hol_20_merry_christmas_b_ba0f7a"
    if (p_bad / "cricut_joy_xtra.svg").exists() and (p_bad / "adapted.png").exists():
        mb = json.loads((p_bad / "manifest.json").read_text(encoding="utf-8"))
        apb = json.loads((p_bad / "adaptation_plan.json").read_text(encoding="utf-8"))
        adb = cv2.cvtColor(cv2.imread(str(p_bad / "adapted.png")), cv2.COLOR_BGR2RGB)
        res_bad = audit_hero_object_guarantee(
            (p_bad / "cricut_joy_xtra.svg").read_text(encoding="utf-8"),
            float(mb["compiled_w_mm"]),
            float(mb["compiled_h_mm"]),
            adb,
            apb,
            focal_heroes=None,
            mode=mb["spec"]["mode"],
        )
        assert res_bad["passed"] is False, "Broken hol_20_ba0f7a must continue to fail Gate 11"

    print("[PASS] Test 21 resume_from='layers' peeler_meta.hero_summaries bbox recovery verified")


def test_22_monochromatic_terrain_color_collapse_waiver_and_ssb_derivation() -> None:
    """Test 22: Monochromatic snow/terrain & low-tonal-spread regions don't trip Check C, while multi-part heroes do; _derive_sub_stack_bondings_from_meta works."""
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee
    from syncs.studio_syncs import _derive_sub_stack_bondings_from_meta

    w_mm, h_mm = 120.0, 120.0
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0_mm: float, y0_mm: float, x1_mm: float, y1_mm: float) -> str:
        x0, y0, x1, y1 = x0_mm * s_pt, y0_mm * s_pt, x1_mm * s_pt, y1_mm * s_pt
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    # A. Snow drift with two subtle off-white/blush tints (ΔE ~ 14) where 98.5% is consolidated onto #F6F1E3
    svg_snow = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.3f}mm" height="{h_mm:.3f}mm" viewBox="0 0 {vw:.3f} {vh:.3f}">'
        f'<g id="L00_Base_Navy" fill="#1B2A4A"><path d="{_rect(0, 0, w_mm, h_mm)}"/></g>'
        f'<g id="L01_Foam_Snow_Drift" fill="#F6F1E3"><path d="{_rect(5, 70, 115, 115)}"/></g>'
        f'<g id="L02_FlatGlue_Snow_Shadow" fill="#F5D9DE"><path d="{_rect(5, 110, 20, 115)}"/></g>'
        "</svg>"
    )
    ad_snow = np.full((480, 480, 3), (27, 42, 74), dtype=np.uint8)
    ad_snow[280:370, 20:460] = (246, 241, 227)  # #F6F1E3 Warm Ivory
    ad_snow[370:460, 20:460] = (245, 217, 222)  # #F5D9DE Petal Blush (ΔE ~ 14)
    plan_snow = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#1B2A4A"},
            {"z_idx": 1, "swatch_hex": "#F6F1E3"},
            {"z_idx": 2, "swatch_hex": "#F5D9DE"},
        ],
        "focal_heroes": [{"name": "foreground_glitter_snow_drift", "role": "snow_drift", "target_z_idx": 1, "bbox_1000": [583, 42, 958, 958]}],
    }
    res_snow = audit_hero_object_guarantee(svg_snow, w_mm, h_mm, ad_snow, plan_snow, mode="shadowbox_framed")
    assert res_snow["passed"] is True, f"Snow drift falsely flagged: {res_snow}"

    # B. Multi-part hero (Crimson + Honey Gold, ΔE >> 16) collapsing onto 1 color MUST still fail Check C
    svg_bauble = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.3f}mm" height="{h_mm:.3f}mm" viewBox="0 0 {vw:.3f} {vh:.3f}">'
        f'<g id="L00_Base_Navy" fill="#1B2A4A"><path d="{_rect(0, 0, w_mm, h_mm)}"/></g>'
        f'<g id="L01_Foam_Crimson" fill="#C8232C"><path d="{_rect(30, 30, 90, 90)}"/></g>'
        "</svg>"
    )
    ad_bauble = np.full((480, 480, 3), (27, 42, 74), dtype=np.uint8)
    ad_bauble[120:240, 120:360] = (200, 35, 44)   # Crimson
    ad_bauble[240:360, 120:360] = (229, 180, 75)  # Honey Gold
    plan_bauble = {
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#1B2A4A"},
            {"z_idx": 1, "swatch_hex": "#C8232C"},
            {"z_idx": 2, "swatch_hex": "#E5B44B"},
        ],
        "focal_heroes": [{"name": "ornate_holiday_bauble", "role": "focal_ornament", "target_z_idx": 1, "bbox_1000": [250, 250, 750, 750]}],
    }
    res_bauble = audit_hero_object_guarantee(svg_bauble, w_mm, h_mm, ad_bauble, plan_bauble, mode="shadowbox_framed")
    assert res_bauble["passed"] is False
    assert any(d["code"] == "SEVERE_HERO_COLOR_COLLAPSE" for d in res_bauble["severe_defects"]), res_bauble

    # C. _derive_sub_stack_bondings_from_meta derivation
    ssb = _derive_sub_stack_bondings_from_meta(
        [{"bonding": "BASE_SHEET"}, {"sub_stack_bonding": "ADHESIVE_SHEET"}, {"sub_stack_bonding": "FOAM_SPACER"}],
        3,
    )
    assert ssb == ["BASE", "ADHESIVE_SHEET", "FOAM_SPACER"], ssb

    print("[PASS] Test 22 monochromatic terrain Check C waiver & sub_stack_bondings derivation verified")


def main() -> None:
    tests = [
        test_1_legacy_broken_svgs_on_disk,
        test_2_new_stencil_cutout_plaques,
        test_3_negative_severe_defect_triggers,
        test_4_server_readiness_guard,
        test_5_syncs_and_instructions_wiring,
        test_6_orchestrator_adjust_layer_guard_and_gate11_midground_overlap,
        test_7_shifted_svg_hero_index_and_contracts_section9_1,
        test_8_faithful_cutout_revealed_cardstock_and_true_collapse,
        test_9_multilayer_hero_local_bg_z_and_rim_contrast,
        test_10_diecut_alignment_and_outer_hd95,
        test_11_multicolor_bauble_and_unintended_burial,
        test_12_snapshot_restore_disk_parity,
        test_13_filigree_top_frame_bezel_detection,
        test_14_rebuild_hybrid_propagates_pinned_tail,
        test_15_shadowbox_pinned_tail_frame_rim_and_checks,
        test_16_studio_syncs_decompose_preserves_pinned_tail,
        test_17_check_b_rim_contrast_excludes_z0_cutout_self_comparison,
        test_18_selective_unoccluded_per_layer_symmetry_audit,
        test_19_expressive_fonts_script_bold_and_applique_letters,
        test_20_challenger_12fold_wheel_submotif_rosette_and_wolf_exemption,
        test_21_layers_resume_peeler_meta_bbox_recovery,
        test_22_monochromatic_terrain_color_collapse_waiver_and_ssb_derivation,
    ]
    for fn in tests:
        fn()
    print(f"\nALL HERO & TYPOGRAPHY GATE REGRESSION TESTS PASSED ({len(tests)}/{len(tests)})!")


if __name__ == "__main__":
    main()
