"""Deterministic-seeded continuous property-based and adversarial fuzz suite for VibeCut Cardstock Studio."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concepts import (
    assembly_guide,
    cricut_exporter,
    layer_stack,
    mat_frame,
    peel_integrity,
    prompt_brief,
    quality_gate,
)
from contracts import (
    ALLOWED_ARTIFACT_FILES,
    CARDSTOCK_72_SWATCHES,
    CraftSpec,
    DEFAULT_ZONE_FOAM_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    LayerStackMetadata,
    MAX_CUSTOM_PALETTE_COLORS,
    MAX_CUSTOM_TEXT_LEN,
    MAX_LAYERS,
    MAX_PROMPT_LEN,
    MAX_STACK_HEIGHT_MM,
    MIN_LAYERS,
    SCALE_ERR_MAX_MM,
    SevereQualityDefectError,
    VALID_ADAPTATION_LATITUDES,
    VALID_FILIGREE,
    VALID_FONT_STYLES,
    VALID_FRAMES,
    VALID_LETTERING_MODES,
    VALID_MODES,
    VALID_PACKS,
    VALID_PAPER_FINISHES,
    VALID_STYLE_PROFILES,
    VALID_SUB_STACK_BONDINGS,
    clamp_diecut_bounds,
    expected_text_component_spec,
    normalize_custom_palette,
    normalize_hex_color,
    normalize_layer_color_overrides,
    normalize_palette_finishes,
    normalize_paper_finish,
    parse_limited_palette_and_finishes,
    read_svg_compiled_dims_mm,
    snap_to_joy_xtra_pen_hex,
    validate_and_normalize_spec,
)
from engine.editor import apply_followup_edit, recolor_project_layers, reconvert_project, resume_project
from engine.pipeline import generate_project
from engine.store import cleanup_stale_stages, json_safe, load_manifest, persist_project
from mcp_server import vibecut_mcp
from qa.wasm_runner import run_wasm_single
from server import app as server_app
from syncs.studio_syncs import STUDIO_BUS
from vendor.py.peel_integrity_hardener import heal_local_motif_symmetry

CURATED_6_FONTS: Tuple[str, ...] = (
    "classic_serif",
    "storybook_display",
    "retro_rounded",
    "art_deco",
    "script_bold",
    "clean_sans",
)

ALL_72_HEXES: Tuple[str, ...] = tuple(hx.upper() for _, hx in CARDSTOCK_72_SWATCHES)

_BAD_SVG_NUM_RE = re.compile(r"\b(?:nan|inf|-inf|infinity|-infinity)\b", re.IGNORECASE)


@dataclass
class FuzzFailure:
    """Single reproducible failure record captured during a fuzz campaign."""

    domain: str
    case_id: str
    seed: int
    detail: str


@dataclass
class DomainStats:
    """Aggregated execution telemetry for one fuzz domain."""

    domain: str
    cases_executed: int = 0
    elapsed_s: float = 0.0
    max_case_s: float = 0.0
    max_case_id: str = ""
    failures: List[FuzzFailure] = field(default_factory=list)

    def record(self, case_id: str, dt_s: float) -> None:
        self.cases_executed += 1
        if dt_s > self.max_case_s:
            self.max_case_s = dt_s
            self.max_case_id = case_id


def _strict_json_loads(raw_text: str) -> Any:
    """Parse JSON while strictly rejecting non-RFC-8259 bare NaN / Infinity tokens."""

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {tok!r} emitted")

    return json.loads(raw_text, parse_constant=_reject_const)


def _assert_valid_svg_xml_and_coords(svg_text: str, label: str) -> ET.Element:
    """Verify compiled SVG is well-formed XML with finite viewBox/dimensions and zero NaN/Inf path tokens."""
    assert svg_text and svg_text.strip(), f"{label}: empty SVG output"
    root = ET.fromstring(svg_text)
    vb = root.attrib.get("viewBox", "")
    vb_parts = [float(x) for x in vb.replace(",", " ").split() if x.strip()]
    assert len(vb_parts) == 4 and all(math.isfinite(v) for v in vb_parts), f"{label}: bad viewBox={vb!r}"
    assert vb_parts[2] > 0.0 and vb_parts[3] > 0.0, f"{label}: non-positive viewBox={vb!r}"
    for el in root.iter():
        d_val = el.attrib.get("d")
        if d_val:
            assert not _BAD_SVG_NUM_RE.search(d_val), f"{label}: NaN/Inf in path d={d_val[:140]!r}"
        for attr_k, attr_v in el.attrib.items():
            if attr_k in ("width", "height", "stroke-width"):
                assert not _BAD_SVG_NUM_RE.search(attr_v), f"{label}: NaN/Inf in {attr_k}={attr_v!r}"
    return root


def _make_clean_seed_png(path: Path, rng: random.Random) -> np.ndarray:
    """Synthesize a clean multi-plane flat-gouache RGB source image suitable for fast deterministic builds."""
    im = Image.new("RGB", (320, 420), (27, 42, 74))
    draw = ImageDraw.Draw(im)
    # Moon / sun
    mx = rng.randint(110, 210)
    draw.ellipse([mx - 58, 44, mx + 58, 160], fill=(246, 241, 227))
    # Midground mountain
    draw.polygon([(0, 270), (110, 175), (225, 220), (320, 185), (320, 420), (0, 420)], fill=(43, 110, 125))
    # Bold center pine tree
    draw.polygon([(160, 115), (78, 320), (242, 320)], fill=(29, 115, 68))
    draw.rectangle([140, 310, 180, 372], fill=(78, 43, 24))
    # Foreground hill
    draw.rectangle([0, 352, 320, 420], fill=(27, 67, 44))
    im.save(path, format="PNG")
    return np.asarray(im, dtype=np.uint8)


# ===========================================================================
# DOMAIN 1: CraftSpec, Chat Router, FastAPI & MCP JSON-RPC Boundary Fuzzing
# ===========================================================================

ADVERSARIAL_PROMPTS: Tuple[str, ...] = (
    "",
    "   \t\r\n  ",
    "A",
    "!",
    "!!! ??? ... --- ''' \"\"\" &&&",
    "X" * MAX_PROMPT_LEN,
    "Y" * (MAX_PROMPT_LEN + 1),
    "Z" * 4000,
    "W" * 10000,
    "Cozy cabin e\u0301\u0308\u0327\u0300\u0302" * 25,
    "🎄🦌✨🎁 Cozy holiday hearth shadowbox ❄️⛄",
    "مرحبا بالعالم فانوس رمضان שלום עולם חנוכה",
    "Zero\u200bwidth\u200djoiner\ufeffpine\u2060forest 👨‍👩‍👧‍👦",
    "<script>alert('xss')</script> & \" ' ; DROP TABLE projects;-- <![CDATA[test]]>",
    "pine\x00tree\x00null\x00bytes",
    'cake topper "🎄🎂✨"',
    'cake topper "' + ("HAPPY " * 12) + '"',
    'shadowbox with banner text "A & B <3!"',
    "using only glitter red, forest green, and sparkling white cardstock",
    "using only #C8232C, #c8232c, and #C8232C",
    "using only metallic gold",
    'Make a 9999x9999 inch shadowbox with 99999 layers and "HELLO!"',
    "0x0 inch 0 layers -5 layers NaN mm",
)

TRAVERSAL_IDS: Tuple[str, ...] = (
    "../etc/passwd",
    "..%2f..%2fetc%2fpasswd",
    "%2e%2e/%2e%2e/secret",
    "..\\..\\windows\\win.ini",
    "proj_null\x00byte",
    "._gen_stage_99999_escape",
    "_edit_stage_deadbeef",
    ".locks",
    "..",
    ".",
    "ab",
    "a" * 80,
    "PROJ_UPPERCASE_MISMATCH",
    "proj valid spaces",
    "proj/slash/inside",
)

ADVERSARIAL_SCALARS: Tuple[Any, ...] = (
    None,
    True,
    False,
    0,
    -1,
    -999.9,
    0.0,
    1e-9,
    24.99,
    25.0,
    208.13,
    208.14,
    271.63,
    271.64,
    1e9,
    1e309,
    float("nan"),
    float("inf"),
    float("-inf"),
    "nan",
    "Infinity",
    "-Infinity",
    "not_a_number",
    [],
    {},
    [1, 2],
)


def _seed_project_bundle(
    *,
    img_rgb: np.ndarray,
    spec: CraftSpec,
    projects_dir: Path,
    project_id: str,
    fast_seed: bool = False,
) -> None:
    """Seed a CriCanvas.wasm-certified project bundle (fast single-pass STUDIO_BUS for --quick, full orchestrator for --soak)."""
    if not fast_seed:
        generate_project(
            img_rgb=img_rgb,
            spec=spec,
            projects_dir=projects_dir,
            wasm_audit_fn=run_wasm_single,
            project_id=project_id,
        )
        return
    norm_spec = validate_and_normalize_spec(spec)
    pdir = projects_dir / project_id
    pdir.mkdir(parents=True, exist_ok=True)
    ctx: Dict[str, Any] = {
        "project_id": project_id,
        "project_dir": str(pdir),
        "spec": norm_spec,
        "img_rgb": img_rgb,
        "source_kind": "rgb",
        "source_payload": img_rgb,
        "wasm_audit_fn": run_wasm_single,
        "api_key": None,
        "iterative_notes": norm_spec.adaptation_notes,
        "patch_pass": 0,
        "cut_time_pass": 0,
    }
    STUDIO_BUS.run("Studio.generate_requested", ctx)
    Image.fromarray(ctx["img_rgb"]).save(pdir / "source.png")
    persist_project(pdir, project_id, 1, ctx["spec"], [], ctx)


def _assert_deterministic_bug_regressions(seed_pid: str) -> None:
    """Lock in deterministic regression assertions for every bug uncovered during adversarial fuzzing."""
    # Bug #1: palette_locked=True with None/empty custom_palette must raise ValueError in validate_and_normalize_spec
    for bad_pal in (None, []):
        got_ve = False
        try:
            validate_and_normalize_spec(CraftSpec(prompt="Pine forest", palette_locked=True, custom_palette=bad_pal))
        except ValueError:
            got_ve = True
        assert got_ve, f"Bug #1 regression: palette_locked=True with custom_palette={bad_pal!r} did not raise ValueError"

    # Bug #2: CraftSpec.from_dict must raise ValueError (not TypeError/OverflowError) on None/bool/list/NaN/Inf scalars
    for bad_k, bad_v in (("w_mm", None), ("max_layers", None), ("max_layers", True), ("zone_foam_mm", [1]), ("w_mm", float("inf"))):
        got_ve = False
        try:
            CraftSpec.from_dict({"prompt": "Pine", bad_k: bad_v})
        except ValueError:
            got_ve = True
        assert got_ve, f"Bug #2 regression: CraftSpec.from_dict({bad_k}={bad_v!r}) did not raise ValueError"

    # Bug #3: PromptBrief.parse_user_prompt on die-cut emoji or >40-char quotes must not poison custom_text
    p_emoji = prompt_brief.parse_user_prompt('cake topper "🎄🎂✨"')
    assert not p_emoji.get("custom_text"), f"Bug #3 regression: emoji quote leaked into custom_text: {p_emoji}"
    p_long = prompt_brief.parse_user_prompt('cake topper "' + ("VERY LONG GREETING " * 4) + '"')
    assert not p_long.get("custom_text"), f"Bug #3 regression: >40-char quote leaked into custom_text: {p_long}"

    # Bug #4: FastAPI /api/chat/turn, /api/projects/stage, /api/projects/{id}/resume never return 500 on malformed specs/quotes
    with TestClient(server_app.app, raise_server_exceptions=False) as client:
        r_emoji = client.post("/api/chat/turn", json={"message": 'cake topper "🎄🎂✨"'})
        assert r_emoji.status_code == 200 and not r_emoji.json().get("draft_spec", {}).get("custom_text"), (
            f"Bug #4a regression: emoji quote chat_turn returned HTTP {r_emoji.status_code}: {r_emoji.text[:160]}"
        )
        for route, payload in (
            ("/api/chat/turn", {"message": "hello", "draft_spec": {"w_mm": None, "max_layers": True}}),
            ("/api/projects/stage", {"stage": "source", "spec": {"w_mm": None}}),
            (f"/api/projects/{seed_pid}/resume", {"resume_from": "layers", "spec_updates": {"w_mm": None}}),
        ):
            r = client.post(route, json=payload)
            assert 400 <= r.status_code < 500, f"Bug #4b regression: {route} returned HTTP {r.status_code}: {r.text[:160]}"

    # Bug #5: engine.store.json_safe & MCP >1 MiB error echo + NaN/Inf visual audit + port=None handling
    cleaned = json_safe({"nan": float("nan"), "inf": float("inf"), "arr": np.array([1.0, float("nan")])})
    assert cleaned["nan"] is None and cleaned["inf"] is None and cleaned["arr"] == [1.0, None]
    huge_s = "Z" * 1_300_000
    for msg in (
        {"jsonrpc": "2.0", "id": 91, "method": "tools/call", "params": {"name": "vibecut_create_or_update_draft", "arguments": {"project_id": huge_s}}},
        {"jsonrpc": "2.0", "id": 92, "method": "tools/call", "params": {"name": "vibecut_export_or_send_cricut", "arguments": {"action": "send_to_design_space", "project_id": seed_pid, "port": None}}},
        {"jsonrpc": "2.0", "id": 93, "method": "tools/call", "params": {"name": "vibecut_submit_visual_audit", "arguments": {"project_id": seed_pid, "blind_eye": {"visual_craft_score": float("nan")}}}},
    ):
        resp = vibecut_mcp.handle_jsonrpc_message(msg)
        assert resp is not None and "result" in resp
        enc = json.dumps(resp["result"], separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        assert len(enc) <= vibecut_mcp.MAX_CALL_TOOL_RESULT_BYTES

    # Bug #6: Contraction apostrophes in script_bold stencil ("Let's Go!") & glitter applique ("Baby's 1st?")
    m_sb, c_sb, b_sb = _make_typo_base_stack(127.0, 177.8, ppm=5.0, framed=True)
    res_lets = layer_stack.weld_banner(
        m_sb, c_sb, b_sb, 5.0, 127.0, 177.8, "Let's Go!",
        mode="shadowbox_framed", frame_shape="arch", pad_px=25,
        font_style="script_bold", lettering_mode="stencil_cutout",
    )
    assert quality_gate.count_layer_pieces(res_lets["masks"][res_lets["text_layer_idx"]]) == 1
    m_dc, c_dc, b_dc = _make_typo_base_stack(127.0, 127.0, ppm=5.0, framed=False)
    res_baby = layer_stack.weld_banner(
        m_dc, c_dc, b_dc, 5.0, 127.0, 127.0, "Baby's 1st?",
        max_w_mm=JOY_XTRA_MAX_W_MM, max_h_mm=JOY_XTRA_MAX_H_MM,
        mode="diecut_cake_topper", font_style="clean_sans",
        lettering_mode="applique_letters", allow_multipiece_applique=True,
        palette_finishes={hx: "glitter" for hx in ALL_72_HEXES},
    )
    assert int(res_baby["expected_text_outer_cc"]) >= 9

    # Bug #7: Double-quote '"HI!"' twin ticks must not fuse and single-piece stencil SVG must keep outer_cc == 1
    res_q = layer_stack.weld_banner(
        m_dc, c_dc, b_dc, 5.0, 127.0, 127.0, '"HI!"',
        max_w_mm=JOY_XTRA_MAX_W_MM, max_h_mm=JOY_XTRA_MAX_H_MM,
        mode="diecut_cake_topper", font_style="clean_sans",
        lettering_mode="stencil_cutout",
        palette_finishes={hx: "glitter" for hx in ALL_72_HEXES},
    )
    assert int(res_q["expected_text_apertures"]) >= 8, (
        f"Bug #7 regression: double-quote '\"HI!\"' twin ticks fused: apertures={res_q['expected_text_apertures']}"
    )

    # Bug #8: Die-cut ribbon expansion without L01 co-backplate ('Hello, World!' glitter) & Gate 12 '?' hook/dot ratio
    res_hw = layer_stack.weld_banner(
        m_dc, c_dc, b_dc, 5.0, 127.0, 127.0, "Hello, World!",
        max_w_mm=JOY_XTRA_MAX_W_MM, max_h_mm=JOY_XTRA_MAX_H_MM,
        mode="diecut_ornament", font_style="storybook_display",
        lettering_mode="stencil_cutout",
        palette_finishes={hx: "glitter" for hx in ALL_72_HEXES},
    )
    assert quality_gate.count_layer_pieces(res_hw["masks"][res_hw["text_layer_idx"]]) == 1
    svg_q_probe = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="80mm" height="100mm" viewBox="0 0 80 100">'
        '<g id="L00_Base"><path fill="#1B2A4A" d="M 0 0 L 80 0 L 80 100 L 0 100 Z"/></g>'
        '<g id="L01_FlatGlue_Banner_Stencil_Text"><path fill="#FAF7F0" fill-rule="evenodd" '
        'd="M 10 70 L 75 70 L 75 95 L 10 95 Z '
        'M 65.0 82.65 L 68.0 82.65 L 68.0 85.35 L 66.2 85.35 L 66.2 84.1 L 65.0 84.1 Z '
        'M 65.6 87.0 L 67.8 87.0 L 67.8 89.2 L 65.6 89.2 Z"/></g></svg>'
    )
    g12_q = quality_gate.audit_typography_punctuation_integrity(
        "?", [], svg_q_probe, 80.0, 100.0, text_layer_idx=1, text_style="stencil_cutout"
    )
    assert g12_q["passed"] and not g12_q["dot_pairs_missing"], f"Bug #8b Gate 12 '?' dot false negative: {g12_q}"

    # Bug #9: Framed contour_relief 16-layer Z-stack must not double-count 0.05mm adhesive or exceed 9.0mm rabbet
    m16 = [np.ones((160, 160), dtype=bool) for _ in range(16)]
    for li_z in range(1, 16):
        m16[li_z][24:-24, 24:-24] = False
    ssb16 = ["FLAT_GLUE"] + ["FOAM_SPACER" if (i % 3 == 1) else "ADHESIVE_SHEET" for i in range(1, 16)]
    b16 = ["BASE_SHEET"] + ["FOAM_TAPE" if s == "FOAM_SPACER" else "FLAT_GLUE" for s in ssb16[1:]]
    c16 = [ALL_72_HEXES[i] for i in range(16)]
    pls16, _, _, _, _ = assembly_guide.plan_foam(
        m16, c16, b16, 2.0, has_frame=True, style_profile="contour_relief", zone_foam_mm=1.20, sub_stack_bondings=ssb16
    )
    assert abs(float(pls16[2]["layer_thickness_mm"]) - 0.28) < 1e-3, f"Bug #9a double-counted adhesive: {pls16[2]}"
    tot_h16, z_enf16 = quality_gate._compute_total_stack_height_mm(
        16, pls16, ssb16, None, c16, None, 1.20, "contour_relief"
    )
    assert z_enf16 and tot_h16 <= MAX_STACK_HEIGHT_MM + 1e-6, f"Bug #9b framed Z-height {tot_h16} > {MAX_STACK_HEIGHT_MM}"


def run_domain_1_boundary_fuzz(
    seed: int,
    target_cases: int,
    *,
    stop_on_first: bool = False,
    fast_seed: bool = False,
) -> DomainStats:
    """Fuzz CraftSpec contracts, NL parsers, FastAPI TestClient routes, and MCP JSON-RPC handlers/stdio."""
    stats = DomainStats(domain="Domain1_Contracts_API_MCP")
    rng = random.Random(seed ^ 0xD101)
    t_domain = time.perf_counter()

    def _fail(case_id: str, msg: str) -> None:
        stats.failures.append(FuzzFailure(stats.domain, case_id, seed, msg))
        if stop_on_first:
            raise AssertionError(f"[{stats.domain}:{case_id}] {msg}")

    with tempfile.TemporaryDirectory(prefix="vibecut_fuzz_d1_") as td:
        tmp = Path(td)
        iso_projects = tmp / "projects"
        iso_data = tmp / "mcp_data"
        iso_staging = tmp / "staging"
        iso_projects.mkdir(parents=True, exist_ok=True)
        iso_data.mkdir(parents=True, exist_ok=True)
        iso_staging.mkdir(parents=True, exist_ok=True)

        orig_srv_projects = server_app.PROJECTS_DIR
        orig_srv_staging = server_app.CRICUT_STAGING_ROOT
        orig_mcp_projects = vibecut_mcp.PROJECTS_DIR
        orig_mcp_data = vibecut_mcp.DATA_DIR
        orig_mcp_staging = vibecut_mcp.CRICUT_STAGING_ROOT
        orig_gemini_key = os.environ.pop("GEMINI_API_KEY", None)
        orig_google_key = os.environ.pop("GOOGLE_API_KEY", None)

        server_app.PROJECTS_DIR = iso_projects
        server_app.CRICUT_STAGING_ROOT = iso_staging
        vibecut_mcp.PROJECTS_DIR = iso_projects
        vibecut_mcp.DATA_DIR = iso_data
        vibecut_mcp.CRICUT_STAGING_ROOT = iso_staging

        try:
            # Seed one real built project so project-bound endpoints & MCP tools exercise live manifests too
            seed_png = tmp / "seed_art.png"
            seed_rgb = _make_clean_seed_png(seed_png, rng)
            seed_pid = "fuzz_seed_proj01"
            _seed_project_bundle(
                img_rgb=seed_rgb,
                spec=CraftSpec(
                    prompt="Cozy pine forest under ivory moon",
                    mode="shadowbox_framed",
                    w_mm=127.0,
                    h_mm=177.8,
                    max_layers=7,
                    converter_id="v8_peel_hardened",
                    use_semantic_adaptation=False,
                    swarm_personas=1,
                    max_orchestration_rounds=1,
                ),
                projects_dir=iso_projects,
                project_id=seed_pid,
                fast_seed=fast_seed,
            )

            # ------------------------------------------------------------------
            # 1.0 Explicit Deterministic Bug-Fix Regressions
            # ------------------------------------------------------------------
            t0 = time.perf_counter()
            try:
                _assert_deterministic_bug_regressions(seed_pid)
            except Exception as exc:
                _fail("deterministic_bug_regressions", f"{type(exc).__name__}: {exc}")
            stats.record("deterministic_bug_regressions", time.perf_counter() - t0)

            # ------------------------------------------------------------------
            # 1A. Full 5 modes x 2 style_profiles x 6 fonts x 2 lettering_modes
            #     + 4 frames x 4 filigrees + palette_locked 1..16 swatches
            # ------------------------------------------------------------------
            combo_idx = 0
            for mode in VALID_MODES:
                for style_prof in VALID_STYLE_PROFILES:
                    for font_fam in CURATED_6_FONTS:
                        for let_mode in VALID_LETTERING_MODES:
                            if stats.cases_executed >= target_cases and target_cases < 250:
                                break
                            t0 = time.perf_counter()
                            cid = f"matrix_{combo_idx:03d}_{mode}_{style_prof}_{font_fam}_{let_mode}"
                            frame_sh = VALID_FRAMES[combo_idx % len(VALID_FRAMES)]
                            fil_st = VALID_FILIGREE[(combo_idx // len(VALID_FRAMES)) % len(VALID_FILIGREE)]
                            sw_count = (combo_idx % 16) + 1  # 1..16 swatches
                            pal_swatches = list(ALL_72_HEXES[:sw_count])
                            fin_map = {
                                hx: VALID_PAPER_FINISHES[(i + combo_idx) % len(VALID_PAPER_FINISHES)]
                                for i, hx in enumerate(pal_swatches)
                            }
                            allow_mp = (let_mode == "applique_letters") or (combo_idx % 3 == 0)
                            combo_idx += 1
                            try:
                                sp_in = CraftSpec(
                                    prompt="Winter pine forest & mountain moon",
                                    mode=mode,
                                    w_mm=152.4,
                                    h_mm=152.4,
                                    frame_shape=frame_sh,
                                    filigree_style=fil_st,
                                    max_layers=rng.randint(MIN_LAYERS, MAX_LAYERS),
                                    custom_text="HI & JOY!",
                                    allow_multipiece_applique=allow_mp,
                                    custom_palette=pal_swatches,
                                    palette_locked=True,
                                    palette_finishes=fin_map,
                                    style_profile=style_prof,
                                    zone_foam_mm=round(rng.uniform(0.25, 2.50), 2),
                                    font_style=font_fam,
                                    lettering_mode=let_mode,
                                )
                                if sw_count < 2:
                                    try:
                                        validate_and_normalize_spec(sp_in)
                                        _fail(cid, "Expected ValueError for palette_locked=True with <2 swatches")
                                    except ValueError:
                                        pass
                                else:
                                    norm_sp = validate_and_normalize_spec(sp_in)
                                    rt_sp = validate_and_normalize_spec(CraftSpec.from_dict(norm_sp.to_dict()))
                                    assert rt_sp.palette_locked is True
                                    assert len(rt_sp.custom_palette or []) == sw_count
                                    assert rt_sp.font_style == font_fam
                                    assert rt_sp.lettering_mode == let_mode
                                    assert rt_sp.style_profile == style_prof
                            except Exception as exc:
                                _fail(cid, f"Unexpected exception: {type(exc).__name__}: {exc}")
                            stats.record(cid, time.perf_counter() - t0)

            # Explicit palette_locked=True with 0 swatches (None / []) & >16 swatches & applique without allow_mp
            for bad_tag, bad_kwargs in (
                ("locked_none_palette", {"prompt": "Pine tree", "palette_locked": True, "custom_palette": None}),
                ("locked_empty_palette", {"prompt": "Pine tree", "palette_locked": True, "custom_palette": []}),
                ("over_16_palette", {"prompt": "Pine tree", "palette_locked": True, "custom_palette": list(ALL_72_HEXES[:17])}),
                ("applique_without_allow_mp", {"prompt": "Pine tree", "lettering_mode": "applique_letters", "allow_multipiece_applique": False}),
            ):
                t0 = time.perf_counter()
                try:
                    sp_bad = CraftSpec(**bad_kwargs)
                    if bad_tag == "locked_empty_palette":
                        # empty list normalizes to None -> must still fail if palette_locked=True!
                        pass
                    validate_and_normalize_spec(sp_bad)
                    _fail(bad_tag, f"Expected ValueError on {bad_kwargs}")
                except ValueError:
                    pass
                except Exception as exc:
                    _fail(bad_tag, f"Expected ValueError, got {type(exc).__name__}: {exc}")
                stats.record(bad_tag, time.perf_counter() - t0)

            # Adversarial prompt / parser / CraftSpec.from_dict fuzzing
            for p_idx, adv_p in enumerate(ADVERSARIAL_PROMPTS):
                t0 = time.perf_counter()
                cid = f"adv_prompt_{p_idx:02d}"
                try:
                    parsed_pal = parse_limited_palette_and_finishes(adv_p)
                    assert isinstance(parsed_pal, dict)
                    parsed_up = prompt_brief.parse_user_prompt(adv_p)
                    assert parsed_up["mode"] in VALID_MODES
                    try:
                        prompt_brief.parse_edit(adv_p)
                    except ValueError:
                        pass
                    try:
                        prompt_brief.optimize(adv_p)
                    except ValueError:
                        pass
                    _ = expected_text_component_spec(adv_p[:60])
                    _ = snap_to_joy_xtra_pen_hex(adv_p[:12])
                except Exception as exc:
                    _fail(cid, f"Unhandled parser crash on prompt={adv_p[:60]!r}: {type(exc).__name__}: {exc}")
                stats.record(cid, time.perf_counter() - t0)

            # Adversarial CraftSpec.from_dict scalar fuzzing (must raise ValueError, never TypeError/OverflowError!)
            fuzz_fields = (
                "w_mm", "h_mm", "zone_foam_mm", "max_layers", "swarm_personas",
                "max_orchestration_rounds", "custom_palette", "palette_finishes",
                "layer_color_overrides", "custom_text", "mode", "frame_shape",
                "filigree_style", "style_profile", "font_style", "lettering_mode",
            )
            for s_idx in range(28):
                t0 = time.perf_counter()
                cid = f"from_dict_fuzz_{s_idx:02d}"
                fld = fuzz_fields[s_idx % len(fuzz_fields)]
                val = ADVERSARIAL_SCALARS[s_idx % len(ADVERSARIAL_SCALARS)]
                raw_d: Dict[str, Any] = {"prompt": "Cozy cabin"}
                raw_d[fld] = val
                try:
                    sp_f = CraftSpec.from_dict(raw_d)
                    validate_and_normalize_spec(sp_f)
                except ValueError:
                    pass
                except Exception as exc:
                    _fail(cid, f"CraftSpec.from_dict({fld}={val!r}) raised non-ValueError {type(exc).__name__}: {exc}")
                stats.record(cid, time.perf_counter() - t0)

            # ------------------------------------------------------------------
            # 1B. FastAPI TestClient Route & Payload Boundary Fuzzing (ZERO 500s!)
            # ------------------------------------------------------------------
            with TestClient(server_app.app, raise_server_exceptions=False) as client:
                # Path-traversal & malformed project_id / sample_id / filename sweeps
                for t_idx, bad_id in enumerate(TRAVERSAL_IDS):
                    t0 = time.perf_counter()
                    cid = f"http_traversal_{t_idx:02d}"
                    try:
                        for url in (
                            f"/api/projects/{bad_id}",
                            f"/api/projects/{bad_id}/readiness",
                            f"/api/projects/{bad_id}/files/cricut_joy_xtra.svg",
                            f"/api/projects/{ seed_pid }/files/{bad_id}",
                            f"/api/samples/{bad_id}",
                        ):
                            if "\x00" in url:
                                continue
                            r = client.get(url)
                            if r.status_code >= 500:
                                _fail(cid, f"GET {url!r} returned HTTP {r.status_code}: {r.text[:200]}")
                        if "\x00" not in bad_id:
                            r_chat = client.post("/api/chat/turn", json={"message": "hello", "project_id": bad_id})
                            if r_chat.status_code >= 500:
                                _fail(cid, f"POST /api/chat/turn project_id={bad_id!r} -> HTTP {r_chat.status_code}: {r_chat.text[:200]}")
                    except Exception as exc:
                        _fail(cid, f"TestClient traversal exception on {bad_id!r}: {type(exc).__name__}: {exc}")
                    stats.record(cid, time.perf_counter() - t0)

                # Disallowed internal files inside valid seed_pid must return 404 (never leak state_meta.json!)
                for sec_f in ("state_meta.json", "state_masks.npz", "virtual_cricut_audit.json", "manifest.tmp.json"):
                    t0 = time.perf_counter()
                    cid = f"http_confined_secret_{sec_f}"
                    r_sec = client.get(f"/api/projects/{seed_pid}/files/{sec_f}")
                    if r_sec.status_code != 404:
                        _fail(cid, f"Expected 404 for non-allowlisted {sec_f}, got {r_sec.status_code}")
                    stats.record(cid, time.perf_counter() - t0)

                # Malformed JSON & adversarial payloads across all POST routes
                adversarial_chat_payloads: List[Dict[str, Any]] = [
                    {"message": ""},
                    {"message": "   "},
                    {"message": "X" * 4005},
                    {"message": 'cake topper "🎄🎂✨"'},
                    {"message": 'cake topper "' + ("LONG WORD " * 8) + '"'},
                    {"message": "hello", "draft_spec": {"w_mm": None}},
                    {"message": "hello", "draft_spec": {"w_mm": "nan", "h_mm": "inf"}},
                    {"message": "hello", "draft_spec": {"w_mm": -50, "h_mm": 99999}},
                    {"message": "hello", "draft_spec": {"max_layers": "abc"}},
                    {"message": "hello", "draft_spec": {"max_layers": None}},
                    {"message": "hello", "draft_spec": {"max_layers": True}},
                    {"message": "hello", "draft_spec": {"palette_finishes": {"not_a_hex": "glitter"}}},
                    {"message": "hello", "draft_spec": {"palette_finishes": {"#FFFFFF": "sandpaper"}}},
                    {"message": "hello", "draft_spec": {"palette_finishes": ["bad_list"]}},
                    {"message": "hello", "draft_spec": {"custom_text": "🎄 emoji text"}},
                    {"message": "hello", "draft_spec": {"custom_text": "A" * 90}},
                    {"message": "hello", "draft_spec": {"layer_color_overrides": {"bad_idx": "#FFFFFF"}}},
                    {"message": "hello", "draft_spec": {"layer_color_overrides": {"0": "not_hex"}}},
                    {"message": "hello", "draft_spec": {"adaptation_notes": "N" * 1500}},
                    {"message": "hello", "draft_spec": {"prompt": "P" * 3500}},
                    {"message": "hello", "draft_spec": {"swarm_personas": "many", "max_orchestration_rounds": None}},
                    {"message": "Swap layer 99 to #GGGGGG", "project_id": seed_pid},
                    {"message": "<script>alert(1)</script> & ' \" ??? !!!", "project_id": seed_pid},
                    {"message": "مرحبا بالعالم שלום עולם", "project_id": seed_pid},
                ]
                for c_idx, c_body in enumerate(adversarial_chat_payloads):
                    t0 = time.perf_counter()
                    cid = f"http_chat_turn_{c_idx:02d}"
                    r = client.post("/api/chat/turn", json=c_body)
                    if r.status_code >= 500:
                        _fail(cid, f"POST /api/chat/turn body={c_body!r} -> HTTP {r.status_code}: {r.text[:240]}")
                    stats.record(cid, time.perf_counter() - t0)

                adversarial_post_calls: List[Tuple[str, Any, Optional[bytes]]] = [
                    ("/api/optimize-prompt", None, b"{bad json"),
                    ("/api/optimize-prompt", {"prompt": "", "mode": "bad_mode"}, None),
                    ("/api/optimize-prompt", {"prompt": "Pine", "custom_palette": ["#GGGGGG"]}, None),
                    ("/api/optimize-prompt", {"prompt": "Pine", "custom_palette": ["#FFFFFF"]}, None),
                    ("/api/projects/stage", {"stage": "invalid_stage"}, None),
                    ("/api/projects/stage", {"stage": "source", "spec": {"w_mm": None}}, None),
                    ("/api/projects/stage", {"stage": "source", "spec": {"w_mm": -10, "h_mm": 5000}}, None),
                    ("/api/projects/stage", {"stage": "source", "spec": {"max_layers": "ten"}}, None),
                    ("/api/projects/stage", {"stage": "source", "spec": {"palette_finishes": {"bad": "matte"}}}, None),
                    ("/api/projects/stage", {"stage": "source", "spec": {"custom_text": "🎄"}}, None),
                    ("/api/projects/stage/stream", {"stage": "source", "spec": {"w_mm": None}}, None),
                    (f"/api/projects/{seed_pid}/edit", {"edit_prompt": ""}, None),
                    (f"/api/projects/{seed_pid}/edit", {"edit_prompt": "X" * 2500}, None),
                    (f"/api/projects/{seed_pid}/edit", {"edit_prompt": "oval frame", "swarm_personas": True}, None),
                    (f"/api/projects/{seed_pid}/edit", {"edit_prompt": "set text to \"🎄\""}, None),
                    (f"/api/projects/{seed_pid}/reconvert", {"size_preset": "custom", "w_mm": None, "h_mm": 100}, None),
                    (f"/api/projects/{seed_pid}/reconvert", {"size_preset": "bad_preset"}, None),
                    (f"/api/projects/{seed_pid}/reconvert", {"custom_palette": "[1, 2]"}, None),
                    (f"/api/projects/{seed_pid}/reconvert", {"palette_finishes": {"#ZZZZZZ": "glitter"}}, None),
                    (f"/api/projects/{seed_pid}/reconvert", {"zone_foam_mm": -3.0}, None),
                    (f"/api/projects/{seed_pid}/resume", {"resume_from": "unknown_ckpt"}, None),
                    (f"/api/projects/{seed_pid}/resume", {"resume_from": "layers", "spec_updates": {"w_mm": None}}, None),
                    (f"/api/projects/{seed_pid}/resume", {"resume_from": "layers", "spec_updates": {"max_layers": None}}, None),
                    (f"/api/projects/{seed_pid}/resume", {"resume_from": "layers", "spec_updates": {"max_layers": "bad"}}, None),
                    (f"/api/projects/{seed_pid}/resume", {"resume_from": "layers", "spec_updates": {"zone_foam_mm": [1]}}, None),
                    (f"/api/projects/{seed_pid}/resume", {"resume_from": "layers", "spec_updates": {"w_mm": 190.0}}, None),
                    (f"/api/projects/{seed_pid}/resume", {"resume_from": "layers", "layer_color_overrides": {"99": "#FFFFFF"}}, None),
                    (f"/api/projects/{seed_pid}/resume", {"resume_from": "layers", "layer_color_overrides": {"-1": "#FFFFFF"}}, None),
                    (f"/api/projects/{seed_pid}/recolor-layers", {"layer_color_overrides": {}, "clear_all": False}, None),
                    (f"/api/projects/{seed_pid}/recolor-layers", {"layer_color_overrides": {"0": "#GGGGGG"}}, None),
                    (f"/api/projects/{seed_pid}/recolor-layers", {"layer_color_overrides": {"15": "#FFFFFF"}}, None),
                    ("/api/cricut/select-material", {"material": ""}, None),
                    ("/api/cricut/select-material", {"material": "M" * 200}, None),
                    ("/api/cricut/mat-action", {"action": "self_destruct"}, None),
                ]
                for p_i, (route, j_body, raw_b) in enumerate(adversarial_post_calls):
                    t0 = time.perf_counter()
                    cid = f"http_post_{p_i:02d}"
                    if raw_b is not None:
                        r = client.post(route, content=raw_b, headers={"Content-Type": "application/json"})
                    else:
                        r = client.post(route, json=j_body)
                    if r.status_code >= 500:
                        _fail(cid, f"POST {route} body={j_body!r} -> HTTP {r.status_code}: {r.text[:240]}")
                    if "text/event-stream" in (r.headers.get("content-type") or ""):
                        for line in r.text.splitlines():
                            if line.startswith("data: "):
                                ev = _strict_json_loads(line[6:])
                                if ev.get("status_code", 200) >= 500:
                                    _fail(cid, f"SSE {route} emitted status_code={ev.get('status_code')}: {ev}")
                    stats.record(cid, time.perf_counter() - t0)

                # Multipart /api/generate & /api/chat/upload corrupt image / bad form fields
                for m_i, (m_route, form_data, files_data) in enumerate([
                    ("/api/generate", {"prompt": "Pine", "size_preset": "unknown"}, None),
                    ("/api/generate", {"prompt": "", "sample_id": "01_mountain_lake"}, None),
                    ("/api/generate", {"prompt": "Pine", "palette_finishes": "{bad_json"}, None),
                    ("/api/generate", {"prompt": "Pine", "custom_palette": '["#FFFFFF"]', "sample_id": "01_mountain_lake"}, None),
                    ("/api/generate", {"prompt": "Pine", "palette_locked": "true", "sample_id": "01_mountain_lake"}, None),
                    ("/api/generate", {"prompt": "Pine"}, {"file": ("bad.png", b"not_an_image", "image/png")}),
                    ("/api/generate", {"prompt": "Pine"}, {"file": ("tiny.png", _tiny_png_bytes(4, 4), "image/png")}),
                    ("/api/chat/upload", {"prompt": "Pine", "spec_json": "{bad"}, {"file": ("ok.png", seed_png.read_bytes(), "image/png")}),
                    ("/api/chat/upload", {"prompt": "Pine", "spec_json": '{"w_mm": null}'}, {"file": ("ok.png", seed_png.read_bytes(), "image/png")}),
                    ("/api/chat/upload", {"prompt": "Pine"}, {"file": ("corrupt.png", b"\x89PNG\r\n\x1a\ncorrupt", "image/png")}),
                ]):
                    t0 = time.perf_counter()
                    cid = f"http_multipart_{m_i:02d}"
                    r = client.post(m_route, data=form_data, files=files_data)
                    if r.status_code >= 500:
                        _fail(cid, f"Multipart {m_route} data={form_data!r} -> HTTP {r.status_code}: {r.text[:240]}")
                    stats.record(cid, time.perf_counter() - t0)

            # ------------------------------------------------------------------
            # 1C. MCP JSON-RPC Handler & Stdio Purity + 1 MiB Ceiling Fuzzing
            # ------------------------------------------------------------------
            huge_1_3mb = "H" * 1_350_000
            big_artifact = iso_projects / seed_pid / "orchestration_trace.json"
            big_artifact.write_text(json.dumps({"blob": "B" * 1_200_000}), encoding="utf-8")

            mcp_messages: List[Any] = [
                "not_a_dict",
                [],
                42,
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}},
                {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": "not_a_dict"},
                {"jsonrpc": "2.0", "id": 3, "method": "unknown/method"},
                {"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "ui://vibecut/../../etc/passwd"}},
                {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nonexistent_tool", "arguments": {}}},
                # Oversized >1 MiB error echo test!
                {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "vibecut_create_or_update_draft", "arguments": {"project_id": huge_1_3mb}}},
                {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "vibecut_create_or_update_draft", "arguments": {"prompt": huge_1_3mb}}},
                {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "vibecut_create_or_update_draft", "arguments": {"project_id": "../escape", "w_mm": None, "max_layers": "bad"}}},
                {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "vibecut_open_studio", "arguments": {"project_id": "../escape"}}},
                {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "vibecut_open_studio", "arguments": {}}},
                {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "vibecut_ingest_artwork", "arguments": {"project_id": seed_pid, "source_image_path": "/nonexistent/path/img.png"}}},
                {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "vibecut_compile_and_audit", "arguments": {"project_id": "../bad"}}},
                {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "vibecut_recolor_or_resume", "arguments": {"project_id": seed_pid, "resume_from": "bad_ckpt"}}},
                {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "vibecut_submit_visual_audit", "arguments": {
                    "project_id": seed_pid,
                    "blind_eye": {"visual_craft_score": float("nan"), "hero_verdicts": ["not_a_dict", {"hero_name": "tree", "symmetry_intact": False}]},
                    "aesthetic_judge": {"axes": {"gallery_appeal": float("inf")}, "verdict_summary": huge_1_3mb},
                }}},
                {"jsonrpc": "2.0", "id": 15, "method": "tools/call", "params": {"name": "vibecut_export_or_send_cricut", "arguments": {"action": "send_to_design_space", "project_id": seed_pid, "confirmed_by_user": False, "port": None}}},
                {"jsonrpc": "2.0", "id": 16, "method": "tools/call", "params": {"name": "vibecut_export_or_send_cricut", "arguments": {"action": "mat_action", "mat_action": "go", "confirmed_by_user": False}}},
                # >1 MiB artifact read in json, text, data_uri, base64 modes
                {"jsonrpc": "2.0", "id": 17, "method": "tools/call", "params": {"name": "vibecut_app_read_artifact", "arguments": {"project_id": seed_pid, "filename": "orchestration_trace.json", "mode": "json"}}},
                {"jsonrpc": "2.0", "id": 18, "method": "tools/call", "params": {"name": "vibecut_app_read_artifact", "arguments": {"project_id": seed_pid, "filename": "orchestration_trace.json", "mode": "text"}}},
                {"jsonrpc": "2.0", "id": 19, "method": "tools/call", "params": {"name": "vibecut_app_read_artifact", "arguments": {"project_id": seed_pid, "filename": "orchestration_trace.json", "mode": "data_uri"}}},
                {"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "vibecut_app_read_artifact", "arguments": {"project_id": seed_pid, "filename": "orchestration_trace.json", "mode": "base64", "offset": -50, "chunk_bytes": 9_000_000}}},
                {"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "vibecut_app_read_artifact", "arguments": {"project_id": seed_pid, "filename": "state_meta.json", "mode": "text"}}},
                {"jsonrpc": "2.0", "id": 22, "method": "tools/call", "params": {"name": "vibecut_app_upload_source", "arguments": {"image_base64": "not-valid-base64!!!"}}},
                {"jsonrpc": "2.0", "id": 23, "method": "tools/call", "params": {"name": "vibecut_app_studio_action", "arguments": {"action": "chat_turn", "payload": {"message": "hello", "draft_spec": {"w_mm": None}}}}},
                {"jsonrpc": "2.0", "id": 24, "method": "tools/call", "params": {"name": "vibecut_app_save_ui_prefs", "arguments": {"theme_pref": "neon_purple", "revealed_controls": [1, 2, None, "size"] * 20}}},
            ]

            in_lines: List[bytes] = [b"{malformed json line\n", b"   \n"]
            for idx_m, m_obj in enumerate(mcp_messages):
                t0 = time.perf_counter()
                cid = f"mcp_rpc_{idx_m:02d}"
                try:
                    resp = vibecut_mcp.handle_jsonrpc_message(m_obj)
                    if resp is not None:
                        enc = json.dumps(resp, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                        _strict_json_loads(enc.decode("utf-8"))
                        if isinstance(m_obj, dict) and m_obj.get("method") == "tools/call":
                            if "result" not in resp:
                                _fail(cid, f"tools/call returned raw JSON-RPC error instead of CallToolResult: {str(resp)[:220]}")
                            else:
                                res_bytes = len(json.dumps(resp["result"], separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
                                if res_bytes > vibecut_mcp.MAX_CALL_TOOL_RESULT_BYTES:
                                    _fail(cid, f"CallToolResult exceeded 1 MiB: {res_bytes} bytes")
                except Exception as exc:
                    _fail(cid, f"handle_jsonrpc_message crashed: {type(exc).__name__}: {exc}")
                # Also queue standard JSON-serializable messages for serve_stdio framing check
                try:
                    raw_line = (json.dumps(m_obj, allow_nan=False) + "\n").encode("utf-8")
                    in_lines.append(raw_line)
                except ValueError:
                    pass
                stats.record(cid, time.perf_counter() - t0)

            # Verify serve_stdio end-to-end stdout purity & line-by-line <= 1 MiB framing
            t0 = time.perf_counter()
            in_buf = io.BytesIO(b"".join(in_lines))
            out_buf = io.BytesIO()
            vibecut_mcp.serve_stdio(in_buf, out_buf)
            out_lines = [ln for ln in out_buf.getvalue().splitlines() if ln.strip()]
            for l_i, raw_ln in enumerate(out_lines):
                try:
                    parsed_ln = _strict_json_loads(raw_ln.decode("utf-8"))
                    assert parsed_ln.get("jsonrpc") == "2.0"
                    if "result" in parsed_ln and isinstance(parsed_ln["result"], dict) and "content" in parsed_ln["result"]:
                        res_b = len(json.dumps(parsed_ln["result"], separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
                        if res_b > vibecut_mcp.MAX_CALL_TOOL_RESULT_BYTES:
                            _fail(f"mcp_stdio_line_{l_i}", f"Stdio CallToolResult > 1 MiB ({res_b} bytes)")
                except Exception as exc:
                    _fail(f"mcp_stdio_line_{l_i}", f"Corrupt stdio JSON-RPC line: {exc} ({raw_ln[:160]!r})")
            stats.record("mcp_serve_stdio_stream", time.perf_counter() - t0)

            # Top up randomized HTTP/Contract fuzz mutations until target_cases is reached
            extra_i = 0
            with TestClient(server_app.app, raise_server_exceptions=False) as client:
                while stats.cases_executed < target_cases:
                    t0 = time.perf_counter()
                    cid = f"rand_boundary_{extra_i:03d}"
                    extra_i += 1
                    choice = rng.randrange(4)
                    try:
                        if choice == 0:
                            # Randomize chat turn with mutated draft_spec
                            mut_field = rng.choice(fuzz_fields)
                            mut_val = rng.choice([None, True, False, -5, 0, 9999, "bad", [1], {"a": 1}, "NaN", "Infinity"])
                            msg_val = rng.choice([a for a in ADVERSARIAL_PROMPTS if "\x00" not in a])[:2200]
                            r = client.post("/api/chat/turn", json={"message": msg_val, "draft_spec": {mut_field: mut_val}})
                            if r.status_code >= 500:
                                _fail(cid, f"Random /api/chat/turn ({mut_field}={mut_val!r}) -> HTTP {r.status_code}: {r.text[:200]}")
                        elif choice == 1:
                            # Randomize /api/projects/{seed_pid}/resume with random spec_updates
                            mut_field = rng.choice(fuzz_fields)
                            mut_val = rng.choice([None, True, False, -1, 0, 999, "bad", [], {}])
                            ckpt = rng.choice(["layers", "adapted", "source", "invalid"])
                            r = client.post(
                                f"/api/projects/{seed_pid}/resume",
                                json={"resume_from": ckpt, "spec_updates": {mut_field: mut_val}},
                            )
                            if r.status_code >= 500:
                                _fail(cid, f"Random /resume ({ckpt}, {mut_field}={mut_val!r}) -> HTTP {r.status_code}: {r.text[:200]}")
                        elif choice == 2:
                            # Randomize MCP vibecut_create_or_update_draft
                            mut_field = rng.choice(fuzz_fields)
                            mut_val = rng.choice([None, True, False, -7, 0, 5000, "bad", [1, 2], {"#BAD": "glitter"}])
                            resp = vibecut_mcp.handle_jsonrpc_message({
                                "jsonrpc": "2.0",
                                "id": 1000 + extra_i,
                                "method": "tools/call",
                                "params": {
                                    "name": "vibecut_create_or_update_draft",
                                    "arguments": {"prompt": "Pine forest", mut_field: mut_val},
                                },
                            })
                            assert resp is not None and "result" in resp
                            enc_r = json.dumps(resp["result"], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                            _strict_json_loads(enc_r.decode("utf-8"))
                            assert len(enc_r) <= vibecut_mcp.MAX_CALL_TOOL_RESULT_BYTES
                        else:
                            # Randomize hex / palette / override normalizers
                            n_col = rng.randint(0, 18)
                            raw_pal = [rng.choice(list(ALL_72_HEXES) + ["#GGGGGG", "", None, 42]) for _ in range(n_col)]
                            try:
                                normalize_custom_palette(raw_pal)
                            except ValueError:
                                pass
                    except Exception as exc:
                        _fail(cid, f"Random boundary case crashed: {type(exc).__name__}: {exc}")
                    stats.record(cid, time.perf_counter() - t0)

        finally:
            server_app.PROJECTS_DIR = orig_srv_projects
            server_app.CRICUT_STAGING_ROOT = orig_srv_staging
            vibecut_mcp.PROJECTS_DIR = orig_mcp_projects
            vibecut_mcp.DATA_DIR = orig_mcp_data
            vibecut_mcp.CRICUT_STAGING_ROOT = orig_mcp_staging
            if orig_gemini_key is not None:
                os.environ["GEMINI_API_KEY"] = orig_gemini_key
            if orig_google_key is not None:
                os.environ["GOOGLE_API_KEY"] = orig_google_key

    stats.elapsed_s = time.perf_counter() - t_domain
    return stats


def _tiny_png_bytes(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 140, 160)).save(buf, format="PNG")
    return buf.getvalue()


# ===========================================================================
# DOMAIN 2: Curated 6-Font Typography, 2-Line Greeting & Punctuation Fuzzing
# ===========================================================================

TYPOGRAPHY_CORPUS: Tuple[Tuple[str, bool], ...] = (
    # (text, check_strict_dot_survival)
    ("JOY!", True),
    ("HI?", True),
    ("LEO IS 7!", True),
    ("A & B!", True),
    ("'7TH!'", True),
    ('"HI!"', True),
    ("I'M 1!", True),
    ("J & L: 5", False),
    ("I J L 1 !", True),
    ("Happy 8th!", True),
    ("love & joy?", True),
    ("ROAD TRIP", False),
    ("MERRY CHRISTMAS!", True),
    ("HAPPY 10TH BIRTHDAY!", True),
    ("WARM WISHES TO ALL OF YOU!", True),
    ("BEST DAY EVER FOR LITTLE LEO!", True),
    ("NO. 1 - MOM & DAD!", True),
    ("OH, REALLY?!", False),
    ("A", False),
    ("!", False),
    ("?", False),
    ("I", False),
    ("&", False),
    ("!!!", False),
    ("???", False),
    ("...", False),
    ("---", False),
    ("   ", False),
    ("1:2;3", False),
    ("a b d e g o p q", False),
    ("A B D O P Q R 8", False),
    ("HAPPY BIRTHDAY TO OUR SWEET STAR 2026!", True),
)


def _generate_random_banner_text(rng: random.Random) -> Tuple[str, bool]:
    """Generate a randomized 1..40 char banner string across words, narrow glyphs, and punctuation."""
    kind = rng.randrange(5)
    if kind == 0:
        # 5-word 2-line greeting <= 40 chars
        w1 = rng.choice(["HAPPY", "MERRY", "SWEET", "COZY", "SUPER", "MAGIC"])
        w2 = rng.choice(["7TH", "1ST", "8TH", "WINTER", "LITTLE", "GOLDEN"])
        w3 = rng.choice(["DAY", "WISH", "PARTY", "NIGHT", "JOY", "STAR"])
        w4 = rng.choice(["FOR", "TO", "WITH", "&"])
        w5 = rng.choice(["LEO!", "MAYA?", "SAM!", "MOM!", "YOU?", "ALL!"])
        s = f"{w1} {w2} {w3} {w4} {w5}"[:MAX_CUSTOM_TEXT_LEN].rstrip()
        return s, (s.endswith("!") or s.endswith("?"))
    if kind == 1:
        # Narrow glyphs + punctuation
        toks = [rng.choice(["I", "J", "L", "1", "!", "?", "I'M", "LIL'", "&", "-"]) for _ in range(rng.randint(2, 5))]
        return " ".join(toks)[:MAX_CUSTOM_TEXT_LEN], False
    if kind == 2:
        # Mixed lowercase/uppercase with counters & punctuation
        phr = rng.choice([
            "Hello, World!",
            "Joy & Peace!",
            "Baby's 1st?",
            "Camp: Pine - 9!",
            "Let's Go!",
            "Noel '26!",
        ])
        return phr, ("!" in phr or "?" in phr)
    if kind == 3:
        # Single short word or digit
        s = rng.choice(["NOEL", "2026!", "BOO?", "YAY!", "MOM", "DAD!", "100", "HI"])
        return s, ("!" in s or "?" in s)
    # Unusual punctuation / quotes combination
    s = rng.choice(["'YES!'", '"NO?"', "A - B & C!", "1, 2, 3!", "?!", "...!", "'A & B'"])
    return s, False


def _make_typo_base_stack(
    w_mm: float,
    h_mm: float,
    *,
    ppm: float = 5.0,
    framed: bool = True,
) -> Tuple[List[np.ndarray], List[str], List[str]]:
    """Build a clean synthetic base stack (framed shadowbox or die-cut silhouette) for banner fuzzing."""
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


def run_domain_2_typography_fuzz(
    seed: int,
    target_cases: int,
    *,
    stop_on_first: bool = False,
) -> DomainStats:
    """Fuzz all 6 curated fonts x stencil_cutout/applique_letters x matte/glitter x greetings & punctuation."""
    stats = DomainStats(domain="Domain2_Typography_6Fonts")
    rng = random.Random(seed ^ 0xD202)
    t_domain = time.perf_counter()

    def _fail(case_id: str, msg: str) -> None:
        stats.failures.append(FuzzFailure(stats.domain, case_id, seed, msg))
        if stop_on_first:
            raise AssertionError(f"[{stats.domain}:{case_id}] {msg}")

    cases: List[Tuple[str, bool, str, str, str, str, Tuple[float, float]]] = []
    for idx in range(target_cases):
        if idx < len(TYPOGRAPHY_CORPUS):
            txt, strict_dots = TYPOGRAPHY_CORPUS[idx]
        else:
            txt, strict_dots = _generate_random_banner_text(rng)
        font_fam = CURATED_6_FONTS[idx % len(CURATED_6_FONTS)]
        let_mode = "stencil_cutout" if (idx % 3 != 2) else "applique_letters"
        finish = "glitter" if (idx % 2 == 1) else "matte"
        mode = "shadowbox_framed" if (idx % 2 == 0) else rng.choice(["diecut_cake_topper", "diecut_ornament"])
        if len(txt.strip()) > 22:
            dims = (203.2, 203.2) if (idx % 2 == 0) else ((127.0, 177.8) if mode == "shadowbox_framed" else (127.0, 127.0))
        else:
            dims = (127.0, 177.8) if mode == "shadowbox_framed" else rng.choice([(152.4, 152.4), (127.0, 127.0)])
        cases.append((txt, strict_dots, font_fam, let_mode, finish, mode, dims))

    with tempfile.TemporaryDirectory(prefix="vibecut_fuzz_d2_") as td:
        tdp = Path(td)
        for idx, (txt, strict_dots, font_fam, let_mode, finish, mode, (w_mm, h_mm)) in enumerate(cases):
            t0 = time.perf_counter()
            cid = f"typo_{idx:03d}_{font_fam}_{let_mode}_{finish}_{mode}"
            framed = mode == "shadowbox_framed"
            masks, colors, bondings = _make_typo_base_stack(w_mm, h_mm, ppm=5.0, framed=framed)
            pal_fin = (
                {hx: "glitter" for hx in ALL_72_HEXES}
                if finish == "glitter"
                else None
            )
            allow_mp = let_mode == "applique_letters"
            try:
                if not txt.strip():
                    # Whitespace-only text: verify weld_banner either returns cleanly or raises ValueError (zero crash!)
                    try:
                        b_ws = layer_stack.weld_banner(
                            masks,
                            colors,
                            bondings,
                            5.0,
                            w_mm,
                            h_mm,
                            txt,
                            mode=mode,
                            frame_shape="arch" if framed else None,
                            pad_px=25 if framed else 0,
                            font_style=font_fam,
                            lettering_mode=let_mode,
                            allow_multipiece_applique=allow_mp,
                            palette_finishes=pal_fin,
                        )
                        assert isinstance(b_ws, dict) and len(b_ws.get("masks") or []) >= len(masks)
                    except ValueError:
                        pass
                    stats.record(cid, time.perf_counter() - t0)
                    continue

                try:
                    b_res = layer_stack.weld_banner(
                        masks,
                        colors,
                        bondings,
                        5.0,
                        w_mm,
                        h_mm,
                        txt,
                        max_w_mm=JOY_XTRA_MAX_W_MM,
                        max_h_mm=JOY_XTRA_MAX_H_MM,
                        mode=mode,
                        frame_shape="arch" if framed else None,
                        pad_px=25 if framed else 0,
                        font_style=font_fam,
                        lettering_mode=let_mode,
                        allow_multipiece_applique=allow_mp,
                        palette_finishes=pal_fin,
                    )
                except ValueError:
                    # Pure-punctuation / ultra-narrow strings or >22-char 5-word greetings on compact 127mm cards
                    # are allowed to raise clean ValueError rather than emitting collapsed counters or torn bridges.
                    must_fit = strict_dots and (
                        len(txt.strip()) <= 22 or (w_mm >= 175.0 and let_mode == "stencil_cutout")
                    )
                    if must_fit:
                        _fail(cid, f"Standard greeting {txt!r} ({w_mm}x{h_mm}mm) unexpectedly raised ValueError in weld_banner")
                    stats.record(cid, time.perf_counter() - t0)
                    continue

                m_w = b_res["masks"]
                c_w = b_res["colors"]
                b_w = b_res["bondings"]
                p_w = list(b_res.get("pen_draw_paths") or [])
                ppm_w = float(b_res["ppm"])
                tw = float(b_res["target_w_mm"])
                th = float(b_res["target_h_mm"])
                p_idx = int(b_res["plaque_layer_idx"])
                t_idx = int(b_res["text_layer_idx"])

                # Run through PeelIntegrity.harden_stack just as STUDIO_BUS does!
                mp_indices = [t_idx] if allow_mp else []
                min_neck = float(GLITTER_MIN_PEEL_NECK_MM) if finish == "glitter" else 1.0
                protect_top = 2 if (not framed) else 0
                # Protect banner plaque bounding box during PeelIntegrity.harden_stack
                ys_p, xs_p = np.nonzero(m_w[p_idx] > 0)
                prot_boxes = (
                    [(int(xs_p.min()), int(ys_p.min()), int(xs_p.max()) + 1, int(ys_p.max()) + 1)]
                    if len(ys_p) > 0
                    else []
                )
                m_h, c_h, b_h, p_h, hard_log = peel_integrity.harden_stack(
                    m_w,
                    c_w,
                    b_w,
                    ppm_w,
                    pen_draw_paths=p_w,
                    min_neck_mm=min_neck,
                    protect_top_layers=protect_top,
                    protect_bboxes_px=prot_boxes,
                    multipiece_layer_indices=mp_indices,
                    text_layer_idx=t_idx,
                    palette_finishes=pal_fin,
                )
                if len(m_h) != len(m_w):
                    # Remap text_layer_idx if an interior ghost layer was pruned
                    t_idx = len(m_h) - 1
                    p_idx = len(m_h) - 2

                # Invariant 1: stencil_cutout front plaque MUST remain 1 connected piece!
                if let_mode == "stencil_cutout":
                    pieces_mask = quality_gate.count_layer_pieces(m_h[t_idx])
                    if pieces_mask != 1:
                        _fail(cid, f"stencil_cutout mask fractured into {pieces_mask} pieces on text={txt!r}")

                lnames = [f"L{i:02d}_Layer" for i in range(len(m_h))]
                lnames[p_idx] = f"L{p_idx:02d}_Greeting_Plaque"
                lnames[t_idx] = (
                    f"L{t_idx:02d}_FlatGlue_Banner_Text"
                    if allow_mp
                    else f"L{t_idx:02d}_FlatGlue_Banner_Stencil_Text"
                )
                vec_d: List[Any] = [""] * len(m_h)
                if np.array_equal(m_h[t_idx] > 0, m_w[-1] > 0) and b_res.get("letters_d_pt"):
                    vec_d[t_idx] = b_res["letters_d_pt"]
                else:
                    vec_d[t_idx] = layer_stack.mask_to_cubic_d_pt(
                        m_h[t_idx], tw, th, ppm=ppm_w, fill_hex=c_h[t_idx], is_text_layer=True
                    )

                svg_p = tdp / f"{cid}.svg"
                raw_p = tdp / f"{cid}_raw.svg"
                comp = cricut_exporter.compile_svg(
                    m_h,
                    c_h,
                    lnames,
                    b_h,
                    p_h,
                    ppm_w,
                    tw,
                    th,
                    raw_p,
                    svg_p,
                    vector_layer_paths_pt=vec_d,
                    text_layer_indices=[t_idx],
                )
                svg_txt = Path(comp["svg_path"]).read_text(encoding="utf-8")
                _assert_valid_svg_xml_and_coords(svg_txt, cid)

                # Run Gate 12 (audit_typography_punctuation_integrity) — must NEVER crash on any text!
                g12 = quality_gate.audit_typography_punctuation_integrity(
                    txt,
                    [],
                    svg_txt,
                    float(comp["compiled_w_mm"]),
                    float(comp["compiled_h_mm"]),
                    text_layer_idx=t_idx,
                    text_style="loose_letters" if allow_mp else "stencil_cutout",
                    expected_mask_holes=int(b_res.get("expected_text_apertures", 0)),
                    font_style=font_fam,
                    lettering_mode=let_mode,
                )
                assert isinstance(g12, dict), f"{cid}: Gate 12 returned non-dict"

                if let_mode == "stencil_cutout":
                    if int(g12.get("svg_outer_cc", 0)) != 1:
                        _fail(
                            cid,
                            f"stencil_cutout compiled SVG outer_cc={g12.get('svg_outer_cc')} != 1 on text={txt!r}",
                        )
                    if strict_dots and g12.get("dot_pairs_missing"):
                        _fail(
                            cid,
                            f"'!'/'?' dot aperture vanished on {txt!r} ({font_fam}, {finish}): missing={g12['dot_pairs_missing']}",
                        )
                    if strict_dots and not g12.get("passed", False):
                        _fail(
                            cid,
                            f"Gate 12 failed on standard stencil greeting {txt!r} ({font_fam}, {finish}): {g12.get('severe_defects')}",
                        )
                else:
                    if strict_dots and g12.get("dot_pairs_missing"):
                        _fail(
                            cid,
                            f"Applique '!'/'?' dot vanished on {txt!r} ({font_fam}, {finish}): missing={g12['dot_pairs_missing']}",
                        )
            except Exception as exc:
                _fail(cid, f"Unhandled crash on text={txt!r}: {type(exc).__name__}: {exc}")
            stats.record(cid, time.perf_counter() - t0)

    stats.elapsed_s = time.perf_counter() - t_domain
    return stats


# ===========================================================================
# DOMAIN 3: Geometry, Peel Hardener, Selective Symmetry & Contour-Relief Fuzz
# ===========================================================================

def _make_dn_star_with_missing_arm(
    H: int,
    W: int,
    cx: int,
    cy: int,
    r_outer_px: float,
    r_inner_px: float,
    n_fold: int,
    missing_arm_idx: Optional[int] = 0,
    arm_half_w_px: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build an exact D_n symmetric spoke/petal rosette mask and a defective copy missing 1 arm."""
    full = np.zeros((H, W), dtype=np.uint8)
    Def = np.zeros((H, W), dtype=np.uint8)
    cv2.circle(full, (cx, cy), max(4, int(round(r_inner_px))), 1, -1)
    cv2.circle(Def, (cx, cy), max(4, int(round(r_inner_px))), 1, -1)
    for k in range(n_fold):
        ang = 2.0 * math.pi * float(k) / float(n_fold)
        tx = int(round(cx + r_outer_px * math.cos(ang)))
        ty = int(round(cy + r_outer_px * math.sin(ang)))
        cv2.line(full, (cx, cy), (tx, ty), 1, thickness=2 * arm_half_w_px + 1)
        cv2.circle(full, (tx, ty), max(3, arm_half_w_px), 1, -1)
        if missing_arm_idx is None or k != missing_arm_idx:
            cv2.line(Def, (cx, cy), (tx, ty), 1, thickness=2 * arm_half_w_px + 1)
            cv2.circle(Def, (tx, ty), max(3, arm_half_w_px), 1, -1)
    return full > 0, Def > 0


def _make_asymmetric_organic_blob(H: int, W: int, rng: random.Random) -> np.ndarray:
    """Build an unmistakably asymmetric organic creature/tree-like blob that MUST NOT be symmetrized."""
    m = np.zeros((H, W), dtype=np.uint8)
    cx, cy = int(W * 0.44), int(H * 0.56)
    cv2.ellipse(m, (cx, cy), (int(W * 0.18), int(H * 0.13)), 18.0, 0, 360, 1, -1)
    # Off-center head + curving tail on one side only
    cv2.circle(m, (cx + int(W * 0.16), cy - int(H * 0.11)), int(min(H, W) * 0.08), 1, -1)
    pts = np.array([
        [cx - int(W * 0.14), cy],
        [cx - int(W * 0.29), cy - int(H * 0.16)],
        [cx - int(W * 0.22), cy + int(H * 0.14)],
    ], dtype=np.int32)
    cv2.fillPoly(m, [pts], 1)
    _ = rng
    return m > 0


def _build_synthetic_fuzz_stack(
    idx: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Dict[str, Any]:
    """Synthesize a rich, adversarial 6..16 layer boolean mask stack across modes, features, and styles."""
    mode = ("shadowbox_framed", "shadowbox_framed", "led_lightbox", "diecut_ornament")[idx % 4]
    style_profile = "contour_relief" if (idx % 3 == 1 and mode != "led_lightbox") else "classic"
    variant = idx % 6
    max_l_for_var = min(10, MAX_LAYERS) if variant == 1 else MAX_LAYERS
    total_target = rng.randint(MIN_LAYERS, max_l_for_var)

    if mode == "diecut_ornament":
        w_mm, h_mm = rng.choice([(101.6, 101.6), (127.0, 127.0)])
        frame_shape = None
        filigree_style = "none"
    elif mode == "led_lightbox":
        w_mm, h_mm = (
            (127.0, 177.8)
            if total_target >= 13
            else rng.choice([(127.0, 177.8), (152.4, 152.4)])
        )
        frame_shape = rng.choice(["arch", "oval", "scalloped", "none"])
        filigree_style = "none"
    else:
        w_mm, h_mm = (
            (127.0, 177.8)
            if total_target >= 12
            else rng.choice([(127.0, 177.8), (152.4, 152.4), (203.2, 203.2)])
        )
        frame_shape = VALID_FRAMES[idx % len(VALID_FRAMES)]
        filigree_style = (
            VALID_FILIGREE[(idx // 2) % len(VALID_FILIGREE)]
            if frame_shape != "none"
            else "none"
        )

    ppm = 5.0
    pad_px = 25 if (mode != "diecut_ornament" and frame_shape not in (None, "none")) else 0
    W = int(round(w_mm * ppm))
    H = int(round(h_mm * ppm))

    frame_overhead = 0
    if mode in ("shadowbox_framed", "led_lightbox") and frame_shape not in (None, "none"):
        frame_overhead = 1 if mode == "led_lightbox" else 3
    n_int = max(4, total_target - frame_overhead)

    masks: List[np.ndarray] = []
    if mode == "diecut_ornament":
        base = np.zeros((H, W), dtype=np.uint8)
        r0 = int(min(H, W) * 0.37)
        cv2.circle(base, (W // 2, int(H * 0.52)), r0, 1, -1)
        masks.append(base > 0)
    else:
        masks.append(np.ones((H, W), dtype=bool))
    for li in range(1, n_int):
        frac = float(li) / float(max(1, n_int))
        m = np.zeros((H, W), dtype=np.uint8)
        prev_b = masks[-1]

        if mode != "diecut_ornament" and variant == 0:
            # Nested holes-within-islands-within-holes + thin 0.15..1.6 mm bridge necks
            m[:, :] = 1
            rx = max(14, int((W * 0.38) * (1.0 - 0.45 * frac)))
            ry = max(14, int((H * 0.38) * (1.0 - 0.45 * frac)))
            cv2.ellipse(m, (W // 2, H // 2), (rx, ry), 0, 0, 360, 0, -1)
            if li % 2 == 1 and rx > 32 and ry > 32:
                # Island inside hole tethered by a thin neck (0.15..1.6 mm -> 1..8 px at 5 ppm)
                ir = max(12, min(rx, ry) // 2)
                cv2.circle(m, (W // 2, H // 2), ir, 1, -1)
                neck_px = max(1, int(round(rng.uniform(0.15, 1.60) * ppm)))
                x0_n = max(0, W // 2 - neck_px // 2)
                m[H // 2 : H, x0_n : x0_n + neck_px] = 1
                if ir > 20:
                    # Hole inside the tethered island!
                    cv2.circle(m, (W // 2, H // 2), max(6, ir // 2), 0, -1)
        elif variant == 1:
            # High-vertex jagged sawtooth contour (libgeos noding & Potrace/SDF cubic stress test!)
            cx, cy = W // 2, (int(H * 0.52) if mode == "diecut_ornament" else H // 2)
            base_r = min(H, W) * (0.34 - 0.16 * frac)
            n_teeth = rng.randint(36, 96)
            amp = rng.uniform(2.5, 9.0)
            pts_j = []
            for k in range(n_teeth * 2):
                ang = 2.0 * math.pi * float(k) / float(n_teeth * 2)
                rad = max(14.0, base_r + (amp if k % 2 == 0 else -amp) + rng.uniform(-1.2, 1.2))
                pts_j.append([int(round(cx + rad * math.cos(ang))), int(round(cy + rad * math.sin(ang)))])
            if mode != "diecut_ornament":
                m[:, :] = 1
                cv2.fillPoly(m, [np.array(pts_j, dtype=np.int32)], 0)
            else:
                cv2.fillPoly(m, [np.array(pts_j, dtype=np.int32)], 1)
        elif variant == 2:
            # D_4 / D_6 / D_8 symmetric star/snowflake with 1 missing arm anchored inside support
            n_fold = rng.choice([4, 6, 8])
            cx, cy = W // 2, (int(H * 0.52) if mode == "diecut_ornament" else H // 2)
            r_out = min(H, W) * (0.31 - 0.12 * frac)
            r_in = max(12.0, r_out * 0.42)
            _, star_def = _make_dn_star_with_missing_arm(
                H, W, cx, cy, r_out, r_in, n_fold, missing_arm_idx=(li % n_fold), arm_half_w_px=5
            )
            m = star_def.astype(np.uint8)
            if mode != "diecut_ornament":
                # Frame-anchor bottom stem or border frame so non-applique single-piece stays grounded
                m[: pad_px + 18, :] = 1
                m[H - pad_px - 18 :, :] = 1
                m[:, : pad_px + 18] = 1
                m[:, W - pad_px - 18 :] = 1
                m[cy:H, cx - 6 : cx + 6] = 1
        elif variant == 3:
            # 1px/2px confetti noise storm + valid structural horizon hill
            y_cut = int(H * (0.28 + 0.52 * frac))
            if mode == "diecut_ornament":
                r_c = max(18, int(min(H, W) * (0.34 - 0.18 * frac)))
                cv2.circle(m, (W // 2, int(H * 0.52)), r_c, 1, -1)
            else:
                m[y_cut:, :] = 1
            # Inject 40 random 1px-2px confetti specks and pinholes
            xs_n = np_rng.integers(4, W - 4, size=40)
            ys_n = np_rng.integers(4, H - 4, size=40)
            for xn, yn in zip(xs_n.tolist(), ys_n.tolist()):
                val = 1 if m[yn, xn] == 0 else 0
                m[yn : yn + rng.randint(1, 2), xn : xn + rng.randint(1, 2)] = val
        elif variant == 4:
            # Stepped contour-relief terrain bands with gentle wave modulation
            xs_arr = np.arange(W, dtype=np.float64)
            wave = 14.0 * np.sin(xs_arr * (2.0 * math.pi / max(40.0, W * 0.45)) + li * 0.7)
            y_line = int(H * (0.22 + 0.58 * frac))
            if mode == "diecut_ornament":
                r_c = max(18, int(min(H, W) * (0.35 - 0.18 * frac)))
                cv2.circle(m, (W // 2, int(H * 0.52)), r_c, 1, -1)
            else:
                for x_col in range(W):
                    yl = max(8, min(H - 8, int(round(y_line + wave[x_col]))))
                    m[yl:, x_col] = 1
                m[: pad_px + 14, :] = 1
                m[:, : pad_px + 14] = 1
                m[:, W - pad_px - 14 :] = 1
        else:
            # Asymmetric organic silhouette + thin pinch bridge
            blob = _make_asymmetric_organic_blob(H, W, rng)
            if mode == "diecut_ornament":
                r_c = max(20, int(min(H, W) * (0.34 - 0.15 * frac)))
                cv2.circle(m, (W // 2, int(H * 0.52)), r_c, 1, -1)
                m &= (blob | (m > 0)).astype(np.uint8)
            else:
                y_cut = int(H * (0.32 + 0.46 * frac))
                m[y_cut:, :] = 1
                if li == n_int - 1:
                    m |= blob.astype(np.uint8)
                    m[int(H * 0.56) : H, int(W * 0.42) : int(W * 0.46)] = 1

        m_bool = (m > 0) & prev_b if mode == "diecut_ornament" else (m > 0)
        if not m_bool.any():
            m_bool = prev_b.copy()
        masks.append(m_bool)

    # Pick distinct swatches
    if mode == "led_lightbox":
        colors = ["#FAF7F0"] * len(masks)
    else:
        step = max(1, len(ALL_72_HEXES) // (len(masks) + 4))
        offset = idx % step
        colors = [ALL_72_HEXES[(offset + i * step) % len(ALL_72_HEXES)] for i in range(len(masks))]

    bondings = ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(masks) - 1)
    pal_fin: Optional[Dict[str, str]] = None
    if mode != "led_lightbox" and idx % 4 == 2:
        pal_fin = {colors[1]: "glitter", colors[-1]: "shimmer"}

    return {
        "mode": mode,
        "style_profile": style_profile,
        "w_mm": w_mm,
        "h_mm": h_mm,
        "ppm": ppm,
        "pad_px": pad_px,
        "frame_shape": frame_shape,
        "filigree_style": filigree_style,
        "masks": masks,
        "colors": colors,
        "bondings": bondings,
        "palette_finishes": pal_fin,
        "variant": variant,
    }


def run_domain_3_geometry_fuzz(
    seed: int,
    target_cases: int,
    *,
    stop_on_first: bool = False,
) -> DomainStats:
    """Fuzz PeelIntegrity, selective symmetry, MatFrame/filigree, AssemblyGuide, Contour-Relief, Exporter, WASM & VM."""
    stats = DomainStats(domain="Domain3_Geometry_CSG_WASM_VM")
    rng = random.Random(seed ^ 0xD303)
    np_rng = np.random.default_rng(seed ^ 0xD303)
    t_domain = time.perf_counter()

    def _fail(case_id: str, msg: str) -> None:
        stats.failures.append(FuzzFailure(stats.domain, case_id, seed, msg))
        if stop_on_first:
            raise AssertionError(f"[{stats.domain}:{case_id}] {msg}")

    # Dedicated selective symmetry property checks across D4, D6, D8 vs asymmetric organic blobs
    for n_fold in (4, 6, 8):
        t0 = time.perf_counter()
        cid = f"symmetry_property_D{n_fold}"
        try:
            full_s, def_s = _make_dn_star_with_missing_arm(240, 240, 120, 120, 74.0, 26.0, n_fold, missing_arm_idx=1, arm_half_w_px=5)
            healed_s, sym_info = heal_local_motif_symmetry(def_s, 5.0, motif_hint="snowflake rosette")
            assert sym_info["healed_components"] >= 1, f"D_{n_fold} missing arm was not healed: {sym_info}"
            iou_after = float((healed_s & full_s).sum()) / float(max(1, (healed_s | full_s).sum()))
            assert iou_after >= 0.85, f"D_{n_fold} healed IoU too low: {iou_after:.3f}"

            blob = _make_asymmetric_organic_blob(240, 240, rng)
            healed_org, org_info = heal_local_motif_symmetry(blob, 5.0, motif_hint="")
            assert org_info["healed_components"] == 0 and np.array_equal(healed_org, blob), (
                f"Asymmetric organic blob was falsely symmetrized: {org_info}"
            )
        except Exception as exc:
            _fail(cid, f"Symmetry property check failed: {type(exc).__name__}: {exc}")
        stats.record(cid, time.perf_counter() - t0)

    with tempfile.TemporaryDirectory(prefix="vibecut_fuzz_d3_") as td:
        tdp = Path(td)
        n_stacks = max(1, target_cases - stats.cases_executed)
        for s_idx in range(n_stacks):
            t0 = time.perf_counter()
            fx = _build_synthetic_fuzz_stack(s_idx, rng, np_rng)
            mode = fx["mode"]
            style_prof = fx["style_profile"]
            frame_sh = fx["frame_shape"]
            fil_st = fx["filigree_style"]
            cid = f"stack_{s_idx:03d}_{mode}_{style_prof}_{frame_sh or 'nofr'}_{fil_st}_v{fx['variant']}"

            try:
                masks = fx["masks"]
                colors = fx["colors"]
                bondings = fx["bondings"]
                ppm = float(fx["ppm"])
                w_mm = float(fx["w_mm"])
                h_mm = float(fx["h_mm"])
                pad_px = int(fx["pad_px"])
                pal_fin = fx["palette_finishes"]
                is_led = mode == "led_lightbox"
                has_frame = mode in ("shadowbox_framed", "led_lightbox") and frame_sh not in (None, "none")

                # 1. PeelIntegrity.harden_stack
                t_st = time.perf_counter()
                min_neck = float(GLITTER_MIN_PEEL_NECK_MM) if pal_fin else (1.15 if style_prof == "contour_relief" else 1.48)
                m_h, c_h, b_h, p_h, _ = peel_integrity.harden_stack(
                    masks,
                    colors,
                    bondings,
                    ppm,
                    min_neck_mm=min_neck,
                    palette_finishes=pal_fin,
                    style_profile=style_prof,
                )
                if (time.perf_counter() - t_st) >= 5.0:
                    _fail(cid, f"Slow >5s harden_stack hang: {time.perf_counter() - t_st:.2f}s")
                if len(m_h) < 2:
                    # Ensure at least 2 layers remain after extreme noise pruning
                    m_h = [masks[0], masks[-1]]
                    c_h = [colors[0], colors[-1]]
                    b_h = ["BASE_SHEET", "FOAM_TAPE"]

                # 2. MatFrame + filigree OR ornament weld_eyelet + bounds clamp
                t_st = time.perf_counter()
                pin_centers: List[Tuple[float, float]] = []
                frame_tail = 0
                if has_frame:
                    n_bev = 0 if is_led else 2
                    f_hexes = ("#FAF7F0",) if is_led else mat_frame.resolve_frame_hexes("Custom_72_Swatch", n_bev, fil_st)
                    m_h, c_h, b_h, pin_centers = mat_frame.apply_frame(
                        m_h,
                        c_h,
                        b_h,
                        ppm,
                        pad_px,
                        shape=str(frame_sh),
                        n_bevel_steps=n_bev,
                        frame_swatch_hexes=f_hexes,
                        clamp_interior=True,
                    )
                    frame_tail = 1 if is_led else 3
                    if fil_st != "none" and not is_led:
                        carved, _ = mat_frame.carve_filigree(m_h[-1], ppm, style=fil_st, pin_centers_mm=pin_centers)
                        m_h[-1] = carved
                elif mode == "diecut_ornament":
                    m_h, p_h, w_mm, h_mm, ppm = layer_stack.weld_eyelet(
                        m_h,
                        ppm,
                        pen_draw_paths=p_h,
                        max_w_mm=JOY_XTRA_MAX_W_MM,
                        max_h_mm=JOY_XTRA_MAX_H_MM,
                        colors=c_h,
                        palette_finishes=pal_fin,
                    )
                    Hh, Wh = m_h[0].shape[:2]
                    ppm, p_h = clamp_diecut_bounds(Wh, Hh, ppm, p_h, max_w_mm=JOY_XTRA_MAX_W_MM, max_h_mm=JOY_XTRA_MAX_H_MM)
                    w_mm = round(float(Wh) / ppm, 2)
                    h_mm = round(float(Hh) / ppm, 2)
                else:
                    m_h, pin_centers = mat_frame.apply_pinholes_only(m_h, max(10, int(round(5.0 * ppm))), ppm)
                if (time.perf_counter() - t_st) >= 5.0:
                    _fail(cid, f"Slow >5s frame/eyelet hang: {time.perf_counter() - t_st:.2f}s")

                # Trim total layers to MAX_LAYERS if frame append exceeded 16
                if len(m_h) > MAX_LAYERS:
                    keep_int = MAX_LAYERS - frame_tail
                    keep_idxs = list(range(keep_int)) + list(range(len(m_h) - frame_tail, len(m_h)))
                    m_h = [m_h[i] for i in keep_idxs]
                    c_h = [c_h[i] for i in keep_idxs]
                    b_h = [b_h[i] for i in keep_idxs]

                # 3. Hybrid contour_relief sub-stack bondings & safe zone_foam_mm budget (<= 9.0 mm!)
                sub_stack_bondings: Optional[List[str]] = None
                layer_meta: Optional[List[Dict[str, Any]]] = None
                zone_foam_mm = DEFAULT_ZONE_FOAM_MM
                if style_prof == "contour_relief":
                    sub_stack_bondings = []
                    layer_meta = []
                    n_foam_spacers = 0
                    for li in range(len(m_h)):
                        if li == 0:
                            ssb = "FLAT_GLUE"
                        elif has_frame and li == len(m_h) - frame_tail:
                            ssb = "FOAM_SPACER"
                        elif has_frame and li > len(m_h) - frame_tail:
                            ssb = "ADHESIVE_SHEET"
                        elif li % 3 == 1 and n_foam_spacers < 3:
                            ssb = "FOAM_SPACER"
                        else:
                            ssb = "ADHESIVE_SHEET"
                        if ssb == "FOAM_SPACER":
                            n_foam_spacers += 1
                        sub_stack_bondings.append(ssb)
                        b_h[li] = "BASE_SHEET" if li == 0 else (
                            "FOAM_TAPE" if ssb == "FOAM_SPACER" else "FLAT_GLUE"
                        )
                        layer_meta.append(
                            LayerStackMetadata(
                                ramp_group=f"zone_{li // 3}",
                                depth_zone_id=li // 3,
                                sub_stack_bonding=ssb,
                                paper_finish="matte",
                            ).to_dict()
                        )
                    zone_foam_mm = round(rng.uniform(0.45, 0.90), 2)

                # Also exercise 16-ppm SDF cubic conversion on jagged variant to guard against libgeos noding hangs
                vec_paths_pt: Optional[List[str]] = None
                if fx["variant"] == 1:
                    t_st = time.perf_counter()
                    vec_paths_pt = [""] * len(m_h)
                    vec_paths_pt[1] = layer_stack.mask_to_cubic_d_pt(m_h[1], w_mm, h_mm, ppm=ppm, fill_hex=c_h[1])
                    if (time.perf_counter() - t_st) >= 5.0:
                        _fail(cid, f"Slow >5s mask_to_cubic_d_pt hang: {time.perf_counter() - t_st:.2f}s")

                # 4. AssemblyGuide.plan_foam & advise_foam
                t_st = time.perf_counter()
                placements, eff_bond, swatches, cols_72, lnames = assembly_guide.plan_foam(
                    m_h,
                    c_h,
                    b_h,
                    ppm,
                    is_led=is_led,
                    has_frame=has_frame,
                    palette_finishes=pal_fin,
                    style_profile=style_prof,
                    zone_foam_mm=zone_foam_mm,
                    sub_stack_bondings=sub_stack_bondings,
                    layer_metadata=layer_meta,
                )
                adv_f = assembly_guide.advise_foam(
                    m_h,
                    cols_72,
                    eff_bond,
                    ppm,
                    has_frame=has_frame,
                    mode=mode,
                    style_profile=style_prof,
                    zone_foam_mm=zone_foam_mm,
                    sub_stack_bondings=sub_stack_bondings,
                    precomputed_placements=placements,
                    precomputed_eff_bondings=eff_bond,
                )
                assert isinstance(adv_f, dict)
                if (time.perf_counter() - t_st) >= 5.0:
                    _fail(cid, f"Slow >5s plan_foam hang: {time.perf_counter() - t_st:.2f}s")

                # 5. CricutExporter.compile_svg
                t_st = time.perf_counter()
                raw_svg = tdp / f"{cid}_raw.svg"
                hard_svg = tdp / f"{cid}.svg"
                comp = cricut_exporter.compile_svg(
                    m_h,
                    cols_72,
                    lnames,
                    eff_bond,
                    p_h,
                    ppm,
                    w_mm,
                    h_mm,
                    raw_svg,
                    hard_svg,
                    vector_layer_paths_pt=vec_paths_pt,
                    style_profile=style_prof,
                )
                if (time.perf_counter() - t_st) >= 5.0:
                    _fail(cid, f"Slow >5s compile_svg hang: {time.perf_counter() - t_st:.2f}s")
                svg_path = Path(comp["svg_path"])
                svg_txt = svg_path.read_text(encoding="utf-8")
                _assert_valid_svg_xml_and_coords(svg_txt, cid)
                dims = read_svg_compiled_dims_mm(svg_path)
                assert dims is not None, f"{cid}: missing compiled width/height mm header"

                # 6. QualityGate.certify with real CriCanvas.wasm!
                max_p = quality_gate.count_max_pieces(m_h)
                cert = quality_gate.certify(
                    svg_path,
                    placements,
                    max_p,
                    float(comp["compiled_w_mm"]),
                    float(comp["compiled_h_mm"]),
                    len(m_h),
                    0,
                    wasm_audit_fn=run_wasm_single,
                    masks=m_h,
                    pen_draw_paths=p_h,
                    ppm=ppm,
                    colors=cols_72,
                    is_led=is_led,
                    min_neck_mm=(1.15 if style_prof == "contour_relief" else 1.0),
                    frame_tail=frame_tail,
                    mode=mode,
                    palette_finishes=pal_fin,
                    style_profile=style_prof,
                    zone_foam_mm=zone_foam_mm,
                    sub_stack_bondings=sub_stack_bondings,
                    layer_metadata=layer_meta,
                )
                wasm_row = cert["wasm"]
                qa_res = cert["qa"]
                scale_err = float(wasm_row.get("scale_err_mm", 999.0))
                if not wasm_row.get("pass") or scale_err > SCALE_ERR_MAX_MM:
                    _fail(cid, f"CriCanvas.wasm failed or scale_err_mm={scale_err} > {SCALE_ERR_MAX_MM}: {wasm_row}")

                if has_frame and style_prof == "contour_relief":
                    tot_h = float(qa_res["metrics"].get("total_stack_height_mm", 0.0))
                    if tot_h > MAX_STACK_HEIGHT_MM + 1e-6:
                        _fail(cid, f"Framed contour_relief total_stack_height_mm={tot_h:.2f} > {MAX_STACK_HEIGHT_MM}")

                # 7. VirtualCricutVM simulation (0 unhandled exceptions)
                t_st = time.perf_counter()
                vm_rep = quality_gate.simulate_virtual_cricut(
                    svg_path,
                    target_w_mm=float(comp["compiled_w_mm"]),
                    target_h_mm=float(comp["compiled_h_mm"]),
                    expect_pen=0,
                    run_wasm=False,
                )
                assert isinstance(vm_rep.to_dict(), dict)
                if (time.perf_counter() - t_st) >= 5.0:
                    _fail(cid, f"Slow >5s VirtualCricutVM hang: {time.perf_counter() - t_st:.2f}s")

                dt_s = time.perf_counter() - t0
                if dt_s >= 10.0:
                    _fail(cid, f"Per-stack wall-clock budget exceeded: {dt_s:.2f}s >= 10.0s")
            except Exception as exc:
                _fail(cid, f"Unhandled geometry stack exception: {type(exc).__name__}: {exc}")
                dt_s = time.perf_counter() - t0
            stats.record(cid, dt_s)

    stats.elapsed_s = time.perf_counter() - t_domain
    return stats


# ===========================================================================
# DOMAIN 4: Checkpoint Resume & Layer Recolor State-Machine Fuzzing
# ===========================================================================

def _assert_zero_leftover_stages(projects_dir: Path, pdir: Path, label: str) -> None:
    """Assert zero leftover _edit_stage* or ._gen_stage* directories exist after success or failure."""
    leftover_edit = list(pdir.glob("_edit_stage*"))
    assert not leftover_edit, f"{label}: leftover _edit_stage dirs in {pdir}: {leftover_edit}"
    leftover_gen = [c for c in projects_dir.iterdir() if c.name.startswith("._gen_stage")]
    assert not leftover_gen, f"{label}: leftover ._gen_stage dirs in {projects_dir}: {leftover_gen}"


def _extract_svg_fills_set(svg_path: Path) -> set[str]:
    txt = svg_path.read_text(encoding="utf-8")
    return {"#" + m.upper() for m in re.findall(r'fill="#([0-9A-Fa-f]{6})"', txt)}


def run_domain_4_state_machine_fuzz(
    seed: int,
    target_sequences: int,
    *,
    stop_on_first: bool = False,
    fast_seed: bool = False,
) -> DomainStats:
    """Fuzz randomized sequences of recolor_project_layers & resume_project (layers -> layers -> adapted)."""
    stats = DomainStats(domain="Domain4_Resume_Recolor_StateMachine")
    rng = random.Random(seed ^ 0xD404)
    t_domain = time.perf_counter()

    def _fail(case_id: str, msg: str) -> None:
        stats.failures.append(FuzzFailure(stats.domain, case_id, seed, msg))
        if stop_on_first:
            raise AssertionError(f"[{stats.domain}:{case_id}] {msg}")

    with tempfile.TemporaryDirectory(prefix="vibecut_fuzz_d4_") as td:
        tmp = Path(td)
        projects_dir = tmp / "projects"
        projects_dir.mkdir(parents=True, exist_ok=True)
        src_png = tmp / "seed_state.png"
        src_rgb = _make_clean_seed_png(src_png, rng)

        # Build 2 reusable golden template project directories (1 unlocked classic, 1 palette_locked=True)
        # and clone per sequence so 30+ full multi-step sequences run rapidly with real CriCanvas.wasm!
        tpl_root = tmp / "templates"
        tpl_root.mkdir(parents=True, exist_ok=True)

        locked_pal = ["#1B2A4A", "#1D7344", "#C8232C", "#F6F1E3"]
        locked_fin = {"#C8232C": "glitter", "#1D7344": "matte", "#F6F1E3": "shimmer", "#1B2A4A": "matte"}

        d4_w, d4_h, d4_l = (101.6, 101.6, 6)
        _seed_project_bundle(
            img_rgb=src_rgb,
            spec=CraftSpec(
                prompt="Pine tree under moon",
                mode="shadowbox_framed",
                w_mm=d4_w,
                h_mm=d4_h,
                frame_shape="arch",
                max_layers=d4_l,
                converter_id="v8_peel_hardened",
                use_semantic_adaptation=False,
                swarm_personas=1,
                max_orchestration_rounds=1,
            ),
            projects_dir=tpl_root,
            project_id="tpl_unlocked",
            fast_seed=fast_seed,
        )
        if target_sequences > 1:
            _seed_project_bundle(
                img_rgb=src_rgb,
                spec=CraftSpec(
                    prompt="Holiday pine tree using only midnight navy, emerald, glitter crimson, and ivory",
                    mode="shadowbox_framed",
                    w_mm=d4_w,
                    h_mm=d4_h,
                    frame_shape="arch",
                    max_layers=d4_l,
                    converter_id="v8_peel_hardened",
                    use_semantic_adaptation=False,
                    custom_palette=locked_pal,
                    palette_locked=True,
                    palette_finishes=locked_fin,
                    swarm_personas=1,
                    max_orchestration_rounds=1,
                ),
                projects_dir=tpl_root,
                project_id="tpl_locked",
                fast_seed=fast_seed,
            )

        import shutil

        for seq_idx in range(target_sequences):
            t0 = time.perf_counter()
            is_locked = (seq_idx % 2 == 1)
            cid = f"seq_{seq_idx:03d}_{'locked' if is_locked else 'unlocked'}"
            pid = f"fuzz_sm_{seq_idx:03d}"
            tpl_src = tpl_root / ("tpl_locked" if is_locked else "tpl_unlocked")
            pdir = projects_dir / pid
            shutil.copytree(tpl_src, pdir)
            # Rewrite project_id inside cloned manifest.json and state_meta.json
            for jf in ("manifest.json", "state_meta.json"):
                jp = pdir / jf
                obj = json.loads(jp.read_text(encoding="utf-8"))
                obj["project_id"] = pid
                jp.write_text(json.dumps(obj, indent=2), encoding="utf-8")

            try:
                cur_man = load_manifest(projects_dir, pid)
                cur_ver = int(cur_man["version"])
                n_layers = int(cur_man["layers"])

                if fast_seed:
                    steps = ["error_injected", "recolor_valid", "resume_layers_frame", "resume_layers_recolor"]
                elif seq_idx % 5 == 0:
                    # Canonical full spine: recolor -> error -> layers -> layers -> adapted
                    steps = ["recolor_valid", "error_injected", "resume_layers_frame", "resume_layers_recolor", "resume_adapted"]
                else:
                    # Randomized multi-step recolor/resume/error transition sequence
                    pool = ["recolor_valid", "resume_layers_frame", "resume_layers_recolor", "resume_adapted"]
                    rng.shuffle(pool)
                    steps = pool[:2] + ["error_injected"]
                    rng.shuffle(steps)

                for st_i, step_kind in enumerate(steps):
                    step_tag = f"{cid}_step{st_i}_{step_kind}"
                    man_before = load_manifest(projects_dir, pid)
                    ver_before = int(man_before["version"])
                    n_layers = int(man_before["layers"])
                    svg_before = (pdir / "cricut_joy_xtra.svg").read_bytes()

                    if step_kind == "recolor_valid":
                        l_idx = rng.randrange(max(1, n_layers))
                        hx = rng.choice(locked_pal) if is_locked else rng.choice(ALL_72_HEXES)
                        res = recolor_project_layers(pdir, {str(l_idx): hx}, run_wasm_single)
                        _assert_zero_leftover_stages(projects_dir, pdir, step_tag)
                        assert res.version == ver_before + 1, f"{step_tag}: non-monotonic version {res.version} vs {ver_before}"
                        cur_ver = res.version
                    elif step_kind == "resume_layers_frame":
                        new_frame = rng.choice(["arch", "oval", "scalloped"])
                        new_fil = rng.choice(["none", "botanical"])
                        res = resume_project(
                            pdir,
                            "layers",
                            run_wasm_single,
                            spec_updates={"frame_shape": new_frame, "filigree_style": new_fil},
                        )
                        _assert_zero_leftover_stages(projects_dir, pdir, step_tag)
                        assert res.version == ver_before + 1, f"{step_tag}: version {res.version} != {ver_before + 1}"
                        cur_ver = res.version
                    elif step_kind == "resume_layers_recolor":
                        clear_flag = (rng.randrange(3) == 0)
                        ov = None if clear_flag else {0: (locked_pal[0] if is_locked else rng.choice(ALL_72_HEXES))}
                        res = resume_project(
                            pdir,
                            "layers",
                            run_wasm_single,
                            layer_color_overrides=ov,
                            clear_layer_color_overrides=clear_flag,
                        )
                        _assert_zero_leftover_stages(projects_dir, pdir, step_tag)
                        assert res.version == ver_before + 1
                        cur_ver = res.version
                    elif step_kind == "resume_adapted":
                        new_max_l = 6 if fast_seed else rng.choice([6, 7])
                        new_frame_ad = "arch" if fast_seed else rng.choice(["arch", "oval"])
                        res = resume_project(
                            pdir,
                            "adapted",
                            run_wasm_single,
                            spec_updates={"max_layers": new_max_l, "frame_shape": new_frame_ad},
                            clear_layer_color_overrides=True,
                        )
                        _assert_zero_leftover_stages(projects_dir, pdir, step_tag)
                        assert res.version == ver_before + 1
                        cur_ver = res.version
                    elif step_kind == "error_injected":
                        err_choice = (seq_idx + st_i) % 4
                        got_expected_err = False
                        try:
                            if err_choice == 0:
                                # Incompatible dimension change from 'layers' checkpoint
                                resume_project(pdir, "layers", run_wasm_single, spec_updates={"w_mm": 203.2, "h_mm": 203.2})
                            elif err_choice == 1:
                                # Invalid hex color override
                                recolor_project_layers(pdir, {"0": "#NOTHEX"}, run_wasm_single)
                            elif err_choice == 2:
                                # Invalid checkpoint name
                                resume_project(pdir, "invalid_ckpt", run_wasm_single)
                            else:
                                # Out-of-range layer index
                                recolor_project_layers(pdir, {"99": "#FFFFFF"}, run_wasm_single)
                        except ValueError:
                            got_expected_err = True
                        _assert_zero_leftover_stages(projects_dir, pdir, step_tag)
                        if not got_expected_err:
                            _fail(step_tag, f"Expected ValueError on err_choice={err_choice}")
                        man_after_err = load_manifest(projects_dir, pid)
                        if int(man_after_err["version"]) != ver_before:
                            _fail(step_tag, f"Failed edit mutated version {ver_before} -> {man_after_err['version']}")
                        if (pdir / "cricut_joy_xtra.svg").read_bytes() != svg_before:
                            _fail(step_tag, "Failed edit corrupted live cricut_joy_xtra.svg")
                        continue

                    # Post-step invariants after every succeeded transition
                    man_after = load_manifest(projects_dir, pid)
                    assert int(man_after["version"]) == cur_ver
                    if bool(man_after["spec"].get("palette_locked")) != is_locked:
                        _fail(step_tag, f"palette_locked drifted to {man_after['spec'].get('palette_locked')} (expected {is_locked})")
                    if is_locked:
                        svg_fills = _extract_svg_fills_set(pdir / "cricut_joy_xtra.svg")
                        unowned = svg_fills - set(locked_pal)
                        if unowned:
                            _fail(step_tag, f"Locked palette leaked unowned SVG fill hexes: {sorted(unowned)}")

                cleanup_stale_stages(projects_dir)
                _assert_zero_leftover_stages(projects_dir, pdir, cid)
            except Exception as exc:
                _fail(cid, f"Unhandled state-machine exception: {type(exc).__name__}: {exc}")
            stats.record(cid, time.perf_counter() - t0)

    stats.elapsed_s = time.perf_counter() - t_domain
    return stats


# ===========================================================================
# CLI Runner & Campaign Orchestrator
# ===========================================================================

def run_campaign(
    seed: int,
    *,
    d1_cases: int,
    d2_cases: int,
    d3_cases: int,
    d4_sequences: int,
    stop_on_first: bool = False,
    domains: Sequence[int] = (1, 2, 3, 4),
    fast_seed: bool = False,
) -> Tuple[List[DomainStats], float]:
    """Execute selected fuzz domains deterministically for a given seed and return telemetry."""
    t0 = time.perf_counter()
    orig_gem = os.environ.pop("GEMINI_API_KEY", None)
    orig_goog = os.environ.pop("GOOGLE_API_KEY", None)
    out: List[DomainStats] = []
    runners: Tuple[Tuple[int, Callable[[], DomainStats]], ...] = (
        (1, lambda: run_domain_1_boundary_fuzz(seed, d1_cases, stop_on_first=stop_on_first, fast_seed=fast_seed)),
        (2, lambda: run_domain_2_typography_fuzz(seed, d2_cases, stop_on_first=stop_on_first)),
        (3, lambda: run_domain_3_geometry_fuzz(seed, d3_cases, stop_on_first=stop_on_first)),
        (4, lambda: run_domain_4_state_machine_fuzz(seed, d4_sequences, stop_on_first=stop_on_first, fast_seed=fast_seed)),
    )
    try:
        for d_num, fn in runners:
            if d_num not in domains:
                continue
            s = fn()
            status = "PASS" if not s.failures else f"FAIL ({len(s.failures)} failures)"
            print(
                f"  [{status}] {s.domain}: {s.cases_executed} cases in {s.elapsed_s:.2f}s "
                f"(max_case={s.max_case_s:.2f}s on {s.max_case_id})",
                flush=True,
            )
            for f in s.failures[:20]:
                print(f"    -> {f.case_id}: {f.detail}", flush=True)
            out.append(s)
    finally:
        if orig_gem is not None:
            os.environ["GEMINI_API_KEY"] = orig_gem
        if orig_goog is not None:
            os.environ["GOOGLE_API_KEY"] = orig_goog
    return out, (time.perf_counter() - t0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="VibeCut Cardstock Studio Continuous Property & Adversarial Fuzz Suite")
    parser.add_argument("--seed", type=int, default=20261226, help="Deterministic PRNG base seed")
    parser.add_argument("--iterations", type=int, default=None, help="Total fuzz iteration target across all 4 domains")
    parser.add_argument("--quick", action="store_true", help="Fast CI / Gate 1 profile (< 45s)")
    parser.add_argument("--soak", action="store_true", help="Deep 500+ iteration soak campaign")
    parser.add_argument("--stop-on-first", action="store_true", help="Raise immediately on first failure")
    parser.add_argument("--domain", type=str, default="all", help="Comma-separated domain numbers (1,2,3,4 or all)")
    args = parser.parse_args(argv)

    is_quick = bool(args.quick and not args.soak and args.iterations is None)
    if args.iterations is not None:
        tot = max(16, int(args.iterations))
        d1 = max(8, int(round(tot * 0.56)))
        d2 = max(4, int(round(tot * 0.20)))
        d3 = max(3, int(round(tot * 0.15)))
        d4 = max(2, tot - d1 - d2 - d3)
    elif is_quick:
        d1, d2, d3, d4 = 160, 4, 3, 1
    else:
        # Default & --soak: >= 250 Domain 1, >= 80 Domain 2, >= 60 Domain 3, >= 30 Domain 4 -> 506 cases!
        d1, d2, d3, d4 = 312, 92, 68, 34

    if args.domain.strip().lower() == "all":
        doms = (1, 2, 3, 4)
    else:
        doms = tuple(int(x.strip()) for x in args.domain.split(",") if x.strip().isdigit())

    profile = "QUICK" if is_quick else "SOAK"
    print(f"=== VibeCut Fuzz Campaign [{profile}] seed={args.seed} domains={doms} targets=({d1}, {d2}, {d3}, {d4}) ===", flush=True)
    all_stats, total_s = run_campaign(
        args.seed,
        d1_cases=d1,
        d2_cases=d2,
        d3_cases=d3,
        d4_sequences=d4,
        stop_on_first=args.stop_on_first,
        domains=doms,
        fast_seed=is_quick,
    )

    total_cases = sum(s.cases_executed for s in all_stats)
    all_failures = [f for s in all_stats for f in s.failures]
    if all_failures:
        print(f"\nDISCOVERED {len(all_failures)} FUZZ FAILURE(S):")
        for f in all_failures[:40]:
            print(f"  - [{f.domain}] {f.case_id} (seed={f.seed}): {f.detail}")
        return 1

    print(f"FUZZ SUITE PASS: {total_cases} deterministic property/adversarial cases in {total_s:.2f}s (0 failures).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
