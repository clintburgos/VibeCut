"""Verification suite for §14 DRY Dual-Driver Antigravity Plugin, Stdio MCP Server, and Single-File MCP App."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PLUGIN_DIR = ROOT / ".agents" / "plugins" / "vibecut"
ALLOWED_PLUGIN_JSON_FIELDS = frozenset({
    "name",
    "displayName",
    "description",
    "logo",
    "suggestedPrompts",
    "repository",
    "version",
    "author",
    "homepage",
    "disabled",
})


def _parse_frontmatter(md_text: str) -> Dict[str, str]:
    m = re.match(r"^---\s*\n([\s\S]*?)\n---\s*\n", md_text)
    assert m is not None, "Missing YAML frontmatter block (--- ... ---)"
    out: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line and not line.strip().startswith("#"):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def test_plugin_bundle_and_single_file_app() -> None:
    """Validate plugin.json strict allowlist, mcp_config.json, portable run_mcp.sh, agent frontmatter, and single-file studio.html."""
    pjson_path = PLUGIN_DIR / "plugin.json"
    assert pjson_path.is_file(), f"Missing {pjson_path}"
    pjson = json.loads(pjson_path.read_text(encoding="utf-8"))
    extra = set(pjson.keys()) - ALLOWED_PLUGIN_JSON_FIELDS
    assert not extra, f"Unknown top-level keys in plugin.json: {extra}"
    assert pjson.get("name") == "vibecut"
    assert len(pjson.get("suggestedPrompts") or []) == 3

    logo_rel = str(pjson.get("logo") or "")
    logo_path = PLUGIN_DIR / logo_rel
    assert logo_path.is_file(), f"Missing plugin logo {logo_path}"
    logo_root = ET.fromstring(logo_path.read_text(encoding="utf-8"))
    assert logo_root.attrib.get("width") == "128" and logo_root.attrib.get("height") == "128"

    mcfg_path = PLUGIN_DIR / "mcp_config.json"
    assert mcfg_path.is_file()
    mcfg = json.loads(mcfg_path.read_text(encoding="utf-8"))
    assert "variables" not in mcfg, "mcp_config.json must NOT declare top-level variables"
    srv = (mcfg.get("mcpServers") or {}).get("vibecut-studio") or {}
    assert "variables" not in srv, "vibecut-studio server config must NOT declare variables"
    assert srv.get("command") == "${PLUGIN_ROOT}/bin/run_mcp.sh"
    assert srv.get("args") == ["--data-dir", "${PLUGIN_DATA}"]
    assert "${PLUGIN_ROOT}" not in str(srv.get("cwd") or ""), "cwd must not contain ${PLUGIN_ROOT}"

    run_sh = PLUGIN_DIR / "bin" / "run_mcp.sh"
    assert run_sh.is_file() and os.access(run_sh, os.X_OK), "bin/run_mcp.sh must exist and be executable"
    run_txt = run_sh.read_text(encoding="utf-8")
    assert "/Users/" not in run_txt and "sys.path" not in run_txt

    skill_md = PLUGIN_DIR / "skills" / "vibecut" / "SKILL.md"
    assert skill_md.is_file()
    skill_fm = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
    assert skill_fm.get("name") == "vibecut"
    skill_body = skill_md.read_text(encoding="utf-8")
    for req_tok in ("vibecut_open_studio", "blind-eye-judge", "aesthetic-judge", "vibecut_submit_visual_audit", "confirmed_by_user"):
        assert req_tok in skill_body, f"SKILL.md missing workflow token {req_tok!r}"

    for agent_name in ("director.md", "blind-eye-judge.md", "aesthetic-judge.md"):
        ap = PLUGIN_DIR / "agents" / agent_name
        assert ap.is_file(), f"Missing agent file {ap}"
        txt = ap.read_text(encoding="utf-8")
        fm = _parse_frontmatter(txt)
        assert fm.get("subagent") == "true", f"{agent_name} must declare subagent: true"
        assert fm.get("mainAgent") == "false", f"{agent_name} must declare mainAgent: false"
        assert "tools" in fm, f"{agent_name} must declare tools: [...]"
        assert "model" not in fm and "color" not in fm, f"{agent_name} must omit model & color: {fm}"
        assert "engine/ai_driver.py" in txt, f"{agent_name} should reference shared engine/ai_driver.py schemas"
        if agent_name == "blind-eye-judge.md":
            assert fm.get("tools") == "[read_file]", f"blind-eye-judge.md must strictly declare tools: [read_file], got {fm.get('tools')!r}"

    # Parity check with engine/ai_driver.py + director.md + build_director_prompt
    from engine import ai_driver
    from contracts import CraftSpec

    assert hasattr(ai_driver, "AI_SCHEMAS")
    for s_key in ("director_plan", "blind_eye_step1", "blind_eye_step2b", "aesthetic_judge"):
        assert s_key in ai_driver.AI_SCHEMAS
    dp_props = (ai_driver.AI_SCHEMAS["director_plan"] or {}).get("properties") or {}
    for core_field in ("z_planes", "focal_heroes", "focal_subjects", "pen_accents"):
        assert core_field in dp_props, f"AI_SCHEMAS['director_plan'] missing {core_field!r}"
    dir_md_txt = (PLUGIN_DIR / "agents" / "director.md").read_text(encoding="utf-8")
    for doc_field in ("mood", "story_essence", "frame_recommendation", "rationale", "hero_objects", "focal_heroes", "expected_symmetry", "z_planes", "text_layer", "lighting_note"):
        assert doc_field in dir_md_txt, f"director.md missing canonical field {doc_field!r}"
    built_dp_prompt = ai_driver.build_director_prompt(CraftSpec(prompt="test pine forest"))
    for p_tok in ("story_essence", "z_planes", "focal_heroes", "frame_recommendation"):
        assert p_tok in built_dp_prompt, f"build_director_prompt missing {p_tok!r}"

    # Verify symlinked parent directory containment on _read_bounded_local_path
    from mcp_server import vibecut_mcp
    with tempfile.TemporaryDirectory(prefix="vibecut_sym_chk_") as td_sym:
        real_dir = Path(td_sym) / "real"
        real_dir.mkdir()
        real_file = real_dir / "art.png"
        real_file.write_bytes(b"pngdata")
        assert vibecut_mcp._read_bounded_local_path(str(real_file)) == b"pngdata"
        sym_dir = Path(td_sym) / "sym_parent"
        try:
            sym_dir.symlink_to(real_dir, target_is_directory=True)
            rejected = False
            try:
                vibecut_mcp._read_bounded_local_path(str(sym_dir / "art.png"))
            except ValueError:
                rejected = True
            assert rejected, "_read_bounded_local_path must reject symlinked parent directories"
        except OSError:
            pass

    # Verify single-file MCP App HTML compliance (<= 10 MiB, zero external <script src>/<link href>)
    from web.build_mcp_app import MAX_MCP_APP_HTML_BYTES, build_mcp_app_html

    app_html = build_mcp_app_html(ROOT / "web")
    encoded = app_html.encode("utf-8")
    assert 10_000 < len(encoded) <= MAX_MCP_APP_HTML_BYTES, f"Unexpected bundle size: {len(encoded)} bytes"
    assert not re.search(r'<script\b[^>]*\bsrc=', app_html, re.I), "Bundled MCP App must inline all JS (default-src 'none')"
    assert not re.search(r'<link\b[^>]*rel=["\']stylesheet["\']', app_html, re.I), "Bundled MCP App must inline CSS (default-src 'none')"
    for needle in ("IS_MCP_APP_HOST", "ui/initialize", "ui/notifications/initialized", "getHostCapabilities", "vibecut_app_read_artifact", "srcdoc"):
        assert needle in app_html, f"Single-file studio.html missing MCP App adapter symbol {needle!r}"

    print("[PASS] Plugin manifest/agents/SKILL + Single-file ui://vibecut/studio.html compliance")


def _make_sample_craft_png(path: Path) -> None:
    im = Image.new("RGB", (512, 512), (27, 42, 74))
    d = ImageDraw.Draw(im)
    d.ellipse([176, 60, 336, 220], fill=(246, 241, 227))
    d.polygon([(256, 140), (140, 420), (372, 420)], fill=(29, 115, 68))
    d.rectangle([0, 410, 512, 512], fill=(27, 67, 44))
    im.save(path, format="PNG")


def test_stdio_mcp_roundtrip_and_guards() -> None:
    """Spawn bin/run_mcp.sh over real stdio pipes and verify full MCP handshake, 7 tools, 1 MiB cap, stdout isolation & safety guards."""
    with tempfile.TemporaryDirectory(prefix="vibecut_mcp_test_") as td:
        tmp = Path(td)
        projects_dir = tmp / "projects"
        data_dir = tmp / "plugin_data"
        art_dir = tmp / "host_art"
        projects_dir.mkdir(parents=True, exist_ok=True)
        art_dir.mkdir(parents=True, exist_ok=True)

        src_png = art_dir / "source_host.png"
        _make_sample_craft_png(src_png)

        env = {**os.environ, "GEMINI_API_KEY": "AIza_DUMMY_HOST_DRIVER_MUST_NOT_USE", "GOOGLE_API_KEY": "AIza_DUMMY_HOST_DRIVER_MUST_NOT_USE"}
        proc = subprocess.Popen(
            [
                str(PLUGIN_DIR / "bin" / "run_mcp.sh"),
                "--data-dir",
                str(data_dir),
                "--projects-dir",
                str(projects_dir),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=str(ROOT),
        )
        assert proc.stdin is not None and proc.stdout is not None

        req_seq = 0

        def send_msg(obj: Dict[str, Any]) -> None:
            raw = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
            proc.stdin.write(raw)
            proc.stdin.flush()

        def rpc(method: str, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
            nonlocal req_seq
            req_seq += 1
            rid = req_seq
            send_msg({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
            line = proc.stdout.readline()
            assert line, f"MCP server EOF waiting for {method}. stderr={proc.stderr.read().decode('utf-8', errors='replace') if proc.stderr else ''}"
            assert len(line) <= 1_048_576, f"JSON-RPC response exceeded 1 MiB: {len(line)} bytes"
            resp = json.loads(line.decode("utf-8"))
            assert resp.get("id") == rid, f"Mismatched JSON-RPC id: {resp}"
            assert "error" not in resp, f"JSON-RPC error on {method}: {resp['error']}"
            return resp["result"]

        try:
            init_res = rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1.0"}})
            assert init_res["serverInfo"]["name"] == "vibecut-studio"
            assert "tools" in init_res["capabilities"] and "resources" in init_res["capabilities"]

            # Notification (no id -> zero response emitted)
            send_msg({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
            assert rpc("ping") == {}

            # Resource check
            rlist = rpc("resources/list")
            res_entries = rlist.get("resources") or []
            assert any(r["uri"] == "ui://vibecut/studio.html" and r["mimeType"] == "text/html;profile=mcp-app" for r in res_entries)
            rread = rpc("resources/read", {"uri": "ui://vibecut/studio.html"})
            rc0 = rread["contents"][0]
            assert rc0["mimeType"] == "text/html;profile=mcp-app"
            assert rc0["_meta"]["ui"]["prefersBorder"] is False
            assert "<script>" in rc0["text"] and "<style>" in rc0["text"]

            # Tools list check
            tlist = rpc("tools/list")
            tools = {t["name"]: t for t in tlist["tools"]}
            expected_7 = {
                "vibecut_open_studio",
                "vibecut_create_or_update_draft",
                "vibecut_ingest_artwork",
                "vibecut_compile_and_audit",
                "vibecut_recolor_or_resume",
                "vibecut_submit_visual_audit",
                "vibecut_export_or_send_cricut",
            }
            assert expected_7.issubset(set(tools.keys())), f"Missing tools: {expected_7 - set(tools.keys())}"
            open_tool = tools["vibecut_open_studio"]
            assert open_tool["_meta"]["ui"]["resourceUri"] == "ui://vibecut/studio.html"
            eps = open_tool["_meta"]["com.google.antigravity/ui"]["entrypoints"]
            assert any(e["type"] == "aux_pane" and e.get("hideFloatingComposer") is True for e in eps)
            assert any(e["type"] == "global" for e in eps)
            assert tools["vibecut_app_read_artifact"]["_meta"]["ui"]["visibility"] == ["app"]

            # 1. vibecut_open_studio({})
            open_res = rpc("tools/call", {"name": "vibecut_open_studio", "arguments": {}})
            assert not open_res.get("isError")

            # 2. vibecut_create_or_update_draft (with §11/§13 fields)
            draft_res = rpc("tools/call", {
                "name": "vibecut_create_or_update_draft",
                "arguments": {
                    "prompt": "8x8 cozy winter pine tree shadow box",
                    "size_preset": "8x8",
                    "style_profile": "contour_relief",
                    "max_layers": 14,
                    "font_style": "classic_serif",
                    "custom_palette": ["#C8232C", "#1D7344", "#FFFFFF", "#1B2A4A"],
                    "palette_locked": True,
                    "palette_finishes": {"#C8232C": "glitter", "#1D7344": "matte", "#FFFFFF": "shimmer", "#1B2A4A": "matte"},
                },
            })
            assert not draft_res.get("isError"), draft_res
            dsc = draft_res["structuredContent"]
            pid = dsc["project_id"]
            assert dsc["spec"]["w_mm"] == 203.2 and dsc["spec"]["max_layers"] == 14
            assert dsc["spec"]["style_profile"] == "contour_relief" and dsc["spec"]["font_style"] == "classic_serif"

            # Update draft back to fast classic 8L 5x7 for rapid compilation check in test
            rpc("tools/call", {
                "name": "vibecut_create_or_update_draft",
                "arguments": {
                    "project_id": pid,
                    "size_preset": "5x7",
                    "style_profile": "classic",
                    "max_layers": 8,
                    "palette_locked": False,
                },
            })

            # 3. vibecut_ingest_artwork
            ing_res = rpc("tools/call", {
                "name": "vibecut_ingest_artwork",
                "arguments": {
                    "project_id": pid,
                    "source_image_path": str(src_png),
                    "adapted_image_path": str(src_png),
                    "adaptation_plan": {
                        "story_essence": "A stylized green pine tree under a bright ivory moon against midnight sky.",
                        "z_planes": [
                            {"z_idx": 0, "role": "midnight_sky", "swatch_hex": "#1B2A4A", "anchor_mode": "base_full"},
                            {"z_idx": 1, "role": "ivory_moon", "swatch_hex": "#F6F1E3", "anchor_mode": "backed_window"},
                            {"z_idx": 2, "role": "pine_tree", "swatch_hex": "#1D7344", "anchor_mode": "frame_anchored"},
                            {"z_idx": 3, "role": "foreground_hill", "swatch_hex": "#1B432C", "anchor_mode": "frame_anchored"},
                        ],
                        "focal_heroes": [{"name": "pine_tree", "role": "pine_tree", "target_z_idx": 2}],
                    },
                },
            })
            assert not ing_res.get("isError"), ing_res
            assert ing_res["structuredContent"]["stage"] == "adapted"

            # 4. vibecut_compile_and_audit (with spec_updates & use_host_driver=True even when dummy GEMINI_API_KEY is set)
            comp_res = rpc("tools/call", {
                "name": "vibecut_compile_and_audit",
                "arguments": {"project_id": pid, "use_host_driver": True, "spec_updates": {"max_layers": 6}},
            })
            assert not comp_res.get("isError"), comp_res
            csc = comp_res["structuredContent"]
            assert csc["qa_score"] == "10/10" and csc["wasm_pass"] is True
            assert Path(csc["artifacts"]["preview_25d_path"]).is_file()
            assert Path(csc["artifacts"]["cricut_svg_path"]).is_file()
            assert isinstance(csc.get("bundle"), dict) and len(csc["bundle"].get("swatches") or []) >= 1
            assert isinstance(csc["bundle"].get("qa_checks"), dict)
            assert csc["bundle"].get("compiled_w_mm") is not None

            # App-only artifact reader (data_uri + 3D HTML text + prefs)
            art_img = rpc("tools/call", {"name": "vibecut_app_read_artifact", "arguments": {"project_id": pid, "filename": "preview_25d.png", "mode": "data_uri"}})
            assert not art_img.get("isError"), art_img
            assert art_img["structuredContent"]["data_uri"].startswith("data:image/"), art_img
            art_3d = rpc("tools/call", {"name": "vibecut_app_read_artifact", "arguments": {"project_id": pid, "filename": "3d_explorer.html", "mode": "text"}})
            assert "<html" in art_3d["structuredContent"]["text"].lower()
            pref_res = rpc("tools/call", {"name": "vibecut_app_save_ui_prefs", "arguments": {"theme_pref": "dark", "illumination_mode": "warm_2700k", "mat_units": "in"}})
            assert pref_res["structuredContent"]["theme_pref"] == "dark"
            assert pref_res["structuredContent"]["illumination_mode"] == "warm_2700k"
            assert pref_res["structuredContent"]["mat_units"] == "in"

            # Spatial Region Highlight & Callout over stdio MCP
            ann_res = rpc("tools/call", {
                "name": "vibecut_app_studio_action",
                "arguments": {
                    "action": "save_annotations",
                    "project_id": pid,
                    "payload": {
                        "target_artifact": "source_img",
                        "region_annotations": [
                            {"bbox_1000": [150, 260, 420, 740], "comment": "Add golden crescent moon"}
                        ],
                    },
                },
            })
            assert not ann_res.get("isError"), ann_res
            assert Path(ann_res["structuredContent"]["artifacts"]["region_callout_path"]).is_file()
            art_co = rpc("tools/call", {"name": "vibecut_app_read_artifact", "arguments": {"project_id": pid, "filename": "region_callout.png", "mode": "data_uri"}})
            assert art_co["structuredContent"]["data_uri"].startswith("data:image/")

            # Maker Suite stdio MCP roundtrip + path-confinement & malformed-input hardening
            ms_prev = rpc("tools/call", {
                "name": "vibecut_app_studio_action",
                "arguments": {
                    "action": "maker_suite_preview",
                    "payload": {
                        "spec": {
                            "prompt": "5x7 winter hearth",
                            "ergonomic_preset": "gentle_hands",
                            "time_budget_min": 45,
                            "heirloom_dedication": "FOR MAYA 2026",
                            "heirloom_keepsake_pocket": True,
                            "personal_inlay_motif": "sleeping_cat",
                        },
                        "include_svgs": True,
                    },
                },
            })
            assert not ms_prev.get("isError"), ms_prev
            ms_sc = ms_prev["structuredContent"]["maker_suite"]
            assert "<svg" in ms_sc["test_coupon"]["svg_text"] and "<svg" in ms_sc["registration_jig"]["svg_text"]

            ms_bad = rpc("tools/call", {
                "name": "vibecut_app_studio_action",
                "arguments": {"action": "maker_suite_preview", "payload": {"swatches": "not-a-list"}},
            })
            assert ms_bad.get("isError") is True

            ms_state = rpc("tools/call", {
                "name": "vibecut_app_get_state",
                "arguments": {"action": "maker_suite", "project_id": pid},
            })
            assert not ms_state.get("isError"), ms_state
            assert isinstance(ms_state["structuredContent"]["maker_suite"]["tsuri_heatmap"], dict)

            for mf_name, mf_mode in (("test_cut_coupon.svg", "text"), ("registration_jig.svg", "text"), ("tsuri_heatmap.json", "json")):
                mf_res = rpc("tools/call", {
                    "name": "vibecut_app_read_artifact",
                    "arguments": {"project_id": pid, "filename": mf_name, "mode": mf_mode},
                })
                assert not mf_res.get("isError"), (mf_name, mf_res)

            trav_res = rpc("tools/call", {
                "name": "vibecut_app_get_state",
                "arguments": {"action": "maker_suite", "project_id": "../escape"},
            })
            assert trav_res.get("isError") is True

            # 5. vibecut_recolor_or_resume
            rec_res = rpc("tools/call", {
                "name": "vibecut_recolor_or_resume",
                "arguments": {"project_id": pid, "recolor_only": True, "layer_color_overrides": {"1": "#C8232C"}},
            })
            assert not rec_res.get("isError"), rec_res
            assert rec_res["structuredContent"]["qa_score"] == "10/10"
            assert isinstance(rec_res["structuredContent"].get("bundle"), dict)
            assert len(rec_res["structuredContent"]["bundle"].get("swatches") or []) >= 1

            # 6. vibecut_submit_visual_audit (PASS then FAIL severe defect)
            pass_audit = rpc("tools/call", {
                "name": "vibecut_submit_visual_audit",
                "arguments": {
                    "project_id": pid,
                    "blind_eye": {"observed_scene": "Layered pine tree beneath ivory moon", "observed_objects": ["pine tree", "moon"], "visual_craft_score": 9.0},
                    "aesthetic_judge": {
                        "axes": {"silhouette_craftsmanship": 9.0, "composition_and_framing": 8.8, "color_harmony_and_figure_ground": 9.0, "communicative_cardstock_fidelity": 8.9, "gallery_appeal": 9.0},
                        "fatal_aesthetic_flaw": False,
                        "verdict_summary": "Crisp layered paper craft.",
                    },
                },
            })
            assert pass_audit["structuredContent"]["ready_to_cut"] is True
            pa_ok = pass_audit["structuredContent"]["perceptual_audit"]
            assert isinstance(pa_ok.get("metrics", {}).get("blind_eye"), dict)
            assert isinstance(pa_ok.get("metrics", {}).get("aesthetic_judge"), dict)
            assert abs(float(pa_ok["aesthetic_score"]) - 8.94) <= 0.02

            # Confirmed user guard on :9222 even when clean
            guard_res = rpc("tools/call", {
                "name": "vibecut_export_or_send_cricut",
                "arguments": {"action": "send_to_design_space", "project_id": pid, "confirmed_by_user": False},
            })
            assert guard_res.get("isError") is True
            assert guard_res["structuredContent"].get("confirmation_required") is True

            # Low Aesthetic score (< 8.0) without fatal flag must FAIL & set ready_to_cut=False
            low_score_audit = rpc("tools/call", {
                "name": "vibecut_submit_visual_audit",
                "arguments": {
                    "project_id": pid,
                    "blind_eye_step1": {"observed_scene": "Pine tree", "visual_craft_score": 7.4},
                    "aesthetic_judge": {
                        "axes": {"silhouette_craftsmanship": 7.0, "composition_and_framing": 7.5, "color_harmony_and_figure_ground": 7.5, "communicative_cardstock_fidelity": 7.5, "gallery_appeal": 7.5},
                        "fatal_aesthetic_flaw": False,
                    },
                },
            })
            assert low_score_audit["structuredContent"]["ready_to_cut"] is False
            assert low_score_audit["structuredContent"]["qa_overall"] == "FAIL"

            # Step 2B symmetry & punctuation defect must emit SEVERE_BROKEN_MOTIF_SYMMETRY & SEVERE_MISSING_GLYPH_COMPONENT
            step2b_fail = rpc("tools/call", {
                "name": "vibecut_submit_visual_audit",
                "arguments": {
                    "project_id": pid,
                    "blind_eye_step1": {"observed_scene": "Flower and plaque", "visual_craft_score": 8.5, "has_shredded_or_floating_subject": False},
                    "blind_eye_step2b": {
                        "hero_verdicts": [
                            {"hero_name": "pine_rosette", "present": True, "recognizable": True, "shape_crisp": True, "distinct_from_background": True, "symmetry_intact": False, "defect_type": "broken_symmetry", "evidence": "Missing bottom petal"},
                        ],
                        "typography_verdict": {"expected_text": "LEO IS 8!", "observed_text": "LEO IS 8", "exact_match_including_punctuation": False, "missing_or_merged_glyphs": ["! dot"]},
                    },
                    "aesthetic_judge": {"axes": {"silhouette_craftsmanship": 8.2, "composition_and_framing": 8.2, "color_harmony_and_figure_ground": 8.2, "communicative_cardstock_fidelity": 8.2, "gallery_appeal": 8.2}, "fatal_aesthetic_flaw": False},
                },
            })
            s2_codes = {d.get("code") for d in step2b_fail["structuredContent"]["severe_defects"]}
            assert "SEVERE_BROKEN_MOTIF_SYMMETRY" in s2_codes, s2_codes
            assert "SEVERE_MISSING_GLYPH_COMPONENT" in s2_codes, s2_codes
            assert step2b_fail["structuredContent"]["ready_to_cut"] is False

            fail_audit = rpc("tools/call", {
                "name": "vibecut_submit_visual_audit",
                "arguments": {
                    "project_id": pid,
                    "blind_eye": {"observed_scene": "Broken rosette ornament", "visual_craft_score": 4.2, "has_shredded_or_floating_subject": True},
                    "aesthetic_judge": {
                        "axes": {"silhouette_craftsmanship": 3.5, "composition_and_framing": 7.0, "color_harmony_and_figure_ground": 7.0, "communicative_cardstock_fidelity": 5.0, "gallery_appeal": 4.0},
                        "fatal_aesthetic_flaw": True,
                        "severe_defect_category": "SEVERE_BROKEN_MOTIF_SYMMETRY",
                        "severe_reason": "Missing bottom-left flower petal.",
                    },
                },
            })
            assert fail_audit["structuredContent"]["ready_to_cut"] is False
            assert fail_audit["structuredContent"]["qa_overall"] == "FAIL"
            assert any(d.get("code") == "BLIND_EYE_SHREDDED_HERO" for d in fail_audit["structuredContent"]["severe_defects"])

            # 7. Blocked export guard (409)
            blk_res = rpc("tools/call", {
                "name": "vibecut_export_or_send_cricut",
                "arguments": {"action": "send_to_design_space", "project_id": pid, "confirmed_by_user": True},
            })
            assert blk_res.get("isError") is True
            assert blk_res["structuredContent"].get("status_code") == 409
            assert blk_res["structuredContent"].get("blocked") is True
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.terminate()
            proc.wait(timeout=5)

    print("[PASS] Stdio MCP roundtrip across all 7 tools + app-only tools + 1 MiB cap + stdout isolation + guards")


def main() -> int:
    t0 = time.perf_counter()
    test_plugin_bundle_and_single_file_app()
    test_stdio_mcp_roundtrip_and_guards()
    print(f"MCP PLUGIN & APP SUITE PASS in {time.perf_counter() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
