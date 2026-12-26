#!/usr/bin/env python3
"""Pure-stdlib JSON-RPC 2.0 stdio MCP Server + MCP App host backend for VibeCut Studio."""
from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, BinaryIO, Dict, List, Optional, Sequence
import uuid

from contracts import (
    ALLOWED_ARTIFACT_FILES,
    CraftSpec,
    DEFAULT_ZONE_FOAM_MM,
    MAX_UPLOAD_BYTES,
    PROJECT_ID_RE,
    ProjectNotFoundError,
    SevereQualityDefectError,
    VALID_RESUME_CHECKPOINTS,
    resolve_cricut_material_query,
    resolve_env_gemini_api_key,
    validate_and_normalize_spec,
)
from engine import cricut_bridge
from engine.editor import recolor_project_layers, resume_project
from engine.pipeline import (
    generate_project as run_generate_project,
    list_converters,
    list_samples,
    list_swatch_catalog,
    optimize_prompt as run_optimize_prompt,
    resolve_sample,
)
from engine.store import (
    get_project_lock,
    json_safe,
    list_projects as store_list_projects,
    load_confined_adaptation_plan,
    load_confined_image_rgb,
    load_manifest as store_load_manifest,
    resolve_project_artifact,
    validate_project_dir,
)
from qa.wasm_runner import run_wasm_single
from web.build_mcp_app import MAX_MCP_APP_HTML_BYTES, build_mcp_app_html

ROOT = Path(__file__).resolve().parent.parent
PROJECTS_DIR: Path = ROOT / "projects"
DATA_DIR: Path = ROOT / "projects" / ".vibecut_mcp_data"
CRICUT_STAGING_ROOT: Optional[Path] = None

STUDIO_RESOURCE_URI = "ui://vibecut/studio.html"
STUDIO_MIME_TYPE = "text/html;profile=mcp-app"
MAX_CALL_TOOL_RESULT_BYTES = 1_048_576  # 1 MiB trajectory step ceiling
_SAFE_CALL_TOOL_BUDGET_BYTES = 960_000

_SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json",
    ".zip": "application/zip",
    ".txt": "text/plain; charset=utf-8",
}


def _ui_prefs_path() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR / "ui_prefs.json"


def _load_ui_prefs() -> Dict[str, Any]:
    path = _ui_prefs_path()
    if not path.is_file() or path.is_symlink():
        return {
            "theme_pref": "system",
            "revealed_controls": [],
            "illumination_mode": "daylight",
            "mat_units": "mm",
        }
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            return {
                "theme_pref": obj.get("theme_pref", "system")
                if obj.get("theme_pref") in ("system", "dark", "light")
                else "system",
                "revealed_controls": list(obj.get("revealed_controls") or []),
                "illumination_mode": obj.get("illumination_mode", "daylight")
                if obj.get("illumination_mode") in ("daylight", "warm_2700k", "cool_6000k")
                else "daylight",
                "mat_units": obj.get("mat_units", "mm")
                if obj.get("mat_units") in ("mm", "in", "off")
                else "mm",
            }
    except (OSError, ValueError):
        pass
    return {
        "theme_pref": "system",
        "revealed_controls": [],
        "illumination_mode": "daylight",
        "mat_units": "mm",
    }


def _save_ui_prefs(updates: Dict[str, Any]) -> Dict[str, Any]:
    cur = _load_ui_prefs()
    if updates.get("theme_pref") in ("system", "dark", "light"):
        cur["theme_pref"] = updates["theme_pref"]
    if isinstance(updates.get("revealed_controls"), list):
        cur["revealed_controls"] = [str(x) for x in updates["revealed_controls"] if str(x).strip()][:20]
    if updates.get("illumination_mode") in ("daylight", "warm_2700k", "cool_6000k"):
        cur["illumination_mode"] = updates["illumination_mode"]
    if updates.get("mat_units") in ("mm", "in", "off"):
        cur["mat_units"] = updates["mat_units"]
    path = _ui_prefs_path()
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    tmp.replace(path)
    return cur


def _load_ai_driver_module() -> Optional[Any]:
    """Optionally load engine.ai_driver when present (supports transitional parallel build)."""
    try:
        from engine import ai_driver  # type: ignore
        return ai_driver
    except ImportError:
        return None


def _get_schemas_summary() -> Dict[str, Any]:
    ai_drv = _load_ai_driver_module()
    if ai_drv is not None and hasattr(ai_drv, "AI_SCHEMAS"):
        return json_safe(getattr(ai_drv, "AI_SCHEMAS"))
    return {
        "director_plan": {
            "required": ["story_essence", "z_planes", "focal_heroes"],
            "anchor_modes": ["base_full", "backed_window", "frame_anchored", "centered_foam_hero", "multipiece_applique"],
        },
        "blind_eye_step1": {
            "required": ["observed_scene", "observed_objects", "visual_craft_score", "has_recessed_hole_subject", "has_shredded_or_floating_subject", "has_depth_inversion"],
        },
        "blind_eye_step2b": {
            "required": ["hero_verdicts", "typography_verdict", "severe_defects"],
        },
        "aesthetic_judge": {
            "required": ["axes", "fatal_aesthetic_flaw", "severe_reason", "severe_defect_category", "art_direction_fixes", "verdict_summary"],
        },
    }


def _wrap_server_app_helpers() -> Any:
    """Reuse server.app manifest/draft/readiness helpers cleanly without HTTP startup."""
    from server import app as server_app
    server_app.PROJECTS_DIR = PROJECTS_DIR
    return server_app


def _write_manifest_atomic(pdir: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    clean = json_safe(payload)
    tmp = pdir / "manifest.tmp.json"
    tmp.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    tmp.replace(pdir / "manifest.json")
    return clean


def _compact_project_summary(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "project_id": row.get("project_id"),
        "version": row.get("version", 1),
        "stage": row.get("stage"),
        "qa_score": row.get("qa_score"),
        "qa_overall": row.get("qa_overall"),
        "wasm_pass": bool(row.get("wasm_pass", False)),
        "ready_to_cut": bool(row.get("ready_to_cut", False)),
        "layers": row.get("layers", 0),
        "mats": row.get("mats", 0),
        "pen_layers": row.get("pen_layers", 0),
        "svg_kb": row.get("svg_kb", 0.0),
        "est_cut_min": row.get("est_cut_min", 0.0),
        "est_cost_usd": row.get("est_cost_usd"),
        "compiled_w_mm": row.get("compiled_w_mm"),
        "compiled_h_mm": row.get("compiled_h_mm"),
        "qa_checks": row.get("qa_checks") if isinstance(row.get("qa_checks"), dict) else {},
        "swatches": list(row.get("swatches") or []),
        "hero_objects": list(row.get("hero_objects") or []),
        "perceptual_audit": row.get("perceptual_audit") if isinstance(row.get("perceptual_audit"), dict) else None,
        "severe_defect_count": len(row.get("severe_defects") or []),
        "severe_defects": list(row.get("severe_defects") or [])[:8],
        "region_annotations": list(row.get("region_annotations") or [])[:8],
        "maker_suite": row.get("maker_suite") if isinstance(row.get("maker_suite"), dict) else None,
        "spec": row.get("spec") if isinstance(row.get("spec"), dict) else {},
        "files": row.get("files") if isinstance(row.get("files"), dict) else {},
    }


def _artifact_paths_for_project(pdir: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for key, fname in (
        ("source_img_path", "source.png"),
        ("adapted_img_path", "adapted.png"),
        ("adaptation_plan_path", "adaptation_plan.json"),
        ("preview_25d_path", "preview_25d.png"),
        ("layer_contact_sheet_path", "layer_contact_sheet.png"),
        ("assembly_blueprint_path", "assembly_blueprint.png"),
        ("explorer_html_path", "3d_explorer.html"),
        ("cricut_svg_path", "cricut_joy_xtra.svg"),
        ("bundle_zip_path", "bundle.zip"),
        ("perceptual_audit_path", "perceptual_audit.json"),
        ("region_callout_path", "region_callout.png"),
        ("region_annotations_path", "region_annotations.json"),
        ("test_cut_coupon_path", "test_cut_coupon.svg"),
        ("registration_jig_path", "registration_jig.svg"),
        ("tsuri_heatmap_path", "tsuri_heatmap.json"),
    ):
        cand = pdir / fname
        if cand.is_file() and not cand.is_symlink():
            out[key] = str(cand.resolve())
    return out


def _cap_call_tool_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Enforce strict <= 1 MiB (1,048,576 bytes) RFC-8259 CallToolResult JSON payload ceiling."""
    clean_res = json_safe(result)
    encoded = json.dumps(clean_res, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) <= MAX_CALL_TOOL_RESULT_BYTES:
        return clean_res

    trimmed = json.loads(encoded.decode("utf-8"))
    sc = trimmed.get("structuredContent")
    if isinstance(sc, dict):
        if "project_id" in sc and "files" in sc and "project" not in sc and "maker_suite" not in sc:
            trimmed["structuredContent"] = _compact_project_summary(sc)
            sc = trimmed["structuredContent"]
        if isinstance(sc.get("projects"), list):
            sc["projects"] = [_compact_project_summary(p) for p in sc["projects"][:25]]
        for pkey in ("project", "bundle"):
            pobj = sc.get(pkey)
            if isinstance(pobj, dict):
                pobj.pop("adaptation_plan", None)
                pobj.pop("orchestration_trace", None)
                if isinstance(pobj.get("swatches"), list) and len(pobj["swatches"]) > 16:
                    pobj["swatches"] = pobj["swatches"][:16]
        if isinstance(sc.get("swatch_catalog"), list) and len(sc["swatch_catalog"]) > 24:
            sc["swatch_catalog"] = sc["swatch_catalog"][:24]
    encoded2 = json.dumps(trimmed, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded2) <= MAX_CALL_TOOL_RESULT_BYTES:
        return trimmed

    if isinstance(sc, dict):
        sc.pop("projects", None)
        sc.pop("samples", None)
        sc.pop("swatch_catalog", None)
        if isinstance(sc.get("project"), dict):
            sc["project"] = _compact_project_summary(sc["project"])
        if isinstance(sc.get("bundle"), dict):
            sc["bundle"] = _compact_project_summary(sc["bundle"])
    encoded3 = json.dumps(trimmed, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded3) <= MAX_CALL_TOOL_RESULT_BYTES:
        return trimmed

    # Stage 4 hard guarantee: bound content[*].text and oversized structuredContent fields so no error or
    # adversarial echo can ever exceed 1 MiB or raise -32603 inside error handlers.
    if isinstance(trimmed.get("content"), list):
        for item in trimmed["content"]:
            if isinstance(item, dict) and isinstance(item.get("text"), str) and len(item["text"]) > 32_768:
                item["text"] = item["text"][:32_768] + "… [truncated]"
    if isinstance(sc, dict):
        for k in list(sc.keys()):
            val_enc = json.dumps(sc[k], separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(val_enc) > 128_000:
                if isinstance(sc[k], str):
                    sc[k] = sc[k][:32_768] + "… [truncated]"
                else:
                    sc[k] = {"truncated": True, "original_bytes": len(val_enc)}
    encoded4 = json.dumps(trimmed, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded4) <= MAX_CALL_TOOL_RESULT_BYTES:
        return trimmed

    return {
        "content": [{"type": "text", "text": "Tool response truncated to fit 1 MiB MCP CallToolResult ceiling."}],
        "isError": bool(trimmed.get("isError", False)),
        "structuredContent": {"truncated": True},
    }


def _ok_result(text: str, structured: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "content": [{"type": "text", "text": text}],
        "isError": False,
    }
    if structured is not None:
        out["structuredContent"] = json_safe(structured)
    return _cap_call_tool_result(out)


def _err_result(text: str, structured: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "content": [{"type": "text", "text": text}],
        "isError": True,
    }
    if structured is not None:
        out["structuredContent"] = json_safe(structured)
    return _cap_call_tool_result(out)


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------

def _tool_open_studio(args: Dict[str, Any]) -> Dict[str, Any]:
    app = _wrap_server_app_helpers()
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    pid = str(args.get("project_id") or "").strip() or None
    prompt = str(args.get("prompt") or "").strip()

    projects = [
        app._attach_http_file_urls(row)
        for row in store_list_projects(PROJECTS_DIR)[:40]
    ]
    active_project = None
    if pid:
        pdir = validate_project_dir(PROJECTS_DIR, pid)
        active_project = app._attach_http_file_urls(store_load_manifest(PROJECTS_DIR, pid), expected_project_id=pid)
    elif prompt:
        draft_res = _tool_create_or_update_draft(args)
        active_project = (draft_res.get("structuredContent") or {}).get("project")

    prefs = _load_ui_prefs()
    samples = app._sample_catalog_with_urls()
    converters = list_converters()

    msg = (
        f"Opened VibeCut Studio for `{active_project['project_id']}`."
        if active_project
        else f"Opened VibeCut Studio ({len(projects)} saved project(s) available)."
    )
    return _ok_result(
        msg,
        {
            "status": "ok",
            "has_gemini_key": bool(resolve_env_gemini_api_key()),
            "project": _compact_project_summary(active_project) if active_project else None,
            "projects": [_compact_project_summary(p) for p in projects[:20]],
            "samples": samples,
            "converters": converters,
            "ui_prefs": prefs,
            "schemas": _get_schemas_summary(),
        },
    )


def _tool_create_or_update_draft(args: Dict[str, Any]) -> Dict[str, Any]:
    app = _wrap_server_app_helpers()
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    pid = str(args.get("project_id") or "").strip() or f"proj_{uuid.uuid4().hex[:10]}"
    if not PROJECT_ID_RE.fullmatch(pid):
        raise ValueError(f"Invalid project_id: {pid!r}")

    existing_manifest: Optional[Dict[str, Any]] = None
    pdir = PROJECTS_DIR / pid
    if pdir.is_dir() and (pdir / "manifest.json").is_file():
        validate_project_dir(PROJECTS_DIR, pid)
        existing_manifest = store_load_manifest(PROJECTS_DIR, pid)

    raw_spec: Dict[str, Any] = {}
    if existing_manifest and isinstance(existing_manifest.get("spec"), dict):
        raw_spec.update(existing_manifest["spec"])
    for key in (
        "prompt", "mode", "size_preset", "w_mm", "h_mm", "frame_shape", "filigree_style",
        "pack_theme", "max_layers", "custom_text", "converter_id", "adaptation_latitude",
        "allow_multipiece_applique", "enable_pen_accents", "use_semantic_adaptation",
        "custom_palette", "palette_locked", "palette_finishes", "style_profile",
        "zone_foam_mm", "font_style", "lettering_mode", "ergonomic_preset",
        "time_budget_min", "heirloom_dedication", "heirloom_keepsake_pocket",
        "personal_inlay_motif", "adaptation_notes",
    ):
        if key in args and args[key] is not None:
            raw_spec[key] = args[key]
            if key == "size_preset":
                raw_spec["_apply_size_preset"] = True

    spec, spec_dict = app._normalize_draft_spec_dict(raw_spec)
    pdir.mkdir(parents=True, exist_ok=True)
    with get_project_lock(pid, projects_dir=PROJECTS_DIR):
        ver = int(existing_manifest.get("version", 0)) + 1 if existing_manifest else 1
        files = dict(existing_manifest.get("files") or {}) if existing_manifest else {}
        stage = app._infer_project_stage(existing_manifest, pdir) if existing_manifest else "none"
        if stage == "none" and (pdir / "source.png").is_file():
            stage = "source"
            files.setdefault("source_img", "source.png")
        history = list(existing_manifest.get("edit_history") or []) if existing_manifest else []
        history.append(f"Draft updated ({spec.mode}, {spec.max_layers}L, {spec.style_profile})")
        manifest = app._write_draft_manifest(
            pdir,
            pid,
            ver,
            stage if stage in ("source", "adapted", "built") else "source",
            spec,
            history,
            files,
            adaptation_plan=existing_manifest.get("adaptation_plan") if existing_manifest else None,
            swatches=existing_manifest.get("swatches") if existing_manifest else None,
            source_origin=str((existing_manifest or {}).get("source_origin") or "mcp_draft"),
        )
        if stage == "none":
            manifest["stage"] = "none"
            _write_manifest_atomic(pdir, manifest)

    http_proj = app._attach_http_file_urls(manifest, expected_project_id=pid)
    return _ok_result(
        f"Saved validated CraftSpec draft for `{pid}` ({spec.mode}, {spec.w_mm:.1f}x{spec.h_mm:.1f} mm, {spec.max_layers} layers).",
        {
            "project_id": pid,
            "stage": manifest.get("stage", "none"),
            "spec": spec_dict,
            "project": _compact_project_summary(http_proj),
        },
    )


def _read_bounded_local_path(raw_path: str, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    p = Path(str(raw_path)).expanduser()
    if p.is_symlink():
        raise ValueError(f"Symlink path rejected: {raw_path!r}")
    for par in p.parents:
        if par.is_symlink():
            if len(par.parts) == 2 and par.resolve().parts[:2] == ("/", "private"):
                continue
            raise ValueError(f"Symlinked parent directory rejected: {raw_path!r}")
    resolved = p.resolve()
    if not resolved.is_file():
        raise ValueError(f"File not found: {raw_path!r}")
    data = resolved.read_bytes()
    if len(data) > max_bytes:
        raise ValueError(f"File {resolved.name} exceeds {max_bytes} byte limit.")
    return data


def _tool_ingest_artwork(args: Dict[str, Any]) -> Dict[str, Any]:
    from PIL import Image
    from concepts import prompt_brief

    app = _wrap_server_app_helpers()
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

    pid = str(args.get("project_id") or "").strip()
    if not pid:
        draft_res = _tool_create_or_update_draft(args)
        pid = str((draft_res.get("structuredContent") or {}).get("project_id") or "")
    elif not PROJECT_ID_RE.fullmatch(pid):
        raise ValueError(f"Invalid project_id: {pid!r}")

    pdir = PROJECTS_DIR / pid
    pdir.mkdir(parents=True, exist_ok=True)
    existing_manifest = store_load_manifest(PROJECTS_DIR, pid) if (pdir / "manifest.json").is_file() else None

    raw_spec: Dict[str, Any] = dict(existing_manifest.get("spec") or {}) if existing_manifest else {}
    if isinstance(args.get("spec"), dict):
        raw_spec.update(args["spec"])
    for k in (
        "prompt", "mode", "size_preset", "style_profile", "font_style", "lettering_mode",
        "max_layers", "custom_palette", "palette_locked", "palette_finishes",
        "ergonomic_preset", "time_budget_min", "heirloom_dedication",
        "heirloom_keepsake_pocket", "personal_inlay_motif",
    ):
        if k in args and args[k] is not None:
            raw_spec[k] = args[k]
    spec, spec_dict = app._normalize_draft_spec_dict(raw_spec)

    src_path = str(args.get("source_image_path") or "").strip()
    ad_path = str(args.get("adapted_image_path") or "").strip()
    plan_obj = args.get("adaptation_plan") if isinstance(args.get("adaptation_plan"), dict) else None
    plan_path = str(args.get("adaptation_plan_path") or "").strip()
    if plan_obj is None and plan_path:
        plan_bytes = _read_bounded_local_path(plan_path, max_bytes=2 * 1024 * 1024)
        loaded = json.loads(plan_bytes.decode("utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("adaptation_plan_path JSON must be an object.")
        plan_obj = loaded

    with get_project_lock(pid, projects_dir=PROJECTS_DIR):
        files = dict((existing_manifest or {}).get("files") or {})
        if src_path:
            src_bytes = _read_bounded_local_path(src_path)
            rgb = prompt_brief.decode_uploaded_image(src_bytes)
            tmp_src = pdir / "source.tmp.png"
            Image.fromarray(rgb).save(tmp_src, format="PNG")
            tmp_src.replace(pdir / "source.png")
            files["source_img"] = "source.png"

        if ad_path:
            ad_bytes = _read_bounded_local_path(ad_path)
            ad_rgb = prompt_brief.decode_uploaded_image(ad_bytes)
            tmp_ad = pdir / "adapted.tmp.png"
            Image.fromarray(ad_rgb).save(tmp_ad, format="PNG")
            tmp_ad.replace(pdir / "adapted.png")
            files["adapted_img"] = "adapted.png"

        if plan_obj is not None:
            tmp_pl = pdir / "adaptation_plan.tmp.json"
            tmp_pl.write_text(json.dumps(json_safe(plan_obj), indent=2), encoding="utf-8")
            tmp_pl.replace(pdir / "adaptation_plan.json")
            files["adaptation_plan"] = "adaptation_plan.json"

        if not (pdir / "source.png").is_file():
            raise ValueError("source_image_path is required when project does not yet have source.png.")

        stage = "adapted" if (pdir / "adapted.png").is_file() or plan_obj is not None else "source"
        ver = int((existing_manifest or {}).get("version", 0)) + 1
        history = list((existing_manifest or {}).get("edit_history") or []) + [f"Ingested host artwork ({stage})"]
        planned_sw = app._planned_swatches_from_plan(plan_obj, spec_dict) if plan_obj else (existing_manifest or {}).get("swatches")
        manifest = app._write_draft_manifest(
            pdir,
            pid,
            ver,
            stage,
            spec,
            history,
            files,
            adaptation_plan=plan_obj,
            swatches=planned_sw,
            source_origin="host_agent_artifact",
        )

    http_proj = app._attach_http_file_urls(manifest, expected_project_id=pid)
    return _ok_result(
        f"Ingested host artwork into `{pid}` (stage={stage}).",
        {
            "project_id": pid,
            "stage": stage,
            "spec": spec_dict,
            "artifacts": _artifact_paths_for_project(pdir),
            "project": _compact_project_summary(http_proj),
        },
    )


def _tool_compile_and_audit(args: Dict[str, Any]) -> Dict[str, Any]:
    app = _wrap_server_app_helpers()
    pid = str(args.get("project_id") or "").strip()
    if not pid:
        raise ValueError("project_id is required.")
    pdir = validate_project_dir(PROJECTS_DIR, pid)
    manifest = store_load_manifest(PROJECTS_DIR, pid)

    raw_spec = dict(manifest.get("spec") or {})
    for spec_key in ("spec", "spec_updates"):
        if isinstance(args.get(spec_key), dict):
            raw_spec.update(args[spec_key])
    spec, _ = app._normalize_draft_spec_dict(raw_spec)

    src_rgb = load_confined_image_rgb(pdir, "source.png")
    if src_rgb is None:
        raise ValueError(f"Project {pid!r} is missing source.png; call vibecut_ingest_artwork first.")
    ad_rgb = load_confined_image_rgb(pdir, "adapted.png")
    ad_plan = load_confined_adaptation_plan(pdir)
    use_host_driver = bool(args.get("use_host_driver", True))
    api_key = None if use_host_driver else resolve_env_gemini_api_key(args.get("api_key"))

    # Use HostAgentArtifactDriver cleanly when use_host_driver=True (never triggers Gemini REST)
    ai_drv = _load_ai_driver_module()
    host_driver = None
    if use_host_driver and ai_drv is not None and hasattr(ai_drv, "HostAgentArtifactDriver"):
        host_driver = ai_drv.HostAgentArtifactDriver(pdir, pending_on_missing=False)

    stage_mode = "adapted" if ad_rgb is not None else "source"
    req_kwargs: Dict[str, Any] = {
        "resume_from": stage_mode,
        "spec_updates": spec.to_dict(),
        "api_key": api_key,
    }
    if host_driver is not None:
        req_kwargs["ai_driver"] = host_driver

    blocked = False
    try:
        if (pdir / "state_meta.json").is_file() and (pdir / "state_masks.npz").is_file():
            bundle = resume_project(pdir, req_kwargs["resume_from"], run_wasm_single, **{k: v for k, v in req_kwargs.items() if k != "resume_from"})
        else:
            stage_req = app.ProjectStageRequest(
                stage="build",
                project_id=pid,
                spec=spec.to_dict(),
                api_key=api_key,
            )
            out = app._execute_project_stage_sync(stage_req, api_key, ai_driver=host_driver)
            bundle_dict = out["project"]
            bundle = None
    except SevereQualityDefectError as exc:
        blocked = True
        persisted_man = store_load_manifest(PROJECTS_DIR, pid)
        bundle_dict = app._attach_http_file_urls(persisted_man, expected_project_id=pid)
        bundle = None
        if exc.severe_defects and not bundle_dict.get("severe_defects"):
            compact_err = _compact_project_summary(bundle_dict)
            return _err_result(
                str(exc) or f"Compiled `{pid}` — BLOCKED by {len(exc.severe_defects)} severe defect(s).",
                {
                    "status_code": 422,
                    "blocked": True,
                    "project_id": pid,
                    "ready_to_cut": False,
                    "severe_defects": exc.severe_defects,
                    "severe_defect_count": len(exc.severe_defects),
                    "artifacts": _artifact_paths_for_project(pdir),
                    "project": compact_err,
                    "bundle": compact_err,
                },
            )

    if bundle is not None:
        bundle_dict = app._attach_http_file_urls(bundle.to_dict(), expected_project_id=pid)

    readiness = app._build_readiness_report(pid)
    sev_cnt = len(readiness.get("severe_defects") or [])
    status_line = (
        f"Compiled `{pid}` — BLOCKED by {sev_cnt} severe defect(s)."
        if sev_cnt or blocked
        else f"Compiled `{pid}` — QA {readiness.get('qa_score')} ({readiness.get('qa_overall')}), ready_to_cut={readiness.get('ready_to_cut')}."
    )
    compact_bundle = _compact_project_summary(bundle_dict)
    return _ok_result(
        status_line,
        {
            "project_id": pid,
            "qa_score": readiness.get("qa_score"),
            "qa_overall": readiness.get("qa_overall"),
            "wasm_pass": readiness.get("wasm_pass"),
            "ready_to_cut": readiness.get("ready_to_cut"),
            "severe_defects": readiness.get("severe_defects"),
            "virtual_cricut_vm": readiness.get("virtual_cricut_vm"),
            "artifacts": _artifact_paths_for_project(pdir),
            "project": compact_bundle,
            "bundle": compact_bundle,
        },
    )


def _tool_recolor_or_resume(args: Dict[str, Any]) -> Dict[str, Any]:
    app = _wrap_server_app_helpers()
    pid = str(args.get("project_id") or "").strip()
    if not pid:
        raise ValueError("project_id is required.")
    pdir = validate_project_dir(PROJECTS_DIR, pid)

    recolor_only = bool(args.get("recolor_only", False))
    norm_ov = app._validate_layer_override_updates(args.get("layer_color_overrides"))
    clear_ov = bool(args.get("clear_layer_color_overrides") or args.get("clear_all", False))
    use_host_driver = bool(args.get("use_host_driver", True)) and not bool(args.get("api_key"))
    api_key = None if use_host_driver else resolve_env_gemini_api_key(args.get("api_key"))
    ai_drv = _load_ai_driver_module()
    host_driver = (
        ai_drv.HostAgentArtifactDriver(pdir, pending_on_missing=False)
        if (use_host_driver and ai_drv is not None and hasattr(ai_drv, "HostAgentArtifactDriver"))
        else None
    )

    try:
        if recolor_only:
            res = recolor_project_layers(pdir, norm_ov, run_wasm_single, clear_all=clear_ov)
        else:
            ckpt = str(args.get("resume_from") or "layers").strip().lower()
            if ckpt not in VALID_RESUME_CHECKPOINTS:
                raise ValueError(f"Unsupported resume_from: {ckpt!r}")
            spec_updates = args.get("spec_updates") if isinstance(args.get("spec_updates"), dict) else None
            notes = str(args.get("iterative_notes") or "").strip()
            res = resume_project(
                pdir,
                ckpt,
                run_wasm_single,
                spec_updates=spec_updates,
                iterative_notes=notes,
                layer_color_overrides=norm_ov,
                clear_layer_color_overrides=clear_ov,
                api_key=api_key,
                **({"ai_driver": host_driver} if host_driver is not None else {}),
            )
        bundle_dict = app._attach_http_file_urls(res.to_dict(), expected_project_id=pid)
    except SevereQualityDefectError as exc:
        persisted_man = store_load_manifest(PROJECTS_DIR, pid)
        bundle_dict = app._attach_http_file_urls(persisted_man, expected_project_id=pid)
        if exc.severe_defects and not bundle_dict.get("severe_defects"):
            compact_err = _compact_project_summary(bundle_dict)
            return _err_result(
                str(exc) or f"Blocked `{pid}` update due to {len(exc.severe_defects)} severe defect(s).",
                {
                    "status_code": 422,
                    "blocked": True,
                    "project_id": pid,
                    "ready_to_cut": False,
                    "severe_defects": exc.severe_defects,
                    "severe_defect_count": len(exc.severe_defects),
                    "artifacts": _artifact_paths_for_project(pdir),
                    "project": compact_err,
                    "bundle": compact_err,
                },
            )

    readiness = app._build_readiness_report(pid)
    compact_bundle = _compact_project_summary(bundle_dict)
    return _ok_result(
        f"Updated `{pid}` — QA {readiness.get('qa_score')} ({readiness.get('qa_overall')}), ready_to_cut={readiness.get('ready_to_cut')}.",
        {
            "project_id": pid,
            "ready_to_cut": readiness.get("ready_to_cut"),
            "qa_score": readiness.get("qa_score"),
            "qa_overall": readiness.get("qa_overall"),
            "severe_defects": readiness.get("severe_defects"),
            "artifacts": _artifact_paths_for_project(pdir),
            "project": compact_bundle,
            "bundle": compact_bundle,
        },
    )


def _tool_submit_visual_audit(args: Dict[str, Any]) -> Dict[str, Any]:
    from concepts import quality_gate
    from vendor.py.aesthetic_judge import compute_weighted_aesthetic_score

    app = _wrap_server_app_helpers()
    pid = str(args.get("project_id") or "").strip()
    if not pid:
        raise ValueError("project_id is required.")
    pdir = validate_project_dir(PROJECTS_DIR, pid)

    blind_eye = args.get("blind_eye") if isinstance(args.get("blind_eye"), dict) else {}
    step1 = args.get("blind_eye_step1") if isinstance(args.get("blind_eye_step1"), dict) else {}
    step2b = args.get("blind_eye_step2b") if isinstance(args.get("blind_eye_step2b"), dict) else {}
    aes = args.get("aesthetic_judge") if isinstance(args.get("aesthetic_judge"), dict) else {}

    with get_project_lock(pid, projects_dir=PROJECTS_DIR):
        manifest = store_load_manifest(PROJECTS_DIR, pid)
        spec_dict = manifest.get("spec") if isinstance(manifest.get("spec"), dict) else {}
        style_profile = str(spec_dict.get("style_profile") or "classic").strip().lower()

        merged_be: Dict[str, Any] = {**step1, **step2b, **blind_eye}
        hero_verdicts = list(
            merged_be.get("hero_verdicts")
            or step2b.get("hero_verdicts")
            or []
        )
        typo_verdict = (
            merged_be.get("typography_verdict")
            or step2b.get("typography_verdict")
            or None
        )

        # Normalize explicit severe_defects passed in payloads
        severe_list: List[Dict[str, Any]] = []
        seen_sd: set[tuple[str, str]] = set()

        def _push_severe(code: str, category: str, target: str, message: str, measured: Any = None, threshold: Any = None) -> None:
            key = (str(code), str(target).lower())
            if key in seen_sd:
                return
            seen_sd.add(key)
            entry: Dict[str, Any] = {
                "code": code,
                "category": category,
                "target": target,
                "message": message,
                "severity": "SEVERE",
            }
            if measured is not None:
                entry["measured"] = measured
            if threshold is not None:
                entry["threshold"] = threshold
            severe_list.append(entry)

        for src in (blind_eye, step1, step2b, aes):
            for sd in (src.get("severe_defects") or []):
                if isinstance(sd, dict):
                    _push_severe(
                        str(sd.get("code") or "SEVERE_HERO_UNRECOGNIZABLE_VLM"),
                        str(sd.get("category") or "vlm_recognition"),
                        str(sd.get("target") or "craft"),
                        str(sd.get("message") or "Severe visual defect flagged."),
                        sd.get("measured"),
                        sd.get("threshold"),
                    )

        fail_reasons: List[str] = []

        # Step 1 Zero-Prior Blind-Eye severe/fail signals
        be_score_raw = merged_be.get("visual_craft_score")
        be_score = (
            float(be_score_raw)
            if isinstance(be_score_raw, (int, float))
            and not isinstance(be_score_raw, bool)
            and (float(be_score_raw) == float(be_score_raw) and abs(float(be_score_raw)) != float("inf"))
            else None
        )
        if bool(merged_be.get("has_shredded_or_floating_subject")):
            _push_severe("BLIND_EYE_SHREDDED_HERO", "vlm_recognition", "hero_subject", "Blind-Eye VLM flagged a shredded, fragmented, or floating subject silhouette.", be_score)
            fail_reasons.append("Blind-Eye Step 1 shredded/floating subject")
        if bool(merged_be.get("has_recessed_hole_subject")):
            _push_severe("BLIND_EYE_RECESSED_HOLE", "vlm_recognition", "hero_subject", "Blind-Eye VLM flagged a primary subject rendered as a recessed negative hole.", be_score)
            fail_reasons.append("Blind-Eye Step 1 recessed hole subject")
        if bool(merged_be.get("has_depth_inversion")):
            _push_severe("SEVERE_DEPTH_ORDER_INVERSION", "depth_order", "hero_subject", "Blind-Eye VLM flagged foreground-behind-background depth inversion.", be_score)
            fail_reasons.append("Blind-Eye Step 1 depth inversion")
        if merged_be.get("primary_subject_recognized") is False:
            _push_severe("BLIND_EYE_UNRECOGNIZED_SUBJECT", "vlm_recognition", "primary_subject", "Blind-Eye VLM could not recognize the primary subject.", be_score)
            fail_reasons.append("Blind-Eye primary subject unrecognized")
        if be_score is not None and be_score < 8.0:
            fail_reasons.append(f"Blind-Eye visual_craft_score {be_score:.2f} < 8.0")
            if be_score < 4.0:
                _push_severe("SEVERE_HERO_UNRECOGNIZABLE_VLM", "vlm_recognition", "primary_subject", f"Blind-Eye visual craft score critically low ({be_score:.2f} < 4.0).", be_score, 4.0)

        # Step 2B Targeted Per-Hero & Exact-Punctuation signals
        for hv in hero_verdicts:
            if not isinstance(hv, dict):
                continue
            h_name = str(hv.get("hero_name") or hv.get("name") or "focal_hero").strip()
            present = bool(hv.get("present", True))
            recog_h = bool(hv.get("recognizable", True))
            crisp = bool(hv.get("shape_crisp", True))
            distinct = bool(hv.get("distinct_from_background", True))
            sym_ok = bool(hv.get("symmetry_intact", True))
            dtype = str(hv.get("defect_type") or "none").strip().lower()
            evid = str(hv.get("evidence") or "").strip()
            if not (present and recog_h and crisp and distinct and sym_ok):
                if (not sym_ok) or any(k in dtype for k in ("symmetr", "asymmetr", "petal")):
                    code_h = "SEVERE_BROKEN_MOTIF_SYMMETRY"
                    cat_h = "symmetry"
                elif (not present) or any(k in dtype for k in ("missing", "occlud", "hole", "vanish")):
                    code_h = "SEVERE_HERO_MISSING_OR_OCCLUDED"
                    cat_h = "vlm_recognition"
                elif (not distinct) or any(k in dtype for k in ("contrast", "camouflag", "blend")):
                    code_h = "SEVERE_HERO_LOW_CONTRAST"
                    cat_h = "vlm_recognition"
                elif (not crisp) or any(k in dtype for k in ("gloop", "melt", "blob", "lump", "warp", "shape")):
                    code_h = "SEVERE_HERO_GLOOPY_SHAPE"
                    cat_h = "vlm_recognition"
                else:
                    code_h = "SEVERE_HERO_UNRECOGNIZABLE_VLM"
                    cat_h = "vlm_recognition"
                msg_hv = f"Step 2B VLM failed hero '{h_name}'" + (f": {evid}" if evid else ".")
                _push_severe(code_h, cat_h, h_name, msg_hv)
                fail_reasons.append(msg_hv)

        if isinstance(typo_verdict, dict):
            exact_ok = typo_verdict.get("exact_match_including_punctuation")
            mm_glyphs = [str(g).strip() for g in (typo_verdict.get("missing_or_merged_glyphs") or []) if str(g).strip() and str(g).strip().lower() not in ("none", "n/a", "null")]
            if (exact_ok is False) or mm_glyphs:
                exp_txt = str(typo_verdict.get("expected_text") or spec_dict.get("custom_text") or "banner_text").strip()
                obs_txt = str(typo_verdict.get("observed_text") or "").strip()
                msg_tv = f"Typography audit mismatch for '{exp_txt}' (observed={obs_txt!r}, missing_or_merged={mm_glyphs})."
                code_tv = "SEVERE_MISSING_GLYPH_COMPONENT" if (mm_glyphs or "!" in exp_txt or "?" in exp_txt or "dot" in obs_txt.lower()) else "SEVERE_TYPOGRAPHY_MISMATCH_VLM"
                _push_severe(code_tv, "typography", exp_txt, msg_tv)
                fail_reasons.append(msg_tv)

        # Aesthetic Judge weighted score + axis floor + fatal flaw
        axes_dict = aes.get("axes") if isinstance(aes.get("axes"), dict) else {}
        clean_axes_dict = {
            k: float(v)
            for k, v in axes_dict.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and (float(v) == float(v) and abs(float(v)) != float("inf"))
        }
        aes_score = compute_weighted_aesthetic_score(clean_axes_dict, style_profile=style_profile) if clean_axes_dict else aes.get("aesthetic_score")
        if aes_score is not None:
            aes_f = float(aes_score)
            aes_score = aes_f if (aes_f == aes_f and abs(aes_f) != float("inf")) else None
        min_axis_score: Optional[float] = None
        if clean_axes_dict:
            min_axis_score = round(min(clean_axes_dict.values()), 2)
        elif isinstance(aes.get("min_axis_score"), (int, float)) and not isinstance(aes.get("min_axis_score"), bool):
            maf = float(aes["min_axis_score"])
            min_axis_score = maf if (maf == maf and abs(maf) != float("inf")) else None

        fatal_aes = bool(aes.get("fatal_aesthetic_flaw", False))
        if fatal_aes or (min_axis_score is not None and min_axis_score < 4.0):
            code_a = str(aes.get("severe_defect_category") or "").strip() or "FATAL_AESTHETIC_FLAW"
            if code_a not in ("FATAL_AESTHETIC_FLAW", "SEVERE_BROKEN_MOTIF_SYMMETRY", "SEVERE_HERO_GLOOPY_SHAPE", "SEVERE_HERO_UNRECOGNIZABLE_VLM"):
                code_a = "FATAL_AESTHETIC_FLAW"
            _push_severe(
                code_a,
                "vlm_recognition",
                "overall_craft",
                str(aes.get("severe_reason") or aes.get("verdict_summary") or "Fatal aesthetic flaw flagged by Aesthetic Judge."),
                aes_score if aes_score is not None else min_axis_score,
            )
            fail_reasons.append("Aesthetic Judge fatal/critical axis failure")
        elif min_axis_score is not None and min_axis_score < 6.0:
            fail_reasons.append(f"Aesthetic Judge min_axis_score {min_axis_score:.2f} < 6.0")
        if aes_score is not None and aes_score < 8.0:
            fail_reasons.append(f"Aesthetic Judge aesthetic_score {aes_score:.2f} < 8.0")

        passed_overall = (not severe_list) and (not fail_reasons)
        be_out = {
            **merged_be,
            "mode": str(merged_be.get("mode") or "host_agent"),
            "visual_craft_score": be_score,
            "hero_verdicts": hero_verdicts,
            "typography_verdict": typo_verdict,
        }
        aes_out = {
            **aes,
            "mode": str(aes.get("mode") or "host_agent"),
            **({"aesthetic_score": aes_score} if aes_score is not None else {}),
            **({"min_axis_score": min_axis_score} if min_axis_score is not None else {}),
            "fatal_aesthetic_flaw": fatal_aes,
        }
        perceptual_audit = {
            "overall": "PASS" if passed_overall else "FAIL",
            "blind_eye_score": be_score,
            "aesthetic_score": aes_score,
            "fatal_aesthetic_flaw": fatal_aes,
            "fail_reasons": fail_reasons,
            "blind_eye": be_out,
            "aesthetic_judge": aes_out,
            "metrics": {
                "blind_eye": be_out,
                "aesthetic_judge": aes_out,
            },
            "severe_defects": severe_list,
        }

        pa_tmp = pdir / "perceptual_audit.tmp.json"
        pa_tmp.write_text(json.dumps(json_safe(perceptual_audit), indent=2), encoding="utf-8")
        pa_tmp.replace(pdir / "perceptual_audit.json")

        base_qa = {
            "overall": "FAIL" if not passed_overall else manifest.get("qa_overall", "PASS"),
            "score": manifest.get("qa_score", "10/10"),
            "checks": dict(manifest.get("qa_checks") or {}),
            "severe_defects": list(manifest.get("severe_defects") or []),
            "defects": list(fail_reasons),
        }
        merged_qa = quality_gate.merge_perceptual_severe_defects(base_qa, perceptual_audit)
        merged_severe = list(merged_qa.get("severe_defects") or [])
        files = dict(manifest.get("files") or {})
        files["perceptual_audit"] = "perceptual_audit.json"

        manifest["files"] = files
        manifest["perceptual_audit"] = json_safe(perceptual_audit)
        manifest["severe_defects"] = json_safe(merged_severe)
        manifest["qa_overall"] = "FAIL" if (merged_severe or not passed_overall) else str(merged_qa.get("overall") or manifest.get("qa_overall") or "PASS")
        manifest["ready_to_cut"] = bool(
            manifest["qa_overall"] == "PASS"
            and bool(manifest.get("wasm_pass", False))
            and len(merged_severe) == 0
            and passed_overall
        )
        _write_manifest_atomic(pdir, manifest)

    http_proj = app._attach_http_file_urls(manifest, expected_project_id=pid)
    compact_proj = _compact_project_summary(http_proj)
    return _ok_result(
        f"Persisted visual audit for `{pid}`: ready_to_cut={manifest['ready_to_cut']}, severe_defects={len(manifest['severe_defects'])}.",
        {
            "project_id": pid,
            "ready_to_cut": manifest["ready_to_cut"],
            "qa_overall": manifest["qa_overall"],
            "severe_defects": manifest["severe_defects"],
            "perceptual_audit": perceptual_audit,
            "project": compact_proj,
            "bundle": compact_proj,
        },
    )


def _tool_export_or_send_cricut(args: Dict[str, Any]) -> Dict[str, Any]:
    app = _wrap_server_app_helpers()
    action = str(args.get("action") or "export_local").strip().lower()
    pid = str(args.get("project_id") or "").strip() or None
    raw_port = args.get("port")
    port = int(raw_port) if raw_port is not None else int(cricut_bridge.DEFAULT_CDP_PORT)
    force = args.get("force") is True
    confirmed = args.get("confirmed_by_user") is True

    if action == "status":
        return _ok_result("Queried Cricut Design Space bridge status.", app._format_bridge_status(cricut_bridge.get_bridge_status(port=port)))

    if action == "cut_state":
        return _ok_result("Queried Cricut Design Space cut state.", cricut_bridge.get_cut_state(port=port))

    if action == "export_local":
        if not pid:
            raise ValueError("project_id is required for export_local.")
        pdir = validate_project_dir(PROJECTS_DIR, pid)
        resolve_project_artifact(PROJECTS_DIR, pid, "cricut_joy_xtra.svg")
        res = cricut_bridge.export_project_local(
            project_dir=pdir,
            project_slug=pid,
            dest_root=CRICUT_STAGING_ROOT,
            copy_svg_path_to_clipboard=bool(args.get("copy_svg_path_to_clipboard", False)),
            reveal_in_finder=bool(args.get("reveal", True)),
            focus_design_space=bool(args.get("focus_design_space", False)),
        )
        return _ok_result(f"Exported `{pid}` locally.", res)

    # All :9222 bridge actions require explicit confirmed_by_user=True
    if action in ("launch_bridge", "send_to_design_space", "select_material", "verify_layers", "mat_action"):
        manifest: Optional[Dict[str, Any]] = None
        pdir: Optional[Path] = None
        if action == "send_to_design_space":
            if not pid:
                raise ValueError("project_id is required for send_to_design_space.")
            pdir = validate_project_dir(PROJECTS_DIR, pid)
            manifest = store_load_manifest(PROJECTS_DIR, pid)
            severe_defects = app._extract_severe_defects(manifest, pdir)
            if severe_defects and not (force and confirmed):
                return _err_result(
                    f"Blocked from sending `{pid}` to Cricut Design Space: {len(severe_defects)} severe defect(s) detected.",
                    {
                        "status_code": 409,
                        "blocked": True,
                        "project_id": pid,
                        "ready_to_cut": False,
                        "severe_defects": severe_defects,
                        "severe_defect_count": len(severe_defects),
                    },
                )
        if not confirmed:
            return _err_result(
                f"Cricut bridge action '{action}' requires explicit user confirmation (confirmed_by_user=True).",
                {
                    "status_code": 403,
                    "confirmation_required": True,
                    "action": action,
                    "project_id": pid,
                },
            )

        if action == "launch_bridge":
            res = cricut_bridge.launch_bridge_mode(
                port=port,
                relaunch_if_running=bool(args.get("relaunch_if_running", False)),
                wait_timeout_s=float(args.get("wait_timeout_s", 30.0)),
            )
            return _ok_result("Cricut Design Space bridge ready.", res)

        if action == "send_to_design_space":
            assert pid is not None and manifest is not None
            svg_path = resolve_project_artifact(PROJECTS_DIR, pid, "cricut_joy_xtra.svg")
            recommended_material, per_mat_materials = app._derive_project_cricut_materials(manifest)
            raw_mq = str(args.get("material_query") or "").strip()
            if not raw_mq or raw_mq == "Medium Cardstock":
                effective_mq = recommended_material
            else:
                effective_mq = resolve_cricut_material_query(material_query=raw_mq)
            # SAFETY: NEVER clicks physical Go
            res = cricut_bridge.send_svg_to_design_space(
                svg_path=svg_path,
                auto_make=bool(args.get("auto_make", True)),
                material_query=effective_mq,
                port=port,
                reset_canvas=bool(args.get("reset_canvas", True)),
                normalize_joy_pens=bool(args.get("normalize_joy_pens", True)),
            )
            out = dict(res or {})
            out.setdefault("material_query", effective_mq)
            out["recommended_material"] = recommended_material
            out["per_mat_materials"] = per_mat_materials
            out.setdefault("layer_verification", out.get("layer_verification"))
            return _ok_result(f"Uploaded `{pid}` to Cricut Design Space (stopped before physical Go).", out)

        if action == "select_material":
            mat = str(args.get("material") or args.get("material_query") or "").strip()
            if not mat:
                raise ValueError("material or material_query is required.")
            res = cricut_bridge.select_material_and_continue(material_query=mat, port=port)
            return _ok_result(f"Selected material '{mat}' in Design Space (stopped before physical Go).", res)

        if action == "verify_layers":
            svg_path_v: Optional[Path] = None
            exp_layers = args.get("expected_layers")
            exp_pen = args.get("expected_pen")
            exp_mats = args.get("expected_mats")
            exp_w = args.get("expected_w_mm")
            exp_h = args.get("expected_h_mm")
            exp_names = args.get("expected_layer_names")
            if pid:
                pdir = validate_project_dir(PROJECTS_DIR, pid)
                manifest = store_load_manifest(PROJECTS_DIR, pid)
                try:
                    svg_path_v = resolve_project_artifact(PROJECTS_DIR, pid, "cricut_joy_xtra.svg")
                except FileNotFoundError:
                    svg_path_v = None
                if svg_path_v is None:
                    if exp_layers is None and manifest.get("layers") is not None:
                        exp_layers = int(manifest.get("layers"))
                    if exp_pen is None and manifest.get("pen_layers") is not None:
                        exp_pen = int(manifest.get("pen_layers"))
                    if exp_w is None and manifest.get("compiled_w_mm") is not None:
                        exp_w = float(manifest.get("compiled_w_mm"))
                    if exp_h is None and manifest.get("compiled_h_mm") is not None:
                        exp_h = float(manifest.get("compiled_h_mm"))
                if exp_mats is None and manifest.get("mats") is not None and int(manifest.get("mats") or 0) > 0:
                    exp_mats = int(manifest.get("mats"))
            res = cricut_bridge.verify_design_space_layers(
                svg_path=svg_path_v,
                expected_layers=exp_layers,
                expected_pen=exp_pen,
                expected_mats=exp_mats,
                expected_w_mm=exp_w,
                expected_h_mm=exp_h,
                expected_layer_names=exp_names,
                port=port,
            )
            status_lbl = "verified" if res.get("ok") else "mismatch"
            return _ok_result(f"Design Space layer verification ({status_lbl}).", res)

        if action == "mat_action":
            mat_act = str(args.get("mat_action") or args.get("mat_action_type") or "").strip().lower()
            if mat_act not in cricut_bridge.ALLOWED_MAT_ACTIONS:
                raise ValueError(f"Invalid mat_action {mat_act!r}; expected one of {sorted(cricut_bridge.ALLOWED_MAT_ACTIONS)}.")
            if mat_act == "go":
                mat_readiness_confirmed = args.get("mat_readiness_confirmed") is True
                readiness_checklist = args.get("readiness_checklist")
                if not mat_readiness_confirmed:
                    return _err_result(
                        "Physical Go requires explicit human mat-readiness confirmation (confirmed_by_user=True and mat_readiness_confirmed=True).",
                        {
                            "status_code": 403,
                            "confirmation_required": True,
                            "mat_readiness_required": True,
                            "action": action,
                            "mat_action": mat_act,
                            "project_id": pid,
                        },
                    )
                if readiness_checklist is not None:
                    if not isinstance(readiness_checklist, dict):
                        return _err_result(
                            "readiness_checklist must be a mapping of mat_loaded, tool_clamped, and area_clear booleans.",
                            {
                                "status_code": 403,
                                "confirmation_required": True,
                                "mat_readiness_required": True,
                                "action": action,
                                "mat_action": mat_act,
                                "project_id": pid,
                            },
                        )
                    missing_flags = [
                        k for k in cricut_bridge.REQUIRED_READINESS_CHECKLIST_KEYS
                        if readiness_checklist.get(k) is not True
                    ]
                    if missing_flags:
                        return _err_result(
                            f"Physical Go blocked: readiness_checklist requires {', '.join(missing_flags)} to be True.",
                            {
                                "status_code": 403,
                                "confirmation_required": True,
                                "mat_readiness_required": True,
                                "action": action,
                                "mat_action": mat_act,
                                "project_id": pid,
                            },
                        )
                if pid:
                    pdir = validate_project_dir(PROJECTS_DIR, pid)
                    manifest = store_load_manifest(PROJECTS_DIR, pid)
                    severe_defects = app._extract_severe_defects(manifest, pdir)
                    if severe_defects:
                        return _err_result(
                            f"Physical Go blocked: project `{pid}` has {len(severe_defects)} severe defect(s).",
                            {
                                "status_code": 409,
                                "blocked": True,
                                "project_id": pid,
                                "ready_to_cut": False,
                                "severe_defects": severe_defects,
                                "severe_defect_count": len(severe_defects),
                            },
                        )
                try:
                    res = cricut_bridge.trigger_mat_action(
                        mat_act,
                        port=port,
                        confirmed_by_user=confirmed,
                        mat_readiness_confirmed=mat_readiness_confirmed,
                        readiness_checklist=readiness_checklist,
                    )
                except cricut_bridge.CricutConfirmationRequiredError as exc:
                    return _err_result(
                        str(exc),
                        {
                            "status_code": 403,
                            "confirmation_required": True,
                            "mat_readiness_required": True,
                            "action": action,
                            "mat_action": mat_act,
                            "project_id": pid,
                        },
                    )
                except cricut_bridge.CricutSafetyBlockError as exc:
                    return _err_result(
                        str(exc),
                        {
                            "status_code": 409,
                            "blocked": True,
                            "safety_block": True,
                            "action": action,
                            "mat_action": mat_act,
                            "project_id": pid,
                        },
                    )
                return _ok_result(f"Executed confirmed mat_action '{mat_act}'.", res)

            res = cricut_bridge.trigger_mat_action(mat_act, port=port)
            return _ok_result(f"Executed confirmed mat_action '{mat_act}'.", res)

    raise ValueError(f"Unsupported export/bridge action: {action!r}")


# App-Only Tools (visibility: ["app"])

def _tool_app_get_state(args: Dict[str, Any]) -> Dict[str, Any]:
    app = _wrap_server_app_helpers()
    action = str(args.get("action") or "all").strip().lower()
    if action == "health":
        return _ok_result("health", {
            "status": "ok",
            "has_gemini_key": bool(resolve_env_gemini_api_key()),
            "converters": list_converters(),
        })
    if action == "samples":
        return _ok_result("samples", {"samples": app._sample_catalog_with_urls()})
    if action == "projects":
        PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        rows = [app._attach_http_file_urls(r) for r in store_list_projects(PROJECTS_DIR)[:40]]
        return _ok_result("projects", {"projects": [_compact_project_summary(r) for r in rows]})
    if action == "swatches":
        return _ok_result("swatches", list_swatch_catalog())
    if action == "project":
        pid = str(args.get("project_id") or "").strip()
        row = app._attach_http_file_urls(store_load_manifest(PROJECTS_DIR, pid), expected_project_id=pid)
        return _ok_result(f"Loaded {pid}", row)
    if action == "readiness":
        pid = str(args.get("project_id") or "").strip()
        return _ok_result(f"Readiness for {pid}", app._build_readiness_report(pid))
    if action == "maker_suite":
        pid = str(args.get("project_id") or "").strip()
        return _ok_result(f"Maker Suite for {pid}", app._get_or_materialize_project_maker_suite(pid))
    return _tool_open_studio(args)


def _tool_app_read_artifact(args: Dict[str, Any]) -> Dict[str, Any]:
    kind = str(args.get("kind") or ("sample" if args.get("sample_filename") else "project")).strip().lower()
    mode = str(args.get("mode") or "data_uri").strip().lower()

    if kind == "sample":
        fname = str(args.get("sample_filename") or "").strip()
        fpath = resolve_sample(fname, filename_only=True)
    else:
        pid = str(args.get("project_id") or "").strip()
        fname = str(args.get("filename") or "").strip()
        if fname not in ALLOWED_ARTIFACT_FILES:
            raise ProjectNotFoundError("Artifact not found")
        fpath = resolve_project_artifact(PROJECTS_DIR, pid, fname)

    raw_bytes = fpath.read_bytes()
    mime = _MEDIA_TYPES.get(fpath.suffix.lower(), "application/octet-stream")
    if mode == "text":
        txt = raw_bytes.decode("utf-8", errors="replace")
        if len(txt.encode("utf-8")) > _SAFE_CALL_TOOL_BUDGET_BYTES:
            raise ValueError(f"Text artifact {fpath.name} exceeds safe 1 MiB MCP App payload budget.")
        return _ok_result(f"Read {fpath.name}", {"filename": fpath.name, "mime_type": mime, "text": txt})
    if mode == "json":
        if len(raw_bytes) > _SAFE_CALL_TOOL_BUDGET_BYTES:
            raise ValueError(f"JSON artifact {fpath.name} exceeds safe 1 MiB MCP App payload budget; use mode='base64'.")
        obj = json.loads(raw_bytes.decode("utf-8"))
        return _ok_result(f"Read {fpath.name}", obj if isinstance(obj, dict) else {"data": obj})

    if mode == "base64":
        total_bytes = len(raw_bytes)
        raw_offset = args.get("offset")
        if isinstance(raw_offset, bool):
            raise ValueError("offset must be an integer, got bool.")
        try:
            offset = max(0, int(0 if raw_offset is None else raw_offset))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid offset: {raw_offset!r}") from exc
        raw_chunk = args.get("chunk_bytes")
        if isinstance(raw_chunk, bool):
            raise ValueError("chunk_bytes must be an integer, got bool.")
        try:
            req_chunk = int(600_000 if raw_chunk is None else raw_chunk)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid chunk_bytes: {raw_chunk!r}") from exc
        chunk_bytes = max(64_000, min(req_chunk, 650_000))
        if offset > total_bytes:
            offset = total_bytes
        chunk = raw_bytes[offset : offset + chunk_bytes]
        b64 = base64.b64encode(chunk).decode("ascii")
        next_offset = offset + len(chunk)
        return _ok_result(
            f"Read {fpath.name} ({offset}..{next_offset}/{total_bytes})",
            {
                "filename": fpath.name,
                "download_name": fpath.name,
                "mime_type": mime,
                "base64": b64,
                "offset": offset,
                "next_offset": next_offset,
                "total_bytes": total_bytes,
                "has_more": next_offset < total_bytes,
            },
        )

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    if len(b64) > _SAFE_CALL_TOOL_BUDGET_BYTES and fpath.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            work = img.convert("RGBA" if "A" in img.getbands() else "RGB")
            for max_side, quality in ((None, 88), (1280, 84), (960, 80), (720, 74)):
                buf = io.BytesIO()
                candidate = work
                if max_side is not None and max(work.size) > max_side:
                    candidate = work.copy()
                    candidate.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                candidate.save(buf, format="WEBP", quality=quality)
                cand_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                if len(cand_b64) <= _SAFE_CALL_TOOL_BUDGET_BYTES:
                    b64 = cand_b64
                    mime = "image/webp"
                    break

    if len(b64) > _SAFE_CALL_TOOL_BUDGET_BYTES:
        raise ValueError(f"Binary artifact {fpath.name} ({len(b64)} b64 bytes) exceeds 1 MiB CallToolResult limit.")
    return _ok_result(
        f"Read {fpath.name}",
        {
            "filename": fpath.name,
            "download_name": fpath.name,
            "mime_type": mime,
            "data_uri": f"data:{mime};base64,{b64}",
        },
    )


def _tool_app_upload_source(args: Dict[str, Any]) -> Dict[str, Any]:
    from PIL import Image
    from concepts import prompt_brief

    app = _wrap_server_app_helpers()
    b64 = str(args.get("image_base64") or "").strip()
    if not b64:
        raise ValueError("image_base64 is required.")
    raw_bytes = base64.b64decode(b64, validate=True)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded image exceeds 15 MB limit.")

    rgb = prompt_brief.decode_uploaded_image(raw_bytes)
    spec_raw = dict(args.get("spec") or {}) if isinstance(args.get("spec"), dict) else {}
    prompt_in = str(args.get("prompt") or "").strip()
    if prompt_in:
        spec_raw["prompt"] = prompt_in
    spec, spec_dict = app._normalize_draft_spec_dict(spec_raw, fallback_prompt=prompt_in or "Uploaded artwork shadow box")
    pid = f"proj_{uuid.uuid4().hex[:10]}"
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    pdir = PROJECTS_DIR / pid
    pdir.mkdir(parents=True, exist_ok=True)
    tmp_src = pdir / "source.tmp.png"
    Image.fromarray(rgb).save(tmp_src, format="PNG")
    tmp_src.replace(pdir / "source.png")
    manifest = app._write_draft_manifest(
        pdir, pid, 1, "source", spec, ["Uploaded source artwork"], {"source_img": "source.png"}, source_origin="mcp_upload"
    )
    http_proj = app._attach_http_file_urls(manifest, expected_project_id=pid)
    return _ok_result(
        f"Uploaded artwork into `{pid}`.",
        {
            "stage": "source",
            "project_id": pid,
            "project": http_proj,
            "draft_spec": spec_dict,
            "hero_objects": app._extract_hero_objects(spec.prompt, spec_dict, manifest),
            "revealed_controls": ["size", "frame_shape", "palette"],
            "assistant_summary": f"Uploaded your artwork into `{pid}`.",
        },
    )


def _tool_app_studio_action(args: Dict[str, Any]) -> Dict[str, Any]:
    app = _wrap_server_app_helpers()
    action = str(args.get("action") or "").strip().lower()
    payload = args.get("payload") if isinstance(args.get("payload"), dict) else {}
    pid = str(args.get("project_id") or payload.get("project_id") or "").strip() or None

    if action == "chat_turn":
        msg = str(payload.get("message") or "").strip()
        manifest = None
        stage_ctx = "none"
        if pid:
            pdir = validate_project_dir(PROJECTS_DIR, pid)
            manifest = store_load_manifest(PROJECTS_DIR, pid)
            stage_ctx = app._infer_project_stage(manifest, pdir)
        api_key = resolve_env_gemini_api_key(payload.get("api_key"))
        llm_res = None
        if api_key:
            _, norm_draft = app._normalize_draft_spec_dict(payload.get("draft_spec"), fallback_prompt=msg)
            llm_res = app._call_gemini_chat_router(
                msg, stage_ctx, norm_draft, manifest, payload.get("history"), api_key,
                dirty_controls=payload.get("dirty_controls"), revealed_controls=payload.get("revealed_controls"),
                region_annotations=payload.get("region_annotations"),
            )
        res = llm_res or app._offline_chat_router(
            msg, stage_ctx, payload.get("draft_spec"), manifest, payload.get("sample_id"),
            dirty_controls=payload.get("dirty_controls"), revealed_controls=payload.get("revealed_controls"),
            region_annotations=payload.get("region_annotations"),
        )
        if res.get("tool_call", {}).get("tool") == "inspect_cut_readiness" and pid:
            res["readiness"] = app._build_readiness_report(pid)
            res["tool_call"]["auto_run"] = False
        return _ok_result(res.get("assistant_message", "Updated draft."), res)

    if action == "save_annotations":
        if not pid:
            raise ValueError("project_id is required for save_annotations.")
        pdir = validate_project_dir(PROJECTS_DIR, pid)
        with get_project_lock(pid, projects_dir=PROJECTS_DIR):
            pins, man = app._persist_project_region_annotations(
                pdir,
                pid,
                payload.get("region_annotations") or [],
                target_artifact=str(payload.get("target_artifact") or "source_img"),
            )
        http_proj = app._attach_http_file_urls(man, expected_project_id=pid)
        return _ok_result(
            f"Saved {len(pins)} region annotation(s) for `{pid}`.",
            {
                "project_id": pid,
                "region_annotations": pins,
                "region_callout_url": (http_proj.get("files") or {}).get("region_callout"),
                "artifacts": _artifact_paths_for_project(pdir),
                "project": _compact_project_summary(http_proj),
            },
        )

    if action == "optimize_prompt":
        res = run_optimize_prompt(
            str(payload.get("prompt") or ""),
            str(payload.get("mode") or "shadowbox_framed"),
            payload.get("custom_text"),
            custom_palette=payload.get("custom_palette"),
        )
        return _ok_result("Optimized prompt.", res)

    if action == "maker_suite_preview":
        from engine.maker_suite import build_maker_suite_preview
        spec_obj, spec_dict = app._normalize_draft_spec_dict(payload.get("spec"))
        preview = build_maker_suite_preview(
            spec_obj,
            swatches=payload.get("swatches"),
            est_cut_min=payload.get("est_cut_min"),
            mats=payload.get("mats"),
            include_svgs=bool(payload.get("include_svgs", False)),
        )
        return _ok_result("Computed Maker Suite preview.", {"spec": spec_dict, "maker_suite": preview})

    if action == "stage":
        req = app.ProjectStageRequest(**{**payload, **({"project_id": pid} if pid else {})})
        resolved_key = resolve_env_gemini_api_key(req.api_key)
        try:
            out = app._execute_project_stage_sync(req, resolved_key)
            return _ok_result(out.get("assistant_summary", "Stage complete."), out)
        except SevereQualityDefectError as exc:
            err_pid = getattr(exc, "project_id", None) or pid
            err_payload = app._build_severe_defect_payload(err_pid, exc, stage="built")
            return _err_result(err_payload.get("detail") or "Severe defect detected.", err_payload)

    if action == "reconvert":
        if not pid:
            raise ValueError("project_id is required for reconvert.")
        from engine.editor import reconvert_project
        pdir = validate_project_dir(PROJECTS_DIR, pid)
        manifest = store_load_manifest(PROJECTS_DIR, pid)
        raw_spec = dict(manifest.get("spec") or {})
        raw_spec.update({k: v for k, v in payload.items() if v is not None})
        spec, _ = app._normalize_draft_spec_dict(raw_spec)
        res = reconvert_project(pdir, spec, run_wasm_single, api_key=resolve_env_gemini_api_key(payload.get("api_key")))
        b_dict = app._attach_http_file_urls(res.to_dict(), expected_project_id=pid)
        return _ok_result(f"Re-converted `{pid}`.", {"bundle": _compact_project_summary(b_dict)})

    raise ValueError(f"Unsupported studio action: {action!r}")


def _tool_app_save_ui_prefs(args: Dict[str, Any]) -> Dict[str, Any]:
    saved = _save_ui_prefs(args)
    return _ok_result("Saved UI preferences.", saved)


# ---------------------------------------------------------------------------
# Tool & Resource Registries
# ---------------------------------------------------------------------------

TOOLS_REGISTRY: List[Dict[str, Any]] = [
    {
        "name": "vibecut_open_studio",
        "title": "Open VibeCut Studio",
        "description": "Open the interactive VibeCut 1:1 Light Table & Relief Atelier UI and return current studio projects, samples, and schemas. All parameters are optional.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "description": "Optional project_id to focus immediately."},
                "prompt": {"type": "string", "description": "Optional initial craft prompt to initialize a blank session."},
                "mode": {"type": "string"},
                "style_profile": {"type": "string"},
            },
        },
        "_meta": {
            "ui": {"resourceUri": STUDIO_RESOURCE_URI},
            "com.google.antigravity/ui": {
                "entrypoints": [
                    {"type": "aux_pane", "title": "VibeCut Studio", "hideFloatingComposer": True},
                    {"type": "global", "title": "VibeCut Studio"},
                ]
            },
        },
        "handler": _tool_open_studio,
    },
    {
        "name": "vibecut_create_or_update_draft",
        "title": "Create or Update CraftSpec Draft",
        "description": "Create or update a validated CraftSpec draft (supporting 8x8, contour_relief, max_layers 6..16, palette_locked, palette_finishes, font_style, lettering_mode).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "prompt": {"type": "string"},
                "mode": {"type": "string"},
                "size_preset": {"type": "string"},
                "frame_shape": {"type": "string"},
                "filigree_style": {"type": "string"},
                "max_layers": {"type": "integer", "minimum": 6, "maximum": 16},
                "custom_text": {"type": "string"},
                "font_style": {"type": "string"},
                "lettering_mode": {"type": "string"},
                "allow_multipiece_applique": {"type": "boolean"},
                "enable_pen_accents": {"type": "boolean"},
                "custom_palette": {"type": "array", "items": {"type": "string"}},
                "palette_locked": {"type": "boolean"},
                "palette_finishes": {"type": "object"},
                "style_profile": {"type": "string"},
                "zone_foam_mm": {"type": "number"},
                "ergonomic_preset": {"type": "string", "enum": ["standard", "gentle_hands"]},
                "time_budget_min": {"type": ["integer", "null"], "enum": [30, 45, 60, None]},
                "heirloom_dedication": {"type": ["string", "null"]},
                "heirloom_keepsake_pocket": {"type": "boolean"},
                "personal_inlay_motif": {"type": "string", "enum": ["none", "family_dog", "sleeping_cat", "memorial_cardinal", "nursery_moon", "pine_crest"]},
            },
        },
        "handler": _tool_create_or_update_draft,
    },
    {
        "name": "vibecut_ingest_artwork",
        "title": "Ingest Host-Generated Artwork & AdaptationPlan",
        "description": "Bind source PNG, optional adapted flat-swatch PNG, and AdaptationPlan JSON produced by host image-generator / director subagents into a confined project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "source_image_path": {"type": "string"},
                "adapted_image_path": {"type": "string"},
                "adaptation_plan": {"type": "object"},
                "adaptation_plan_path": {"type": "string"},
                "prompt": {"type": "string"},
                "spec": {"type": "object"},
            },
        },
        "handler": _tool_ingest_artwork,
    },
    {
        "name": "vibecut_compile_and_audit",
        "title": "Compile Cardstock Layers & Run Physical/WASM/VM Audit",
        "description": "Compile LayerStack, MatFrame, PeelIntegrity, AssemblyGuide, CricutExporter, CriCanvas.wasm, VirtualCricutVM, and Gates 11/12, returning artifact paths and QA telemetry.",
        "inputSchema": {
            "type": "object",
            "required": ["project_id"],
            "properties": {
                "project_id": {"type": "string"},
                "spec": {"type": "object"},
                "spec_updates": {"type": "object"},
                "use_host_driver": {"type": "boolean"},
                "api_key": {"type": "string"},
            },
        },
        "handler": _tool_compile_and_audit,
    },
    {
        "name": "vibecut_recolor_or_resume",
        "title": "Recolor Layers or Resume from Checkpoint",
        "description": "Apply instant 0-based layer swatch overrides or resume compilation from 'source', 'adapted', or 'layers' checkpoints.",
        "inputSchema": {
            "type": "object",
            "required": ["project_id"],
            "properties": {
                "project_id": {"type": "string"},
                "resume_from": {"type": "string", "enum": ["source", "adapted", "layers"]},
                "recolor_only": {"type": "boolean"},
                "layer_color_overrides": {"type": "object"},
                "clear_layer_color_overrides": {"type": "boolean"},
                "spec_updates": {"type": "object"},
                "iterative_notes": {"type": "string"},
            },
        },
        "handler": _tool_recolor_or_resume,
    },
    {
        "name": "vibecut_submit_visual_audit",
        "title": "Submit Blind-Eye & Aesthetic Judge Verdicts",
        "description": "Merge blind-eye-judge and aesthetic-judge JSON verdicts into perceptual_audit.json and manifest.json, updating severe_defects and ready_to_cut.",
        "inputSchema": {
            "type": "object",
            "required": ["project_id"],
            "properties": {
                "project_id": {"type": "string"},
                "blind_eye": {"type": "object"},
                "blind_eye_step1": {"type": "object"},
                "blind_eye_step2b": {"type": "object"},
                "aesthetic_judge": {"type": "object"},
            },
        },
        "handler": _tool_submit_visual_audit,
    },
    {
        "name": "vibecut_export_or_send_cricut",
        "title": "Export Cut Bundle or Bridge to Cricut Design Space",
        "description": "Export local cut bundle or interact with the :9222 Design Space bridge. Refuses severe-defect sends unless force=True AND confirmed_by_user=True; requires confirmed_by_user=True for all :9222 actions and never clicks Go automatically.",
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["export_local", "send_to_design_space", "select_material", "verify_layers", "mat_action", "status", "cut_state", "launch_bridge"],
                },
                "project_id": {"type": "string"},
                "material_query": {"type": "string"},
                "material": {"type": "string"},
                "mat_action": {"type": "string", "enum": ["go", "unload", "next_mat", "finish"]},
                "force": {"type": "boolean"},
                "confirmed_by_user": {"type": "boolean"},
                "mat_readiness_confirmed": {"type": "boolean"},
                "readiness_checklist": {"type": "object"},
                "expected_layers": {"type": "integer"},
                "expected_pen": {"type": "integer"},
                "expected_mats": {"type": "integer"},
                "port": {"type": "integer"},
                "reveal": {"type": "boolean"},
            },
        },
        "handler": _tool_export_or_send_cricut,
    },
    # App-Only Tools (hidden from model; callable only by ui://vibecut/studio.html)
    {
        "name": "vibecut_app_get_state",
        "title": "App State Loader",
        "description": "App-only endpoint returning health, samples, projects, swatches, or project readiness.",
        "inputSchema": {
            "type": "object",
            "properties": {"action": {"type": "string"}, "project_id": {"type": "string"}},
        },
        "_meta": {"ui": {"visibility": ["app"]}},
        "handler": _tool_app_get_state,
    },
    {
        "name": "vibecut_app_read_artifact",
        "title": "App Artifact Reader",
        "description": "App-only reader returning confined PNG/SVG/HTML/ZIP artifacts as data URIs, base64, JSON, or UTF-8 text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string"},
                "project_id": {"type": "string"},
                "filename": {"type": "string"},
                "sample_filename": {"type": "string"},
                "mode": {"type": "string"},
                "offset": {"type": "integer"},
                "chunk_bytes": {"type": "integer"},
            },
        },
        "_meta": {"ui": {"visibility": ["app"]}},
        "handler": _tool_app_read_artifact,
    },
    {
        "name": "vibecut_app_upload_source",
        "title": "App Upload Source Artwork",
        "description": "App-only base64 image uploader staging a new source craft project.",
        "inputSchema": {
            "type": "object",
            "required": ["image_base64"],
            "properties": {
                "filename": {"type": "string"},
                "image_base64": {"type": "string"},
                "prompt": {"type": "string"},
                "spec": {"type": "object"},
            },
        },
        "_meta": {"ui": {"visibility": ["app"]}},
        "handler": _tool_app_upload_source,
    },
    {
        "name": "vibecut_app_studio_action",
        "title": "App Studio Action Dispatcher",
        "description": "App-only non-HTTP dispatcher for chat_turn, optimize_prompt, stage, and reconvert.",
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string"},
                "project_id": {"type": "string"},
                "payload": {"type": "object"},
            },
        },
        "_meta": {"ui": {"visibility": ["app"]}},
        "handler": _tool_app_studio_action,
    },
    {
        "name": "vibecut_app_save_ui_prefs",
        "title": "App UI Preferences Persistence",
        "description": "App-only persistent store for theme_pref and revealed_controls across opaque origin reloads.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "theme_pref": {"type": "string"},
                "revealed_controls": {"type": "array", "items": {"type": "string"}},
            },
        },
        "_meta": {"ui": {"visibility": ["app"]}},
        "handler": _tool_app_save_ui_prefs,
    },
]

_TOOL_BY_NAME: Dict[str, Dict[str, Any]] = {t["name"]: t for t in TOOLS_REGISTRY}


def get_studio_app_html() -> str:
    """Return single-file ui://vibecut/studio.html (supports VIBECUT_APP_HTML override for rapid iteration)."""
    override = os.environ.get("VIBECUT_APP_HTML", "").strip()
    if override:
        p = Path(override)
        if p.is_file() and not p.is_symlink():
            html = p.read_text(encoding="utf-8")
            if len(html.encode("utf-8")) <= MAX_MCP_APP_HTML_BYTES:
                return html
    return build_mcp_app_html(ROOT / "web")


def handle_jsonrpc_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process one JSON-RPC 2.0 request or notification; return response dict or None for notifications."""
    if not isinstance(msg, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}

    req_id = msg.get("id")
    method = str(msg.get("method") or "")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    # Notifications have no id
    if req_id is None and method.startswith("notifications/"):
        return None
    if req_id is None and method in ("initialized", "ui/notifications/initialized"):
        return None

    try:
        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or "2025-03-26")
            proto_ver = client_ver if client_ver in _SUPPORTED_PROTOCOL_VERSIONS else _SUPPORTED_PROTOCOL_VERSIONS[0]
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto_ver,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {"name": "vibecut-studio", "version": "1.0.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            tools_out = []
            for t in TOOLS_REGISTRY:
                entry = {
                    "name": t["name"],
                    "title": t["title"],
                    "description": t["description"],
                    "inputSchema": t["inputSchema"],
                }
                if "_meta" in t:
                    entry["_meta"] = t["_meta"]
                tools_out.append(entry)
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools_out}}

        if method == "tools/call":
            tname = str(params.get("name") or "").strip()
            targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            spec = _TOOL_BY_NAME.get(tname)
            if spec is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": _err_result(f"Unknown tool: {tname!r}", {"error": f"Unknown tool: {tname!r}"}),
                }
            try:
                # Redirect stdout -> stderr around every tool call so stray prints never break JSON-RPC framing
                with redirect_stdout(sys.stderr):
                    tool_res = spec["handler"](targs)
            except Exception as exc:
                tool_res = _err_result(f"{type(exc).__name__}: {exc}", {"error": str(exc)})
            return {"jsonrpc": "2.0", "id": req_id, "result": tool_res}

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": STUDIO_RESOURCE_URI,
                            "name": "VibeCut Studio",
                            "description": "Single-file interactive VibeCut 1:1 Light Table, Multiplane Paper Theater & Relief Atelier.",
                            "mimeType": STUDIO_MIME_TYPE,
                            "_meta": {"ui": {"prefersBorder": False}},
                        }
                    ]
                },
            }

        if method == "resources/read":
            uri = str(params.get("uri") or "").strip()
            if uri != STUDIO_RESOURCE_URI:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": f"Resource not found: {uri!r}"},
                }
            with redirect_stdout(sys.stderr):
                html_txt = get_studio_app_html()
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": STUDIO_RESOURCE_URI,
                            "mimeType": STUDIO_MIME_TYPE,
                            "text": html_txt,
                            "_meta": {"ui": {"prefersBorder": False}},
                        }
                    ]
                },
            }

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }
    except Exception as exc:
        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": f"Internal error: {exc}"},
        }


def serve_stdio(in_stream: Optional[BinaryIO] = None, out_stream: Optional[BinaryIO] = None) -> int:
    """Run deterministic newline-delimited JSON-RPC 2.0 MCP loop with strict stdout isolation."""
    raw_in = in_stream or sys.stdin.buffer
    proto_out = out_stream or sys.stdout.buffer
    write_lock = threading.Lock()

    # Permanently redirect Python sys.stdout to sys.stderr so no library call ever corrupts proto_out
    orig_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        while True:
            line = raw_in.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                msg = json.loads(stripped.decode("utf-8"))
                resp = handle_jsonrpc_message(msg)
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            if resp is not None:
                raw_resp = (json.dumps(resp, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
                with write_lock:
                    proto_out.write(raw_resp)
                    proto_out.flush()
    finally:
        sys.stdout = orig_stdout
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    global PROJECTS_DIR, DATA_DIR
    parser = argparse.ArgumentParser(description="VibeCut Studio Stdio MCP Server")
    parser.add_argument("--data-dir", type=Path, default=None, help="Persistent MCP plugin data directory")
    parser.add_argument("--projects-dir", type=Path, default=None, help="Projects directory (defaults to repo projects/)")
    args = parser.parse_args(argv)

    if args.projects_dir is not None:
        PROJECTS_DIR = Path(args.projects_dir).resolve()
    if args.data_dir is not None:
        DATA_DIR = Path(args.data_dir).resolve()
    else:
        DATA_DIR = PROJECTS_DIR / ".vibecut_mcp_data"

    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
