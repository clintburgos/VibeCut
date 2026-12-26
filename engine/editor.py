"""Thin WYSIWID facade dispatching follow-up edits and Phase 2 re-conversions through STUDIO_BUS."""
from __future__ import annotations

from dataclasses import replace
import json
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from concepts import layer_stack, prompt_brief
from contracts import (
    BundleResult,
    CraftSpec,
    GenerationCancelledError,
    MAX_PROMPT_LEN,
    ProjectNotFoundError,
    VALID_RESUME_CHECKPOINTS,
    WasmAuditFn,
    frame_layer_overhead,
    normalize_hex_color,
    normalize_layer_color_overrides,
    prompt_requests_pen_accents,
    validate_and_normalize_spec,
)
from engine.maker_suite import apply_maker_spec_constraints, parse_maker_suite_nl_patch
from engine.orchestrator import orchestrate_project_ctx, upgrade_cubic_baseline_ctx
from engine.progress import ProgressCallback, ProgressReporter
from engine.store import (
    cleanup_project_stages,
    commit_staged_files,
    get_project_lock,
    load_confined_adaptation_plan,
    load_confined_image_rgb,
    load_editable_state,
    load_manifest,
    persist_project,
    validate_project_dir,
)
from syncs.studio_syncs import STUDIO_BUS


def _load_confined_source_rgb(pdir: Path) -> Any:
    """Optionally load confined source.png for frame-aware relief carving, chromatic QA, and Phase 2 re-conversion."""
    raw = pdir / "source.png"
    if raw.is_symlink() or not raw.is_file():
        return None
    resolved = raw.resolve()
    if resolved.parent != pdir or not resolved.is_relative_to(pdir):
        return None
    try:
        with Image.open(resolved) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def _valid_converter_ids() -> set[str]:
    return {c["id"] for c in layer_stack.available_converters()}


def _is_creative_nl_edit(clean_edit: str) -> bool:
    """Return True when a follow-up prompt expresses creative, structural, or geometric scene re-synthesis."""
    low = clean_edit.lower()
    keywords = (
        "curve", "curves", "sharper", "smooth", "star", "stars", "moon", "stocking", "stockings",
        "ornament", "ornaments", "bauble", "glow", "glowing", "distinct", "recompose", "redesign",
        "window", "cabin", "tree", "trees", "snow", "fireplace", "lantern", "ramen",
        "spirit", "depth", "parallax", "applique", "warbled", "blocky",
    )
    return any(k in low for k in keywords)


def _plan_edit_against_spec(
    old_spec: CraftSpec,
    clean_edit: str,
    n_interior_masks: Optional[int] = None,
) -> Dict[str, Any]:
    """Parse an edit prompt, apply it to old_spec, and route creative NL edits or raise ValueError on no-ops."""
    muts = prompt_brief.parse_edit(clean_edit)
    plan = prompt_brief.apply_edit_to_spec(old_spec, muts, valid_converter_ids=_valid_converter_ids())
    maker_patch, maker_changes = parse_maker_suite_nl_patch(clean_edit)
    if maker_patch:
        patched_dict = plan["spec"].to_dict()
        patched_dict.update(maker_patch)
        patched_sp, _ = apply_maker_spec_constraints(CraftSpec.from_dict(patched_dict))
        plan["spec"] = patched_sp
        plan["changes"] = list(plan["changes"]) + maker_changes
        if "personal_inlay_motif" in maker_patch or "ergonomic_preset" in maker_patch or "time_budget_min" in maker_patch:
            plan["needs_redecompose"] = True
    if not plan["changes"]:
        if _is_creative_nl_edit(clean_edit) or prompt_requests_pen_accents(clean_edit):
            new_sp = replace(
                old_spec,
                adaptation_notes=clean_edit[:1000],
                enable_pen_accents=bool(old_spec.enable_pen_accents or prompt_requests_pen_accents(clean_edit)),
            )
            return {
                "spec": new_sp,
                "changes": [f"orchestrated_nl_edit: {clean_edit[:80]}"],
                "needs_redecompose": True,
                "is_creative_nl": True,
            }
        raise ValueError(prompt_brief.format_noop_edit_error(plan, old_spec))

    new_sp: CraftSpec = plan["spec"]
    needs_redecompose = bool(plan["needs_redecompose"])
    # If the only reason for re-decomposition was a higher max_layers, check whether persisted interior_masks
    # already have enough layers (e.g., 14L -> 8L -> 12L stays fast in-place).
    if (
        needs_redecompose
        and n_interior_masks is not None
        and new_sp.converter_id == old_spec.converter_id
        and abs(new_sp.w_mm - old_spec.w_mm) <= 0.1
        and abs(new_sp.h_mm - old_spec.h_mm) <= 0.1
        and (
            new_sp.mode == old_spec.mode
            or (old_spec.mode == "diecut_cake_topper" and new_sp.mode == "diecut_ornament")
        )
    ):
        target_int = max(
            3,
            int(new_sp.max_layers) - frame_layer_overhead(new_sp.mode, new_sp.frame_shape, new_sp.custom_text),
        )
        if target_int <= int(n_interior_masks):
            needs_redecompose = False

    plan["needs_redecompose"] = needs_redecompose
    return plan


def preflight_followup_edit(project_dir: Path | str, edit_prompt: str) -> Dict[str, Any]:
    """Fast lock-free preflight validation for edit prompts (catches no-ops before starting SSE streams)."""
    if not isinstance(edit_prompt, str) or len(edit_prompt) > MAX_PROMPT_LEN:
        raise ValueError(f"edit_prompt must be <= {MAX_PROMPT_LEN} characters.")
    clean_edit = edit_prompt.strip()
    if not clean_edit:
        raise ValueError("edit_prompt cannot be empty.")

    raw_dir = Path(project_dir)
    if raw_dir.is_symlink():
        raise ProjectNotFoundError("Project not found")
    parent = raw_dir.parent.resolve()
    pid = raw_dir.name
    pdir = validate_project_dir(parent, pid)
    manifest = load_manifest(parent, pid)
    raw_spec = manifest.get("spec")
    if not isinstance(raw_spec, dict):
        raise RuntimeError("Project manifest spec is missing or corrupt.")
    old_spec = CraftSpec.from_dict(raw_spec)
    n_interior_masks: Optional[int] = None
    meta_raw = pdir / "state_meta.json"
    if not meta_raw.is_symlink() and meta_raw.is_file():
        meta_resolved = meta_raw.resolve()
        if meta_resolved.parent == pdir and meta_resolved.is_relative_to(pdir):
            try:
                meta_obj = json.loads(meta_resolved.read_text(encoding="utf-8"))
                if isinstance(meta_obj, dict) and isinstance(meta_obj.get("n_interior_masks"), int):
                    n_interior_masks = int(meta_obj["n_interior_masks"])
            except Exception:
                n_interior_masks = None
    plan = _plan_edit_against_spec(old_spec, clean_edit, n_interior_masks=n_interior_masks)
    raw_src = pdir / "source.png"
    has_confined_src = (
        not raw_src.is_symlink()
        and raw_src.is_file()
        and raw_src.resolve().parent == pdir
        and raw_src.resolve().is_relative_to(pdir)
    )
    if plan["needs_redecompose"] and not has_confined_src:
        raise ValueError(
            "This edit requires re-converting the source raster, but source.png is missing for this project."
        )
    return plan


def _run_bus_with_progress(
    event_name: str,
    ctx: Dict[str, Any],
    reporter: Optional[ProgressReporter],
    cancel_event: Optional[threading.Event],
    initial_source_rgb: Any = None,
    initial_adapted_rgb: Any = None,
) -> None:
    """Execute STUDIO_BUS with optional progress reporting and client-disconnect cancellation."""
    def _check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Job cancelled by client disconnect.")

    if reporter is not None or cancel_event is not None:
        def _on_start(rule: Any, ev: str, run_ctx: Dict[str, Any]) -> None:
            _check_cancelled()
            if reporter is not None:
                reporter.on_rule_start(rule, ev, run_ctx)

        def _on_complete(rule: Any, ev: str, next_ev: Optional[str], run_ctx: Dict[str, Any]) -> None:
            if reporter is not None:
                reporter.on_rule_complete(rule, ev, next_ev, run_ctx)
            _check_cancelled()

        if reporter is not None:
            reporter.emit_start(
                initial_source_rgb=initial_source_rgb,
                initial_adapted_rgb=initial_adapted_rgb,
            )
        STUDIO_BUS.run(
            event_name,
            ctx,
            on_rule_start=_on_start,
            on_rule_complete=_on_complete,
        )
    else:
        STUDIO_BUS.run(event_name, ctx)
    _check_cancelled()
    upgrade_cubic_baseline_ctx(
        ctx,
        cancel_event=cancel_event,
        heal_frame_foam=True,
        run_perceptual_audit=False,
    )
    _check_cancelled()


def apply_followup_edit(
    project_dir: Path | str,
    edit_prompt: str,
    wasm_audit_fn: WasmAuditFn,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    api_key: Optional[str] = None,
    swarm_personas: Optional[int] = None,
    medium_autonomy: Optional[bool] = None,
    max_orchestration_rounds: Optional[int] = None,
    transport: Optional[Any] = None,
) -> BundleResult:
    """Apply a natural-language follow-up edit non-destructively via fast SyncBus or deep Orchestrator."""
    if wasm_audit_fn is None or not callable(wasm_audit_fn):
        raise ValueError("wasm_audit_fn is required for Joy Xtra certification.")
    if not isinstance(edit_prompt, str) or len(edit_prompt) > MAX_PROMPT_LEN:
        raise ValueError(f"edit_prompt must be <= {MAX_PROMPT_LEN} characters.")
    clean_edit = edit_prompt.strip()
    if not clean_edit:
        raise ValueError("edit_prompt cannot be empty.")

    raw_dir = Path(project_dir)
    if raw_dir.is_symlink():
        raise ProjectNotFoundError("Project not found")
    parent = raw_dir.parent.resolve()
    lock_id = raw_dir.name
    # Validate project directory BEFORE creating/acquiring any lockfile
    validate_project_dir(parent, lock_id)

    with get_project_lock(lock_id, projects_dir=parent):
        pdir = validate_project_dir(parent, lock_id)
        cleanup_project_stages(pdir)
        state = load_editable_state(pdir)
        pid = state["project_id"]
        if pid != lock_id:
            raise RuntimeError("Editable project state project_id mismatch.")

        old_spec: CraftSpec = state["spec"]
        plan = _plan_edit_against_spec(old_spec, clean_edit, n_interior_masks=len(state["interior_masks"]))
        new_spec: CraftSpec = plan["spec"]
        if swarm_personas is not None:
            new_spec = replace(new_spec, swarm_personas=max(1, min(4, int(swarm_personas))))
        if medium_autonomy is not None:
            new_spec = replace(new_spec, medium_autonomy=bool(medium_autonomy))
        if max_orchestration_rounds is not None:
            new_spec = replace(new_spec, max_orchestration_rounds=max(1, min(4, int(max_orchestration_rounds))))
        new_spec = validate_and_normalize_spec(new_spec)
        needs_redecompose = bool(plan["needs_redecompose"])
        is_creative_nl = bool(plan.get("is_creative_nl", False)) or (
            new_spec.converter_id == "semantic_adaptation"
            and not new_spec.mode.startswith("diecut_")
            and _is_creative_nl_edit(clean_edit)
        )
        change_summary = ", ".join(plan["changes"])

        src_rgb = _load_confined_source_rgb(pdir)
        if needs_redecompose and src_rgb is None:
            raise ValueError(
                "This edit requires re-converting the source raster (converter, mode, size, or more layers), "
                "but source.png is missing for this project."
            )

        edit_history = state["edit_history"] + [clean_edit]
        new_version = state["version"] + 1

        stage_dir = pdir / f"_edit_stage_{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            if needs_redecompose or is_creative_nl:
                ctx: Dict[str, Any] = {
                    "project_id": pid,
                    "project_dir": str(stage_dir),
                    "spec": new_spec,
                    "img_rgb": src_rgb,
                    "source_kind": "project_raster",
                    "source_payload": None,
                    "wasm_audit_fn": wasm_audit_fn,
                    "api_key": api_key,
                    "iterative_notes": clean_edit,
                    "force_adapt": is_creative_nl,
                    "write_adapted": is_creative_nl or new_spec.converter_id == "semantic_adaptation",
                    "patch_pass": 0,
                    "cut_time_pass": 0,
                }
                reporter = (
                    ProgressReporter(
                        flow="reconvert",
                        project_id=pid,
                        source_kind="project_raster",
                        spec=new_spec,
                        emit=progress_cb,
                        version=new_version,
                        change_summary=change_summary,
                    )
                    if progress_cb is not None
                    else None
                )
                if is_creative_nl or new_spec.converter_id == "semantic_adaptation":
                    orchestrate_project_ctx(
                        ctx,
                        bus_event="Studio.generate_requested",
                        reporter=reporter,
                        cancel_event=cancel_event,
                        transport=transport,
                    )
                else:
                    _run_bus_with_progress(
                        "Studio.generate_requested",
                        ctx,
                        reporter,
                        cancel_event,
                        initial_source_rgb=src_rgb,
                    )
            else:
                ctx = {
                    "project_id": pid,
                    "project_dir": str(stage_dir),
                    "spec": new_spec,
                    "edit_prompt": clean_edit,
                    "img_rgb": src_rgb,
                    "wasm_audit_fn": wasm_audit_fn,
                    "patch_pass": 0,
                    "cut_time_pass": 0,
                    "interior_masks": state["interior_masks"],
                    "interior_colors": state["interior_colors"],
                    "interior_bondings": state["interior_bondings"],
                    "interior_pens": state["interior_pens"],
                    "interior_multipiece_layers": state.get("interior_multipiece_layers", []),
                    "adapted_rgb": load_confined_image_rgb(pdir, "adapted.png"),
                    "adaptation_plan": load_confined_adaptation_plan(pdir),
                    "write_adapted": False,
                    "text_boxes": state["text_boxes"],
                    "pad_px": state["pad_px"],
                    "ppm": state["interior_ppm"],
                    "interior_ppm": state["interior_ppm"],
                    "target_w_mm": state["target_w_mm"],
                    "target_h_mm": state["target_h_mm"],
                }
                reporter = (
                    ProgressReporter(
                        flow="edit",
                        project_id=pid,
                        source_kind="project_raster",
                        spec=new_spec,
                        emit=progress_cb,
                        version=new_version,
                        change_summary=change_summary,
                    )
                    if progress_cb is not None
                    else None
                )
                _run_bus_with_progress(
                    "Studio.edit_requested",
                    ctx,
                    reporter,
                    cancel_event,
                    initial_source_rgb=src_rgb,
                )

            for req_key in ("wasm", "qa", "bom", "swatch_rows"):
                if req_key not in ctx:
                    raise RuntimeError(f"Edit pipeline halted before producing {req_key!r}.")
            staged_res = persist_project(
                stage_dir, pid, new_version, ctx["spec"], edit_history, ctx, existing_project_dir=pdir
            )
            commit_staged_files(stage_dir, pdir)
            return staged_res
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)


def reconvert_project(
    project_dir: Path | str,
    new_spec: CraftSpec,
    wasm_audit_fn: WasmAuditFn,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    api_key: Optional[str] = None,
) -> BundleResult:
    """Re-run Phase 2 converter engine & cardstock build on a project's locked source.png without regenerating raster."""
    if wasm_audit_fn is None or not callable(wasm_audit_fn):
        raise ValueError("wasm_audit_fn is required for Joy Xtra certification.")

    norm_spec, _ = apply_maker_spec_constraints(validate_and_normalize_spec(new_spec))
    if norm_spec.converter_id not in _valid_converter_ids():
        raise ValueError(f"Unknown converter_id: {norm_spec.converter_id!r}")

    raw_dir = Path(project_dir)
    if raw_dir.is_symlink():
        raise ProjectNotFoundError("Project not found")
    parent = raw_dir.parent.resolve()
    lock_id = raw_dir.name
    # Validate project directory BEFORE creating/acquiring any lockfile
    validate_project_dir(parent, lock_id)

    with get_project_lock(lock_id, projects_dir=parent):
        pdir = validate_project_dir(parent, lock_id)
        cleanup_project_stages(pdir)
        manifest = load_manifest(parent, lock_id)
        pid = str(manifest.get("project_id", ""))
        if pid != lock_id:
            raise RuntimeError("Project manifest project_id mismatch.")

        src_rgb = _load_confined_source_rgb(pdir)
        if src_rgb is None:
            raise ProjectNotFoundError("Project source raster (source.png) not found.")

        old_version = int(manifest.get("version", 1))
        new_version = old_version + 1
        old_history: List[str] = list(manifest.get("edit_history", []))
        reconvert_note = (
            f"Re-convert: {norm_spec.converter_id}, {norm_spec.mode}, "
            f"{norm_spec.w_mm:.0f}x{norm_spec.h_mm:.0f}mm, {norm_spec.max_layers}L"
        )
        if norm_spec.frame_shape:
            reconvert_note += f", {norm_spec.frame_shape} frame"
        if norm_spec.filigree_style and norm_spec.filigree_style != "none":
            reconvert_note += f", {norm_spec.filigree_style} filigree"
        if norm_spec.pack_theme != "Custom_72_Swatch":
            reconvert_note += f", {norm_spec.pack_theme}"
        if norm_spec.enable_pen_accents:
            reconvert_note += ", Joy Pen"
        edit_history = old_history + [reconvert_note]

        stage_dir = pdir / f"_edit_stage_{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Passing pre-loaded img_rgb guarantees _on_attach_image reuses source.png and NEVER calls Gemini!
            will_adapt = bool(
                norm_spec.use_semantic_adaptation
                and norm_spec.mode != "led_lightbox"
                and (norm_spec.converter_id == "semantic_adaptation" or bool(norm_spec.adaptation_notes))
            )
            ctx: Dict[str, Any] = {
                "project_id": pid,
                "project_dir": str(stage_dir),
                "spec": norm_spec,
                "img_rgb": src_rgb,
                "source_kind": "project_raster",
                "source_payload": None,
                "wasm_audit_fn": wasm_audit_fn,
                "api_key": api_key,
                "iterative_notes": norm_spec.adaptation_notes,
                "write_adapted": will_adapt,
                "clear_adapted": not will_adapt,
                "patch_pass": 0,
                "cut_time_pass": 0,
            }
            reporter = (
                ProgressReporter(
                    flow="reconvert",
                    project_id=pid,
                    source_kind="project_raster",
                    spec=norm_spec,
                    emit=progress_cb,
                    version=new_version,
                    change_summary=reconvert_note,
                )
                if progress_cb is not None
                else None
            )
            _run_bus_with_progress(
                "Studio.generate_requested",
                ctx,
                reporter,
                cancel_event,
                initial_source_rgb=src_rgb,
            )
            for req_key in ("wasm", "qa", "bom", "swatch_rows"):
                if req_key not in ctx:
                    raise RuntimeError(f"Re-convert pipeline halted before producing {req_key!r}.")
            staged_res = persist_project(
                stage_dir, pid, new_version, ctx["spec"], edit_history, ctx, existing_project_dir=pdir
            )
            commit_staged_files(
                stage_dir,
                pdir,
                remove_files=("adapted.png", "adaptation_plan.json") if ctx.get("clear_adapted") else (),
            )
            return staged_res
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)


def _merge_layer_color_overrides(
    existing: Optional[Dict[int, str]],
    updates: Optional[Dict[Any, Any]],
    *,
    clear_all: bool = False,
) -> Optional[Dict[int, str]]:
    """Merge per-layer 0-based hex overrides (value None/'' removes a single override; clear_all resets all)."""
    if clear_all:
        return None
    merged: Dict[int, str] = dict(normalize_layer_color_overrides(existing) or {})
    if updates is None:
        return merged or None
    if not isinstance(updates, dict):
        raise ValueError("layer_color_overrides must be a dict mapping 0-based layer_idx -> '#RRGGBB' or None.")
    for raw_k, raw_v in updates.items():
        if isinstance(raw_k, bool):
            raise ValueError(f"Invalid layer index in layer_color_overrides: {raw_k!r}")
        if isinstance(raw_k, int):
            idx = raw_k
        elif isinstance(raw_k, str) and raw_k.strip().isdigit():
            idx = int(raw_k.strip())
        else:
            raise ValueError(f"Invalid 0-based layer index in layer_color_overrides: {raw_k!r}")
        if raw_v is None or (isinstance(raw_v, str) and not raw_v.strip()):
            merged.pop(idx, None)
        else:
            merged[idx] = normalize_hex_color(raw_v)
    return normalize_layer_color_overrides(merged)


def resume_project(
    project_dir: Path | str,
    resume_from: str,
    wasm_audit_fn: WasmAuditFn,
    *,
    spec_updates: Optional[Dict[str, Any]] = None,
    iterative_notes: str = "",
    layer_color_overrides: Optional[Dict[Any, Any]] = None,
    clear_layer_color_overrides: bool = False,
    api_key: Optional[str] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    ai_driver: Optional[Any] = None,
) -> BundleResult:
    """Resume a persisted project from checkpoint 'source', 'adapted', or 'layers' atomically.

    - ``"source"``: preserves ``source.png`` byte-identical, re-runs SceneAdapter (when enabled)
      with optional ``iterative_notes`` & ``spec_updates``, then decomposes/compiles/certifies.
    - ``"adapted"``: preserves ``source.png`` and ``adapted.png`` byte-identical (zero Gemini/Director calls),
      re-runs layer decomposition onward with updated ``spec_updates``.
    - ``"layers"``: preserves ``source.png``, ``adapted.png``, and persisted interior masks (zero Gemini,
      Director, or decomposition calls), applies ``layer_color_overrides`` & frame/pack tweaks, and recompiles.
    """
    if wasm_audit_fn is None or not callable(wasm_audit_fn):
        raise ValueError("wasm_audit_fn is required for Joy Xtra certification.")
    ckpt = str(resume_from or "").strip().lower()
    if ckpt not in VALID_RESUME_CHECKPOINTS:
        raise ValueError(f"Unsupported resume_from checkpoint: {resume_from!r} (expected one of {VALID_RESUME_CHECKPOINTS}).")

    raw_dir = Path(project_dir)
    if raw_dir.is_symlink():
        raise ProjectNotFoundError("Project not found")
    parent = raw_dir.parent.resolve()
    lock_id = raw_dir.name
    validate_project_dir(parent, lock_id)

    with get_project_lock(lock_id, projects_dir=parent):
        pdir = validate_project_dir(parent, lock_id)
        cleanup_project_stages(pdir)
        state = load_editable_state(pdir)
        pid = state["project_id"]
        if pid != lock_id:
            raise RuntimeError("Editable project state project_id mismatch.")

        base_spec_dict = state["spec"].to_dict()
        if spec_updates:
            if not isinstance(spec_updates, dict):
                raise ValueError("spec_updates must be a dict.")
            base_spec_dict.update(spec_updates)
        merged_spec = CraftSpec.from_dict(base_spec_dict)

        if clear_layer_color_overrides or layer_color_overrides is not None:
            merged_overrides = _merge_layer_color_overrides(
                merged_spec.layer_color_overrides,
                layer_color_overrides,
                clear_all=clear_layer_color_overrides,
            )
            merged_spec = replace(merged_spec, layer_color_overrides=merged_overrides)

        clean_notes = (iterative_notes or "").strip()
        if clean_notes:
            merged_spec = replace(merged_spec, adaptation_notes=clean_notes)

        new_spec, _ = apply_maker_spec_constraints(validate_and_normalize_spec(merged_spec))
        if new_spec.converter_id not in _valid_converter_ids():
            raise ValueError(f"Unknown converter_id: {new_spec.converter_id!r}")

        if ckpt == "layers":
            old_sp: CraftSpec = state["spec"]
            incompat: List[str] = []
            if abs(float(new_spec.w_mm) - float(old_sp.w_mm)) > 0.1 or abs(float(new_spec.h_mm) - float(old_sp.h_mm)) > 0.1:
                incompat.append("dimensions (w_mm/h_mm)")
            if new_spec.converter_id != old_sp.converter_id:
                incompat.append("converter_id")
            if new_spec.mode != old_sp.mode and not (
                old_sp.mode == "diecut_cake_topper" and new_spec.mode == "diecut_ornament"
            ):
                incompat.append("mode")
            if bool(new_spec.enable_pen_accents) != bool(old_sp.enable_pen_accents):
                incompat.append("enable_pen_accents")
            if incompat:
                raise ValueError(
                    f"Cannot change {', '.join(incompat)} from the 'layers' checkpoint; "
                    "resume from 'adapted' or 'source' instead."
                )

        src_rgb = load_confined_image_rgb(pdir, "source.png")
        adapted_rgb = load_confined_image_rgb(pdir, "adapted.png")
        adapted_plan = load_confined_adaptation_plan(pdir)

        if ckpt in ("source", "adapted") and src_rgb is None:
            raise ProjectNotFoundError("Project source raster (source.png) not found.")

        new_version = int(state["version"]) + 1
        note_parts = [f"Resume({ckpt})"]
        if clean_notes:
            note_parts.append(clean_notes[:120])
        if clear_layer_color_overrides:
            note_parts.append("cleared layer color overrides")
        elif layer_color_overrides is not None:
            note_parts.append(f"updated {len(layer_color_overrides)} layer color(s)")
        if bool(new_spec.enable_pen_accents) != bool(state["spec"].enable_pen_accents):
            note_parts.append("enabled Joy Pen accents" if new_spec.enable_pen_accents else "disabled Joy Pen accents")
        if (
            getattr(new_spec, "font_style", "auto") != getattr(state["spec"], "font_style", "auto")
            or getattr(new_spec, "lettering_mode", "stencil_cutout") != getattr(state["spec"], "lettering_mode", "stencil_cutout")
            or bool(new_spec.allow_multipiece_applique) != bool(state["spec"].allow_multipiece_applique)
        ):
            note_parts.append(
                f"updated typography ({getattr(new_spec, 'font_style', 'auto')}/{getattr(new_spec, 'lettering_mode', 'stencil_cutout')})"
            )
        history_entry = ": ".join(note_parts) if len(note_parts) > 1 else f"Resume({ckpt}): {new_spec.converter_id}"
        edit_history = list(state["edit_history"]) + [history_entry]

        stage_dir = pdir / f"_edit_stage_{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            if ckpt == "source":
                will_adapt = bool(new_spec.use_semantic_adaptation and new_spec.mode != "led_lightbox")
                ctx: Dict[str, Any] = {
                    "project_id": pid,
                    "project_dir": str(stage_dir),
                    "spec": new_spec,
                    "img_rgb": src_rgb,
                    "source_kind": "project_raster",
                    "source_payload": None,
                    "wasm_audit_fn": wasm_audit_fn,
                    "api_key": api_key,
                    "iterative_notes": clean_notes or new_spec.adaptation_notes,
                    "force_adapt": will_adapt,
                    "write_adapted": will_adapt,
                    "clear_adapted": not will_adapt,
                    "patch_pass": 0,
                    "cut_time_pass": 0,
                }
                bus_event = "Studio.generate_requested"
                flow_name = "resume_source"
                init_adapted = None
            elif ckpt == "adapted":
                # Zero Gemini or SceneAdapter calls: reuse persisted adapted.png & adaptation_plan.json (falling back cleanly to source.png when absent).
                ctx = {
                    "project_id": pid,
                    "project_dir": str(stage_dir),
                    "spec": new_spec,
                    "img_rgb": src_rgb,
                    "adapted_rgb": adapted_rgb,
                    "adaptation_plan": adapted_plan,
                    "source_kind": "project_raster",
                    "source_payload": None,
                    "wasm_audit_fn": wasm_audit_fn,
                    "api_key": api_key,
                    "skip_adapt": True,
                    "write_adapted": False,
                    "patch_pass": 0,
                    "cut_time_pass": 0,
                }
                bus_event = "Studio.generate_requested"
                flow_name = "resume_adapted"
                init_adapted = adapted_rgb
            else:  # ckpt == "layers"
                ctx = {
                    "project_id": pid,
                    "project_dir": str(stage_dir),
                    "spec": new_spec,
                    "img_rgb": src_rgb,
                    "adapted_rgb": adapted_rgb,
                    "adaptation_plan": adapted_plan,
                    "skip_adapt": True,
                    "write_adapted": False,
                    "wasm_audit_fn": wasm_audit_fn,
                    "patch_pass": 0,
                    "cut_time_pass": 0,
                    "interior_masks": state["interior_masks"],
                    "interior_colors": state["interior_colors"],
                    "interior_bondings": state["interior_bondings"],
                    "interior_pens": state["interior_pens"],
                    "interior_multipiece_layers": state.get("interior_multipiece_layers", []),
                    "interior_sub_stack_bondings": state.get("interior_sub_stack_bondings"),
                    "interior_layer_meta": state.get("interior_layer_meta"),
                    "interior_vector_rings_mm": state.get("interior_vector_rings_mm"),
                    "text_boxes": state["text_boxes"],
                    "pad_px": state["pad_px"],
                    "ppm": state["interior_ppm"],
                    "interior_ppm": state["interior_ppm"],
                    "target_w_mm": state["target_w_mm"],
                    "target_h_mm": state["target_h_mm"],
                }
                bus_event = "Studio.resume_layers_requested"
                flow_name = "resume_layers"
                init_adapted = adapted_rgb
            if ai_driver is not None:
                ctx["ai_driver"] = ai_driver

            reporter = (
                ProgressReporter(
                    flow=flow_name,
                    project_id=pid,
                    source_kind="project_raster",
                    spec=new_spec,
                    emit=progress_cb,
                    version=new_version,
                    change_summary=history_entry,
                )
                if progress_cb is not None
                else None
            )
            if ckpt == "source" and new_spec.converter_id == "semantic_adaptation":
                orchestrate_project_ctx(
                    ctx,
                    bus_event=bus_event,
                    reporter=reporter,
                    cancel_event=cancel_event,
                )
            else:
                _run_bus_with_progress(
                    bus_event,
                    ctx,
                    reporter,
                    cancel_event,
                    initial_source_rgb=src_rgb,
                    initial_adapted_rgb=init_adapted,
                )
            for req_key in ("wasm", "qa", "bom", "swatch_rows"):
                if req_key not in ctx:
                    raise RuntimeError(f"Resume({ckpt}) pipeline halted before producing {req_key!r}.")
            staged_res = persist_project(
                stage_dir, pid, new_version, ctx["spec"], edit_history, ctx, existing_project_dir=pdir
            )
            commit_staged_files(
                stage_dir,
                pdir,
                remove_files=("adapted.png", "adaptation_plan.json") if ctx.get("clear_adapted") else (),
            )
            return staged_res
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)


def recolor_project_layers(
    project_dir: Path | str,
    layer_color_overrides: Optional[Dict[Any, Any]],
    wasm_audit_fn: WasmAuditFn,
    *,
    clear_all: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> BundleResult:
    """Fast per-layer '#RRGGBB' color swap from the 'layers' checkpoint (zero raster regen or decomposition)."""
    return resume_project(
        project_dir,
        "layers",
        wasm_audit_fn,
        layer_color_overrides=layer_color_overrides,
        clear_layer_color_overrides=clear_all,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
