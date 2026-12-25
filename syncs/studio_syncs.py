"""Declarative WYSIWID synchronization table mediating all 8 Cardstock Studio concepts."""
from __future__ import annotations

from dataclasses import replace
import inspect
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from concepts import (
    assembly_guide,
    cricut_exporter,
    layer_stack,
    mat_frame,
    peel_integrity,
    prompt_brief,
    quality_gate,
    scene_adapter,
)
from contracts import (
    CRICUT_FINISH_MATERIAL_MAP,
    GeminiSourcePayload,
    MAX_LAYERS,
    MIN_LAYERS,
    frame_layer_overhead,
    normalize_hex_color,
    normalize_palette_finishes,
    normalize_paper_finish,
    prompt_requests_pen_accents,
    snap_to_joy_xtra_pen_hex,
    total_layer_overhead,
    validate_and_normalize_spec,
)
from syncs.engine import SyncBus, SyncRule


def _filter_kwargs(fn: Any, candidates: Dict[str, Any]) -> Dict[str, Any]:
    """Filter optional keyword arguments against target function signature for cross-area safety."""
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _resolve_frame_hexes(sp: Any, n_bevel: int) -> Tuple[str, ...]:
    """Call mat_frame.resolve_frame_hexes forwarding custom_palette & palette_locked when supported."""
    kw = _filter_kwargs(
        mat_frame.resolve_frame_hexes,
        {
            "custom_palette": sp.custom_palette,
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
        },
    )
    return mat_frame.resolve_frame_hexes(sp.pack_theme, n_bevel, sp.filigree_style, **kw)


def _sync_multipiece_and_swatches(ctx: Dict[str, Any]) -> None:
    """Filter multipiece_layers strictly to active FLAT_GLUE multi-piece (>1 CC) masks and build swatch_rows."""
    sp = ctx["spec"]
    masks = ctx.get("masks") or []
    placements = ctx.get("placements") or []
    bondings = ctx.get("bondings") or []
    swatches = ctx.get("swatches") or []
    allowed_mp_idxs = (
        {int(i) for i in (ctx.get("multipiece_layer_indices") or []) if 0 <= int(i) < len(masks)}
        if sp.allow_multipiece_applique
        else set()
    )
    mp_by_idx = {
        int(m["layer_idx"]): m
        for m in (ctx.get("multipiece_layers") or [])
        if isinstance(m, dict) and m.get("layer_idx") is not None
    }
    swatches_out: List[Dict[str, Any]] = []
    valid_mp_counts: Dict[int, int] = {}
    for idx, s in enumerate(swatches):
        lidx = int(s.get("layer_idx", idx))
        pl = placements[lidx] if 0 <= lidx < len(placements) else {}
        bond = str((pl.get("bonding") if isinstance(pl, dict) else None) or (bondings[lidx] if 0 <= lidx < len(bondings) else "FOAM_TAPE")).upper()
        actual_cc = quality_gate.count_layer_pieces(masks[lidx]) if 0 <= lidx < len(masks) else 0
        is_active_mp = bool(
            sp.allow_multipiece_applique
            and lidx in allowed_mp_idxs
            and bond == "FLAT_GLUE"
            and actual_cc > 1
        )
        if isinstance(pl, dict):
            if is_active_mp:
                pl["is_multipiece_applique"] = True
                pl["applique_piece_count"] = int(actual_cc)
            else:
                if pl.get("is_multipiece_applique"):
                    pl["is_multipiece_applique"] = False
                if "applique_piece_count" in pl:
                    pl["applique_piece_count"] = int(actual_cc)
        try:
            fin_map = normalize_palette_finishes(getattr(sp, "palette_finishes", None)) or {}
        except ValueError:
            fin_map = {}
        try:
            hx_norm = normalize_hex_color(s.get("swatch_hex"))
        except ValueError:
            hx_norm = str(s.get("swatch_hex") or "").strip().upper()
        raw_fin = s.get("finish") or fin_map.get(hx_norm) or "matte"
        try:
            fin_val = normalize_paper_finish(raw_fin)
        except ValueError:
            fin_val = "matte"
        mat_val = str(
            s.get("cricut_material")
            or CRICUT_FINISH_MATERIAL_MAP.get(fin_val, CRICUT_FINISH_MATERIAL_MAP["matte"])
        )
        row: Dict[str, Any] = {
            "layer_idx": lidx,
            "swatch_name": s["swatch_name"],
            "swatch_hex": s["swatch_hex"],
            "finish": fin_val,
            "cricut_material": mat_val,
            "bonding": bond,
            "mount_type": "FLAT_GLUE" if bond == "FLAT_GLUE" else ("BASE" if bond == "BASE_SHEET" else "FOAM_TAPE"),
            "spacer_layers": int(pl.get("spacer_layers", 0)) if isinstance(pl, dict) else 0,
        }
        if is_active_mp:
            row["is_multipiece_applique"] = True
            row["piece_count"] = int(actual_cc)
            valid_mp_counts[lidx] = int(actual_cc)
        swatches_out.append(row)

    sw_by_idx = {int(r["layer_idx"]): r for r in swatches_out}
    synced_mp: List[Dict[str, Any]] = []
    if sp.allow_multipiece_applique:
        for lidx in sorted(valid_mp_counts.keys()):
            ec = dict(mp_by_idx.get(lidx, {}))
            ec["layer_idx"] = lidx
            if lidx in sw_by_idx:
                ec["swatch_hex"] = sw_by_idx[lidx]["swatch_hex"]
                ec["swatch_name"] = sw_by_idx[lidx]["swatch_name"]
                ec["bonding"] = sw_by_idx[lidx]["bonding"]
                ec["mount_type"] = sw_by_idx[lidx]["mount_type"]
            ec["piece_count"] = int(valid_mp_counts[lidx])
            ec["is_multipiece_applique"] = True
            synced_mp.append(ec)
    ctx["multipiece_layers"] = synced_mp
    ctx["multipiece_layer_indices"] = [int(e["layer_idx"]) for e in synced_mp]
    ctx["swatch_rows"] = swatches_out


def _always(_ctx: Dict[str, Any]) -> bool:
    return True


def _is_shadowbox(ctx: Dict[str, Any]) -> bool:
    return ctx["spec"].mode in ("shadowbox_framed", "photo_shadowbox")


def _is_led(ctx: Dict[str, Any]) -> bool:
    return ctx["spec"].mode == "led_lightbox"


def _supports_frame(ctx: Dict[str, Any]) -> bool:
    return _is_shadowbox(ctx) or _is_led(ctx)


def _has_frame(ctx: Dict[str, Any]) -> bool:
    return _supports_frame(ctx) and bool(ctx["spec"].frame_shape) and ctx["spec"].frame_shape != "none"


def _is_diecut(ctx: Dict[str, Any]) -> bool:
    return ctx["spec"].mode in ("diecut_cake_topper", "diecut_ornament")


def _needs_eyelet(ctx: Dict[str, Any]) -> bool:
    return ctx["spec"].mode == "diecut_ornament"


def _needs_banner(ctx: Dict[str, Any]) -> bool:
    return (
        ctx["spec"].mode in ("diecut_cake_topper", "diecut_ornament", "shadowbox_framed")
        and bool((ctx["spec"].custom_text or "").strip())
    )


def _needs_diecut_banner(ctx: Dict[str, Any]) -> bool:
    return _is_diecut(ctx) and _needs_banner(ctx)


def _needs_shadowbox_banner(ctx: Dict[str, Any]) -> bool:
    return (
        ctx["spec"].mode == "shadowbox_framed"
        and _needs_banner(ctx)
        and int(ctx.get("pinned_tail", 0)) == 0
    )


def _needs_pinholes_only(ctx: Dict[str, Any]) -> bool:
    return _supports_frame(ctx) and not _has_frame(ctx)


def _is_plain_diecut(ctx: Dict[str, Any]) -> bool:
    return _is_diecut(ctx) and not _needs_diecut_banner(ctx)


def _needs_filigree(ctx: Dict[str, Any]) -> bool:
    return _is_shadowbox(ctx) and _has_frame(ctx) and ctx["spec"].filigree_style not in ("", "none", None) and len(ctx.get("masks", [])) > 0


def _needs_recolor(ctx: Dict[str, Any]) -> bool:
    sp = ctx["spec"]
    if _is_led(ctx):
        return False
    if sp.converter_id == "semantic_adaptation" and bool(sp.custom_palette):
        return False
    has_pack = bool(sp.pack_theme) and sp.pack_theme != "Custom_72_Swatch"
    has_custom = bool(sp.custom_palette)
    return has_pack or has_custom


def _should_adapt_scene(ctx: Dict[str, Any]) -> bool:
    """Return True when Book-to-Movie SceneAdapter should run before layer decomposition."""
    if ctx.get("skip_adapt"):
        return False
    sp = ctx["spec"]
    if not getattr(sp, "use_semantic_adaptation", True):
        return False
    if _is_led(ctx):
        return False
    # If resuming from an already-persisted "adapted" checkpoint, skip re-running SceneAdapter!
    if ctx.get("adapted_rgb") is not None and ctx.get("adaptation_plan") is not None:
        return False
    if sp.converter_id == "semantic_adaptation":
        return True
    if ctx.get("force_adapt"):
        return True
    if (getattr(sp, "adaptation_notes", "") or "").strip() or (ctx.get("iterative_notes") or "").strip():
        return True
    return False


def _needs_interior_relief(ctx: Dict[str, Any]) -> bool:
    sp = ctx["spec"]
    return (
        _is_shadowbox(ctx)
        and _has_frame(ctx)
        and sp.filigree_style not in ("", "none", None)
        and layer_stack.supports_interior_relief(sp.converter_id)
        and len(ctx.get("masks", [])) >= 2
    )


def _needs_cut_time_remediation(ctx: Dict[str, Any]) -> bool:
    # Run cut-time smoothing BEFORE peel-fracture patching so we never burn patch passes on unsmoothed masks!
    qa = ctx.get("qa", {})
    if qa.get("overall") == "PASS":
        return False
    checks = qa.get("checks", {})
    over_budget = (not checks.get("8_cut_time_budget", True)) or (not checks.get("4_svg_payload", True))
    return over_budget and ctx.get("cut_time_pass", 0) < 2


def _needs_svg_patch(ctx: Dict[str, Any]) -> bool:
    qa = ctx.get("qa", {})
    if qa.get("overall") == "PASS" or _needs_cut_time_remediation(ctx):
        return False
    metrics = qa.get("metrics", {})
    checks = qa.get("checks", {})
    frags = ctx.get("failing_layer_fragments", {})
    needs_heal = (
        metrics.get("peel_fractures", 0) > 0
        or metrics.get("ring_pinch_tears", 0) > 0
        or metrics.get("vanished_parts", 0) > 0
        or not checks.get("3_single_piece", True)
    )
    return needs_heal and bool(frags) and ctx.get("patch_pass", 0) < 3


def _ready_to_package(ctx: Dict[str, Any]) -> bool:
    return (not _needs_cut_time_remediation(ctx)) and (not _needs_svg_patch(ctx))


def _shifted_protect_boxes(ctx: Dict[str, Any]) -> List[tuple]:
    pad_px = int(ctx.get("pad_px", 0))
    return [
        (tb["bbox_px"][0] + pad_px, tb["bbox_px"][1] + pad_px, tb["bbox_px"][2] + pad_px, tb["bbox_px"][3] + pad_px)
        for tb in ctx.get("text_boxes", []) if "bbox_px" in tb
    ]


_SYNC_TEXT_LAYER_RE = re.compile(
    r"(?:^|_)(?:bannerstencil|greetingstencil|stenciltext|stencil|banner|greeting|text|letters?)(?:_|$)",
    re.IGNORECASE,
)


def _resolve_text_layer_idx(ctx: Dict[str, Any]) -> Optional[int]:
    """Resolve the 0-based text/stencil layer index from ctx metadata, pinned_tail, or layer_names."""
    masks = ctx.get("masks") or []
    n_m = len(masks)
    if n_m <= 0:
        return None
    explicit = ctx.get("text_layer_idx")
    if explicit is not None:
        idx = int(explicit)
        if 0 <= idx < n_m:
            return idx
    if int(ctx.get("pinned_tail", 0)) > 0:
        return n_m - 1
    for mp in (ctx.get("multipiece_layers") or []):
        if isinstance(mp, dict) and mp.get("layer_idx") is not None:
            role_nm = f"{mp.get('role') or ''} {mp.get('name') or ''}".lower()
            if any(tok in role_nm for tok in ("text", "greeting", "banner", "stencil", "letter")):
                idx = int(mp["layer_idx"])
                if 0 <= idx < n_m:
                    return idx
    lnames = ctx.get("layer_names") or []
    for i in range(min(n_m, len(lnames)) - 1, -1, -1):
        if _SYNC_TEXT_LAYER_RE.search(str(lnames[i] or "")):
            return i
    return None


def _resolve_hero_bboxes_px(ctx: Dict[str, Any]) -> Optional[List[Tuple[int, int, int, int]]]:
    """Return hero (x1, y1, x2, y2) mask-pixel bounding boxes from ctx['hero_bboxes_px'] or peeler focal_heroes."""
    explicit = ctx.get("hero_bboxes_px")
    if isinstance(explicit, (list, tuple)) and explicit:
        out_ex: List[Tuple[int, int, int, int]] = []
        for bb in explicit:
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                x1, y1, x2, y2 = (int(round(float(v))) for v in bb)
                if x2 > x1 and y2 > y1:
                    out_ex.append((x1, y1, x2, y2))
        return out_ex or None

    masks = ctx.get("masks") or []
    peeler_res = ctx.get("peeler_result")
    if not masks or not isinstance(peeler_res, dict):
        return None
    heroes = peeler_res.get("focal_heroes")
    if not isinstance(heroes, list) or not heroes:
        return None

    m_shape = getattr(masks[0], "shape", None)
    if not m_shape or len(m_shape) < 2:
        return None
    H, W = int(m_shape[0]), int(m_shape[1])
    pad_px = int(ctx.get("pad_px", 0))
    dx = int(ctx.get("hero_shift_dx_px", 0))
    dy = int(ctx.get("hero_shift_dy_px", 0))

    int_masks = ctx.get("interior_masks") or []
    if _is_diecut(ctx) and int_masks and getattr(int_masks[0], "shape", None):
        int_h, int_w = int(int_masks[0].shape[0]), int(int_masks[0].shape[1])
    else:
        int_h = max(1, H - 2 * pad_px)
        int_w = max(1, W - 2 * pad_px)

    ref_shape = None
    ref_depth = peeler_res.get("reference_depth_map")
    if ref_depth is not None and getattr(ref_depth, "shape", None):
        ref_shape = (int(ref_depth.shape[0]), int(ref_depth.shape[1]))
    elif ctx.get("adapted_rgb") is not None and getattr(ctx["adapted_rgb"], "shape", None):
        ref_shape = (int(ctx["adapted_rgb"].shape[0]), int(ctx["adapted_rgb"].shape[1]))

    out_boxes: List[Tuple[int, int, int, int]] = []
    for hr in heroes:
        if not isinstance(hr, dict):
            continue
        bb = hr.get("bbox_px")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        hm = hr.get("mask")
        src_hw = (
            (int(hm.shape[0]), int(hm.shape[1]))
            if (hm is not None and getattr(hm, "shape", None) and len(hm.shape) >= 2)
            else ref_shape
        )
        if not src_hw or src_hw[0] <= 0 or src_hw[1] <= 0:
            continue
        # peeler_result['focal_heroes'][i]['bbox_px'] uses [y0, x0, y1, x1] in peeler pixels
        y0_s, x0_s, y1_s, x1_s = (float(v) for v in bb)
        x1 = max(0, min(W, int(round(x0_s * float(int_w) / float(src_hw[1]))) + pad_px + dx))
        y1 = max(0, min(H, int(round(y0_s * float(int_h) / float(src_hw[0]))) + pad_px + dy))
        x2 = max(0, min(W, int(round(x1_s * float(int_w) / float(src_hw[1]))) + pad_px + dx))
        y2 = max(0, min(H, int(round(y1_s * float(int_h) / float(src_hw[0]))) + pad_px + dy))
        if x2 > x1 and y2 > y1:
            out_boxes.append((x1, y1, x2, y2))
    return out_boxes or None


def _store_banner_text_meta(ctx: Dict[str, Any], b_res: Dict[str, Any]) -> None:
    """Persist LayerStack banner/stencil text metadata cleanly into ctx."""
    t_idx = b_res.get("text_layer_idx")
    if t_idx is not None and int(t_idx) >= 0:
        ctx["text_layer_idx"] = int(t_idx)
    p_idx = b_res.get("plaque_layer_idx")
    if p_idx is not None and int(p_idx) >= 0:
        ctx["plaque_layer_idx"] = int(p_idx)
    if b_res.get("text_style"):
        ctx["text_style"] = str(b_res["text_style"])
    if b_res.get("text_layer_name"):
        ctx["text_layer_name"] = str(b_res["text_layer_name"])
    if b_res.get("expected_text_apertures") is not None:
        ctx["expected_text_apertures"] = int(b_res["expected_text_apertures"])
    if b_res.get("expected_text_holes") is not None:
        ctx["expected_text_holes"] = int(b_res["expected_text_holes"])


def _on_attach_image(ctx: Dict[str, Any]) -> str:
    sp = replace(ctx["spec"])
    ctx["spec"] = sp
    if ctx.get("img_rgb") is None:
        source_kind = ctx["source_kind"]
        source_payload = ctx["source_payload"]
        if source_kind == "gemini_api":
            opt_kw = _filter_kwargs(
                prompt_brief.optimize,
                {
                    "custom_palette": sp.custom_palette,
                    "palette_locked": bool(getattr(sp, "palette_locked", False)),
                    "palette_finishes": getattr(sp, "palette_finishes", None),
                },
            )
            prompt_meta = prompt_brief.optimize(
                sp.prompt,
                sp.mode,
                sp.custom_text,
                parse_quoted_text=False,
                **opt_kw,
            )
            ctx["prompt_meta"] = prompt_meta
            if isinstance(source_payload, GeminiSourcePayload):
                if not ctx.get("api_key") and source_payload.api_key:
                    ctx["api_key"] = source_payload.api_key
                source_payload = GeminiSourcePayload(
                    prompt=prompt_meta["optimized_prompt"],
                    api_key=source_payload.api_key,
                    w_mm=sp.w_mm,
                    h_mm=sp.h_mm,
                )
        ctx["img_rgb"] = prompt_brief.attach_image(source_kind, source_payload)
    return "PromptBrief.image_attached"


def _on_guard_source_frequency(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: reject extreme sub-millimeter checkerboards/pixel noise before heavy vectorization."""
    sp = ctx["spec"]
    quality_gate.assert_cuttable_source_frequency(ctx.get("img_rgb"), sp.w_mm, sp.h_mm)
    return "QualityGate.source_verified"


def _on_adapt_scene(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: translate source artwork into an AdaptationPlan and flat-swatch adapted_rgb."""
    sp = ctx["spec"]
    adapt_sp = (
        replace(sp, allow_multipiece_applique=True)
        if (
            sp.medium_autonomy
            and sp.converter_id == "semantic_adaptation"
            and not sp.allow_multipiece_applique
            and not _is_diecut(ctx)
        )
        else sp
    )
    adapted_rgb, plan_dict = scene_adapter.adapt_scene(
        ctx["img_rgb"],
        adapt_sp,
        api_key=ctx.get("api_key"),
        iterative_notes=str(ctx.get("iterative_notes") or ""),
    )
    ctx["adapted_rgb"] = adapted_rgb
    ctx["adaptation_plan"] = plan_dict
    peel_kw = _filter_kwargs(
        scene_adapter.peel_scene,
        {
            "custom_palette": sp.custom_palette,
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
        },
    )
    peeler_res = scene_adapter.peel_scene(
        adapted_rgb,
        plan_dict,
        mode=sp.mode,
        api_key=ctx.get("api_key"),
        transport=ctx.get("transport"),
        **peel_kw,
    )
    ctx["peeler_result"] = peeler_res
    if isinstance(peeler_res, dict) and isinstance(peeler_res.get("peeler_meta"), dict):
        plan_dict["peeler_meta"] = dict(peeler_res["peeler_meta"])
    return "SceneAdapter.adapted"


def _on_skip_adapt_scene(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    if (
        sp.converter_id == "semantic_adaptation"
        and not _is_led(ctx)
        and ctx.get("adapted_rgb") is not None
        and ctx.get("adaptation_plan") is not None
        and ctx.get("peeler_result") is None
    ):
        plan = ctx["adaptation_plan"]
        saved_meta = (
            dict(plan["peeler_meta"])
            if isinstance(plan, dict) and isinstance(plan.get("peeler_meta"), dict) and plan.get("peeler_meta")
            else None
        )
        if isinstance(saved_meta, dict) and isinstance(saved_meta.get("hero_summaries"), list):
            saved_meta["hero_summaries"] = [
                dict(h) if isinstance(h, dict) else h for h in saved_meta["hero_summaries"]
            ]
        saved_hero_summaries = (
            [dict(h) if isinstance(h, dict) else h for h in plan["hero_summaries"]]
            if isinstance(plan, dict) and isinstance(plan.get("hero_summaries"), list)
            else None
        )
        saved_focal_heroes = (
            [dict(h) if isinstance(h, dict) else h for h in plan["focal_heroes"]]
            if isinstance(plan, dict) and isinstance(plan.get("focal_heroes"), list)
            else None
        )
        peeler_res = scene_adapter.peel_scene(
            ctx["adapted_rgb"],
            plan,
            mode=sp.mode,
            api_key=ctx.get("api_key"),
            transport=ctx.get("transport"),
        )
        ctx["peeler_result"] = peeler_res
        if isinstance(plan, dict):
            if saved_meta is not None:
                plan["peeler_meta"] = saved_meta
            elif isinstance(peeler_res, dict) and isinstance(peeler_res.get("peeler_meta"), dict):
                plan["peeler_meta"] = dict(peeler_res["peeler_meta"])
            if saved_hero_summaries is not None:
                plan["hero_summaries"] = saved_hero_summaries
            if saved_focal_heroes is not None:
                plan["focal_heroes"] = saved_focal_heroes
    return "SceneAdapter.adapted"


def _on_decompose(ctx: Dict[str, Any]) -> str:
    sp = replace(ctx["spec"])
    ctx["spec"] = sp
    target_int = max(3, int(sp.max_layers) - total_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text))
    src_img = ctx["adapted_rgb"] if ctx.get("adapted_rgb") is not None else ctx["img_rgb"]
    eff_allow_mp = bool(
        sp.allow_multipiece_applique
        or (sp.medium_autonomy and sp.converter_id == "semantic_adaptation" and not _is_diecut(ctx))
    )
    eff_pen = bool(
        sp.enable_pen_accents
        or prompt_requests_pen_accents(sp.prompt, f"{sp.adaptation_notes or ''} {ctx.get('iterative_notes') or ''}")
    )
    dec_kw = _filter_kwargs(
        layer_stack.decompose,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
        },
    )
    dec = layer_stack.decompose(
        src_img,
        mode=sp.mode,
        w_mm=sp.w_mm,
        h_mm=sp.h_mm,
        target_interior_layers=target_int,
        converter_id=sp.converter_id,
        adaptation_plan=ctx.get("adaptation_plan"),
        allow_multipiece_applique=eff_allow_mp,
        enable_pen_accents=eff_pen,
        custom_palette=sp.custom_palette,
        prompt=sp.prompt,
        peeler_result=ctx.get("peeler_result"),
        **dec_kw,
    )
    if eff_allow_mp and not sp.allow_multipiece_applique and dec.get("multipiece_layers"):
        sp = replace(sp, allow_multipiece_applique=True)
        ctx["spec"] = sp
    ctx.update(dec)
    dec_b = dec.get("bondings")
    bondings = (
        list(dec_b)
        if isinstance(dec_b, list) and len(dec_b) == len(dec["masks"])
        else layer_stack.assign_physical_bondings(dec["masks"], float(dec["ppm"]), sp.mode)
    )
    ctx["bondings"] = list(bondings)
    ctx["desired_bondings"] = list(bondings)
    ctx["interior_bondings"] = list(bondings)
    ctx["interior_ppm"] = float(dec["ppm"])
    if _is_diecut(ctx):
        ctx["target_w_mm"] = round(float(dec["target_w_mm"]), 2)
        ctx["target_h_mm"] = round(float(dec["target_h_mm"]), 2)
    ctx["interior_masks"] = [m.copy() for m in dec["masks"]]
    ctx["interior_colors"] = list(dec["colors"])
    ctx["interior_pens"] = [dict(p) for p in dec.get("pen_draw_paths", [])]
    mp_layers = [dict(m) for m in (dec.get("multipiece_layers") or [])]
    ctx["interior_multipiece_layers"] = [dict(m) for m in mp_layers]
    ctx["multipiece_layers"] = mp_layers
    ctx["multipiece_layer_indices"] = (
        sorted({int(m["layer_idx"]) for m in mp_layers if m.get("layer_idx") is not None})
        if sp.allow_multipiece_applique
        else []
    )
    ctx["pin_centers"] = []
    ctx["pin_centers_mm"] = []
    ctx["pinned_tail"] = int(dec.get("banner_layers_pinned") or 0)
    ctx["hero_shift_dx_px"] = 0
    ctx["hero_shift_dy_px"] = 0
    for _tk in (
        "text_layer_idx",
        "plaque_layer_idx",
        "text_style",
        "text_layer_name",
        "expected_text_apertures",
        "expected_text_holes",
    ):
        if _tk not in dec:
            ctx[_tk] = None
    return "LayerStack.ready"


def _on_parse_edit(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: parse edit prompt via PromptBrief and normalize via CraftSpec contract."""
    muts = prompt_brief.parse_edit(ctx["edit_prompt"])
    plan = prompt_brief.apply_edit_to_spec(ctx["spec"], muts)
    ctx["spec"] = validate_and_normalize_spec(plan["spec"])
    return "PromptBrief.edit_parsed"


def _on_prepare_edit_stack(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: prepare & budget-compress persisted interior masks via LayerStack."""
    sp = ctx["spec"]
    raw_masks = [m.copy() for m in ctx["interior_masks"]]
    masks = list(raw_masks)
    cols = list(ctx["interior_colors"])
    pens = [dict(p) for p in ctx.get("interior_pens", [])]

    base_ppm = float(ctx.get("interior_ppm", ctx["ppm"]))
    ctx["ppm"] = base_ppm
    ctx["interior_ppm"] = base_ppm
    persisted_b = ctx.get("interior_bondings")
    valid_b = {"BASE_SHEET", "FOAM_TAPE", "FLAT_GLUE"}
    full_interior_bondings = (
        list(persisted_b)
        if (
            isinstance(persisted_b, list)
            and len(persisted_b) == len(raw_masks)
            and all(b in valid_b for b in persisted_b)
        )
        else layer_stack.assign_physical_bondings(raw_masks, base_ppm, sp.mode)
    )
    ctx["interior_bondings"] = list(full_interior_bondings)

    target_int = max(3, int(sp.max_layers) - total_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text))
    mp_persisted = [dict(m) for m in (ctx.get("interior_multipiece_layers") or [])] if sp.allow_multipiece_applique else []
    compressed = False
    bondings = list(full_interior_bondings)
    if len(masks) > target_int:
        if mp_persisted:
            masks, cols, pens, mp_persisted, bondings = layer_stack.compress_preserving_multipiece(
                masks, cols, pens, mp_persisted, target_int, ppm=base_ppm, mode=sp.mode
            )
        else:
            masks, cols, pens = layer_stack.compress(masks, cols, pens, target_int, ppm=base_ppm, mode=sp.mode)
            bondings = layer_stack.assign_physical_bondings(masks, base_ppm, sp.mode)
        compressed = True

    ctx["masks"] = masks
    ctx["colors"] = cols
    ctx["pen_draw_paths"] = pens
    ctx["bondings"] = bondings
    ctx["desired_bondings"] = list(bondings)
    ctx["multipiece_layers"] = mp_persisted
    ctx["multipiece_layer_indices"] = (
        sorted({int(m["layer_idx"]) for m in mp_persisted if m.get("layer_idx") is not None and int(m["layer_idx"]) < len(masks)})
        if sp.allow_multipiece_applique
        else []
    )
    ctx["pin_centers"] = []
    ctx["pin_centers_mm"] = []
    ctx["pinned_tail"] = 0
    ctx["patch_pass"] = 0
    ctx["cut_time_pass"] = 0
    ctx["hero_shift_dx_px"] = 0
    ctx["hero_shift_dy_px"] = 0
    for _tk in (
        "text_layer_idx",
        "plaque_layer_idx",
        "text_style",
        "text_layer_name",
        "expected_text_apertures",
        "expected_text_holes",
    ):
        ctx[_tk] = None
    if _is_diecut(ctx) and masks:
        ctx["target_w_mm"] = round(float(masks[0].shape[1]) / base_ppm, 2)
        ctx["target_h_mm"] = round(float(masks[0].shape[0]) / base_ppm, 2)
    return "LayerStack.ready"


def _on_prepare_layers_resume(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: resume directly from persisted interior layers (zero raster regen or decomposition)."""
    ctx["spec"] = validate_and_normalize_spec(ctx["spec"])
    return _on_prepare_edit_stack(ctx)


def _on_weld_eyelet(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    masks, pens, new_w_mm, new_h_mm, new_ppm, dx, dy = layer_stack.weld_eyelet(
        ctx["masks"],
        float(ctx["ppm"]),
        ctx.get("pen_draw_paths", []),
        return_shift=True,
        max_w_mm=sp.w_mm,
        max_h_mm=sp.h_mm,
    )
    ctx["masks"] = masks
    ctx["pen_draw_paths"] = pens
    ctx["ppm"] = new_ppm
    ctx["target_w_mm"] = new_w_mm
    ctx["target_h_mm"] = new_h_mm
    ctx["hero_shift_dx_px"] = int(ctx.get("hero_shift_dx_px", 0)) + int(dx)
    ctx["hero_shift_dy_px"] = int(ctx.get("hero_shift_dy_px", 0)) + int(dy)
    return "LayerStack.shaped"


def _on_skip_eyelet(_ctx: Dict[str, Any]) -> str:
    return "LayerStack.shaped"


def _on_carve_interior_relief(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    n_bevel = max(0, frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) - 1)
    ctx["masks"] = mat_frame.carve_interior_relief(
        ctx["masks"],
        ctx.get("img_rgb"),
        float(ctx["ppm"]),
        pad_px=int(ctx.get("pad_px", 0)),
        style=sp.filigree_style,
        text_boxes=ctx.get("text_boxes", []),
        frame_shape=sp.frame_shape,
        colors=ctx.get("colors"),
        n_bevel_steps=n_bevel,
        text_margin_mm=5.5,
    )
    return "InteriorRelief.ready"


def _on_skip_interior_relief(_ctx: Dict[str, Any]) -> str:
    return "InteriorRelief.ready"


def _on_harden_stack(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    prot = _shifted_protect_boxes(ctx) if _is_shadowbox(ctx) else None
    neck_mm = 1.2 if _is_led(ctx) else 1.4
    mp_in = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
    hard_kw = _filter_kwargs(
        peel_integrity.harden_stack,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
        },
    )
    masks, cols, bondings, pens, hard_log = peel_integrity.harden_stack(
        ctx["masks"],
        ctx["colors"],
        ctx["bondings"],
        float(ctx["ppm"]),
        pen_draw_paths=ctx.get("pen_draw_paths", []),
        min_neck_mm=neck_mm,
        protect_bboxes_px=prot,
        multipiece_layer_indices=mp_in,
        hero_bboxes_px=_resolve_hero_bboxes_px(ctx),
        text_layer_idx=_resolve_text_layer_idx(ctx),
        **hard_kw,
    )
    ctx["masks"], ctx["colors"], ctx["bondings"], ctx["pen_draw_paths"] = masks, cols, bondings, pens
    ctx["desired_bondings"] = list(bondings)
    if sp.allow_multipiece_applique and isinstance(hard_log, dict) and "multipiece_layer_indices" in hard_log:
        remapped_mp = sorted({int(i) for i in hard_log["multipiece_layer_indices"] if 0 <= int(i) < len(masks)})
        ctx["multipiece_layer_indices"] = remapped_mp
        old_mp = sorted(
            [
                dict(e)
                for e in (ctx.get("multipiece_layers") or [])
                if isinstance(e, dict) and e.get("layer_idx") is not None
            ],
            key=lambda e: int(e["layer_idx"]),
        )
        if len(old_mp) == len(remapped_mp):
            updated_mp = []
            for entry, new_idx in zip(old_mp, remapped_mp):
                entry["layer_idx"] = new_idx
                updated_mp.append(entry)
            ctx["multipiece_layers"] = updated_mp
        else:
            remapped_set = set(remapped_mp)
            kept = [e for e in old_mp if int(e["layer_idx"]) in remapped_set]
            kept_idxs = {int(e["layer_idx"]) for e in kept}
            for new_idx in remapped_mp:
                if new_idx not in kept_idxs:
                    kept.append({"layer_idx": new_idx})
            ctx["multipiece_layers"] = sorted(kept, key=lambda e: int(e["layer_idx"]))
    return "PeelIntegrity.hardened"


def _on_weld_banner(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    eff_pen = bool(
        sp.enable_pen_accents
        or prompt_requests_pen_accents(
            sp.prompt,
            f"{sp.adaptation_notes or ''} {ctx.get('iterative_notes') or ''}".strip(),
        )
    )
    wb_kwargs: Dict[str, Any] = {
        "max_w_mm": sp.w_mm,
        "max_h_mm": sp.h_mm,
    }
    wb_kwargs.update(
        _filter_kwargs(
            layer_stack.weld_banner,
            {
                "enable_pen_accents": eff_pen,
                "custom_palette": sp.custom_palette,
                "palette_locked": bool(getattr(sp, "palette_locked", False)),
            },
        )
    )
    b_res = layer_stack.weld_banner(
        ctx["masks"],
        ctx["colors"],
        ctx["bondings"],
        float(ctx["ppm"]),
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        str(sp.custom_text),
        **wb_kwargs,
    )
    ctx["masks"] = b_res["masks"]
    ctx["colors"] = b_res["colors"]
    ctx["bondings"] = b_res["bondings"]
    ctx["desired_bondings"] = list(ctx["bondings"])
    ctx["pen_draw_paths"] = b_res.get("pen_draw_paths", ctx.get("pen_draw_paths", []))
    ctx["pinned_tail"] = int(b_res.get("banner_layers_pinned", 2))
    _store_banner_text_meta(ctx, b_res)
    ctx["hero_shift_dx_px"] = int(ctx.get("hero_shift_dx_px", 0)) + int(b_res.get("shift_dx_px", 0))
    ctx["hero_shift_dy_px"] = int(ctx.get("hero_shift_dy_px", 0)) + int(b_res.get("shift_dy_px", 0))
    if b_res.get("ppm"):
        ctx["ppm"] = float(b_res["ppm"])
    if b_res.get("target_w_mm"):
        ctx["target_w_mm"] = round(float(b_res["target_w_mm"]), 2)
    if b_res.get("target_h_mm"):
        ctx["target_h_mm"] = round(float(b_res["target_h_mm"]), 2)
    if sp.allow_multipiece_applique:
        max_int_idx = max(0, len(ctx["masks"]) - int(ctx["pinned_tail"]))
        ctx["multipiece_layer_indices"] = [
            i for i in (ctx.get("multipiece_layer_indices") or []) if 0 <= int(i) < max_int_idx
        ]
        ctx["multipiece_layers"] = [
            m for m in (ctx.get("multipiece_layers") or [])
            if isinstance(m, dict) and m.get("layer_idx") is not None and 0 <= int(m["layer_idx"]) < max_int_idx
        ]
    return "DiecutBanner.ready"


def _on_skip_banner(_ctx: Dict[str, Any]) -> str:
    return "DiecutBanner.ready"


def _on_weld_shadowbox_banner(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    eff_pen = bool(
        sp.enable_pen_accents
        or prompt_requests_pen_accents(
            sp.prompt,
            f"{sp.adaptation_notes or ''} {ctx.get('iterative_notes') or ''}".strip(),
        )
    )
    sb_wb_kw = _filter_kwargs(
        layer_stack.weld_banner,
        {
            "custom_palette": sp.custom_palette,
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
        },
    )
    b_res = layer_stack.weld_banner(
        ctx["masks"],
        ctx["colors"],
        ctx["bondings"],
        float(ctx["ppm"]),
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        str(sp.custom_text),
        enable_pen_accents=eff_pen,
        mode=sp.mode,
        frame_shape=sp.frame_shape,
        pad_px=int(ctx.get("pad_px", 25)),
        **sb_wb_kw,
    )
    ctx["masks"] = b_res["masks"]
    ctx["colors"] = b_res["colors"]
    ctx["bondings"] = b_res["bondings"]
    ctx["desired_bondings"] = list(ctx["bondings"])
    if b_res.get("pen_draw_paths"):
        ctx["pen_draw_paths"] = list(ctx.get("pen_draw_paths") or []) + list(b_res["pen_draw_paths"])
    ctx["pinned_tail"] = int(b_res.get("banner_layers_pinned", 2))
    _store_banner_text_meta(ctx, b_res)
    text_idx = b_res.get("text_layer_idx")
    text_cc = int(b_res.get("text_piece_count", 0))
    if text_idx is not None and text_cc > 1:
        if not sp.allow_multipiece_applique:
            sp = replace(sp, allow_multipiece_applique=True)
            ctx["spec"] = sp
        mp_idxs = sorted(set(list(ctx.get("multipiece_layer_indices") or []) + [int(text_idx)]))
        ctx["multipiece_layer_indices"] = mp_idxs
        mp_layers = list(ctx.get("multipiece_layers") or [])
        mp_layers.append({
            "layer_idx": int(text_idx),
            "role": "custom_text_greeting_letters",
            "swatch_hex": ctx["colors"][int(text_idx)],
            "bonding": "FLAT_GLUE",
            "piece_count": text_cc,
            "is_multipiece_applique": True,
        })
        ctx["multipiece_layers"] = mp_layers
    return "FramedBanner.ready"


def _on_skip_shadowbox_banner(_ctx: Dict[str, Any]) -> str:
    return "FramedBanner.ready"


def _on_finish_diecut_halo(ctx: Dict[str, Any]) -> str:
    if ctx.get("masks"):
        sp = ctx["spec"]
        cur_ppm = float(ctx["ppm"])
        old_len = len(ctx["masks"])
        new_masks, new_colors, new_bondings, new_pen_paths, new_ppm, dx, dy = (
            layer_stack.finish_diecut_halo(
                sp.converter_id,
                ctx["masks"],
                ctx["colors"],
                ctx.get("bondings", []),
                ctx.get("pen_draw_paths", []),
                cur_ppm,
                max_w_mm=sp.w_mm,
                max_h_mm=sp.h_mm,
            )
        )
        new_ppm_f = float(new_ppm)
        delta_len = len(new_masks) - old_len
        ctx["masks"] = new_masks
        ctx["colors"] = new_colors
        ctx["bondings"] = list(new_bondings)
        ctx["desired_bondings"] = list(new_bondings)
        ctx["pen_draw_paths"] = new_pen_paths
        ctx["ppm"] = new_ppm_f
        if delta_len != 0:
            if ctx.get("text_layer_idx") is not None:
                ctx["text_layer_idx"] = int(ctx["text_layer_idx"]) + delta_len
            if ctx.get("plaque_layer_idx") is not None:
                ctx["plaque_layer_idx"] = int(ctx["plaque_layer_idx"]) + delta_len
        ctx["hero_shift_dx_px"] = int(ctx.get("hero_shift_dx_px", 0)) + int(dx)
        ctx["hero_shift_dy_px"] = int(ctx.get("hero_shift_dy_px", 0)) + int(dy)
        if new_masks and new_ppm_f > 0.0:
            ctx["target_w_mm"] = round(float(new_masks[0].shape[1]) / new_ppm_f, 3)
            ctx["target_h_mm"] = round(float(new_masks[0].shape[0]) / new_ppm_f, 3)
    return "DiecutHalo.ready"


def _on_apply_frame(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    pad_px = int(ctx.get("pad_px", 25))
    if _is_led(ctx):
        paper_hex = ctx["colors"][0] if ctx.get("colors") else "#FAF7F0"
        masks, cols, bondings, pins = mat_frame.apply_frame(
            ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            float(ctx["ppm"]),
            pad_px,
            shape=sp.frame_shape or "arch",
            n_bevel_steps=0,
            frame_swatch_hexes=(paper_hex,),
            text_boxes=None,
            clamp_interior=True,
        )
    else:
        n_bevel = max(0, frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) - 1)
        f_hex = _resolve_frame_hexes(sp, n_bevel)
        masks, cols, bondings, pins = mat_frame.apply_frame(
            ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            float(ctx["ppm"]),
            pad_px,
            shape=sp.frame_shape or "arch",
            n_bevel_steps=n_bevel,
            frame_swatch_hexes=f_hex,
            text_boxes=ctx.get("text_boxes", []),
            text_margin_mm=5.5,
        )
    ctx["masks"], ctx["colors"], ctx["bondings"] = masks, cols, bondings
    ctx["desired_bondings"] = list(bondings)
    ctx["pin_centers"] = list(pins)
    ctx["pin_centers_mm"] = list(pins)
    return "MatFrame.applied"


def _on_apply_pinholes(ctx: Dict[str, Any]) -> str:
    pad_px = int(ctx.get("pad_px", 25))
    masks, pins = mat_frame.apply_pinholes_only(ctx["masks"], pad_px, float(ctx["ppm"]), hole_d_mm=1.8)
    ctx["masks"] = masks
    ctx["pin_centers"] = list(pins)
    ctx["pin_centers_mm"] = list(pins)
    return "LayerStack.shaped"


def _on_carve_filigree(ctx: Dict[str, Any]) -> str:
    style = ctx["spec"].filigree_style
    rim_m = 3.2 if style == "botanical" else 4.6
    web_m = 1.8 if style == "botanical" else 2.2
    carved, f_info = mat_frame.carve_filigree(
        ctx["masks"][-1],
        float(ctx["ppm"]),
        style=style,
        pin_centers_mm=ctx.get("pin_centers_mm") or ctx.get("pin_centers") or [],
        rim_margin_mm=rim_m,
        min_web_mm=web_m,
    )
    ctx["masks"][-1] = carved
    ctx["filigree_info"] = f_info
    return "LayerStack.shaped"


def _on_skip_filigree(_ctx: Dict[str, Any]) -> str:
    return "LayerStack.shaped"


def _on_recolor(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    frame_tail = frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if _has_frame(ctx) else 0
    pinned_tail = int(ctx.get("pinned_tail", 0)) + frame_tail
    rec_kw = _filter_kwargs(
        layer_stack.recolor,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
        },
    )
    ctx["colors"] = layer_stack.recolor(
        ctx["masks"],
        ctx["colors"],
        sp.pack_theme,
        pinned_tail=pinned_tail,
        custom_palette=sp.custom_palette,
        **rec_kw,
    )
    if sp.layer_color_overrides:
        ctx["colors"] = layer_stack.apply_layer_color_overrides(ctx["colors"], sp.layer_color_overrides)
    return "LayerStack.finalized"


def _on_skip_recolor(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    if sp.layer_color_overrides:
        ctx["colors"] = layer_stack.apply_layer_color_overrides(ctx["colors"], sp.layer_color_overrides)
    return "LayerStack.finalized"


def _on_plan_foam(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    desired = ctx.get("desired_bondings")
    if desired is None or len(desired) != len(ctx["masks"]):
        ctx["desired_bondings"] = list(ctx["bondings"])
    preserve = bool(
        (sp.pack_theme and sp.pack_theme != "Custom_72_Swatch")
        or _is_led(ctx)
        or bool(sp.custom_palette)
        or bool(getattr(sp, "palette_locked", False))
        or bool(sp.layer_color_overrides)
    )
    mp_idxs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
    foam_kw = _filter_kwargs(
        assembly_guide.plan_foam,
        {
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
        },
    )
    placements, eff_bond, swatches, cols_72, lnames = assembly_guide.plan_foam(
        ctx["masks"],
        ctx["colors"],
        list(ctx["desired_bondings"]),
        float(ctx["ppm"]),
        max_dots=20,
        preserve_colors=preserve,
        pack_theme=sp.pack_theme,
        is_led=_is_led(ctx),
        has_frame=(sp.frame_shape not in (None, "", "none")),
        multipiece_layer_indices=mp_idxs,
        **foam_kw,
    )
    ctx["placements"] = placements
    ctx["bondings"] = eff_bond
    ctx["swatches"] = swatches
    ctx["colors"] = cols_72
    lnames_out = list(lnames)
    raw_tname = str(ctx.get("text_layer_name") or "").strip()
    t_idx_name = _resolve_text_layer_idx(ctx)
    if raw_tname and t_idx_name is not None and 0 <= t_idx_name < len(lnames_out):
        suffix = re.sub(r"^L\d{2}_", "", raw_tname)
        lnames_out[t_idx_name] = f"L{t_idx_name:02d}_{suffix}" if suffix else raw_tname
    plq_idx = ctx.get("plaque_layer_idx")
    if plq_idx is not None and 0 <= int(plq_idx) < len(lnames_out):
        pi = int(plq_idx)
        cur_p_low = str(lnames_out[pi] or "").lower()
        if "plaque" not in cur_p_low and "banner" not in cur_p_low:
            lnames_out[pi] = f"L{pi:02d}_Greeting_Plaque"
    ctx["layer_names"] = lnames_out
    return "AssemblyGuide.planned"


def _on_compile_svg(ctx: Dict[str, Any]) -> str:
    pdir = Path(ctx["project_dir"])
    masks = ctx.get("masks") or []
    text_idx = _resolve_text_layer_idx(ctx)
    vec_paths = ctx.get("vector_layer_paths_pt")
    ppm = float(ctx.get("ppm", 5.0) or 5.0)
    if text_idx is not None and 0 <= text_idx < len(masks) and ppm > 0.0:
        cur_entry = vec_paths[text_idx] if (isinstance(vec_paths, list) and len(vec_paths) == len(masks)) else None
        has_entry = bool(
            (isinstance(cur_entry, str) and cur_entry.strip())
            or (isinstance(cur_entry, dict) and cur_entry.get("d"))
        )
        if not has_entry:
            m_shape = getattr(masks[text_idx], "shape", None)
            if m_shape and len(m_shape) >= 2:
                mask_w_mm = float(m_shape[1]) / ppm
                mask_h_mm = float(m_shape[0]) / ppm
                if mask_w_mm > 0.0 and mask_h_mm > 0.0:
                    colors = ctx.get("colors") or []
                    col_i = str(colors[text_idx]) if text_idx < len(colors) else "#F6F1E3"
                    cubic_kw: Dict[str, Any] = {
                        "ppm": ppm,
                        "fill_hex": col_i,
                        "min_neck_mm": 0.0,
                    }
                    if "is_text_layer" in inspect.signature(layer_stack.mask_to_cubic_d_pt).parameters:
                        cubic_kw["is_text_layer"] = True
                    try:
                        d_txt = layer_stack.mask_to_cubic_d_pt(masks[text_idx], mask_w_mm, mask_h_mm, **cubic_kw)
                    except Exception:
                        d_txt = ""
                    if d_txt and d_txt.strip():
                        exp_out, exp_hol = quality_gate.count_mask_outer_and_hole_cc(masks[text_idx], mask_w_mm, mask_h_mm)
                        exp_meta = ctx.get("expected_text_apertures")
                        if exp_meta is None:
                            exp_meta = ctx.get("expected_text_holes")
                        if exp_meta is not None and int(exp_meta) > 0:
                            exp_hol = max(exp_hol, int(exp_meta))
                        got_out, got_hol = quality_gate.count_svg_outer_and_hole_components(d_txt)
                        if got_out >= exp_out and got_hol >= exp_hol:
                            vec_paths = list(vec_paths) if (isinstance(vec_paths, list) and len(vec_paths) == len(masks)) else ([""] * len(masks))
                            vec_paths[text_idx] = d_txt
                            ctx["vector_layer_paths_pt"] = vec_paths
    res = cricut_exporter.compile_svg(
        masks,
        ctx["colors"],
        ctx["layer_names"],
        ctx["bondings"],
        ctx.get("pen_draw_paths", []),
        ppm,
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        pdir / "_raw.svg",
        pdir / "cricut_joy_xtra.svg",
        min_mats=int(ctx.get("wasm", {}).get("mats", 0)),
        vector_layer_paths_pt=vec_paths,
        vector_rings_mm=ctx.get("vector_rings_mm"),
        text_layer_indices=([text_idx] if text_idx is not None else None),
    )
    ctx["svg_path"] = Path(res["svg_path"])
    ctx["mfg"] = res["mfg"]
    return "CricutExporter.compiled"


def _on_certify(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    masks = ctx["masks"]
    pinned_tail = int(ctx.get("pinned_tail", 0))
    frame_tail = frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if _has_frame(ctx) else 0
    mp_idxs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
    max_p = quality_gate.count_max_pieces(
        masks, pinned_tail=pinned_tail, allowed_multipiece_indices=mp_idxs
    )
    pen_paths = ctx.get("pen_draw_paths", [])
    expect_pen = len({
        (int(p.get("host_layer_idx", -1)), snap_to_joy_xtra_pen_hex(str(p.get("color", "#000101")))[1])
        for p in pen_paths
        if p.get("host_layer_idx") is not None
    })
    peeler_res = ctx.get("peeler_result")
    focal_heroes = peeler_res.get("focal_heroes") if isinstance(peeler_res, dict) else None
    cert_kw = _filter_kwargs(
        quality_gate.certify,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "custom_palette": sp.custom_palette,
        },
    )
    cert = quality_gate.certify(
        ctx["svg_path"],
        ctx["placements"],
        max_p,
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        len(masks),
        expect_pen,
        ctx.get("wasm_audit_fn"),
        masks=masks,
        pen_draw_paths=pen_paths,
        ppm=float(ctx["ppm"]),
        pinned_tail=pinned_tail,
        frame_tail=frame_tail,
        colors=ctx.get("colors"),
        is_led=_is_led(ctx),
        source_rgb=ctx.get("img_rgb"),
        adapted_rgb=ctx.get("adapted_rgb"),
        pad_px=int(ctx.get("pad_px", 0)),
        allow_color_shift=bool(
            _needs_recolor(ctx)
            or _is_led(ctx)
            or bool(sp.layer_color_overrides)
            or bool(sp.custom_palette)
            or bool(getattr(sp, "palette_locked", False))
        ),
        mode=sp.mode,
        max_layers=int(sp.max_layers),
        allow_multipiece_applique=bool(sp.allow_multipiece_applique),
        multipiece_layer_indices=mp_idxs,
        custom_text=sp.custom_text,
        adaptation_plan=ctx.get("adaptation_plan"),
        focal_heroes=focal_heroes,
        text_layer_idx=_resolve_text_layer_idx(ctx),
        text_style=ctx.get("text_style"),
        expected_text_apertures=ctx.get("expected_text_apertures"),
        expected_text_holes=ctx.get("expected_text_holes"),
        **cert_kw,
    )
    ctx["wasm"] = cert["wasm"]
    ctx["qa"] = cert["qa"]
    ctx["failing_layer_fragments"] = cert["failing_layer_fragments"]
    return "QualityGate.certified"


def _on_patch_fractures(ctx: Dict[str, Any]) -> str:
    ctx["patch_pass"] = ctx.get("patch_pass", 0) + 1
    ctx["masks"] = peel_integrity.patch_svg_fractures(
        ctx["masks"],
        float(ctx["ppm"]),
        ctx["failing_layer_fragments"],
        protect_bboxes_px=_shifted_protect_boxes(ctx),
        pass_idx=int(ctx["patch_pass"]),
        skip_top_layers=1 if int(ctx.get("pinned_tail", 0)) > 0 else 0,
        is_led=_is_led(ctx),
        hero_bboxes_px=_resolve_hero_bboxes_px(ctx),
        text_layer_idx=_resolve_text_layer_idx(ctx),
    )
    return "LayerStack.finalized"


def _on_remediate_cut_time(ctx: Dict[str, Any]) -> str:
    ctx["cut_time_pass"] = ctx.get("cut_time_pass", 0) + 1
    # Reset peel patch budget after smoothing so any newly narrowed necks get full healing passes!
    ctx["patch_pass"] = 0
    sp = ctx["spec"]
    frame_tail = frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if _has_frame(ctx) else 0
    protect_top = int(ctx.get("pinned_tail", 0)) + frame_tail
    mp_idxs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
    ctx["masks"] = peel_integrity.smooth_for_cut_budget(
        ctx["masks"],
        float(ctx["ppm"]),
        pass_idx=int(ctx["cut_time_pass"]),
        protect_top_layers=protect_top,
        protect_bboxes_px=_shifted_protect_boxes(ctx),
        pen_draw_paths=ctx.get("pen_draw_paths"),
        multipiece_layer_indices=mp_idxs,
    )
    return "LayerStack.finalized"


def _on_enforce_certification(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: enforce QualityGate certification before rendering or raise typed error."""
    quality_gate.assert_certified_or_raise(ctx["qa"])
    return "QualityGate.passed"


def _on_render_previews(ctx: Dict[str, Any]) -> str:
    pdir = Path(ctx["project_dir"])
    sp = ctx["spec"]
    _sync_multipiece_and_swatches(ctx)

    rp_kw = _filter_kwargs(
        assembly_guide.render_previews,
        {
            "palette_finishes": getattr(sp, "palette_finishes", None),
        },
    )
    rendered = assembly_guide.render_previews(
        ctx["project_id"],
        ctx["masks"],
        ctx["colors"],
        ctx["bondings"],
        ctx["swatches"],
        ctx["placements"],
        ctx.get("pen_draw_paths", []),
        float(ctx["ppm"]),
        ctx["mfg"],
        ctx["svg_path"],
        pdir,
        mats=int(ctx["wasm"].get("mats", len(ctx["masks"]))),
        is_led=_is_led(ctx),
        pin_centers_mm=ctx.get("pin_centers_mm") or ctx.get("pin_centers") or [],
        multipiece_layers=ctx.get("multipiece_layers") if sp.allow_multipiece_applique else None,
        **rp_kw,
    )
    ctx["bom"] = rendered["bom"]
    return "AssemblyGuide.rendered"


def _on_package_zip(ctx: Dict[str, Any]) -> str:
    pdir = Path(ctx["project_dir"])
    sp = ctx["spec"]
    qa = ctx["qa"]
    bom = ctx["bom"]
    _sync_multipiece_and_swatches(ctx)
    swatches_out = ctx["swatch_rows"]
    pkg_kw = _filter_kwargs(
        cricut_exporter.package_zip,
        {
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
        },
    )
    cricut_exporter.package_zip(
        pdir,
        ctx["project_id"],
        sp.to_dict(),
        layers=len(ctx["masks"]),
        mats=int(ctx["wasm"].get("mats", len(ctx["masks"]))),
        pen_layers=int(ctx["wasm"].get("pen", 0)),
        est_cut_min=float(bom["total_est_min"]),
        est_cost_usd=float(bom["total_material_cost_usd"]),
        qa_score=qa["score"],
        qa_overall=qa["overall"],
        swatches=swatches_out,
        placements=ctx["placements"],
        has_pinholes=bool(ctx.get("pin_centers_mm") or ctx.get("pin_centers")),
        text_style=ctx.get("text_style"),
        **pkg_kw,
    )
    return "Bundle.packaged"


STUDIO_BUS = SyncBus([
    SyncRule("attach_image", "Studio.generate_requested", _always, _on_attach_image),
    SyncRule("guard_source_frequency", "PromptBrief.image_attached", _always, _on_guard_source_frequency),
    SyncRule("adapt_scene", "QualityGate.source_verified", _should_adapt_scene, _on_adapt_scene),
    SyncRule("skip_adapt_scene", "QualityGate.source_verified", lambda c: not _should_adapt_scene(c), _on_skip_adapt_scene),
    SyncRule("decompose_layers", "SceneAdapter.adapted", _always, _on_decompose),
    SyncRule("parse_edit", "Studio.edit_requested", _always, _on_parse_edit),
    SyncRule("prepare_edit_stack", "PromptBrief.edit_parsed", _always, _on_prepare_edit_stack),
    SyncRule("prepare_layers_resume", "Studio.resume_layers_requested", _always, _on_prepare_layers_resume),
    SyncRule("harden_stack", "LayerStack.ready", _always, _on_harden_stack),
    SyncRule("weld_banner", "PeelIntegrity.hardened", _needs_diecut_banner, _on_weld_banner),
    SyncRule("skip_banner", "PeelIntegrity.hardened", _is_plain_diecut, _on_skip_banner),
    SyncRule("finish_diecut_halo", "DiecutBanner.ready", _always, _on_finish_diecut_halo),
    SyncRule("weld_eyelet", "DiecutHalo.ready", _needs_eyelet, _on_weld_eyelet),
    SyncRule("skip_eyelet", "DiecutHalo.ready", lambda c: not _needs_eyelet(c), _on_skip_eyelet),
    SyncRule("carve_interior_relief", "PeelIntegrity.hardened", _needs_interior_relief, _on_carve_interior_relief),
    SyncRule("skip_interior_relief", "PeelIntegrity.hardened", lambda c: _supports_frame(c) and not _needs_interior_relief(c), _on_skip_interior_relief),
    SyncRule("weld_banner", "InteriorRelief.ready", _needs_shadowbox_banner, _on_weld_shadowbox_banner),
    SyncRule("skip_banner", "InteriorRelief.ready", lambda c: not _needs_shadowbox_banner(c), _on_skip_shadowbox_banner),
    SyncRule("apply_frame", "FramedBanner.ready", _has_frame, _on_apply_frame),
    SyncRule("apply_pinholes", "FramedBanner.ready", _needs_pinholes_only, _on_apply_pinholes),
    SyncRule("carve_filigree", "MatFrame.applied", _needs_filigree, _on_carve_filigree),
    SyncRule("skip_filigree", "MatFrame.applied", lambda c: not _needs_filigree(c), _on_skip_filigree),
    SyncRule("recolor_pack", "LayerStack.shaped", _needs_recolor, _on_recolor),
    SyncRule("skip_recolor", "LayerStack.shaped", lambda c: not _needs_recolor(c), _on_skip_recolor),
    SyncRule("plan_foam", "LayerStack.finalized", _always, _on_plan_foam),
    SyncRule("compile_svg", "AssemblyGuide.planned", _always, _on_compile_svg),
    SyncRule("certify_qa", "CricutExporter.compiled", _always, _on_certify),
    SyncRule("remediate_cut_time", "QualityGate.certified", _needs_cut_time_remediation, _on_remediate_cut_time),
    SyncRule("patch_fractures", "QualityGate.certified", _needs_svg_patch, _on_patch_fractures),
    SyncRule("enforce_certification", "QualityGate.certified", _ready_to_package, _on_enforce_certification),
    SyncRule("render_previews", "QualityGate.passed", _always, _on_render_previews),
    SyncRule("package_zip", "AssemblyGuide.rendered", _always, _on_package_zip),
])
