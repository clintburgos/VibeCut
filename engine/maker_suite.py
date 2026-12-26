"""Coordinates Stash Shield coupons/trim guides, Heirloom L00 backplates/inlays, Gentle-Hands ergonomics/time budgets, and Tsuri heatmaps/registration jigs."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from contracts import (
    CARDSTOCK_PACKS,
    CRICUT_FINISH_MATERIAL_MAP,
    CraftSpec,
    GENTLE_HANDS_MIN_PEEL_NECK_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    MAX_HEIRLOOM_DEDICATION_LEN,
    VALID_PERSONAL_INLAY_MOTIFS,
    VM_PEEL_NECK_FAIL_MM,
    normalize_hex_color,
    normalize_palette_finishes,
    normalize_paper_finish,
    swatch_name_for_hex,
)
from engine.ergonomics_and_time_budget import (
    apply_ergonomic_and_time_constraints,
    compute_kitchen_table_time_budget,
    evaluate_gentle_hands_ergonomics,
)
from engine.heirloom_and_inlay import (
    apply_personal_inlay_to_mask,
    inject_heirloom_l00_backplate,
    list_personal_inlay_motifs,
)
from engine.stash_test_coupon import (
    compile_test_cut_coupon_svg,
    compute_us_letter_trim_guide,
)
from engine.tsuri_heatmap_and_jig import (
    analyze_svg_tsuri_bridge_heatmap,
    compile_corner_registration_jig_svg,
)

_DEFAULT_SWATCH_PALETTE: Tuple[str, ...] = (
    "#1B2A4A",
    "#1B432C",
    "#4E2B18",
    "#D4962A",
    "#C8232C",
    "#F6F1E3",
)

_DEDICATION_QUOTED_RE = re.compile(
    r"(?:dedicat(?:e|ion)|engrav(?:e|ing)|inscrib(?:e|ing)|colophon|backplate(?:\s+note|\s+text)?)"
    r"\s*(?:saying|reading|with|:|=)?\s*[\"'“”‘’]([^\"'“”‘’]{1,64})[\"'“”‘’]",
    re.IGNORECASE,
)


def apply_maker_spec_constraints(spec: CraftSpec) -> Tuple[CraftSpec, Dict[str, Any]]:
    """Apply Gentle-Hands accessibility and Kitchen-Table Evening Time-Budget constraints to a CraftSpec."""
    return apply_ergonomic_and_time_constraints(spec)


def _synthesize_fallback_swatches(spec: CraftSpec) -> List[Dict[str, Any]]:
    """Synthesize representative per-layer swatch rows from a draft CraftSpec before full layer build."""
    n_layers = max(1, int(spec.max_layers))
    if spec.custom_palette and len(spec.custom_palette) >= 2:
        pal = [str(hx).upper() for hx in spec.custom_palette]
    elif spec.pack_theme in CARDSTOCK_PACKS:
        pal = [hx.upper() for _, hx in CARDSTOCK_PACKS[spec.pack_theme]]
    else:
        pal = list(_DEFAULT_SWATCH_PALETTE)
    fin_map = normalize_palette_finishes(spec.palette_finishes) or {}
    out: List[Dict[str, Any]] = []
    for idx in range(n_layers):
        hx = pal[idx % len(pal)]
        try:
            hx = normalize_hex_color(hx)
        except ValueError:
            hx = "#F6F1E3"
        fin = fin_map.get(hx, "matte")
        try:
            fin = normalize_paper_finish(fin)
        except ValueError:
            fin = "matte"
        out.append(
            {
                "layer_idx": idx,
                "swatch_name": swatch_name_for_hex(hx) or hx,
                "swatch_hex": hx,
                "finish": fin,
                "cricut_material": CRICUT_FINISH_MATERIAL_MAP.get(fin, CRICUT_FINISH_MATERIAL_MAP["matte"]),
                "bonding": "BASE_SHEET" if idx == 0 else "FOAM_TAPE",
            }
        )
    return out


def _select_strictest_coupon_finish_and_hex(
    spec: CraftSpec,
    swatches: Sequence[Dict[str, Any]],
) -> Tuple[str, str]:
    """Select the most blade-critical paper finish (glitter > metallic_foil > shimmer > vellum > matte) and its swatch hex."""
    fin_map = normalize_palette_finishes(spec.palette_finishes) or {}
    priority = {"glitter": 5, "metallic_foil": 4, "shimmer": 3, "vellum": 2, "matte": 1}
    best_fin = "matte"
    best_hex = "#C8232C"
    best_rank = 0
    for idx, sw in enumerate(swatches):
        raw_hx = str(sw.get("swatch_hex") or "").strip().upper()
        try:
            hx = normalize_hex_color(raw_hx)
        except ValueError:
            hx = "#C8232C"
        raw_fin = sw.get("finish") or fin_map.get(hx) or "matte"
        try:
            fin = normalize_paper_finish(raw_fin)
        except ValueError:
            fin = "matte"
        rk = priority.get(fin, 1)
        if rk > best_rank or (rk == best_rank and idx > 0 and best_hex == "#1B2A4A"):
            best_rank = rk
            best_fin = fin
            best_hex = hx
    for hx_f, fin_f in fin_map.items():
        try:
            fin_n = normalize_paper_finish(fin_f)
            hx_n = normalize_hex_color(hx_f)
        except ValueError:
            continue
        if priority.get(fin_n, 1) > best_rank:
            best_rank = priority[fin_n]
            best_fin = fin_n
            best_hex = hx_n
    return best_fin, best_hex


def target_min_neck_for_spec(spec: CraftSpec, swatches: Sequence[Dict[str, Any]] = ()) -> float:
    """Return the active minimum peel-neck threshold in millimeters for a CraftSpec and swatch stack."""
    if getattr(spec, "ergonomic_preset", "standard") == "gentle_hands":
        return float(GENTLE_HANDS_MIN_PEEL_NECK_MM)
    strict_fin, _ = _select_strictest_coupon_finish_and_hex(spec, swatches)
    if strict_fin == "glitter":
        return float(GLITTER_MIN_PEEL_NECK_MM)
    return float(VM_PEEL_NECK_FAIL_MM)


def apply_personal_inlay_to_ctx_masks(
    ctx: Dict[str, Any],
    *,
    frame_span: Tuple[int, int] = (0, 0),
    text_layer_idx: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Weld the maker's chosen personal silhouette inlay motif onto the foremost eligible foreground relief mask."""
    sp = ctx.get("spec")
    motif = str(getattr(sp, "personal_inlay_motif", "none") or "none").strip().lower()
    if motif == "none" or motif not in VALID_PERSONAL_INLAY_MOTIFS:
        return None
    masks = ctx.get("masks")
    if not isinstance(masks, list) or not masks:
        return None

    n_m = len(masks)
    f_start, _ = frame_span
    upper_exclusive = f_start if (f_start > 1 and f_start <= n_m) else n_m
    plaque_idx_raw = ctx.get("plaque_layer_idx")
    plaque_idx = int(plaque_idx_raw) if isinstance(plaque_idx_raw, int) and not isinstance(plaque_idx_raw, bool) else None
    pinned_tail = int(ctx.get("pinned_tail", 0) or 0)
    excluded_idxs: set[int] = set()
    if text_layer_idx is not None:
        excluded_idxs.add(int(text_layer_idx))
    if plaque_idx is not None:
        excluded_idxs.add(int(plaque_idx))
    if pinned_tail > 0 and upper_exclusive > pinned_tail + 1:
        excluded_idxs.update(range(upper_exclusive - pinned_tail, upper_exclusive))
    candidates = [
        idx
        for idx in range(upper_exclusive - 1, 0, -1)
        if idx not in excluded_idxs
    ]
    if not candidates:
        candidates = [0]

    preferred_candidates: List[int] = []
    fallback_candidates: List[int] = []
    for idx in candidates:
        arr = np.asarray(masks[idx]) > 0
        if arr.size <= 0 or arr.ndim != 2:
            continue
        fill_ratio = float(arr.sum()) / float(arr.size)
        if 0.03 <= fill_ratio <= 0.90:
            preferred_candidates.append(idx)
        elif fill_ratio > 0.0:
            fallback_candidates.append(idx)

    ordered_candidates = preferred_candidates + fallback_candidates
    if not ordered_candidates:
        ordered_candidates = [candidates[0]]

    ppm = float(ctx.get("ppm", 5.0) or 5.0)
    welded_mask = None
    tele: Optional[Dict[str, Any]] = None
    target_idx = ordered_candidates[0]
    last_err: Optional[str] = None
    for cand_idx in ordered_candidates:
        try:
            cand_mask, cand_tele = apply_personal_inlay_to_mask(masks[cand_idx], motif, ppm=ppm)
        except ValueError as exc:
            last_err = str(exc)
            continue
        target_idx = cand_idx
        welded_mask = cand_mask
        tele = cand_tele
        if cand_tele.get("applied"):
            break

    if tele is None:
        return {
            "applied": False,
            "motif_id": motif,
            "ppm": ppm,
            "layer_idx": int(target_idx),
            "skipped_reason": last_err or "No foreground mask had sufficient interior room for personal inlay.",
        }
    if not tele.get("applied") or welded_mask is None:
        return tele

    new_masks = list(masks)
    new_masks[target_idx] = welded_mask
    ctx["masks"] = new_masks

    old_vec = ctx.get("vector_layer_paths_pt")
    if isinstance(old_vec, list) and len(old_vec) == n_m:
        vec_copy = list(old_vec)
        vec_copy[target_idx] = ""
        ctx["vector_layer_paths_pt"] = vec_copy
    ctx["vector_rings_mm"] = None

    tele_out = {**tele, "layer_idx": int(target_idx)}
    ctx["personal_inlay_telemetry"] = tele_out
    return tele_out


def parse_maker_suite_nl_patch(message: str) -> Tuple[Dict[str, Any], List[str]]:
    """Parse natural-language requests for Gentle-Hands, Evening Time Budget, Heirloom L00, and Personal Inlays."""
    msg = (message or "").strip()
    if not msg:
        return {}, []
    low = msg.lower()
    patch: Dict[str, Any] = {}
    changes: List[str] = []

    if re.search(
        r"\b(?:gentle[-\s]*hands?|arthritis|low[-\s]*dexterity|shaky\s+hands?|zero[-\s]*tweezers?|no[-\s]*tweezers?|easy[-\s]*peel)\b",
        low,
    ):
        if re.search(r"\b(?:disable|turn\s+off|standard|normal)\s+(?:gentle[-\s]*hands?|ergonomics?)\b", low):
            patch["ergonomic_preset"] = "standard"
            changes.append("standard precision ergonomics")
        else:
            patch["ergonomic_preset"] = "gentle_hands"
            changes.append("Gentle-Hands accessibility preset (>=1.6 mm necks, <=8 high-contrast layers)")
    elif re.search(r"\bstandard\s+(?:ergonomics?|dexterity|precision)\b", low):
        patch["ergonomic_preset"] = "standard"
        changes.append("standard precision ergonomics")

    if re.search(r"\b(?:no|clear|remove|unlimited)\s+(?:time\s*(?:budget|cap|limit)|evening\s+cap)\b", low):
        patch["time_budget_min"] = None
        changes.append("cleared evening time cap")
    else:
        m_tb = re.search(r"\b(30|45|60)\s*(?:-\s*)?(?:min(?:ute)?s?)\b", low)
        if m_tb:
            mins = int(m_tb.group(1))
            patch["time_budget_min"] = mins
            changes.append(f"{mins}-minute kitchen-table time budget")
        elif re.search(r"\bhalf[-\s]+(?:an\s+)?hour\b", low):
            patch["time_budget_min"] = 30
            changes.append("30-minute kitchen-table time budget")
        elif re.search(r"\b(?:1|one)[-\s]+hour\s+(?:budget|window|build|craft|session|tonight)\b", low):
            patch["time_budget_min"] = 60
            changes.append("60-minute kitchen-table time budget")

    if re.search(r"\b(?:remove|no|disable|without)\s+(?:keepsake|note|photo|gift[-\s]*card)\s+(?:pocket|slots?)\b", low):
        patch["heirloom_keepsake_pocket"] = False
        changes.append("removed L00 keepsake pocket")
    elif re.search(r"\b(?:keepsake|note|photo|gift[-\s]*card)\s+(?:pocket|tuck[-\s]*slots?|holder)\b", low):
        patch["heirloom_keepsake_pocket"] = True
        changes.append("4-corner L00 keepsake note/photo pocket")

    if re.search(r"\b(?:clear|remove|no)\s+(?:heirloom\s+)?(?:dedication|engraving|inscription|colophon)\b", low):
        patch["heirloom_dedication"] = None
        changes.append("cleared L00 heirloom dedication")
    else:
        m_ded = _DEDICATION_QUOTED_RE.search(msg)
        if m_ded:
            ded = m_ded.group(1).strip().upper()[:MAX_HEIRLOOM_DEDICATION_LEN]
            if ded:
                patch["heirloom_dedication"] = ded
                changes.append(f'L00 heirloom dedication "{ded}"')

    if re.search(r"\b(?:no|remove|clear)\s+(?:personal\s+)?(?:inlay|silhouette\s+inlay)\b", low):
        patch["personal_inlay_motif"] = "none"
        changes.append("cleared personal silhouette inlay")
    else:
        inlay_patterns: Tuple[Tuple[str, str, str], ...] = (
            (r"\b(?:family[_\s-]*)?dog\s+inlay\b|\binlay\s+(?:a\s+|our\s+|my\s+)?(?:family\s+)?dog\b|\bfamily_dog\b", "family_dog", "Loyal Family Dog inlay"),
            (r"\b(?:sleeping[_\s-]*)?cat\s+inlay\b|\binlay\s+(?:a\s+|our\s+|my\s+)?(?:sleeping\s+|window\s+)?cat\b|\bsleeping_cat\b", "sleeping_cat", "Sleeping Window Cat inlay"),
            (r"\bmemorial[_\s-]*cardinal\b|\bcardinal\s+inlay\b|\binlay\s+(?:a\s+)?(?:memorial\s+)?cardinal\b", "memorial_cardinal", "Memorial Cardinal inlay"),
            (r"\bnursery[_\s-]*moon\b|\bmoon\s+inlay\b|\binlay\s+(?:a\s+)?(?:nursery\s+|crescent\s+)?moon\b", "nursery_moon", "Nursery Crescent Moon inlay"),
            (r"\bpine[_\s-]*crest\b|\bpine\s+inlay\b|\binlay\s+(?:a\s+)?pine(?:\s+crest)?\b", "pine_crest", "Evergreen Pine Crest inlay"),
        )
        for pat, motif_id, label in inlay_patterns:
            if re.search(pat, low):
                patch["personal_inlay_motif"] = motif_id
                changes.append(label)
                break

    return patch, changes


def build_maker_suite_preview(
    spec: CraftSpec,
    *,
    swatches: Optional[List[Dict[str, Any]]] = None,
    est_cut_min: Optional[float] = None,
    mats: Optional[int] = None,
    include_svgs: bool = False,
) -> Dict[str, Any]:
    """Compute stateless Maker Suite preview telemetry (plus optional coupon/jig SVGs) from a draft CraftSpec."""
    import math as _math

    if swatches is not None:
        if not isinstance(swatches, (list, tuple)) or any(not isinstance(s, dict) for s in swatches):
            raise ValueError("swatches must be a list of swatch dicts or None.")
    if mats is not None:
        if isinstance(mats, bool):
            raise ValueError("mats must be an integer or None.")
        try:
            if isinstance(mats, float) and not _math.isfinite(mats):
                raise ValueError("mats must be a finite integer or None.")
            mats_int = int(mats)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("mats must be an integer or None.") from exc
        if mats_int < 0:
            raise ValueError("mats must be >= 0 or None.")
    else:
        mats_int = 0
    if est_cut_min is not None:
        if isinstance(est_cut_min, bool):
            raise ValueError("est_cut_min must be a finite number or None.")
        try:
            cut_float = float(est_cut_min)
        except (TypeError, ValueError) as exc:
            raise ValueError("est_cut_min must be a finite number or None.") from exc
        if not _math.isfinite(cut_float) or cut_float < 0.0:
            raise ValueError("est_cut_min must be a finite non-negative number or None.")
    else:
        cut_float = 0.0

    norm_spec, constraints = apply_maker_spec_constraints(spec)
    eff_swatches = list(swatches) if swatches else _synthesize_fallback_swatches(norm_spec)
    n_layers = max(1, len(eff_swatches))
    unique_mats = len({(str(s.get("swatch_hex") or ""), str(s.get("finish") or "matte")) for s in eff_swatches}) or n_layers
    eff_mats = mats_int if mats is not None and mats_int > 0 else unique_mats
    eff_cut_min = cut_float if est_cut_min is not None and cut_float > 0.0 else round(n_layers * 1.15, 1)

    target_neck = target_min_neck_for_spec(norm_spec, eff_swatches)
    coupon_fin, coupon_hex = _select_strictest_coupon_finish_and_hex(norm_spec, eff_swatches)
    coupon_svg, coupon_meta = compile_test_cut_coupon_svg(
        min_neck_mm=target_neck,
        paper_finish=coupon_fin,
        swatch_hex=coupon_hex,
    )
    trim_guide = compute_us_letter_trim_guide(
        norm_spec.w_mm,
        norm_spec.h_mm,
        layers=n_layers,
        swatches=eff_swatches,
    )
    ergonomics = evaluate_gentle_hands_ergonomics(
        eff_swatches,
        min_neck_mm=target_neck,
        multipiece_count=1 if norm_spec.allow_multipiece_applique else 0,
        preset=norm_spec.ergonomic_preset,
        palette_locked=bool(norm_spec.palette_locked),
        allowed_palette=norm_spec.custom_palette,
    )
    time_budget = compute_kitchen_table_time_budget(
        eff_cut_min,
        layers=n_layers,
        mats=eff_mats,
        budget_min=norm_spec.time_budget_min,
        multipiece_layers=1 if norm_spec.allow_multipiece_applique else 0,
    )
    jig_svg, jig_meta = compile_corner_registration_jig_svg(
        norm_spec.w_mm,
        norm_spec.h_mm,
        layer_count=n_layers,
    )
    out: Dict[str, Any] = {
        "constraints": constraints,
        "trim_guide": trim_guide,
        "test_coupon": {
            **coupon_meta,
            **({"svg_text": coupon_svg} if include_svgs else {}),
        },
        "ergonomics": ergonomics,
        "time_budget": time_budget,
        "heirloom": {
            "personal_inlay_motif": norm_spec.personal_inlay_motif,
            "heirloom_dedication": norm_spec.heirloom_dedication,
            "heirloom_keepsake_pocket": bool(norm_spec.heirloom_keepsake_pocket),
            "motifs": list_personal_inlay_motifs(),
        },
        "registration_jig": {
            **jig_meta,
            **({"svg_text": jig_svg} if include_svgs else {}),
        },
        "tsuri_heatmap": None,
    }
    return out


def _count_svg_draw_pen_groups(svg_text: str) -> int:
    """Count distinct Joy Pen draw sub-groups (<g ... data-operation='draw'> or id containing '_Pen_') in an SVG."""
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return 0
    count = 0
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1] if isinstance(elem.tag, str) else ""
        if tag != "g":
            continue
        gid = str(elem.attrib.get("id") or "")
        op = str(elem.attrib.get("data-operation") or "").strip().lower()
        if op == "draw" or ("_Pen_" in gid and not gid.endswith("_PenGroup")):
            count += 1
    return count


def _sync_cricut_instructions_for_maker_suite(
    project_dir: Path,
    final_svg_text: str,
    eff_pen_layers: int,
    heirloom_tele: Dict[str, Any],
) -> None:
    """Keep CRICUT_INSTRUCTIONS.txt synchronized with L00 heirloom Joy Pen colophons, tuck-slots, and Maker-Suite guides."""
    instr_path = project_dir / "CRICUT_INSTRUCTIONS.txt"
    if not instr_path.is_file() or instr_path.is_symlink():
        return
    try:
        txt = instr_path.read_text(encoding="utf-8")
    except OSError:
        return

    updated = re.sub(
        r"(Layers:\s*\d+\s*\|\s*Mats:\s*\d+\s*\|\s*Pen Layers:\s*)\d+",
        rf"\g<1>{int(eff_pen_layers)}",
        txt,
        count=1,
    )
    if "test_cut_coupon.svg" not in updated and "- Included Guides:" in updated:
        updated = re.sub(
            r"^(- Included Guides:[^\n]*)$",
            r"\1, test_cut_coupon.svg (20x20mm peel test), registration_jig.svg (90-deg corner stacking jig)",
            updated,
            count=1,
            flags=re.MULTILINE,
        )

    pen_ids: List[str] = []
    for pid_m in re.findall(r'id="([^"]*_Pen_#?[0-9A-Fa-f]{6})"', final_svg_text):
        if pid_m not in pen_ids:
            pen_ids.append(pid_m)
    if heirloom_tele.get("dedication_applied"):
        col_m = re.search(r'<path\b[^>]*data-heirloom-colophon="1"[^>]*\bid="([^"]+)"', final_svg_text) or re.search(
            r'<path\b[^>]*\bid="([^"]+)"[^>]*data-heirloom-colophon="1"', final_svg_text
        )
        col_label = col_m.group(1) if col_m else f"L00_Heirloom_Pen_{heirloom_tele.get('pen_hex', '#000101')}"
        if col_label not in pen_ids:
            pen_ids.append(col_label)

    if int(eff_pen_layers) > 0:
        pen_det_line = (
            f"   Pen Layers Detected: {', '.join(pen_ids)}"
            if pen_ids
            else f"   Pen Layers Detected: {int(eff_pen_layers)} pen layer(s)."
        )
        cut_only_block = (
            "2. Layers L00..LNN are pre-grouped individually (all layers are Basic Cut; you may Ungroup only the top-level SVG import wrapper if needed).\n"
            "3. Confirm every layer L00..LNN is set to Basic Cut on its assigned cardstock color (distinct mat colors prevent accidental mat mixing).\n"
            "   Pen Layers Detected: none (all layers are Basic Cut)."
        )
        pen_block = (
            "2. Layers L00..LNN are pre-grouped individually and every *_PenGroup is pre-attached (Draw *_Pen_<HEX> paired above Cut *_Cut) — do NOT ungroup *_PenGroup.\n"
            "3. Verify *_Pen_<HEX> shows Operation=Pen (0.40 mm Joy Fine-Point Pen) and *_Cut shows Operation=Basic Cut (only adjust manually if Design Space strips Cricut attributes).\n"
            f"{pen_det_line}"
        )
        if cut_only_block in updated:
            updated = updated.replace(cut_only_block, pen_block, 1)
        elif "   Pen Layers Detected:" in updated and pen_ids:
            updated = re.sub(
                r"^[ \t]*Pen Layers Detected:[^\n]*$",
                pen_det_line,
                updated,
                count=1,
                flags=re.MULTILINE,
            )

    if (heirloom_tele.get("dedication_applied") or heirloom_tele.get("keepsake_pocket_applied")) and "- Heirloom L00 Backplate:" not in updated:
        parts_h: List[str] = []
        if heirloom_tele.get("dedication_applied"):
            parts_h.append(
                f"0.40 mm Joy Fine-Point Pen colophon ({heirloom_tele.get('pen_hex', '#000101')}) attached to L00"
            )
        if heirloom_tele.get("keepsake_pocket_applied"):
            parts_h.append("4-corner keepsake note/photo tuck-slots cut inner-first on L00")
        h_line = f"- Heirloom L00 Backplate: {'; '.join(parts_h)}."
        if "- Included Guides:" in updated:
            updated = re.sub(
                r"^(- Included Guides:[^\n]*)$",
                rf"\1\n{h_line}",
                updated,
                count=1,
                flags=re.MULTILINE,
            )

    if updated != txt:
        tmp_instr = project_dir / "CRICUT_INSTRUCTIONS.maker.tmp.txt"
        tmp_instr.write_text(updated, encoding="utf-8")
        tmp_instr.replace(instr_path)


def _refresh_bundle_zip_with_maker_files(
    project_dir: Path,
    extra_entries: Sequence[Tuple[str, Path]],
    *,
    refresh_cricut_svg: bool = False,
) -> None:
    """Atomically inject test_cut_coupon.svg and registration_jig.svg (plus updated cricut_joy_xtra.svg) into bundle.zip."""
    zip_path = project_dir / "bundle.zip"
    if not zip_path.is_file() or zip_path.is_symlink():
        return
    replace_names = {arc_name for arc_name, src_p in extra_entries if src_p.is_file()}
    svg_main = project_dir / "cricut_joy_xtra.svg"
    if refresh_cricut_svg and svg_main.is_file():
        replace_names.add("cricut_joy_xtra.svg")

    tmp_zip = project_dir / "bundle.maker.tmp.zip"
    try:
        with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(
            tmp_zip, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            for info in zin.infolist():
                base_name = Path(info.filename).name
                if base_name in replace_names or info.filename in replace_names:
                    continue
                zout.writestr(info, zin.read(info.filename))
            if refresh_cricut_svg and svg_main.is_file():
                zout.write(svg_main, arcname="cricut_joy_xtra.svg")
            for arc_name, src_p in extra_entries:
                if src_p.is_file() and not src_p.is_symlink():
                    zout.write(src_p, arcname=arc_name)
        tmp_zip.replace(zip_path)
    except (zipfile.BadZipFile, OSError):
        tmp_zip.unlink(missing_ok=True)


def materialize_project_maker_suite(
    project_dir: Path,
    project_id: str,
    spec: CraftSpec,
    *,
    swatches: List[Dict[str, Any]],
    compiled_w_mm: float,
    compiled_h_mm: float,
    est_cut_min: float,
    mats: int,
    pen_layers: int,
    multipiece_layers: Any = 0,
    inlay_telemetry: Optional[Dict[str, Any]] = None,
    wasm_audit_fn: Any = None,
) -> Dict[str, Any]:
    """Generate and persist test_cut_coupon.svg, registration_jig.svg, tsuri_heatmap.json, and L00 heirloom upgrades."""
    pdir = Path(project_dir).resolve()
    svg_path = pdir / "cricut_joy_xtra.svg"
    if not svg_path.is_file() or svg_path.is_symlink():
        return {
            "maker_suite": build_maker_suite_preview(
                spec,
                swatches=swatches,
                est_cut_min=est_cut_min,
                mats=mats,
                include_svgs=False,
            ),
            "extra_files": {},
            "pen_layers": pen_layers,
            "svg_kb": 0.0,
        }

    orig_svg_text = svg_path.read_text(encoding="utf-8")
    final_svg_text = orig_svg_text
    eff_pen_layers = int(pen_layers)
    heirloom_tele: Dict[str, Any] = {
        "applied": False,
        "dedication_applied": False,
        "keepsake_pocket_applied": False,
    }
    svg_modified = False

    if (spec.heirloom_dedication and spec.heirloom_dedication.strip()) or bool(spec.heirloom_keepsake_pocket):
        aug_svg = orig_svg_text
        h_tele: Optional[Dict[str, Any]] = None
        try:
            aug_svg, h_tele = inject_heirloom_l00_backplate(
                orig_svg_text,
                dedication_text=spec.heirloom_dedication,
                keepsake_pocket=bool(spec.heirloom_keepsake_pocket),
            )
        except ValueError as exc:
            if bool(spec.heirloom_keepsake_pocket) and spec.heirloom_dedication and spec.heirloom_dedication.strip():
                try:
                    aug_svg, h_tele = inject_heirloom_l00_backplate(
                        orig_svg_text,
                        dedication_text=spec.heirloom_dedication,
                        keepsake_pocket=False,
                    )
                    h_tele["keepsake_pocket_skipped_reason"] = str(exc)
                except ValueError as exc2:
                    heirloom_tele["skipped_reason"] = str(exc2)
            else:
                heirloom_tele["skipped_reason"] = str(exc)
        if h_tele is not None and h_tele.get("applied") and aug_svg != orig_svg_text:
            tmp_svg = pdir / "cricut_joy_xtra.heirloom.tmp.svg"
            tmp_svg.write_text(aug_svg, encoding="utf-8")
            expected_pens = _count_svg_draw_pen_groups(aug_svg)
            wasm_ok = True
            if callable(wasm_audit_fn):
                w_res = wasm_audit_fn(str(tmp_svg), expected_pens, float(compiled_w_mm), float(compiled_h_mm))
                wasm_ok = bool(isinstance(w_res, dict) and w_res.get("pass"))
                if wasm_ok and isinstance(w_res, dict) and w_res.get("pen") is not None:
                    expected_pens = int(w_res["pen"])
            if wasm_ok:
                tmp_svg.replace(svg_path)
                final_svg_text = aug_svg
                heirloom_tele = h_tele
                eff_pen_layers = expected_pens
                svg_modified = True
            else:
                tmp_svg.unlink(missing_ok=True)

    target_neck = target_min_neck_for_spec(spec, swatches)
    try:
        heatmap = analyze_svg_tsuri_bridge_heatmap(final_svg_text, target_min_neck_mm=target_neck)
    except (ET.ParseError, ValueError) as exc:
        heatmap = {
            "overall_min_neck_mm": 0.0,
            "target_min_neck_mm": round(float(target_neck), 2),
            "zero_confetti_verified": False,
            "single_piece_verified": False,
            "anti_scam_verdict": "NEEDS_REINFORCEMENT",
            "total_confetti_count": 0,
            "total_piece_count": 0,
            "layer_count": 0,
            "w_mm": round(float(compiled_w_mm), 4),
            "h_mm": round(float(compiled_h_mm), 4),
            "ppm": 6.25,
            "elapsed_ms": 0.0,
            "layers": [],
            "error": str(exc),
        }
    hm_tmp = pdir / "tsuri_heatmap.tmp.json"
    hm_tmp.write_text(json.dumps(heatmap, indent=2), encoding="utf-8")
    hm_tmp.replace(pdir / "tsuri_heatmap.json")

    measured_neck = float(heatmap.get("overall_min_neck_mm") or target_neck)
    coupon_fin, coupon_hex = _select_strictest_coupon_finish_and_hex(spec, swatches)
    coupon_svg, coupon_meta = compile_test_cut_coupon_svg(
        min_neck_mm=measured_neck if measured_neck > 0.0 else target_neck,
        paper_finish=coupon_fin,
        swatch_hex=coupon_hex,
    )
    cp_tmp = pdir / "test_cut_coupon.tmp.svg"
    cp_tmp.write_text(coupon_svg, encoding="utf-8")
    cp_tmp.replace(pdir / "test_cut_coupon.svg")

    n_layers = max(1, len(swatches))
    jig_svg, jig_meta = compile_corner_registration_jig_svg(
        float(compiled_w_mm),
        float(compiled_h_mm),
        layer_count=n_layers,
    )
    jg_tmp = pdir / "registration_jig.tmp.svg"
    jg_tmp.write_text(jig_svg, encoding="utf-8")
    jg_tmp.replace(pdir / "registration_jig.svg")

    _sync_cricut_instructions_for_maker_suite(pdir, final_svg_text, eff_pen_layers, heirloom_tele)

    _refresh_bundle_zip_with_maker_files(
        pdir,
        (
            ("test_cut_coupon.svg", pdir / "test_cut_coupon.svg"),
            ("registration_jig.svg", pdir / "registration_jig.svg"),
            ("CRICUT_INSTRUCTIONS.txt", pdir / "CRICUT_INSTRUCTIONS.txt"),
        ),
        refresh_cricut_svg=svg_modified,
    )

    trim_guide = compute_us_letter_trim_guide(
        float(compiled_w_mm),
        float(compiled_h_mm),
        layers=n_layers,
        swatches=swatches,
    )
    ergonomics = evaluate_gentle_hands_ergonomics(
        swatches,
        min_neck_mm=measured_neck if measured_neck > 0.0 else target_neck,
        multipiece_count=multipiece_layers,
        preset=spec.ergonomic_preset,
        palette_locked=bool(spec.palette_locked),
        allowed_palette=spec.custom_palette,
    )
    time_budget = compute_kitchen_table_time_budget(
        float(est_cut_min),
        layers=n_layers,
        mats=max(1, int(mats)),
        budget_min=spec.time_budget_min,
        multipiece_layers=multipiece_layers,
    )

    svg_kb_now = round(len(final_svg_text.encode("utf-8")) / 1024.0, 2)
    maker_suite: Dict[str, Any] = {
        "project_id": project_id,
        "trim_guide": trim_guide,
        "test_coupon": coupon_meta,
        "ergonomics": ergonomics,
        "time_budget": time_budget,
        "heirloom": {
            "personal_inlay_motif": spec.personal_inlay_motif,
            "heirloom_dedication": spec.heirloom_dedication,
            "heirloom_keepsake_pocket": bool(spec.heirloom_keepsake_pocket),
            "backplate_telemetry": heirloom_tele,
            "inlay_telemetry": inlay_telemetry,
        },
        "registration_jig": jig_meta,
        "tsuri_heatmap": heatmap,
    }
    return {
        "maker_suite": maker_suite,
        "extra_files": {
            "test_cut_coupon": "test_cut_coupon.svg",
            "registration_jig": "registration_jig.svg",
            "tsuri_heatmap": "tsuri_heatmap.json",
        },
        "pen_layers": eff_pen_layers,
        "svg_kb": svg_kb_now,
    }
