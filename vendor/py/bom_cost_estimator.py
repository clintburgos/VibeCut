import os
"""Estimate Joy Xtra material counts, cardstock/foam BOM cost, and realistic machine+swap cut time."""
import sys

from contracts import CUT_SPEED_MM_S, LIFT_OVERHEAD_S, MAT_SWAP_MIN, estimate_cut_time_min_raw, normalize_paper_finish
from .audit_manufacturing_v7 import parse_svg_mfg  # noqa: E402


def estimate_project_bom(
    svg_path,
    wasm_mats_count,
    placements,
    swatches,
    sheet_cost_usd=0.18,
    strip_cost_usd=0.015,
    dot_cost_usd=0.005,
    adhesive_sheet_cost_usd=0.22,
    glitter_surcharge_usd=0.27,
    shimmer_surcharge_usd=0.14,
    foil_surcharge_usd=0.22,
    vellum_surcharge_usd=0.16,
):
    """Compute material sheet count, USD BOM cost, and canonical Joy Xtra cut + swap time."""
    mfg = parse_svg_mfg(svg_path)
    cut_m = float(mfg.get("cut_path_m_raw", mfg["cut_path_m"]))
    lifts = int(mfg["blade_lifts"])

    pl_by_idx = {}
    eff_strips = 0
    eff_pads = 0
    for p in placements:
        if "layer_idx" in p:
            pl_by_idx[int(p["layer_idx"])] = p
        sp = max(1, int(p.get("spacer_layers", 1)))
        st_all = p.get("strips", [])
        n_long = sum(1 for st in st_all if st.get("side") != "Pad")
        n_pad = (
            len(p.get("pads", []))
            + sum(1 for st in st_all if st.get("side") == "Pad")
            + len(p.get("dots", []))
        )
        eff_strips += n_long * sp
        eff_pads += n_pad * sp

    # Track double-sided adhesive sheets & specialty finishes (glitter/shimmer/foil/vellum)
    adhesive_sheets = 0
    seen_specialty = set()
    finish_sheet_counts = {"glitter": 0, "shimmer": 0, "foil": 0, "vellum": 0}
    for s in (swatches or []):
        li = int(s.get("layer_idx", 0))
        pl = pl_by_idx.get(li, {})
        sub_stack = str(s.get("sub_stack_bonding") or pl.get("sub_stack_bonding") or "").strip().upper()
        if sub_stack == "ADHESIVE_SHEET":
            adhesive_sheets += 1
        raw_fin = s.get("finish") or pl.get("finish") or "matte"
        try:
            fin = normalize_paper_finish(str(raw_fin))
        except ValueError:
            fin = "matte"
        if fin in finish_sheet_counts:
            key = (str(s.get("swatch_hex") or s.get("orig_hex") or li).strip().upper(), fin)
            if key not in seen_specialty:
                seen_specialty.add(key)
                finish_sheet_counts[fin] += 1

    if adhesive_sheets == 0:
        adhesive_sheets = sum(
            1 for p in (placements or [])
            if str(p.get("sub_stack_bonding") or "").strip().upper() == "ADHESIVE_SHEET"
        )

    specialty_surcharge = (
        finish_sheet_counts["glitter"] * glitter_surcharge_usd
        + finish_sheet_counts["shimmer"] * shimmer_surcharge_usd
        + finish_sheet_counts["foil"] * foil_surcharge_usd
        + finish_sheet_counts["vellum"] * vellum_surcharge_usd
    )
    cardstock_usd = wasm_mats_count * sheet_cost_usd + specialty_surcharge
    adhesive_usd = adhesive_sheets * adhesive_sheet_cost_usd
    foam_usd = eff_strips * strip_cost_usd + eff_pads * dot_cost_usd
    total_usd = cardstock_usd + adhesive_usd + foam_usd

    line_items = [
        {
            "item": "cardstock_sheet_base",
            "qty": int(wasm_mats_count),
            "unit_usd": round(float(sheet_cost_usd), 3),
            "total_usd": round(float(wasm_mats_count * sheet_cost_usd), 2),
        }
    ]
    if finish_sheet_counts["glitter"] > 0:
        line_items.append({
            "item": "glitter_cardstock_surcharge",
            "qty": int(finish_sheet_counts["glitter"]),
            "unit_usd": round(float(glitter_surcharge_usd), 3),
            "total_usd": round(float(finish_sheet_counts["glitter"] * glitter_surcharge_usd), 2),
        })
    if finish_sheet_counts["shimmer"] > 0:
        line_items.append({
            "item": "shimmer_cardstock_surcharge",
            "qty": int(finish_sheet_counts["shimmer"]),
            "unit_usd": round(float(shimmer_surcharge_usd), 3),
            "total_usd": round(float(finish_sheet_counts["shimmer"] * shimmer_surcharge_usd), 2),
        })
    if finish_sheet_counts["foil"] > 0:
        line_items.append({
            "item": "foil_cardstock_surcharge",
            "qty": int(finish_sheet_counts["foil"]),
            "unit_usd": round(float(foil_surcharge_usd), 3),
            "total_usd": round(float(finish_sheet_counts["foil"] * foil_surcharge_usd), 2),
        })
    if finish_sheet_counts["vellum"] > 0:
        line_items.append({
            "item": "vellum_sheet_surcharge",
            "qty": int(finish_sheet_counts["vellum"]),
            "unit_usd": round(float(vellum_surcharge_usd), 3),
            "total_usd": round(float(finish_sheet_counts["vellum"] * vellum_surcharge_usd), 2),
        })
    if adhesive_sheets > 0:
        line_items.append({
            "item": "double_sided_adhesive_sheet",
            "qty": int(adhesive_sheets),
            "unit_usd": round(float(adhesive_sheet_cost_usd), 3),
            "total_usd": round(float(adhesive_usd), 2),
        })
    if eff_strips > 0:
        line_items.append({
            "item": "foam_strip",
            "qty": int(eff_strips),
            "unit_usd": round(float(strip_cost_usd), 3),
            "total_usd": round(float(eff_strips * strip_cost_usd), 2),
        })
    if eff_pads > 0:
        line_items.append({
            "item": "foam_pad",
            "qty": int(eff_pads),
            "unit_usd": round(float(dot_cost_usd), 3),
            "total_usd": round(float(eff_pads * dot_cost_usd), 2),
        })

    machine_min = (cut_m / (CUT_SPEED_MM_S / 1000.0) + lifts * LIFT_OVERHEAD_S) / 60.0
    swap_min = wasm_mats_count * MAT_SWAP_MIN
    total_min_raw = estimate_cut_time_min_raw(cut_m, lifts, wasm_mats_count)

    return {
        "layers": len(swatches),
        "sheets_needed": int(wasm_mats_count),
        "adhesive_sheets": int(adhesive_sheets),
        "glitter_sheets": int(finish_sheet_counts["glitter"]),
        "shimmer_sheets": int(finish_sheet_counts["shimmer"]),
        "foil_sheets": int(finish_sheet_counts["foil"]),
        "vellum_sheets": int(finish_sheet_counts["vellum"]),
        "foam_strips": int(eff_strips),
        "foam_pads": int(eff_pads),
        "foam_dots": int(eff_pads),
        "foam_total_pcs": int(eff_strips + eff_pads),
        "cardstock_cost_usd": round(cardstock_usd, 2),
        "specialty_surcharge_usd": round(specialty_surcharge, 2),
        "adhesive_sheet_cost_usd": round(adhesive_usd, 2),
        "foam_cost_usd": round(foam_usd, 2),
        "total_material_cost_usd": round(total_usd, 2),
        "line_items": line_items,
        "cut_path_m": round(cut_m, 2),
        "blade_lifts": lifts,
        "machine_cut_min": round(machine_min, 1),
        "human_mat_swap_min": round(swap_min, 1),
        "total_est_min": round(total_min_raw, 1),
    }
