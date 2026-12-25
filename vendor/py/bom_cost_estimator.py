import os
"""Estimate Joy Xtra material counts, cardstock/foam BOM cost, and realistic machine+swap cut time."""
import sys

from contracts import CUT_SPEED_MM_S, LIFT_OVERHEAD_S, MAT_SWAP_MIN, estimate_cut_time_min_raw
from .audit_manufacturing_v7 import parse_svg_mfg  # noqa: E402


def estimate_project_bom(svg_path, wasm_mats_count, placements, swatches,
                         sheet_cost_usd=0.18, strip_cost_usd=0.015, dot_cost_usd=0.005):
    """Compute material sheet count, USD BOM cost, and canonical Joy Xtra cut + swap time."""
    mfg = parse_svg_mfg(svg_path)
    cut_m = float(mfg.get("cut_path_m_raw", mfg["cut_path_m"]))
    lifts = int(mfg["blade_lifts"])

    eff_strips = 0
    eff_pads = 0
    for p in placements:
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
    cardstock_usd = wasm_mats_count * sheet_cost_usd
    foam_usd = eff_strips * strip_cost_usd + eff_pads * dot_cost_usd
    total_usd = cardstock_usd + foam_usd

    machine_min = (cut_m / (CUT_SPEED_MM_S / 1000.0) + lifts * LIFT_OVERHEAD_S) / 60.0
    swap_min = wasm_mats_count * MAT_SWAP_MIN
    total_min_raw = estimate_cut_time_min_raw(cut_m, lifts, wasm_mats_count)

    return {
        "layers": len(swatches),
        "sheets_needed": int(wasm_mats_count),
        "foam_strips": int(eff_strips),
        "foam_pads": int(eff_pads),
        "foam_dots": int(eff_pads),
        "foam_total_pcs": int(eff_strips + eff_pads),
        "cardstock_cost_usd": round(cardstock_usd, 2),
        "foam_cost_usd": round(foam_usd, 2),
        "total_material_cost_usd": round(total_usd, 2),
        "cut_path_m": round(cut_m, 2),
        "blade_lifts": lifts,
        "machine_cut_min": round(machine_min, 1),
        "human_mat_swap_min": round(swap_min, 1),
        "total_est_min": round(total_min_raw, 1),
    }
