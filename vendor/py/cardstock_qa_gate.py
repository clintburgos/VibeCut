"""Run a deterministic 9-point physical manufacturing QA certification gate on any Cricut Joy Xtra cardstock bundle."""
import os

from contracts import (
    BLADE_LIFTS_MAX,
    CUT_TIME_MAX_MIN,
    MAX_LAYERS,
    MM_PER_PT,
    SCALE_ERR_MAX_MM,
    SVG_MAX_BYTES,
    estimate_cut_time_min_raw,
)
from .audit_manufacturing_v7 import parse_svg_mfg
from .bom_cost_estimator import estimate_project_bom
from .svg_drag_blade_hardener import audit_svg_blade_hazards


def evaluate_9point_qa_gate(svg_path, wasm_row, placements, maxP, target_w_mm, target_h_mm,
                            layers=None, expect_pen=0):
    """Evaluate all 9 physical Joy Xtra manufacturing checks and return PASS/FAIL scorecard."""
    mfg = parse_svg_mfg(svg_path)
    hp_info = audit_svg_blade_hazards(svg_path)
    n_layers = int(layers if layers is not None else wasm_row.get("layers", 1))
    mats_cnt = int(wasm_row.get("mats", 0) or 0)
    sw_stub = [{"layer_idx": i} for i in range(n_layers)]
    bom = estimate_project_bom(svg_path, mats_cnt, placements, sw_stub)

    air_px = sum(int(p.get("foam_over_air_px", 0)) for p in placements)
    bleed_px = sum(int(p.get("edge_bleed_px", 0)) for p in placements)
    nb_fg_air = sum(
        int(p.get("foam_over_air_px", 0))
        for p in placements[1:]
        if str(p.get("bonding", "")) == "FLAT_GLUE"
    )
    max_pcs = max((int(p.get("footprint_pieces", p.get("total_pieces", 0))) for p in placements), default=0)
    total_foam_pieces = sum(int(p.get("total_pieces", 0)) for p in placements)
    exp_viol = sum(int(p.get("exposed_edge_violations", 0)) for p in placements)
    pad_dims = []
    micro_dots = 0
    total_foam_pads = 0
    for p in placements:
        for st in p.get("strips", []):
            sw = float(st.get("width_mm", p.get("strip_w_mm", 3.0) or 3.0))
            sl = float(st.get("len_mm", sw))
            if sw > 0.0 and sl > 0.0:
                pad_dims.append(min(sw, sl))
        for pd in p.get("pads", []):
            total_foam_pads += 1
            pw = float(pd.get("width_mm", p.get("pad_d_mm", 4.0) or 4.0))
            pl_len = float(pd.get("len_mm", pw))
            if pw > 0.0 and pl_len > 0.0:
                pad_dims.append(min(pw, pl_len))
        dots_list = p.get("dots", [])
        if dots_list:
            dot_d = float(p.get("dot_d_mm", 1.6) or 1.6)
            pad_dims.append(dot_d)
            if dot_d < 3.0 - 1e-6:
                micro_dots += len(dots_list)
        elif (not p.get("strips")) and (not p.get("pads")) and float(p.get("min_pad_mm", 0.0) or 0.0) > 0.0:
            pad_dims.append(float(p["min_pad_mm"]))
    min_pad_mm = round(min(pad_dims), 2) if pad_dims else None
    min_pad_ok = (min_pad_mm is None) or (min_pad_mm >= 2.5 - 1e-6)
    svg_bytes = (
        os.path.getsize(svg_path)
        if os.path.isfile(svg_path)
        else int(wasm_row.get("svg_bytes", hp_info.get("svg_bytes", 0)))
    )
    svg_kb = (svg_bytes / 1024.0) if svg_bytes > 0 else float(wasm_row.get("svg_kb", 0.0))
    cut_path_m_raw = float(mfg.get("cut_path_m_raw", mfg["cut_path_m"]))
    raw_est_min = estimate_cut_time_min_raw(cut_path_m_raw, int(mfg["blade_lifts"]), mats_cnt)

    scale_err = float(wasm_row.get("scale_err_mm", 0.0))
    if target_w_mm and target_h_mm and "w_pt" in wasm_row and "h_pt" in wasm_row:
        act_w = float(wasm_row["w_pt"]) * MM_PER_PT
        act_h = float(wasm_row["h_pt"]) * MM_PER_PT
        scale_err = max(scale_err, abs(act_w - float(target_w_mm)), abs(act_h - float(target_h_mm)))
    pen_cnt = int(wasm_row.get("pen", 0))
    pen_paired = int(wasm_row.get("pen_paired", pen_cnt))
    pen_attached_mat = int(wasm_row.get("pen_attached_on_mat", pen_cnt))
    malformed_pen = int(wasm_row.get("malformed_pen", 0))
    micro_jitter = int(hp_info.get("micro_jitter_segs", 0))
    wasm_layers = int(wasm_row.get("layers", 0))
    layers_match_wasm = (layers is None) or (int(layers) <= 0) or (wasm_layers == int(layers))

    checks = {
        "1_wasm_fit": bool(wasm_row.get("pass", False)) and layers_match_wasm,
        "2_exact_scale": scale_err <= SCALE_ERR_MAX_MM,
        "3_single_piece": int(maxP) == 1,
        "4_svg_payload": int(svg_bytes) <= SVG_MAX_BYTES,
        "5_blade_hardened": (int(hp_info["hairpin_corners"]) == 0 and micro_jitter == 0),
        "6_foam_zero_defect": (
            air_px == 0
            and bleed_px == 0
            and nb_fg_air == 0
            and max_pcs <= 25
            and min_pad_ok
            and micro_dots == 0
            and exp_viol == 0
        ),
        "7_pen_attached": (
            int(expect_pen) >= 0
            and pen_cnt >= int(expect_pen)
            and pen_paired == pen_cnt
            and pen_attached_mat == pen_cnt
            and malformed_pen == 0
        ),
        "8_cut_time_budget": (raw_est_min <= CUT_TIME_MAX_MIN and int(mfg["blade_lifts"]) <= BLADE_LIFTS_MAX),
        "9_palette_swatches": (1 <= n_layers <= MAX_LAYERS),
    }
    passed = sum(1 for v in checks.values() if v)
    return {
        "overall": "PASS" if passed == 9 else "FAIL",
        "score": f"{passed}/9",
        "checks": checks,
        "metrics": {
            "mats": mats_cnt,
            "svg_bytes": int(svg_bytes),
            "svg_kb": round(svg_kb, 1),
            "hairpins": int(hp_info["hairpin_corners"]),
            "blade_lifts": int(mfg["blade_lifts"]),
            "cut_path_m": round(cut_path_m_raw, 2),
            "cut_path_m_raw": round(cut_path_m_raw, 6),
            "total_est_min": bom["total_est_min"],
            "total_est_min_raw": round(raw_est_min, 5),
            "cost_usd": bom["total_material_cost_usd"],
            "maxP": int(maxP),
            "foam_over_air_px": int(air_px),
            "edge_bleed_px": int(bleed_px),
            "non_base_flat_glue_air": int(nb_fg_air),
            "total_foam_pieces": int(total_foam_pieces),
            "total_foam_pads": int(total_foam_pads),
            "micro_dots": int(micro_dots),
            "min_pad_mm": min_pad_mm,
            "exposed_edge_violations": int(exp_viol),
        },
    }
