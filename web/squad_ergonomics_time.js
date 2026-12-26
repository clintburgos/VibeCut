/* VibeCut Squad Gamma — Gentle-Hands Accessibility Preset & Kitchen-Table Evening Time-Budget Instrument
 * Single responsibility: Renders the Swiss Die-Cut Gentle-Hands accessibility rocker, segmented evening clock,
 * stacked setup/cut/foam bar meter, CIE L* ergonomic score stamp, and 1-click high-contrast Colorplan swap panel.
 */
"use strict";

(() => {
  if (typeof window === "undefined") return;

  const STYLE_ELEMENT_ID = "vc-squad-ergonomics-time-css";
  const SETUP_PACKAWAY_MIN = 3.5;
  const MAT_HANDLING_MIN = 0.6;
  const FOAM_PER_STEP_MIN = 1.35;
  const MULTIPIECE_PENALTY_MIN = 2.5;
  const GENTLE_HANDS_MIN_NECK_MM = 1.6;
  const GENTLE_HANDS_MAX_LAYERS = 8;
  const GENTLE_HANDS_MIN_DELTA_L = 15.0;
  const MIN_LAYERS = 6;
  const TIME_BUDGET_LAYER_CAPS = { 30: 7, 45: 9, 60: 11 };

  const BUILTIN_COLORPLAN_ANCHORS = [
    { name: "Pure White", hex: "#FFFFFF" },
    { name: "Warm Ivory", hex: "#F6F1E3" },
    { name: "Cream Parchment", hex: "#EFE3C8" },
    { name: "Sandstone", hex: "#DFC9A6" },
    { name: "Kraft Tan", hex: "#C49E72" },
    { name: "Warm Caramel", hex: "#A77447" },
    { name: "Cinnamon Bark", hex: "#864D2A" },
    { name: "Espresso Brown", hex: "#4E2B18" },
    { name: "Dark Chocolate", hex: "#2F1B12" },
    { name: "Silver Mist", hex: "#D7DBDF" },
    { name: "Dove Grey", hex: "#AEB5BC" },
    { name: "Pewter Mist", hex: "#929BA3" },
    { name: "Slate Pewter", hex: "#6F7882" },
    { name: "Charcoal", hex: "#3A3F45" },
    { name: "Midnight Black", hex: "#17191C" },
    { name: "Ice Blue", hex: "#CDE4F2" },
    { name: "Powder Blue", hex: "#B5D0E6" },
    { name: "Sky Blue", hex: "#86BEE0" },
    { name: "Cerulean", hex: "#3B82B8" },
    { name: "Cobalt Blue", hex: "#235391" },
    { name: "Midnight Navy", hex: "#1B2A4A" },
    { name: "Mint Whisper", hex: "#CBE6D0" },
    { name: "Pale Sage", hex: "#B8CCB4" },
    { name: "Sage Leaf", hex: "#8FAE8B" },
    { name: "Emerald", hex: "#1D7344" },
    { name: "Forest Pine", hex: "#1B432C" },
    { name: "Deep Pine", hex: "#183626" },
    { name: "Petal Blush", hex: "#F5D9DE" },
    { name: "Blush Pink", hex: "#F4C9CE" },
    { name: "Dusty Rose", hex: "#D99499" },
    { name: "Terracotta", hex: "#C95D3E" },
    { name: "Crimson", hex: "#C8232C" },
    { name: "Brick Red", hex: "#A62E2A" },
    { name: "Burgundy Wine", hex: "#6E1E29" },
    { name: "Pale Butter", hex: "#F9EBB2" },
    { name: "Buttercream", hex: "#F7E49C" },
    { name: "Honey Gold", hex: "#E5B44B" },
    { name: "Mustard Gold", hex: "#D4962A" },
    { name: "Amber Ochre", hex: "#C67D24" },
    { name: "Lilac Mist", hex: "#D5CBE3" },
    { name: "Soft Lavender", hex: "#B49AC9" },
    { name: "Plum Violet", hex: "#6B427B" },
    { name: "Deep Eggplant", hex: "#3B2246" },
  ];

  function clamp(val, lo, hi) {
    return Math.max(lo, Math.min(hi, val));
  }

  function round1(val) {
    return Math.round(Number(val) * 10) / 10;
  }

  function round2(val) {
    return Math.round(Number(val) * 100) / 100;
  }

  function normalizeHex(hex) {
    const clean = String(hex || "").trim().replace(/^#/, "");
    if (/^[0-9a-fA-F]{3}$/.test(clean)) {
      return (
        "#" +
        clean
          .split("")
          .map((ch) => ch + ch)
          .join("")
          .toUpperCase()
      );
    }
    if (/^[0-9a-fA-F]{6}$/.test(clean)) {
      return "#" + clean.toUpperCase();
    }
    return "#808080";
  }

  function hexToRgb(hex) {
    const norm = normalizeHex(hex);
    return [
      parseInt(norm.slice(1, 3), 16),
      parseInt(norm.slice(3, 5), 16),
      parseInt(norm.slice(5, 7), 16),
    ];
  }

  function srgbToLinear(c8) {
    const s = clamp(Number(c8) / 255.0, 0.0, 1.0);
    return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  }

  function rgbToCieLStar(r8, g8, b8) {
    if (typeof r8 === "string") {
      return hexToCieLStar(r8);
    }
    const y =
      0.2126 * srgbToLinear(r8) +
      0.7152 * srgbToLinear(g8) +
      0.0722 * srgbToLinear(b8);
    const eps = Math.pow(6.0 / 29.0, 3);
    const kappa = Math.pow(29.0 / 3.0, 3);
    return y <= eps ? kappa * y : 116.0 * Math.pow(y, 1.0 / 3.0) - 16.0;
  }

  function hexToCieLStar(hex) {
    const [r, g, b] = hexToRgb(hex);
    return rgbToCieLStar(r, g, b);
  }

  function hexToCieLab(hex) {
    const [r, g, b] = hexToRgb(hex);
    const rl = srgbToLinear(r);
    const gl = srgbToLinear(g);
    const bl = srgbToLinear(b);
    const x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    const y = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl;
    const z = (0.0193339 * rl + 0.119192 * gl + 0.9503041 * bl) / 1.08883;
    const eps = Math.pow(6.0 / 29.0, 3);
    const kappa = Math.pow(29.0 / 3.0, 3);
    const f = (t) => (t > eps ? Math.pow(t, 1.0 / 3.0) : (kappa * t + 16.0) / 116.0);
    const fx = f(x);
    const fy = f(y);
    const fz = f(z);
    return [rgbToCieLStar(r, g, b), 500.0 * (fx - fy), 200.0 * (fy - fz)];
  }

  function pickContrastSwap(origHex, prevL, prevHex, nextL, nextHex, catalog) {
    const [, origA, origB] = hexToCieLab(origHex);
    const pool =
      Array.isArray(catalog) && catalog.length ? catalog : BUILTIN_COLORPLAN_ANCHORS;
    const forbidden = new Set([
      normalizeHex(origHex),
      normalizeHex(prevHex),
      nextHex ? normalizeHex(nextHex) : "",
    ]);

    let bestDual = null;
    let bestPrev = null;
    for (let i = 0; i < pool.length; i += 1) {
      const item = pool[i];
      const candHex = normalizeHex(item.hex || item.swatch_hex);
      if (forbidden.has(candHex)) continue;
      const [candL, candA, candB] = hexToCieLab(candHex);
      const dPrev = Math.abs(candL - prevL);
      if (dPrev < GENTLE_HANDS_MIN_DELTA_L) continue;
      const chromaDist = Math.hypot(candA - origA, candB - origB);
      const overshoot = Math.max(0, dPrev - 42.0) * 0.35;
      const dNext = typeof nextL === "number" ? Math.abs(candL - nextL) : 100.0;
      if (dNext >= GENTLE_HANDS_MIN_DELTA_L) {
        const bonus = Math.min(8.0, Math.min(dPrev, dNext) - GENTLE_HANDS_MIN_DELTA_L) * 0.5;
        const score = chromaDist + overshoot - bonus;
        if (!bestDual || score < bestDual.score) {
          bestDual = { score, name: item.name || candHex, hex: candHex, lStar: candL };
        }
      } else {
        const scorePrev = chromaDist + (GENTLE_HANDS_MIN_DELTA_L - dNext) * 2.0 + overshoot;
        if (!bestPrev || scorePrev < bestPrev.score) {
          bestPrev = { score: scorePrev, name: item.name || candHex, hex: candHex, lStar: candL };
        }
      }
    }
    const chosen = bestDual || bestPrev;
    if (chosen) return chosen;
    return prevL < 50.0
      ? { name: "Pure White", hex: "#FFFFFF", lStar: 100.0 }
      : { name: "Midnight Black", hex: "#17191C", lStar: 8.66 };
  }

  function evaluateGentleHandsErgonomics(swatches, opts) {
    const cfg = opts || {};
    const preset =
      String(cfg.preset || "standard")
        .trim()
        .toLowerCase()
        .replace(/-/g, "_") === "gentle_hands"
        ? "gentle_hands"
        : "standard";
    const gentleActive = preset === "gentle_hands";
    const minNeckMm =
      typeof cfg.minNeckMm === "number" && Number.isFinite(cfg.minNeckMm)
        ? cfg.minNeckMm
        : gentleActive
          ? GENTLE_HANDS_MIN_NECK_MM
          : 1.2;
    const mpCount = Array.isArray(cfg.multipieceCount)
      ? cfg.multipieceCount.length
      : Math.max(0, Number(cfg.multipieceCount || 0));

    const list = Array.isArray(swatches) ? swatches.slice() : [];
    const rows = list
      .map((item, pos) => {
        const lIdx =
          typeof item.layer_idx === "number" ? item.layer_idx : pos;
        const hx = normalizeHex(
          item.swatch_hex || item.hex || item.color || "#D8CFC0"
        );
        const nm = String(item.swatch_name || item.name || hx);
        return { layer_idx: lIdx, pos, swatch_name: nm, swatch_hex: hx };
      })
      .sort((a, b) => a.layer_idx - b.layer_idx || a.pos - b.pos);

    const rawL = rows.map((r) => hexToCieLStar(r.swatch_hex));
    const layerLuminance = rows.map((r, i) => ({
      layer_idx: r.layer_idx,
      swatch_name: r.swatch_name,
      swatch_hex: r.swatch_hex,
      l_star: round2(rawL[i]),
    }));

    const adjacentPairs = [];
    const muddyPairs = [];
    for (let i = 0; i < layerLuminance.length - 1; i += 1) {
      const lo = layerLuminance[i];
      const hi = layerLuminance[i + 1];
      const delta = round2(Math.abs(rawL[i] - rawL[i + 1]));
      const passes = delta >= GENTLE_HANDS_MIN_DELTA_L;
      const pair = {
        pair_idx: i,
        lower_layer_idx: lo.layer_idx,
        upper_layer_idx: hi.layer_idx,
        lower_name: lo.swatch_name,
        upper_name: hi.swatch_name,
        lower_hex: lo.swatch_hex,
        upper_hex: hi.swatch_hex,
        lower_l_star: lo.l_star,
        upper_l_star: hi.l_star,
        delta_l_star: delta,
        passes,
        is_muddy: !passes,
      };
      adjacentPairs.push(pair);
      if (!passes) muddyPairs.push(pair);
    }

    const swapRecommendations = [];
    const recommendedOverrides = {};
    if (gentleActive && muddyPairs.length > 0) {
      const workHex = layerLuminance.map((r) => r.swatch_hex);
      const workName = layerLuminance.map((r) => r.swatch_name);
      const workL = rawL.slice();
      for (let i = 0; i < layerLuminance.length - 1; i += 1) {
        const curDelta = round2(Math.abs(workL[i] - workL[i + 1]));
        if (curDelta >= GENTLE_HANDS_MIN_DELTA_L) continue;
        const targetPos = i + 1;
        const nextL = targetPos + 1 < workL.length ? workL[targetPos + 1] : null;
        const nextHex = targetPos + 1 < workHex.length ? workHex[targetPos + 1] : null;
        const cand = pickContrastSwap(
          workHex[targetPos],
          workL[i],
          workHex[i],
          nextL,
          nextHex,
          cfg.swatchCatalog
        );
        const projDelta = round2(Math.abs(cand.lStar - workL[i]));
        const targetLayerIdx = layerLuminance[targetPos].layer_idx;
        swapRecommendations.push({
          pair_idx: i,
          layer_idx: targetLayerIdx,
          from_hex: layerLuminance[targetPos].swatch_hex,
          from_name: layerLuminance[targetPos].swatch_name,
          from_l_star: layerLuminance[targetPos].l_star,
          recommended_hex: cand.hex,
          recommended_name: cand.name,
          recommended_l_star: round2(cand.lStar),
          neighbor_layer_idx: layerLuminance[i].layer_idx,
          neighbor_hex: workHex[i],
          neighbor_name: workName[i],
          previous_delta_l_star: curDelta,
          projected_delta_l_star: projDelta,
        });
        workHex[targetPos] = cand.hex;
        workName[targetPos] = cand.name;
        workL[targetPos] = cand.lStar;
        recommendedOverrides[targetLayerIdx] = cand.hex;
      }
    }

    const contrastOk = muddyPairs.length === 0;
    const neckOk = minNeckMm + 1e-9 >= GENTLE_HANDS_MIN_NECK_MM;
    const zeroTweezerOk = mpCount === 0;
    const layerCapOk = layerLuminance.length <= GENTLE_HANDS_MAX_LAYERS;

    let contrastPen = 0;
    for (let i = 0; i < muddyPairs.length; i += 1) {
      const def = Math.max(0, GENTLE_HANDS_MIN_DELTA_L - muddyPairs[i].delta_l_star);
      contrastPen += 11.0 + 11.0 * (def / GENTLE_HANDS_MIN_DELTA_L);
    }
    contrastPen = Math.min(48.0, contrastPen);
    const neckPen = neckOk
      ? 0
      : Math.min(24.0, Math.max(8.0, (GENTLE_HANDS_MIN_NECK_MM - minNeckMm) * 35.0));
    const mpPen = Math.min(20.0, mpCount * 10.0);
    const layerPen = Math.min(
      8.0,
      Math.max(0, layerLuminance.length - GENTLE_HANDS_MAX_LAYERS) * 2.5
    );
    const ergonomicScore = clamp(
      Math.round(100.0 - (contrastPen + neckPen + mpPen + layerPen)),
      0,
      100
    );

    const minAdjDelta = adjacentPairs.length
      ? Math.min(...adjacentPairs.map((p) => p.delta_l_star))
      : 100.0;

    return {
      preset,
      gentle_hands_active: gentleActive,
      ergonomic_score: ergonomicScore,
      passes_gentle_hands: contrastOk && neckOk && zeroTweezerOk && layerCapOk,
      min_neck_mm: round2(minNeckMm),
      multipiece_count: mpCount,
      min_adjacent_delta_l_star: round2(minAdjDelta),
      muddy_pair_count: muddyPairs.length,
      layer_luminance: layerLuminance,
      adjacent_pairs: adjacentPairs,
      muddy_pairs: muddyPairs,
      swap_recommendations: swapRecommendations,
      recommended_layer_color_overrides: recommendedOverrides,
      bench_rituals: [
        { title: "Pin-Pen / Zero-Tweezer", code: "≥1.60MM · 1-PC" },
        { title: "6mm Dry Tape-Runner", code: "ZERO CRAMP" },
        { title: "Face-Down Mat-Roll", code: "FLAT PEEL" },
        { title: "Warm-Light 2700K/Squint Check", code: "ΔL* ≥15" },
      ],
    };
  }

  function computeKitchenTableTimeBudget(
    estCutMin,
    layers,
    mats,
    budgetMin,
    multipieceLayers
  ) {
    const cutVal = Math.max(0, Number(estCutMin || 0));
    const nLayers = Math.max(0, Math.round(Number(layers || 0)));
    const nMats = Math.max(0, Math.round(Number(mats || 0)));
    const nMp = Array.isArray(multipieceLayers)
      ? multipieceLayers.length
      : Math.max(0, Math.round(Number(multipieceLayers || 0)));
    const cap =
      budgetMin === null || budgetMin === undefined || budgetMin === ""
        ? null
        : Math.round(Number(budgetMin));

    const setupPackawayMin = SETUP_PACKAWAY_MIN;
    const machineCutAndMatMin = round1(cutVal + nMats * MAT_HANDLING_MIN);
    const foamAssemblyMin = round1(
      Math.max(1, nLayers - 1) * FOAM_PER_STEP_MIN + nMp * MULTIPIECE_PENALTY_MIN
    );
    const totalEveningMin = round1(
      setupPackawayMin + machineCutAndMatMin + foamAssemblyMin
    );

    const fitsBudget = cap === null ? true : totalEveningMin <= cap;
    const headroomMin = cap === null ? null : round1(cap - totalEveningMin);
    const suggestions = [];

    if (cap !== null && !fitsBudget) {
      if (nMp > 0) {
        suggestions.push(
          `Switch to Gentle-Hands 1-piece stencil sheets to save ~${round1(
            nMp * MULTIPIECE_PENALTY_MIN
          ).toFixed(1)}m of tweezer appliqué.`
        );
      }
      const targetCap = TIME_BUDGET_LAYER_CAPS[cap] || 7;
      if (nLayers > MIN_LAYERS) {
        const recL = Math.max(MIN_LAYERS, Math.min(nLayers - 1, targetCap));
        suggestions.push(
          `Clamp stack from ${nLayers}L to ${recL}L to save ~${round1(
            (nLayers - recL) * FOAM_PER_STEP_MIN
          ).toFixed(1)}m foam stacking + cut cycles.`
        );
      }
      const sharedMats = Math.max(2, Math.floor((Math.max(MIN_LAYERS, nLayers) + 1) / 2));
      if (nMats > sharedMats) {
        suggestions.push(
          `Consolidate ${nMats} mats to ${sharedMats} shared Colorplan mats (~${round1(
            (nMats - sharedMats) * MAT_HANDLING_MIN
          ).toFixed(1)}m unload savings).`
        );
      }
      if (!suggestions.length) {
        suggestions.push(
          `Step Evening Clock up from ${cap}m to ${cap <= 30 ? "45 MIN" : "60 MIN"} for this ${nLayers}-layer build.`
        );
      }
    }

    return {
      setup_packaway_min: setupPackawayMin,
      machine_cut_and_mat_min: machineCutAndMatMin,
      foam_assembly_min: foamAssemblyMin,
      total_evening_min: totalEveningMin,
      budget_min: cap,
      fits_budget: fitsBudget,
      headroom_min: headroomMin,
      suggestions,
    };
  }

  function ensureStylesInjected() {
    if (typeof document === "undefined") return;
    if (document.getElementById(STYLE_ELEMENT_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ELEMENT_ID;
    style.textContent = `
      .vc-ergo-card {
        background: var(--paper-card, #ffffff);
        border: 1px solid var(--paper-border, #ddd6c7);
        border-radius: var(--radius-md, 10px);
        padding: 12px 13px;
        box-shadow: var(--shadow-paper, 0 2px 8px rgba(29, 27, 24, 0.06));
        display: flex;
        flex-direction: column;
        gap: 10px;
        color: var(--ink-primary, #1d1b18);
      }
      .vc-ergo-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        flex-wrap: wrap;
        border-bottom: 1px solid var(--paper-border, #ddd6c7);
        padding-bottom: 8px;
      }
      .vc-ergo-kicker {
        font-family: var(--font-sans, sans-serif);
        font-size: 12px;
        font-weight: 700;
        color: var(--ink-primary, #1d1b18);
      }
      .vc-ergo-stamp {
        font-family: var(--font-mono, monospace);
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.03em;
        font-variant-numeric: tabular-nums;
        padding: 2px 8px;
        border-radius: var(--radius-pill, 999px);
        border: 1px solid var(--pine-border, rgba(31, 110, 78, 0.32));
        background: var(--pine-soft, #e4f2ec);
        color: var(--pine, #1f6e4e);
      }
      .vc-ergo-stamp--warn {
        border-color: var(--brass-border, rgba(176, 118, 22, 0.34));
        background: var(--brass-soft, #faf0d8);
        color: var(--brass-ink, #6d4809);
      }
      .vc-ergo-stamp--signal {
        border-color: var(--vc-signal-border, rgba(199, 73, 46, 0.34));
        background: var(--vc-signal-soft, rgba(199, 73, 46, 0.10));
        color: var(--vc-signal, #c7492e);
      }
      .vc-ergo-section-lbl {
        font-family: var(--font-sans, sans-serif);
        font-size: 11px;
        font-weight: 600;
        color: var(--ink-secondary, #585248);
        margin-bottom: 5px;
      }
      .vc-ergo-rocker,
      .vc-ergo-clock {
        display: grid;
        gap: 4px;
        background: var(--paper-elevated, #efeae0);
        border: 1px solid var(--paper-border, #ddd6c7);
        border-radius: var(--radius-sm, 6px);
        padding: 3px;
      }
      .vc-ergo-rocker {
        grid-template-columns: minmax(0, 1fr) minmax(0, 1.45fr);
      }
      .vc-ergo-clock {
        grid-template-columns: repeat(4, minmax(0, 1fr));
      }
      .vc-ergo-detent {
        appearance: none;
        border: 1px solid transparent;
        border-radius: 4px;
        background: transparent;
        color: var(--ink-secondary, #585248);
        font-family: var(--font-sans, sans-serif);
        font-size: 10.5px;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        padding: 6px 7px;
        cursor: pointer;
        text-align: center;
        line-height: 1.25;
        transition: background 0.12s ease, color 0.12s ease, border-color 0.12s ease;
      }
      .vc-ergo-detent:hover {
        background: var(--paper-card, #ffffff);
        color: var(--ink-primary, #1d1b18);
      }
      .vc-ergo-detent.is-active {
        background: var(--paper-card, #ffffff);
        color: var(--ink-primary, #1d1b18);
        border-color: var(--paper-border-strong, #b8af9e);
        box-shadow: var(--shadow-paper, 0 2px 8px rgba(29, 27, 24, 0.06));
      }
      .vc-ergo-detent--gentle.is-active {
        background: var(--vc-signal-soft, rgba(199, 73, 46, 0.10));
        border-color: var(--vc-signal-border, rgba(199, 73, 46, 0.34));
        color: var(--vc-signal, #c7492e);
      }
      .vc-ergo-meter-wrap {
        display: flex;
        flex-direction: column;
        gap: 6px;
        padding: 9px 10px;
        background: var(--paper-surface, #fcfbf8);
        border: 1px solid var(--paper-border, #ddd6c7);
        border-radius: var(--radius-sm, 6px);
      }
      .vc-ergo-meter-top {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 8px;
        font-family: var(--font-mono, monospace);
        font-size: 10.5px;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
      }
      .vc-ergo-bar-track {
        position: relative;
        height: 12px;
        display: flex;
        width: 100%;
        background: var(--paper-elevated, #efeae0);
        border: 1px solid var(--paper-border, #ddd6c7);
        border-radius: var(--radius-pill, 999px);
        overflow: hidden;
      }
      .vc-ergo-bar-seg {
        height: 100%;
        transition: width 140ms ease;
      }
      .vc-ergo-bar-seg--setup {
        background: var(--brass, #b07616);
      }
      .vc-ergo-bar-seg--cut {
        background: var(--pine, #1f6e4e);
      }
      .vc-ergo-bar-seg--foam {
        background: var(--vc-signal, #c7492e);
      }
      .vc-ergo-cap-line {
        position: absolute;
        top: 0;
        bottom: 0;
        width: 2px;
        background: var(--ink-primary, #1d1b18);
        pointer-events: none;
      }
      .vc-ergo-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        font-family: var(--font-mono, monospace);
        font-size: 9.5px;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        color: var(--ink-secondary, #585248);
      }
      .vc-ergo-pip {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 4px;
        vertical-align: middle;
      }
      .vc-ergo-swap-box {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        flex-wrap: wrap;
        padding: 8px 10px;
        border-radius: var(--radius-sm, 6px);
        border: 1px solid var(--brass-border, rgba(176, 118, 22, 0.34));
        background: var(--brass-soft, #faf0d8);
      }
      .vc-ergo-swap-text {
        font-family: var(--font-mono, monospace);
        font-size: 10px;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: var(--ink-primary, #1d1b18);
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
      }
      .vc-ergo-chip {
        display: inline-block;
        width: 11px;
        height: 11px;
        border-radius: 50%;
        border: 1px solid var(--hairline-ink, rgba(29, 27, 24, 0.16));
        vertical-align: middle;
      }
      .vc-ergo-swap-btn {
        appearance: none;
        border: 1px solid var(--vc-signal, #c7492e);
        border-radius: var(--radius-sm, 6px);
        background: var(--vc-signal, #c7492e);
        color: var(--vc-on-signal, #ffffff);
        font-family: var(--font-sans, sans-serif);
        font-size: 11px;
        font-weight: 700;
        padding: 5px 10px;
        cursor: pointer;
      }
      .vc-ergo-swap-btn:hover {
        background: var(--vc-signal-hover, #af3b22);
      }
      .vc-ergo-rituals {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 5px;
      }
      .vc-ergo-ritual-tag {
        font-family: var(--font-sans, sans-serif);
        font-size: 10px;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        padding: 5px 7px;
        border-radius: var(--radius-sm, 6px);
        border: 1px solid var(--paper-border, #ddd6c7);
        background: var(--paper-surface, #fcfbf8);
        color: var(--ink-secondary, #585248);
        display: flex;
        justify-content: space-between;
        gap: 4px;
      }
      .vc-ergo-suggest-list {
        margin: 2px 0 0;
        padding-left: 15px;
        font-family: var(--font-sans, sans-serif);
        font-size: 11px;
        line-height: 1.35;
        color: var(--vc-signal, #c7492e);
      }
    `;
    document.head.appendChild(style);
  }

  function resolveContainer(target) {
    if (!target) return null;
    if (typeof target === "string" && typeof document !== "undefined") {
      return document.querySelector(target);
    }
    return typeof target === "object" && target.nodeType === 1 ? target : null;
  }

  function deriveSwatchesFromContext(spec, project) {
    if (project && Array.isArray(project.swatches) && project.swatches.length) {
      const overrides = (spec && spec.layer_color_overrides) || {};
      return project.swatches.map((sw, idx) => {
        const lIdx = typeof sw.layer_idx === "number" ? sw.layer_idx : idx;
        const ovHex = overrides[lIdx] || overrides[String(lIdx)];
        return ovHex
          ? Object.assign({}, sw, { swatch_hex: normalizeHex(ovHex) })
          : sw;
      });
    }
    if (spec && Array.isArray(spec.custom_palette) && spec.custom_palette.length) {
      return spec.custom_palette.map((hx, idx) => ({
        layer_idx: idx,
        swatch_name: hx,
        swatch_hex: normalizeHex(hx),
      }));
    }
    return [
      { layer_idx: 0, swatch_name: "Midnight Navy", swatch_hex: "#1B2A4A" },
      { layer_idx: 1, swatch_name: "Warm Ivory", swatch_hex: "#F6F1E3" },
      { layer_idx: 2, swatch_name: "Forest Pine", swatch_hex: "#1B432C" },
      { layer_idx: 3, swatch_name: "Buttercream", swatch_hex: "#F7E49C" },
      { layer_idx: 4, swatch_name: "Crimson", swatch_hex: "#C8232C" },
      { layer_idx: 5, swatch_name: "Cream Parchment", swatch_hex: "#EFE3C8" },
    ];
  }

  function renderErgonomicsAndTimePanel(containerOrSelector, options) {
    const host = resolveContainer(containerOrSelector);
    if (!host) return null;
    ensureStylesInjected();

    const opts = options || {};
    const bridge = opts.bridge || (typeof opts.getDraftSpec === "function" ? opts : null);
    const spec =
      opts.spec ||
      (bridge && typeof bridge.getDraftSpec === "function" && bridge.getDraftSpec()) ||
      {};
    const project =
      opts.project ||
      (bridge && typeof bridge.getCurrentProject === "function" && bridge.getCurrentProject()) ||
      null;
    const swatchCatalog =
      opts.swatchCatalog ||
      (bridge && typeof bridge.getSwatchCatalog === "function" && bridge.getSwatchCatalog()) ||
      BUILTIN_COLORPLAN_ANCHORS;

    const preset =
      String(spec.ergonomic_preset || "standard")
        .trim()
        .toLowerCase()
        .replace(/-/g, "_") === "gentle_hands"
        ? "gentle_hands"
        : "standard";
    const budgetMin =
      spec.time_budget_min === 30 || spec.time_budget_min === 45 || spec.time_budget_min === 60
        ? spec.time_budget_min
        : null;

    const activeSwatches = opts.swatches || deriveSwatchesFromContext(spec, project);
    const estLayers =
      (project && Number(project.layers)) ||
      Number(spec.max_layers) ||
      activeSwatches.length ||
      8;
    const estMats =
      (project && Number(project.mats)) ||
      Math.max(2, Math.min(estLayers, Math.ceil(estLayers * 0.75)));
    const estCutMin =
      project && typeof project.est_cut_min === "number" && project.est_cut_min > 0
        ? project.est_cut_min
        : round1(estLayers * 1.15);
    const mpLayers =
      project && Array.isArray(project.multipiece_layers)
        ? project.multipiece_layers.length
        : spec.allow_multipiece_applique && preset !== "gentle_hands"
          ? 1
          : 0;

    const ergo =
      opts.ergonomics ||
      evaluateGentleHandsErgonomics(activeSwatches, {
        preset,
        minNeckMm: preset === "gentle_hands" ? GENTLE_HANDS_MIN_NECK_MM : 1.25,
        multipieceCount: mpLayers,
        swatchCatalog,
      });

    const timeReport =
      opts.timeBudget ||
      computeKitchenTableTimeBudget(estCutMin, estLayers, estMats, budgetMin, mpLayers);

    function emitSpecPatch(patch, dirtyKey) {
      if (typeof opts.onPatchSpec === "function") {
        opts.onPatchSpec(patch, dirtyKey);
      } else if (bridge && typeof bridge.patchDraftSpec === "function") {
        bridge.patchDraftSpec(patch, dirtyKey);
      } else {
        Object.assign(spec, patch);
      }
      renderErgonomicsAndTimePanel(host, Object.assign({}, opts, { spec: Object.assign({}, spec, patch), ergonomics: null, timeBudget: null }));
    }

    host.innerHTML = "";
    const card = document.createElement("section");
    card.className = "vc-ergo-card";
    card.setAttribute("aria-label", "Gentle-Hands Accessibility and Kitchen-Table Time Budget");

    // 1. Header + Ergonomic Score Stamp
    const head = document.createElement("div");
    head.className = "vc-ergo-head";
    const kicker = document.createElement("span");
    kicker.className = "vc-ergo-kicker";
    kicker.textContent = "Comfort Mode & Evening Time Budget";

    const stamp = document.createElement("span");
    const score = Number(ergo.ergonomic_score || 0);
    const stampTone =
      score >= 85 ? "" : score >= 65 ? " vc-ergo-stamp--warn" : " vc-ergo-stamp--signal";
    stamp.className = `vc-ergo-stamp${stampTone}`;
    stamp.textContent = `ERGONOMIC SCORE · ${score}/100`;
    head.appendChild(kicker);
    head.appendChild(stamp);
    card.appendChild(head);

    // 2. Detented Rocker: STANDARD PRECISION vs GENTLE HANDS
    const rockerGroup = document.createElement("div");
    const rockerLbl = document.createElement("div");
    rockerLbl.className = "vc-ergo-section-lbl";
    rockerLbl.textContent = "Hand & Vision Comfort";
    const rocker = document.createElement("div");
    rocker.className = "vc-ergo-rocker";
    rocker.setAttribute("role", "radiogroup");

    [
      { id: "standard", label: "STANDARD PRECISION" },
      { id: "gentle_hands", label: "GENTLE HANDS (≥1.6mm · 1-Piece · High Contrast)" },
    ].forEach((opt) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `vc-ergo-detent${opt.id === "gentle_hands" ? " vc-ergo-detent--gentle" : ""}${preset === opt.id ? " is-active" : ""}`;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", preset === opt.id ? "true" : "false");
      btn.dataset.ergonomicPreset = opt.id;
      btn.textContent = opt.label;
      btn.addEventListener("click", () => {
        const curMax = Number(spec.max_layers) || 10;
        const tbCap = budgetMin ? TIME_BUDGET_LAYER_CAPS[budgetMin] : 16;
        const patch = { ergonomic_preset: opt.id };
        if (opt.id === "gentle_hands") {
          patch.allow_multipiece_applique = false;
          patch.lettering_mode = "stencil_cutout";
          patch.max_layers = Math.max(MIN_LAYERS, Math.min(curMax, GENTLE_HANDS_MAX_LAYERS, tbCap));
        }
        if (typeof opts.onPresetChange === "function") opts.onPresetChange(opt.id, patch);
        emitSpecPatch(patch, "ergonomic_preset");
      });
      rocker.appendChild(btn);
    });
    rockerGroup.appendChild(rockerLbl);
    rockerGroup.appendChild(rocker);
    card.appendChild(rockerGroup);

    // 3. Segmented Evening Clock: NO CAP | 30 MIN | 45 MIN | 60 MIN
    const clockGroup = document.createElement("div");
    const clockLbl = document.createElement("div");
    clockLbl.className = "vc-ergo-section-lbl";
    clockLbl.textContent = "Evening Session Target";
    const clock = document.createElement("div");
    clock.className = "vc-ergo-clock";
    clock.setAttribute("role", "radiogroup");

    [
      { val: null, label: "NO CAP" },
      { val: 30, label: "30 MIN" },
      { val: 45, label: "45 MIN" },
      { val: 60, label: "60 MIN" },
    ].forEach((tier) => {
      const active = budgetMin === tier.val;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `vc-ergo-detent${active ? " is-active" : ""}`;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", active ? "true" : "false");
      btn.dataset.timeBudget = tier.val === null ? "none" : String(tier.val);
      btn.textContent = tier.label;
      btn.addEventListener("click", () => {
        const curMax = Number(spec.max_layers) || 10;
        const patch = { time_budget_min: tier.val };
        if (tier.val !== null && TIME_BUDGET_LAYER_CAPS[tier.val]) {
          let nextMax = Math.min(curMax, TIME_BUDGET_LAYER_CAPS[tier.val]);
          if (preset === "gentle_hands") nextMax = Math.min(nextMax, GENTLE_HANDS_MAX_LAYERS);
          patch.max_layers = Math.max(MIN_LAYERS, nextMax);
        }
        if (typeof opts.onTimeBudgetChange === "function") opts.onTimeBudgetChange(tier.val, patch);
        emitSpecPatch(patch, "time_budget_min");
      });
      clock.appendChild(btn);
    });
    clockGroup.appendChild(clockLbl);
    clockGroup.appendChild(clock);
    card.appendChild(clockGroup);

    // 4. Stacked Horizontal Swiss Bar Meter
    const meterWrap = document.createElement("div");
    meterWrap.className = "vc-ergo-meter-wrap";

    const meterTop = document.createElement("div");
    meterTop.className = "vc-ergo-meter-top";
    const totalSpan = document.createElement("span");
    totalSpan.textContent = `TOTAL EVENING · ${timeReport.total_evening_min.toFixed(1)}M`;
    const headroomSpan = document.createElement("span");
    if (timeReport.budget_min === null) {
      headroomSpan.textContent = `CAP · OPEN (${estLayers}L / ${estMats} MATS)`;
      headroomSpan.style.color = "var(--ink-muted, #6f685d)";
    } else if (timeReport.fits_budget) {
      headroomSpan.textContent = `+${Math.abs(timeReport.headroom_min).toFixed(1)}M HEADROOM (≤${timeReport.budget_min}M)`;
      headroomSpan.style.color = "var(--pine, #0d6e49)";
    } else {
      headroomSpan.textContent = `+${Math.abs(timeReport.headroom_min).toFixed(1)}M OVER ${timeReport.budget_min}M CAP`;
      headroomSpan.style.color = "var(--vc-signal, #e03400)";
    }
    meterTop.appendChild(totalSpan);
    meterTop.appendChild(headroomSpan);

    const scaleMax = Math.max(
      timeReport.total_evening_min,
      timeReport.budget_min || 0,
      30
    );
    const track = document.createElement("div");
    track.className = "vc-ergo-bar-track";

    const segSetup = document.createElement("div");
    segSetup.className = "vc-ergo-bar-seg vc-ergo-bar-seg--setup";
    segSetup.style.width = `${clamp((timeReport.setup_packaway_min / scaleMax) * 100, 2, 100).toFixed(2)}%`;
    segSetup.title = `Setup & Pack-away: ${timeReport.setup_packaway_min.toFixed(1)} min`;

    const segCut = document.createElement("div");
    segCut.className = "vc-ergo-bar-seg vc-ergo-bar-seg--cut";
    segCut.style.width = `${clamp((timeReport.machine_cut_and_mat_min / scaleMax) * 100, 2, 100).toFixed(2)}%`;
    segCut.title = `Joy Xtra Cut & Mats: ${timeReport.machine_cut_and_mat_min.toFixed(1)} min`;

    const segFoam = document.createElement("div");
    segFoam.className = "vc-ergo-bar-seg vc-ergo-bar-seg--foam";
    segFoam.style.width = `${clamp((timeReport.foam_assembly_min / scaleMax) * 100, 2, 100).toFixed(2)}%`;
    segFoam.title = `Foam Stack Assembly: ${timeReport.foam_assembly_min.toFixed(1)} min`;

    track.appendChild(segSetup);
    track.appendChild(segCut);
    track.appendChild(segFoam);

    if (timeReport.budget_min !== null) {
      const capTick = document.createElement("div");
      capTick.className = "vc-ergo-cap-line";
      capTick.style.left = `${clamp((timeReport.budget_min / scaleMax) * 100, 0, 99.5).toFixed(2)}%`;
      capTick.title = `Evening Cap: ${timeReport.budget_min} min`;
      track.appendChild(capTick);
    }

    const legend = document.createElement("div");
    legend.className = "vc-ergo-legend";
    [
      { label: `SETUP ${timeReport.setup_packaway_min.toFixed(1)}M`, color: "var(--brass, #b87d14)" },
      { label: `JOY XTRA CUT ${timeReport.machine_cut_and_mat_min.toFixed(1)}M`, color: "var(--pine, #0d6e49)" },
      { label: `FOAM STACK ${timeReport.foam_assembly_min.toFixed(1)}M`, color: "var(--vc-signal, #e03400)" },
    ].forEach((row) => {
      const item = document.createElement("span");
      const pip = document.createElement("span");
      pip.className = "vc-ergo-pip";
      pip.style.background = row.color;
      item.appendChild(pip);
      item.appendChild(document.createTextNode(row.label));
      legend.appendChild(item);
    });

    meterWrap.appendChild(meterTop);
    meterWrap.appendChild(track);
    meterWrap.appendChild(legend);

    if (Array.isArray(timeReport.suggestions) && timeReport.suggestions.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "vc-ergo-suggest-list";
      timeReport.suggestions.forEach((msg) => {
        const li = document.createElement("li");
        li.textContent = msg;
        ul.appendChild(li);
      });
      meterWrap.appendChild(ul);
    }
    card.appendChild(meterWrap);

    // 5. 1-Click High-Contrast Colorplan Swap Recommendation (or Contrast Pass Notice)
    const swaps = Array.isArray(ergo.swap_recommendations) ? ergo.swap_recommendations : [];
    if (swaps.length > 0) {
      const first = swaps[0];
      const swapBox = document.createElement("div");
      swapBox.className = "vc-ergo-swap-box";

      const txt = document.createElement("div");
      txt.className = "vc-ergo-swap-text";
      const chipFrom = document.createElement("span");
      chipFrom.className = "vc-ergo-chip";
      chipFrom.style.background = first.from_hex;
      const chipTo = document.createElement("span");
      chipTo.className = "vc-ergo-chip";
      chipTo.style.background = first.recommended_hex;

      txt.appendChild(
        document.createTextNode(
          `LOW ΔL* (${Number(first.previous_delta_l_star).toFixed(1)} < 15) · L${first.layer_idx} `
        )
      );
      txt.appendChild(chipFrom);
      txt.appendChild(document.createTextNode(` → `));
      txt.appendChild(chipTo);
      txt.appendChild(
        document.createTextNode(
          ` ${first.recommended_name} (ΔL* ${Number(first.projected_delta_l_star).toFixed(1)})`
        )
      );

      const swapBtn = document.createElement("button");
      swapBtn.type = "button";
      swapBtn.className = "vc-ergo-swap-btn";
      swapBtn.textContent =
        swaps.length > 1
          ? `1-CLICK SWAP (${swaps.length} LAYERS)`
          : `1-CLICK SWAP L${first.layer_idx}`;
      swapBtn.addEventListener("click", () => {
        if (typeof opts.onApplyContrastSwap === "function") {
          opts.onApplyContrastSwap(swaps, ergo.recommended_layer_color_overrides);
          return;
        }
        if (
          project &&
          swaps.length === 1 &&
          bridge &&
          typeof bridge.quickRecolorLayer === "function"
        ) {
          bridge.quickRecolorLayer(first.layer_idx, first.recommended_hex);
          return;
        }
        const merged = Object.assign(
          {},
          spec.layer_color_overrides || {},
          ergo.recommended_layer_color_overrides || {
            [first.layer_idx]: first.recommended_hex,
          }
        );
        emitSpecPatch({ layer_color_overrides: merged }, "layer_color_overrides");
      });

      swapBox.appendChild(txt);
      swapBox.appendChild(swapBtn);
      card.appendChild(swapBox);
    }

    // 6. Arthritis & Low-Vision Bench Ritual Strip
    const ritualGrid = document.createElement("div");
    ritualGrid.className = "vc-ergo-rituals";
    (ergo.bench_rituals || []).slice(0, 4).forEach((rit) => {
      const tag = document.createElement("div");
      tag.className = "vc-ergo-ritual-tag";
      const tSpan = document.createElement("span");
      tSpan.textContent = rit.title || String(rit);
      const cSpan = document.createElement("span");
      cSpan.textContent = rit.code || (preset === "gentle_hands" ? "ACTIVE" : "READY");
      cSpan.style.color =
        preset === "gentle_hands"
          ? "var(--pine, #0d6e49)"
          : "var(--ink-muted, #6f685d)";
      tag.appendChild(tSpan);
      tag.appendChild(cSpan);
      ritualGrid.appendChild(tag);
    });
    card.appendChild(ritualGrid);

    host.appendChild(card);
    return { ergonomics: ergo, timeBudget: timeReport, element: card };
  }

  function createController(bridge) {
    let mountedHost = null;
    return {
      mount(containerOrSelector) {
        mountedHost = resolveContainer(containerOrSelector);
        if (mountedHost) renderErgonomicsAndTimePanel(mountedHost, { bridge });
      },
      refresh() {
        if (mountedHost) renderErgonomicsAndTimePanel(mountedHost, { bridge });
      },
      render: renderErgonomicsAndTimePanel,
    };
  }

  window.VibeCutSquads = window.VibeCutSquads || {};
  window.VibeCutSquads.ergonomicsTime = {
    renderErgonomicsAndTimePanel,
    createController,
    evaluateGentleHandsErgonomics,
    computeKitchenTableTimeBudget,
    rgbToCieLStar,
    hexToCieLStar,
  };
})();
