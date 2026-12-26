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

  function safeStr(val, fallback = "") {
    if (typeof val === "string") return val;
    if (typeof val === "number" || typeof val === "boolean") return String(val);
    return fallback;
  }

  function normalizeHex(hex) {
    const clean = safeStr(hex, "").trim().replace(/^#/, "");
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

  function pickContrastSwap(origHex, prevL, prevHex, nextL, nextHex, catalog, strictCatalogOnly) {
    const [, origA, origB] = hexToCieLab(origHex);
    const pool = strictCatalogOnly
      ? Array.isArray(catalog)
        ? catalog
        : []
      : Array.isArray(catalog) && catalog.length
        ? catalog
        : BUILTIN_COLORPLAN_ANCHORS;
    const forbidden = new Set([
      normalizeHex(origHex),
      normalizeHex(prevHex),
      nextHex ? normalizeHex(nextHex) : "",
    ]);

    let bestDual = null;
    let bestPrev = null;
    for (let i = 0; i < pool.length; i += 1) {
      const item = pool[i];
      if (!item || typeof item !== "object") continue;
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
    if (strictCatalogOnly) return null;
    return prevL < 50.0
      ? { name: "Pure White", hex: "#FFFFFF", lStar: 100.0 }
      : { name: "Midnight Black", hex: "#17191C", lStar: 8.66 };
  }

  function evaluateGentleHandsErgonomics(swatches, opts) {
    const cfg = opts || {};
    const preset =
      safeStr(cfg.preset, "standard")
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
    const mpRaw = Array.isArray(cfg.multipieceCount)
      ? cfg.multipieceCount.length
      : Number(cfg.multipieceCount || 0);
    const mpCount = Number.isFinite(mpRaw) ? Math.max(0, mpRaw) : 0;

    const list = Array.isArray(swatches) ? swatches.filter((s) => s && typeof s === "object") : [];
    const rows = list
      .map((item, pos) => {
        const lIdx =
          typeof item.layer_idx === "number" && Number.isFinite(item.layer_idx) ? item.layer_idx : pos;
        const hx = normalizeHex(
          item.swatch_hex || item.hex || item.color || "#D8CFC0"
        );
        const nm = safeStr(item.swatch_name || item.name, hx) || hx;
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

    const paletteLocked = Boolean(cfg.paletteLocked);
    let candidateCatalog = cfg.swatchCatalog;
    if (paletteLocked) {
      const baseCatalog =
        Array.isArray(cfg.swatchCatalog) && cfg.swatchCatalog.length
          ? cfg.swatchCatalog
          : BUILTIN_COLORPLAN_ANCHORS;
      const nameByHex = {};
      for (let k = 0; k < baseCatalog.length; k += 1) {
        const entry = baseCatalog[k];
        if (entry && typeof entry === "object") {
          nameByHex[normalizeHex(entry.hex || entry.swatch_hex)] = entry.name || entry.swatch_name;
        }
      }
      const rawAllowed = Array.isArray(cfg.allowedPalette)
        ? cfg.allowedPalette.filter((x) => typeof x === "string" && x.trim())
        : [];
      const hexList = rawAllowed.length
        ? rawAllowed.map((x) => normalizeHex(x))
        : layerLuminance.map((r) => r.swatch_hex);
      const seenLocked = new Set();
      candidateCatalog = [];
      for (let k = 0; k < hexList.length; k += 1) {
        const hx = hexList[k];
        if (seenLocked.has(hx)) continue;
        seenLocked.add(hx);
        candidateCatalog.push({ hex: hx, name: nameByHex[hx] || hx });
      }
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
          candidateCatalog,
          paletteLocked
        );
        if (!cand) continue;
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
        border: 1px solid var(--paper-border-strong, #9c917b);
        border-radius: 2px;
        padding: 12px 13px;
        box-shadow: 2px 2px 0 rgba(18, 18, 16, 0.12);
        display: flex;
        flex-direction: column;
        gap: 10px;
        color: var(--ink-primary, #121210);
      }
      .vc-ergo-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        flex-wrap: wrap;
        border-bottom: 1px solid var(--paper-border, #d4cab6);
        padding-bottom: 7px;
      }
      .vc-ergo-kicker {
        font-family: var(--font-mono, monospace);
        font-size: 9.5px;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--ink-secondary, #433f39);
      }
      .vc-ergo-stamp {
        font-family: var(--font-mono, monospace);
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        font-variant-numeric: tabular-nums;
        padding: 2px 7px;
        border-radius: 2px;
        border: 1px solid var(--pine-border, rgba(13, 110, 73, 0.34));
        background: var(--pine-soft, #e3f2ec);
        color: var(--pine, #0d6e49);
      }
      .vc-ergo-stamp--warn {
        border-color: var(--brass-border, rgba(184, 125, 20, 0.38));
        background: var(--brass-soft, #faf0d7);
        color: var(--brass-ink, #754e08);
      }
      .vc-ergo-stamp--signal {
        border-color: var(--vc-signal-border, rgba(224, 52, 0, 0.38));
        background: var(--vc-signal-soft, #fff0eb);
        color: var(--vc-signal, #e03400);
      }
      .vc-ergo-section-lbl {
        font-family: var(--font-mono, monospace);
        font-size: 9px;
        font-weight: 800;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: var(--ink-muted, #6f685d);
        margin-bottom: 4px;
      }
      .vc-ergo-rocker,
      .vc-ergo-clock {
        display: grid;
        gap: 4px;
        background: var(--paper-elevated, #f3ede1);
        border: 1px solid var(--paper-border-strong, #9c917b);
        border-radius: 2px;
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
        border-radius: 2px;
        background: transparent;
        color: var(--ink-secondary, #433f39);
        font-family: var(--font-mono, monospace);
        font-size: 9.5px;
        font-weight: 800;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        font-variant-numeric: tabular-nums;
        padding: 6px 7px;
        cursor: pointer;
        text-align: center;
        line-height: 1.25;
      }
      .vc-ergo-detent:hover {
        background: var(--paper-card, #ffffff);
        border-color: var(--paper-border, #d4cab6);
      }
      .vc-ergo-detent.is-active {
        background: var(--paper-card, #ffffff);
        color: var(--ink-primary, #121210);
        border-color: var(--vc-signal, #e03400);
        box-shadow: 1px 1px 0 var(--vc-caliper-shadow, #141311);
      }
      .vc-ergo-detent--gentle.is-active {
        background: var(--vc-signal-soft, #fff0eb);
        color: var(--vc-signal, #e03400);
      }
      .vc-ergo-meter-wrap {
        display: flex;
        flex-direction: column;
        gap: 5px;
        padding: 8px 9px;
        background: var(--paper-surface, #faf7f0);
        border: 1px solid var(--paper-border, #d4cab6);
        border-radius: 2px;
      }
      .vc-ergo-meter-top {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 8px;
        font-family: var(--font-mono, monospace);
        font-size: 10px;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
      }
      .vc-ergo-bar-track {
        position: relative;
        height: 14px;
        display: flex;
        width: 100%;
        background: var(--paper-elevated, #f3ede1);
        border: 1px solid var(--paper-border-strong, #9c917b);
        border-radius: 2px;
        overflow: hidden;
      }
      .vc-ergo-bar-seg {
        height: 100%;
        transition: width 140ms ease;
      }
      .vc-ergo-bar-seg--setup {
        background: var(--brass, #b87d14);
      }
      .vc-ergo-bar-seg--cut {
        background: var(--pine, #0d6e49);
      }
      .vc-ergo-bar-seg--foam {
        background: var(--vc-signal, #e03400);
      }
      .vc-ergo-cap-line {
        position: absolute;
        top: 0;
        bottom: 0;
        width: 2px;
        background: var(--ink-primary, #121210);
        pointer-events: none;
      }
      .vc-ergo-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        font-family: var(--font-mono, monospace);
        font-size: 9px;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        font-variant-numeric: tabular-nums;
        color: var(--ink-secondary, #433f39);
      }
      .vc-ergo-pip {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 1px;
        margin-right: 4px;
        vertical-align: middle;
      }
      .vc-ergo-swap-box {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        flex-wrap: wrap;
        padding: 7px 9px;
        border-radius: 2px;
        border: 1px solid var(--brass-border, rgba(184, 125, 20, 0.38));
        background: var(--brass-soft, #faf0d7);
      }
      .vc-ergo-swap-text {
        font-family: var(--font-mono, monospace);
        font-size: 9.5px;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: var(--ink-primary, #121210);
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
      }
      .vc-ergo-chip {
        display: inline-block;
        width: 11px;
        height: 11px;
        border-radius: 2px;
        border: 1px solid var(--paper-border-strong, #9c917b);
        vertical-align: middle;
      }
      .vc-ergo-swap-btn {
        appearance: none;
        border: none;
        background: var(--vc-signal, #e03400);
        color: #ffffff;
        font-family: var(--font-mono, monospace);
        font-size: 9.5px;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 5px 10px;
        cursor: pointer;
        clip-path: polygon(0 0, calc(100% - 5px) 0, 100% 5px, 100% 100%, 5px 100%, 0 calc(100% - 5px));
      }
      .vc-ergo-rituals {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 5px;
      }
      .vc-ergo-ritual-tag {
        font-family: var(--font-mono, monospace);
        font-size: 8.8px;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        font-variant-numeric: tabular-nums;
        padding: 4px 6px;
        border-radius: 2px;
        border: 1px solid var(--paper-border, #d4cab6);
        background: var(--paper-surface, #faf7f0);
        color: var(--ink-secondary, #433f39);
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
        color: var(--vc-signal, #e03400);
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
    if (project && Array.isArray(project.swatches)) {
      const validSw = project.swatches.filter((s) => s && typeof s === "object");
      if (validSw.length) {
        const overrides = (spec && spec.layer_color_overrides && typeof spec.layer_color_overrides === "object" && spec.layer_color_overrides) || {};
        return validSw.map((sw, idx) => {
          const lIdx = typeof sw.layer_idx === "number" && Number.isFinite(sw.layer_idx) ? sw.layer_idx : idx;
          const ovHex = overrides[lIdx] || overrides[String(lIdx)];
          return ovHex
            ? Object.assign({}, sw, { swatch_hex: normalizeHex(ovHex) })
            : sw;
        });
      }
    }
    if (spec && Array.isArray(spec.custom_palette)) {
      const validPal = spec.custom_palette.filter((hx) => typeof hx === "string" && hx.trim());
      if (validPal.length) {
        return validPal.map((hx, idx) => ({
          layer_idx: idx,
          swatch_name: safeStr(hx, "#808080"),
          swatch_hex: normalizeHex(hx),
        }));
      }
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
      safeStr(spec.ergonomic_preset, "standard")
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
    const rawProjLayers = project && Number(project.layers);
    const specLayers = Number(spec.max_layers);
    const estLayers =
      rawProjLayers > 0
        ? specLayers > 0 && (preset === "gentle_hands" || budgetMin !== null)
          ? Math.min(rawProjLayers, specLayers)
          : rawProjLayers
        : specLayers || activeSwatches.length || 8;
    const rawProjMats = project && Number(project.mats);
    const estMats =
      rawProjMats > 0
        ? Math.min(rawProjMats, estLayers)
        : Math.max(2, Math.min(estLayers, Math.ceil(estLayers * 0.75)));
    const layerScale =
      rawProjLayers > 0 && estLayers < rawProjLayers ? estLayers / rawProjLayers : 1.0;
    const estCutMin =
      project && typeof project.est_cut_min === "number" && project.est_cut_min > 0
        ? round1(project.est_cut_min * layerScale)
        : round1(estLayers * 1.15);
    const mpLayers =
      preset === "gentle_hands"
        ? project && Array.isArray(project.multipiece_layers) && (!spec || spec.ergonomic_preset !== "gentle_hands")
          ? project.multipiece_layers.length
          : 0
        : project && Array.isArray(project.multipiece_layers)
          ? project.multipiece_layers.length
          : spec.allow_multipiece_applique
            ? 1
            : 0;

    const ergo =
      opts.ergonomics ||
      evaluateGentleHandsErgonomics(activeSwatches, {
        preset,
        minNeckMm: preset === "gentle_hands" ? GENTLE_HANDS_MIN_NECK_MM : 1.25,
        multipieceCount: mpLayers,
        swatchCatalog,
        paletteLocked: Boolean(spec.palette_locked),
        allowedPalette: Array.isArray(spec.custom_palette) ? spec.custom_palette : null,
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
    kicker.textContent = "ACCESSIBILITY & EVENING CLOCK // GENTLE-HANDS + TIME CAP";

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
    rockerLbl.textContent = "HAND & VISION PRESET // DETENTED ROCKER";
    const rocker = document.createElement("div");
    rocker.className = "vc-ergo-rocker";
    rocker.setAttribute("role", "radiogroup");

    [
      { id: "standard", label: "STANDARD PRECISION" },
      { id: "gentle_hands", label: "GENTLE HANDS (≥1.6MM · ZERO-TWEEZER · HIGH ΔL*)" },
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
    clockLbl.textContent = "KITCHEN-TABLE EVENING CLOCK // SESSION BUDGET";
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
      chipFrom.style.background = normalizeHex(first.from_hex);
      const chipTo = document.createElement("span");
      chipTo.className = "vc-ergo-chip";
      chipTo.style.background = normalizeHex(first.recommended_hex);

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
      tSpan.textContent = (rit && typeof rit === "object" ? safeStr(rit.title, "BENCH RITUAL") : safeStr(rit, "BENCH RITUAL")) || "BENCH RITUAL";
      const cSpan = document.createElement("span");
      cSpan.textContent = (rit && typeof rit === "object" && safeStr(rit.code, "")) || (preset === "gentle_hands" ? "ACTIVE" : "READY");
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
