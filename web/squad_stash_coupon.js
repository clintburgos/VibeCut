/* VibeCut Squad Alpha — Stash Shield, 20x20 mm Sacrificial Test-Cut Coupon & 8.5x11" US Letter Trim Guide */
(function () {
  "use strict";
  if (typeof window === "undefined") return;

  var STYLE_EL_ID = "vc-squad-stash-coupon-styles";
  var FINISH_MATERIAL_MAP = {
    matte: "Medium Cardstock (80 lb)",
    glitter: "Glitter Cardstock",
    shimmer: "Shimmer Paper / Glitter (Light)",
    metallic_foil: "Foil Poster Board / Metallic",
    vellum: "Vellum"
  };

  function safeStr(val, fallback) {
    if (typeof val === "string") return val;
    if (typeof val === "number" || typeof val === "boolean") return String(val);
    return fallback !== undefined ? fallback : "";
  }

  function escapeHtml(val) {
    return safeStr(val, "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function finiteNum(val, fallback) {
    if (val === null || val === undefined || typeof val === "object" || typeof val === "boolean") return fallback;
    var n = Number(val);
    return Number.isFinite(n) ? n : fallback;
  }

  function clampNum(val, lo, hi) {
    return Math.max(lo, Math.min(hi, val));
  }

  function sanitizeHex(hex, fallback) {
    var raw = safeStr(hex, "").trim();
    if (/^#[0-9A-Fa-f]{6}$/.test(raw)) return raw.toUpperCase();
    if (/^[0-9A-Fa-f]{6}$/.test(raw)) return "#" + raw.toUpperCase();
    return fallback || "#C8232C";
  }

  function normalizeFinish(raw) {
    var key = safeStr(raw, "matte")
      .trim()
      .toLowerCase()
      .replace(/[\s-]+/g, "_");
    if (key === "glitter" || key === "glittery" || key === "glittered") return "glitter";
    if (key === "shimmer" || key === "sparkle" || key === "pearl" || key === "iridescent") return "shimmer";
    if (key === "metallic_foil" || key === "metallic" || key === "foil" || key === "chrome") return "metallic_foil";
    if (key === "vellum" || key === "translucent") return "vellum";
    return "matte";
  }

  function computeEffectiveNeckMm(minNeckMm, finish) {
    var floorMm = finish === "glitter" ? 1.35 : 1.0;
    var req = finiteNum(minNeckMm, 1.15);
    return Math.max(floorMm, Math.min(4.0, req));
  }

  function normalizeGuide(rawGuide) {
    var g = rawGuide && typeof rawGuide === "object" ? rawGuide : {};
    var usW = clampNum(finiteNum(g.us_letter_w_mm, 215.9), 40.0, 1000.0);
    var usH = clampNum(finiteNum(g.us_letter_h_mm, 279.4), 40.0, 1000.0);
    var placedW = clampNum(finiteNum(g.placed_w_mm != null ? g.placed_w_mm : g.card_w_mm, 127.0), 20.0, usW);
    var placedH = clampNum(finiteNum(g.placed_h_mm != null ? g.placed_h_mm : g.card_h_mm, 177.8), 20.0, usH);
    var margin = clampNum(finiteNum(g.roller_margin_mm, 3.175), 0.0, 25.0);
    var trimmedW = clampNum(finiteNum(g.trimmed_sheet_w_mm, 209.55), 30.0, usW);
    var fitsJoy = g.fits_joy_xtra !== false && placedW <= 208.13 + 1e-3 && placedH <= 271.63 + 1e-3;
    var requiresTrim =
      g.requires_guillotine_trim != null
        ? Boolean(g.requires_guillotine_trim)
        : fitsJoy && placedW <= trimmedW - 2 * margin + 1e-3;
    var trimMm = requiresTrim ? clampNum(finiteNum(g.guillotine_trim_mm, 6.35), 0.0, Math.max(0.0, usW - 20.0)) : 0.0;
    var workingW = requiresTrim ? trimmedW : usW;
    var cutMaxX = Math.max(margin, Math.min(margin + 208.13, workingW - margin));
    var cutMaxY = Math.max(margin, Math.min(margin + 271.63, usH - margin));
    var couponSize = clampNum(finiteNum(g.test_coupon_size_mm, 20.0), 5.0, 80.0);

    var rightClear = Math.max(0, cutMaxX - margin - placedW);
    var bottomClear = Math.max(0, cutMaxY - margin - placedH);
    var autoFitsCoupon =
      fitsJoy && ((rightClear >= couponSize + 2.0 && cutMaxY - margin >= couponSize) ||
      (bottomClear >= couponSize + 2.0 && cutMaxX - margin >= couponSize));
    var cp = g.coupon_placement && typeof g.coupon_placement === "object" ? g.coupon_placement : null;
    var couponFits = g.coupon_fits_in_scrap != null ? Boolean(g.coupon_fits_in_scrap) : autoFitsCoupon;
    var couponX = clampNum(
      cp && cp.x_mm != null ? finiteNum(cp.x_mm, cutMaxX - couponSize) : cutMaxX - couponSize,
      0.0,
      Math.max(0.0, usW - couponSize)
    );
    var couponY = clampNum(
      cp && cp.y_mm != null ? finiteNum(cp.y_mm, cutMaxY - couponSize) : cutMaxY - couponSize,
      0.0,
      Math.max(0.0, usH - couponSize)
    );
    var couponZone = cp && cp.zone ? safeStr(cp.zone, "bottom_right_scrap") : couponFits ? "bottom_right_scrap" : "separate_scrap_required";

    var rightStrip = g.right_scrap_strip && typeof g.right_scrap_strip === "object" ? g.right_scrap_strip : null;
    var bottomStrip = g.bottom_scrap_strip && typeof g.bottom_scrap_strip === "object" ? g.bottom_scrap_strip : null;
    var rightGrossMm = Math.max(
      0,
      rightStrip ? finiteNum(rightStrip.width_mm, Math.max(0, workingW - placedW)) : Math.max(0, workingW - placedW)
    );
    var bottomGrossMm = Math.max(
      0,
      bottomStrip ? finiteNum(bottomStrip.height_mm, Math.max(0, usH - placedH)) : Math.max(0, usH - placedH)
    );

    var canNest2Up =
      g.can_nest_2up != null
        ? Boolean(g.can_nest_2up)
        : fitsJoy && ((placedW <= 203.2 && 2 * placedH + 3.0 <= 271.63) || (2 * placedW + 3.0 <= 203.2 && placedH <= 271.63));
    var nestLayout = safeStr(g.nest_2up_layout, "")
      ? safeStr(g.nest_2up_layout, "none")
      : canNest2Up
      ? 2 * placedH + 3.0 <= 271.63
        ? "vertical_1x2"
        : "horizontal_2x1"
      : "none";

    var normLayers = clampNum(Math.round(finiteNum(g.layers, 8)), 1, 999);
    return {
      preset_id: safeStr(g.preset_id, "custom") || "custom",
      us_letter_w_mm: usW,
      us_letter_h_mm: usH,
      trimmed_sheet_w_mm: trimmedW,
      working_sheet_w_mm: workingW,
      working_sheet_h_mm: usH,
      placed_w_mm: placedW,
      placed_h_mm: placedH,
      roller_margin_mm: margin,
      requires_guillotine_trim: requiresTrim,
      guillotine_trim_mm: trimMm,
      guillotine_trim_in: trimMm / 25.4,
      fits_joy_xtra: fitsJoy,
      right_scrap_mm: rightGrossMm,
      right_scrap_in: rightGrossMm / 25.4,
      bottom_scrap_mm: bottomGrossMm,
      bottom_scrap_in: bottomGrossMm / 25.4,
      test_coupon_size_mm: couponSize,
      coupon_fits_in_scrap: couponFits,
      coupon_x_mm: couponX,
      coupon_y_mm: couponY,
      coupon_zone: couponZone,
      can_nest_2up: canNest2Up,
      nest_2up_layout: nestLayout,
      layers: normLayers,
      sheets_required_1up: clampNum(Math.round(finiteNum(g.sheets_required_1up, normLayers)), 1, 999),
      sheets_required_nested: clampNum(Math.round(finiteNum(g.sheets_required_nested, normLayers)), 1, 999),
      sheets_saved_by_2up: clampNum(Math.round(finiteNum(g.sheets_saved_by_2up, 0)), 0, 999),
      trim_instruction: safeStr(
        g.trim_instruction,
        requiresTrim
          ? 'Guillotine 0.25" (6.35 mm) off right 11" long edge (8.50" -> 8.25") to clear Joy Xtra star-wheel rail.'
          : 'Feed untrimmed 8.50 x 11.00" US Letter flush to left guide rail.'
      )
    };
  }

  function ensureStylesInjected() {
    if (typeof document === "undefined" || !document.head) return;
    if (document.getElementById(STYLE_EL_ID)) return;
    var styleEl = document.createElement("style");
    styleEl.id = STYLE_EL_ID;
    styleEl.textContent = [
      ".vc-stash-shield-root {",
      "  font-variant-numeric: tabular-nums;",
      "}",
      ".vc-stash-bridge-pill {",
      "  display: inline-flex;",
      "  align-items: center;",
      "  gap: 6px;",
      "  padding: 3px 8px;",
      "  border-radius: 2px;",
      "  font-family: var(--font-mono);",
      "  font-size: 10px;",
      "  font-weight: 800;",
      "  letter-spacing: 0.05em;",
      "  text-transform: uppercase;",
      "  white-space: nowrap;",
      "  background: var(--pine-soft, #e3f2ec);",
      "  color: var(--pine, #0d6e49);",
      "  border: 1px solid var(--pine-border, rgba(13, 110, 73, 0.34));",
      "}",
      ".vc-stash-bridge-pill--glitter {",
      "  background: var(--brass-soft, #faf0d7);",
      "  color: var(--brass-ink, #754e08);",
      "  border-color: var(--brass-border, rgba(184, 125, 20, 0.38));",
      "}",
      ".vc-stash-grid {",
      "  display: grid;",
      "  grid-template-columns: minmax(156px, 192px) minmax(0, 1fr);",
      "  gap: 12px;",
      "  align-items: stretch;",
      "}",
      "@media (max-width: 520px) {",
      "  .vc-stash-grid { grid-template-columns: 1fr; }",
      "}",
      ".vc-stash-diagram-plate {",
      "  background: var(--paper-card, #ffffff);",
      "  border: 1px solid var(--paper-border-strong, #9c917b);",
      "  border-radius: 2px;",
      "  padding: 8px;",
      "  display: flex;",
      "  align-items: center;",
      "  justify-content: center;",
      "  box-shadow: var(--shadow-paper, 2px 2px 0 rgba(18,18,16,0.12));",
      "}",
      ".vc-stash-diagram-plate svg {",
      "  width: 100%;",
      "  height: auto;",
      "  max-height: 236px;",
      "  display: block;",
      "}",
      ".vc-stash-specs {",
      "  display: flex;",
      "  flex-direction: column;",
      "  gap: 7px;",
      "  justify-content: space-between;",
      "}",
      ".vc-stash-spec-row {",
      "  background: var(--paper-card, #ffffff);",
      "  border: 1px solid var(--paper-border, #d4cab6);",
      "  border-left: 3px solid var(--paper-border-strong, #9c917b);",
      "  border-radius: 2px;",
      "  padding: 6px 9px;",
      "}",
      ".vc-stash-spec-row--signal {",
      "  border-left-color: var(--vc-signal, #e03400);",
      "}",
      ".vc-stash-spec-row--pine {",
      "  border-left-color: var(--pine, #0d6e49);",
      "}",
      ".vc-stash-spec-row--brass {",
      "  border-left-color: var(--brass, #b87d14);",
      "}",
      ".vc-stash-kicker {",
      "  font-family: var(--font-mono);",
      "  font-size: 9.5px;",
      "  font-weight: 800;",
      "  letter-spacing: 0.06em;",
      "  text-transform: uppercase;",
      "  color: var(--ink-muted, #6f685d);",
      "  margin-bottom: 2px;",
      "}",
      ".vc-stash-val {",
      "  font-family: var(--font-mono);",
      "  font-size: 11px;",
      "  font-weight: 700;",
      "  color: var(--ink-primary, #121210);",
      "  line-height: 1.35;",
      "}",
      ".vc-stash-sub {",
      "  font-family: var(--font-mono);",
      "  font-size: 9.8px;",
      "  color: var(--ink-secondary, #433f39);",
      "  margin-top: 2px;",
      "  line-height: 1.35;",
      "}",
      ".vc-stash-swatch-dot {",
      "  display: inline-block;",
      "  width: 10px;",
      "  height: 10px;",
      "  border-radius: 2px;",
      "  border: 1px solid var(--paper-border-strong, #9c917b);",
      "  vertical-align: -1px;",
      "  margin-right: 5px;",
      "}",
      ".vc-stash-actions {",
      "  display: flex;",
      "  flex-wrap: wrap;",
      "  gap: 8px;",
      "  margin-top: 11px;",
      "}",
      ".vc-stash-btn {",
      "  flex: 1 1 160px;",
      "  padding: 8px 11px;",
      "  border-radius: 2px;",
      "  font-family: var(--font-mono);",
      "  font-size: 10.5px;",
      "  font-weight: 800;",
      "  letter-spacing: 0.05em;",
      "  text-transform: uppercase;",
      "  cursor: pointer;",
      "  border: 1px solid var(--paper-border-strong, #9c917b);",
      "  background: var(--paper-card, #ffffff);",
      "  color: var(--ink-primary, #121210);",
      "  box-shadow: var(--shadow-paper, 2px 2px 0 rgba(18,18,16,0.12));",
      "}",
      ".vc-stash-btn--signal {",
      "  background: var(--vc-signal, #e03400);",
      "  border-color: var(--vc-signal, #e03400);",
      "  color: var(--vc-on-signal, #ffffff);",
      "}",
      ".vc-stash-btn:hover {",
      "  filter: brightness(0.97);",
      "}"
    ].join("\n");
    document.head.appendChild(styleEl);
  }

  /**
   * Build an inline Swiss Die-Cut technical diagram SVG of the 8.5x11" US Letter sheet,
   * 0.25" (6.35 mm) right-edge guillotine trim line, placed shadowbox card, and 20x20 mm scrap coupon.
   */
  function buildTrimDiagramSvg(guide) {
    var g = normalizeGuide(guide);
    var scale = 0.72;
    var padL = 22;
    var padT = 24;
    var padR = 26;
    var padB = 22;

    var sheetW = +(g.us_letter_w_mm * scale).toFixed(2);
    var sheetH = +(g.us_letter_h_mm * scale).toFixed(2);
    var vbW = +(padL + sheetW + padR).toFixed(2);
    var vbH = +(padT + sheetH + padB).toFixed(2);

    var trimW = +(g.guillotine_trim_mm * scale).toFixed(2);
    var trimX = +(padL + (g.us_letter_w_mm - g.guillotine_trim_mm) * scale).toFixed(2);

    var cardX = +(padL + g.roller_margin_mm * scale).toFixed(2);
    var cardY = +(padT + g.roller_margin_mm * scale).toFixed(2);
    var cardW = +(g.placed_w_mm * scale).toFixed(2);
    var cardH = +(g.placed_h_mm * scale).toFixed(2);

    var nestSvg = "";
    if (g.can_nest_2up) {
      var n2X = g.nest_2up_layout === "horizontal_2x1" ? +(cardX + (g.placed_w_mm + 3.0) * scale).toFixed(2) : cardX;
      var n2Y = g.nest_2up_layout === "vertical_1x2" ? +(cardY + (g.placed_h_mm + 3.0) * scale).toFixed(2) : cardY;
      nestSvg =
        '<rect x="' + n2X + '" y="' + n2Y + '" width="' + cardW + '" height="' + cardH + '" rx="1.5" ' +
        'fill="var(--pine-soft, #e3f2ec)" fill-opacity="0.55" stroke="var(--pine, #0d6e49)" ' +
        'stroke-width="1" stroke-dasharray="3 2"/>' +
        '<text x="' + +(n2X + cardW * 0.5).toFixed(2) + '" y="' + +(n2Y + cardH * 0.5 + 3).toFixed(2) + '" ' +
        'text-anchor="middle" font-family="var(--font-mono, monospace)" font-size="7.2" font-weight="800" ' +
        'fill="var(--pine, #0d6e49)">2-UP NEST</text>';
    }

    var trimSvg = "";
    if (g.requires_guillotine_trim && trimW > 0) {
      trimSvg =
        '<rect x="' + trimX + '" y="' + padT + '" width="' + trimW + '" height="' + sheetH + '" ' +
        'fill="url(#vcTrimHatch)" stroke="none"/>' +
        '<line x1="' + trimX + '" y1="' + (padT - 5) + '" x2="' + trimX + '" y2="' + +(padT + sheetH + 5).toFixed(2) + '" ' +
        'stroke="var(--vc-signal, #e03400)" stroke-width="1.5" stroke-dasharray="4 2.5"/>' +
        '<text x="' + +(trimX + 10).toFixed(2) + '" y="' + +(padT + sheetH * 0.5).toFixed(2) + '" ' +
        'transform="rotate(90 ' + +(trimX + 10).toFixed(2) + " " + +(padT + sheetH * 0.5).toFixed(2) + ')" ' +
        'text-anchor="middle" font-family="var(--font-mono, monospace)" font-size="7.2" font-weight="800" ' +
        'fill="var(--vc-signal, #e03400)">TRIM 0.25" (6.35 MM)</text>';
    }

    var couponSvg = "";
    if (g.coupon_fits_in_scrap) {
      var cpX = +(padL + g.coupon_x_mm * scale).toFixed(2);
      var cpY = +(padT + g.coupon_y_mm * scale).toFixed(2);
      var cpS = +(g.test_coupon_size_mm * scale).toFixed(2);
      var wW = +(cpS * 0.23).toFixed(2);
      var wH = +(cpS * 0.52).toFixed(2);
      var wY = +(cpY + cpS * 0.24).toFixed(2);
      var w1X = +(cpX + cpS * 0.22).toFixed(2);
      var w2X = +(cpX + cpS * 0.55).toFixed(2);
      var labelX = +(cpX - 3).toFixed(2);
      var labelY = +(cpY + cpS * 0.5 + 2.5).toFixed(2);
      couponSvg =
        '<g class="vc-trim-coupon-zone">' +
        '<rect x="' + cpX + '" y="' + cpY + '" width="' + cpS + '" height="' + cpS + '" rx="1.5" ' +
        'fill="var(--brass-soft, #faf0d7)" stroke="var(--brass, #b87d14)" stroke-width="1.35"/>' +
        '<rect x="' + w1X + '" y="' + wY + '" width="' + wW + '" height="' + wH + '" rx="1" ' +
        'fill="var(--paper-card, #ffffff)" stroke="var(--brass-ink, #754e08)" stroke-width="0.7"/>' +
        '<rect x="' + w2X + '" y="' + wY + '" width="' + wW + '" height="' + wH + '" rx="1" ' +
        'fill="var(--paper-card, #ffffff)" stroke="var(--brass-ink, #754e08)" stroke-width="0.7"/>' +
        '<text x="' + labelX + '" y="' + labelY + '" text-anchor="end" ' +
        'font-family="var(--font-mono, monospace)" font-size="6.8" font-weight="800" ' +
        'fill="var(--brass-ink, #754e08)">20x20 COUPON</text>' +
        "</g>";
    }

    var dimLabel = escapeHtml(g.placed_w_mm.toFixed(1) + " x " + g.placed_h_mm.toFixed(1) + " MM");
    var topHeader = g.requires_guillotine_trim ? '8.50" -> 8.25" (209.6 MM)' : '8.50" US LETTER (215.9 MM)';

    return (
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + vbW + " " + vbH + '" ' +
      'role="img" aria-label="US Letter 8.5 by 11 inch guillotine trim and 20 by 20 millimeter test coupon diagram">' +
      "<defs>" +
      '<pattern id="vcTrimHatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">' +
      '<rect width="5" height="5" fill="var(--vc-signal-soft, #fff0eb)"/>' +
      '<line x1="0" y1="0" x2="0" y2="5" stroke="var(--vc-signal, #e03400)" stroke-width="1.4" stroke-opacity="0.55"/>' +
      "</pattern>" +
      "</defs>" +
      '<text x="' + +(padL + sheetW * 0.5).toFixed(2) + '" y="14" text-anchor="middle" ' +
      'font-family="var(--font-mono, monospace)" font-size="7.6" font-weight="800" ' +
      'fill="var(--ink-secondary, #433f39)">' + escapeHtml(topHeader) + "</text>" +
      '<text x="11" y="' + +(padT + sheetH * 0.5).toFixed(2) + '" ' +
      'transform="rotate(-90 11 ' + +(padT + sheetH * 0.5).toFixed(2) + ')" text-anchor="middle" ' +
      'font-family="var(--font-mono, monospace)" font-size="7.4" font-weight="800" ' +
      'fill="var(--ink-muted, #6f685d)">11.00" (279.4 MM)</text>' +
      '<rect x="' + padL + '" y="' + padT + '" width="' + sheetW + '" height="' + sheetH + '" rx="2" ' +
      'fill="var(--paper-elevated, #f3ede1)" stroke="var(--paper-border-strong, #9c917b)" stroke-width="1.25"/>' +
      trimSvg +
      '<rect x="' + cardX + '" y="' + cardY + '" width="' + cardW + '" height="' + cardH + '" rx="1.5" ' +
      'fill="var(--paper-card, #ffffff)" stroke="var(--ink-primary, #121210)" stroke-width="1.2"/>' +
      '<text x="' + +(cardX + cardW * 0.5).toFixed(2) + '" y="' + +(cardY + cardH * 0.5 - 2).toFixed(2) + '" ' +
      'text-anchor="middle" font-family="var(--font-mono, monospace)" font-size="7.6" font-weight="800" ' +
      'fill="var(--ink-primary, #121210)">SHADOWBOX SHEET</text>' +
      '<text x="' + +(cardX + cardW * 0.5).toFixed(2) + '" y="' + +(cardY + cardH * 0.5 + 8).toFixed(2) + '" ' +
      'text-anchor="middle" font-family="var(--font-mono, monospace)" font-size="6.9" font-weight="700" ' +
      'fill="var(--ink-muted, #6f685d)">' + dimLabel + "</text>" +
      nestSvg +
      couponSvg +
      '<text x="' + +(padL + sheetW * 0.5).toFixed(2) + '" y="' + +(padT + sheetH + 14).toFixed(2) + '" ' +
      'text-anchor="middle" font-family="var(--font-mono, monospace)" font-size="7.1" font-weight="800" ' +
      'fill="var(--pine, #0d6e49)">' +
      (g.coupon_fits_in_scrap ? "FREE OFFCUT SCRAP // 0 EXTRA SHEETS" : "USE BIN SCRAP FOR 20x20 COUPON") +
      "</text>" +
      "</svg>"
    );
  }

  /**
   * Render the Stash Shield workbench card inside containerEl and wire coupon download/preview callbacks.
   */
  function renderStashShieldCard(containerEl, payload, callbacks) {
    if (!containerEl) return null;
    ensureStylesInjected();

    var currentPayload = payload && typeof payload === "object" ? payload : {};
    var cbs = callbacks && typeof callbacks === "object" ? callbacks : {};
    var lastDiagramSvg = "";

    function paint(p) {
      currentPayload = p && typeof p === "object" ? p : {};
      var rawGuide =
        (currentPayload.trim_guide && typeof currentPayload.trim_guide === "object" && currentPayload.trim_guide) ||
        (currentPayload.guide && typeof currentPayload.guide === "object" && currentPayload.guide) ||
        (currentPayload.trimGuide && typeof currentPayload.trimGuide === "object" && currentPayload.trimGuide) ||
        currentPayload;
      var g = normalizeGuide(rawGuide);

      var meta =
        (currentPayload.coupon_meta && typeof currentPayload.coupon_meta === "object" && currentPayload.coupon_meta) ||
        (currentPayload.couponMeta && typeof currentPayload.couponMeta === "object" && currentPayload.couponMeta) ||
        (currentPayload.coupon && typeof currentPayload.coupon === "object" && currentPayload.coupon) ||
        {};
      var finish = normalizeFinish(meta.paper_finish || currentPayload.paper_finish || currentPayload.paperFinish || "matte");
      var reqNeck = meta.effective_neck_mm != null
        ? meta.effective_neck_mm
        : meta.requested_min_neck_mm != null
        ? meta.requested_min_neck_mm
        : currentPayload.min_neck_mm != null
        ? currentPayload.min_neck_mm
        : currentPayload.minNeckMm != null
        ? currentPayload.minNeckMm
        : 1.15;
      var effNeck = computeEffectiveNeckMm(reqNeck, finish);
      var finishUpper = finish.toUpperCase().replace(/_/g, " ");
      var bridgeLabel = safeStr(meta.bridge_label, "") || (effNeck.toFixed(2) + " MM " + finishUpper + " TEST BRIDGE");
      var swatchHex = sanitizeHex(meta.swatch_hex || currentPayload.swatch_hex || currentPayload.swatchHex, "#C8232C");
      var swatchName = safeStr(meta.swatch_name || currentPayload.swatch_name || currentPayload.swatchName, "").trim();
      var baseMaterialSetting =
        safeStr(meta.cricut_material_setting || meta.material_preset || currentPayload.material_preset, "") ||
        FINISH_MATERIAL_MAP[finish] ||
        FINISH_MATERIAL_MAP.matte;
      var materialSetting = swatchName ? baseMaterialSetting + " · " + swatchName : baseMaterialSetting;

      lastDiagramSvg = buildTrimDiagramSvg(g);

      var trimHeadline = g.requires_guillotine_trim
        ? 'TRIM 0.25" (6.35 MM) OFF RIGHT 11" EDGE -> 8.25 x 11.00"'
        : 'FEED UNTRIMMED 8.50 x 11.00" US LETTER FLUSH LEFT';
      var trimSub = g.requires_guillotine_trim
        ? "215.90 -> 209.55 mm anti-buckle clearance past Joy Xtra star-wheel rail"
        : "Wide cut uses full 215.90 mm sheet width; align crisp to left mat guide";

      var scrapHeadline = g.coupon_fits_in_scrap
        ? "20x20 MM COUPON IN FREE SCRAP // ZERO EXTRA SHEETS"
        : "MAIN CARD FILLS SHEET // CUT 20x20 MM ON BIN SCRAP";
      var scrapSub =
        "Offcut margin: " +
        g.right_scrap_mm.toFixed(1) + ' mm (' + g.right_scrap_in.toFixed(2) + '") R / ' +
        g.bottom_scrap_mm.toFixed(1) + ' mm (' + g.bottom_scrap_in.toFixed(2) + '") B';

      var nestHeadline = g.can_nest_2up
        ? '2-UP SHARED-COLOR NESTING READY (8.25 x 11.00")'
        : "1-UP GRAIN-ALIGNED SHEET PER LAYER";
      var nestSub = g.can_nest_2up
        ? g.sheets_saved_by_2up > 0
          ? "Saves " + g.sheets_saved_by_2up + " sheet(s): " + g.sheets_required_nested + " vs " + g.sheets_required_1up + " US Letter sheets"
          : "Two same-color layers nest " + g.nest_2up_layout.replace(/_/g, " ") + " on 1 sheet"
        : g.sheets_required_1up + " US Letter sheet(s) across " + g.layers + " layer(s)";

      var pillClass = "vc-stash-bridge-pill" + (finish === "glitter" ? " vc-stash-bridge-pill--glitter" : "");
      var innerMarkup =
        '<div class="workbench-card-header">' +
        "<div>" +
        "<h3>STASH SHIELD // US LETTER TRIM &amp; 20x20 MM COUPON</h3>" +
        '<p class="field-hint">Guillotine rail-clearance guide + sacrificial corner drag-blade gauge</p>' +
        "</div>" +
        '<span class="' + pillClass + '" data-testid="stash-bridge-readout">' + escapeHtml(bridgeLabel) + "</span>" +
        "</div>" +
        '<div class="vc-stash-grid">' +
        '<div class="vc-stash-diagram-plate" data-testid="stash-trim-diagram">' + lastDiagramSvg + "</div>" +
        '<div class="vc-stash-specs">' +
        '<div class="vc-stash-spec-row vc-stash-spec-row--signal">' +
        '<div class="vc-stash-kicker">01 // GUILLOTINE RAIL GUIDE</div>' +
        '<div class="vc-stash-val">' + escapeHtml(trimHeadline) + "</div>" +
        '<div class="vc-stash-sub">' + escapeHtml(trimSub) + "</div>" +
        "</div>" +
        '<div class="vc-stash-spec-row vc-stash-spec-row--pine">' +
        '<div class="vc-stash-kicker">02 // OFFCUT SCRAP &amp; NESTING</div>' +
        '<div class="vc-stash-val">' + escapeHtml(scrapHeadline) + "</div>" +
        '<div class="vc-stash-sub">' + escapeHtml(scrapSub) + " &bull; " + escapeHtml(nestHeadline) + " (" + escapeHtml(nestSub) + ")</div>" +
        "</div>" +
        '<div class="vc-stash-spec-row vc-stash-spec-row--brass">' +
        '<div class="vc-stash-kicker">03 // SACRIFICIAL COUPON CALIBRATION</div>' +
        '<div class="vc-stash-val"><span class="vc-stash-swatch-dot" style="background:' + escapeHtml(swatchHex) + ';"></span>' +
        escapeHtml(materialSetting) + "</div>" +
        '<div class="vc-stash-sub">Tsuri bridge ' + escapeHtml(effNeck.toFixed(2)) +
        " mm &bull; 4x 90&deg; swivel corners &bull; 2x C1 B&eacute;zier arches</div>" +
        "</div>" +
        "</div>" +
        "</div>" +
        '<div class="vc-stash-actions">' +
        '<button type="button" class="vc-stash-btn vc-stash-btn--signal" data-vc-action="download-coupon-svg">' +
        "DOWNLOAD 20x20 MM COUPON SVG" +
        "</button>" +
        '<button type="button" class="vc-stash-btn" data-vc-action="run-coupon-preview">' +
        "PREVIEW TEST-CUT COUPON" +
        "</button>" +
        "</div>";

      var isCardAlready =
        containerEl.classList && containerEl.classList.contains("workbench-card");
      if (isCardAlready) {
        containerEl.classList.add("vc-stash-shield-root");
        containerEl.innerHTML = innerMarkup;
      } else {
        containerEl.innerHTML =
          '<section class="workbench-card vc-stash-shield-root">' + innerMarkup + "</section>";
      }

      var dlBtn = containerEl.querySelector('[data-vc-action="download-coupon-svg"]');
      if (dlBtn) {
        dlBtn.addEventListener("click", function () {
          if (typeof cbs.onDownloadCouponSvg === "function") {
            cbs.onDownloadCouponSvg({
              finish: finish,
              minNeckMm: effNeck,
              swatchHex: swatchHex,
              bridgeLabel: bridgeLabel,
              guide: g,
              payload: currentPayload
            });
          }
        });
      }

      var prevBtn = containerEl.querySelector('[data-vc-action="run-coupon-preview"]');
      if (prevBtn) {
        prevBtn.addEventListener("click", function () {
          if (typeof cbs.onRunCouponPreview === "function") {
            cbs.onRunCouponPreview({
              finish: finish,
              minNeckMm: effNeck,
              swatchHex: swatchHex,
              bridgeLabel: bridgeLabel,
              guide: g,
              payload: currentPayload
            });
          }
        });
      }
    }

    paint(currentPayload);

    return {
      update: function (nextPayload) {
        paint(nextPayload);
      },
      getDiagramSvg: function () {
        return lastDiagramSvg;
      },
      destroy: function () {
        containerEl.innerHTML = "";
      }
    };
  }

  window.VibeCutSquads = window.VibeCutSquads || {};
  window.VibeCutSquads.stashCoupon = {
    renderStashShieldCard: renderStashShieldCard,
    buildTrimDiagramSvg: buildTrimDiagramSvg
  };
})();
