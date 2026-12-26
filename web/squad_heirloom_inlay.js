"use strict";

(function () {
  if (typeof window === "undefined") return;

  var STYLE_EL_ID = "vc-squad-heirloom-inlay-styles";
  var instanceSeq = 0;

  var MOTIF_CATALOG = [
    {
      id: "none",
      shortLabel: "NONE",
      label: "No Personal Inlay",
      story: "Unmodified foreground layer silhouette.",
      bridgeSpec: "BASELINE",
      svgPath: "M 8 52 L 56 52 L 56 58 L 8 58 Z",
    },
    {
      id: "family_dog",
      shortLabel: "DOG",
      label: "Loyal Family Dog",
      story: "Seated companion with perked ear and raised tail welded continuously to the sill.",
      bridgeSpec: ">=1.4MM SILL WELD",
      svgPath:
        "M 8 52 L 20 52 C 15 47 13 39 16 32 C 17 29 20 30 20 33 C 19 38 20 43 23 45 " +
        "C 24 37 28 31 33 28 L 33 20 L 36 12 L 41 18 C 44 18 47 20 48 22 L 53 23 " +
        "C 55 24 55 28 52 29 L 47 30 C 46 36 45 44 45 52 L 56 52 L 56 58 L 8 58 Z",
    },
    {
      id: "sleeping_cat",
      shortLabel: "CAT",
      label: "Sleeping Window Cat",
      story: "Curled resting feline with twin pointed ears anchored broadly along the lower sill.",
      bridgeSpec: ">=1.4MM SILL WELD",
      svgPath:
        "M 8 52 L 13 52 C 11 47 13 41 18 40 C 20 34 27 30 35 32 C 37 32 39 33 40 34 " +
        "L 42 25 L 46 31 L 49 31 L 52 25 L 54 34 C 56 38 55 45 51 52 L 56 52 L 56 58 L 8 58 Z",
    },
    {
      id: "memorial_cardinal",
      shortLabel: "CARDINAL",
      label: "Memorial Cardinal",
      story: "Crested songbird perched on a sturdy bough ligament fused into the foreground sill.",
      bridgeSpec: ">=1.4MM PERCH WELD",
      svgPath:
        "M 8 52 L 24 52 L 25 46 L 15 50 L 13 46 L 23 39 C 23 32 27 26 32 23 L 34 11 " +
        "L 40 19 C 43 20 45 22 46 24 L 52 26 L 46 29 C 46 35 42 40 37 43 L 37 46 " +
        "L 51 45 L 52 49 L 38 50 L 38 52 L 56 52 L 56 58 L 8 58 Z",
    },
    {
      id: "nursery_moon",
      shortLabel: "MOON",
      label: "Nursery Crescent Moon",
      story: "Cradled crescent moon nested inside a cloud plinth anchored cleanly to the sill.",
      bridgeSpec: ">=1.4MM CRADLE WELD",
      svgPath:
        "M 8 52 L 17 52 C 16 47 19 43 24 43 C 20 35 21 23 28 16 C 34 10 43 10 47 13 " +
        "C 48 15 47 17 44 17 C 37 17 31 22 31 30 C 31 37 36 42 43 42 C 47 42 51 45 50 52 " +
        "L 56 52 L 56 58 L 8 58 Z",
    },
    {
      id: "pine_crest",
      shortLabel: "PINE",
      label: "Evergreen Pine Crest",
      story: "Three-tier alpine evergreen silhouette rooted via a broad trunk plinth into the sill.",
      bridgeSpec: ">=1.4MM ROOT WELD",
      svgPath:
        "M 8 52 L 26 52 L 26 45 L 15 45 L 25 34 L 19 34 L 28 23 L 23 23 L 32 10 " +
        "L 41 23 L 36 23 L 45 34 L 39 34 L 49 45 L 38 45 L 38 52 L 56 52 L 56 58 L 8 58 Z",
    },
  ];

  var MOTIF_ALIAS_MAP = {
    none: "none",
    dog: "family_dog",
    family_dog: "family_dog",
    cat: "sleeping_cat",
    sleeping_cat: "sleeping_cat",
    cardinal: "memorial_cardinal",
    memorial_cardinal: "memorial_cardinal",
    moon: "nursery_moon",
    nursery_moon: "nursery_moon",
    pine: "pine_crest",
    pine_crest: "pine_crest",
  };

  function safeStr(val, fallback) {
    if (typeof val === "string") return val;
    if (typeof val === "number" || typeof val === "boolean") return String(val);
    return fallback !== undefined ? fallback : "";
  }

  function escapeXml(str) {
    return safeStr(str, "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function resolveMotif(motifId) {
    var key = safeStr(motifId, "none").trim().toLowerCase();
    var canonical = MOTIF_ALIAS_MAP[key] || "none";
    for (var i = 0; i < MOTIF_CATALOG.length; i += 1) {
      if (MOTIF_CATALOG[i].id === canonical) return MOTIF_CATALOG[i];
    }
    return MOTIF_CATALOG[0];
  }

  function sanitizeDedication(raw) {
    if (raw == null || typeof raw === "object") return "";
    var normalized = safeStr(raw, "")
      .replace(/[\u2018\u2019]/g, "'")
      .replace(/[\u201C\u201D]/g, '"')
      .replace(/[\u2013\u2014]/g, "-")
      .replace(/[\t\r\n]+/g, " ");
    if (typeof normalized.normalize === "function") {
      normalized = normalized.normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
    }
    return normalized.replace(/[^\x20-\x7E]/g, "").slice(0, 48);
  }

  function ensureStylesInjected() {
    if (typeof document === "undefined" || !document.head) return;
    if (document.getElementById(STYLE_EL_ID)) return;
    var cssText = [
      ".vc-heirloom-bay {",
      "  background: var(--paper-card, #ffffff);",
      "  border: 1px solid var(--paper-border-strong, #9c917b);",
      "  border-radius: 2px;",
      "  padding: 12px;",
      "  display: flex;",
      "  flex-direction: column;",
      "  gap: 12px;",
      "  color: var(--ink-primary, #171614);",
      "}",
      ".vc-heirloom-header {",
      "  display: flex;",
      "  align-items: center;",
      "  justify-content: space-between;",
      "  gap: 8px;",
      "  padding-bottom: 8px;",
      "  border-bottom: 1px solid var(--paper-border, #d8d1c3);",
      "}",
      ".vc-heirloom-title {",
      "  margin: 0;",
      "  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);",
      "  font-size: 11px;",
      "  font-weight: 800;",
      "  letter-spacing: 0.08em;",
      "  text-transform: uppercase;",
      "}",
      ".vc-heirloom-badge {",
      "  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);",
      "  font-size: 9.5px;",
      "  font-weight: 800;",
      "  letter-spacing: 0.06em;",
      "  text-transform: uppercase;",
      "  font-variant-numeric: tabular-nums;",
      "  padding: 2px 6px;",
      "  border-radius: 2px;",
      "  border: 1px solid var(--pine-border, rgba(13, 110, 73, 0.34));",
      "  color: var(--pine, #0d6e49);",
      "  background: var(--pine-soft, rgba(13, 110, 73, 0.08));",
      "  white-space: nowrap;",
      "}",
      ".vc-heirloom-section-lbl {",
      "  display: flex;",
      "  align-items: center;",
      "  justify-content: space-between;",
      "  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);",
      "  font-size: 10px;",
      "  font-weight: 700;",
      "  letter-spacing: 0.06em;",
      "  text-transform: uppercase;",
      "  font-variant-numeric: tabular-nums;",
      "  color: var(--ink-secondary, #4a463f);",
      "  margin-bottom: 5px;",
      "}",
      ".vc-heirloom-motif-grid {",
      "  display: grid;",
      "  grid-template-columns: repeat(3, minmax(0, 1fr));",
      "  gap: 6px;",
      "}",
      ".vc-heirloom-motif-tile {",
      "  appearance: none;",
      "  display: flex;",
      "  flex-direction: column;",
      "  align-items: center;",
      "  justify-content: center;",
      "  gap: 4px;",
      "  padding: 7px 4px 6px;",
      "  background: var(--paper-elevated, #f3ede1);",
      "  border: 1px solid var(--paper-border-strong, #9c917b);",
      "  border-radius: 2px;",
      "  cursor: pointer;",
      "  color: var(--ink-primary, #171614);",
      "  transition: background-color 110ms ease, border-color 110ms ease, box-shadow 110ms ease;",
      "}",
      ".vc-heirloom-motif-tile:hover {",
      "  border-color: var(--vc-signal, #e03400);",
      "}",
      ".vc-heirloom-motif-tile:focus-visible {",
      "  outline: 2px solid var(--vc-signal, #e03400);",
      "  outline-offset: 1px;",
      "}",
      ".vc-heirloom-motif-tile.is-active {",
      "  background: var(--paper-card, #ffffff);",
      "  border-color: var(--vc-signal, #e03400);",
      "  box-shadow: inset 0 -2.5px 0 var(--vc-signal, #e03400);",
      "}",
      ".vc-heirloom-motif-tile svg {",
      "  width: 38px;",
      "  height: 38px;",
      "  display: block;",
      "}",
      ".vc-heirloom-motif-code {",
      "  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);",
      "  font-size: 9.5px;",
      "  font-weight: 800;",
      "  letter-spacing: 0.07em;",
      "  text-transform: uppercase;",
      "  font-variant-numeric: tabular-nums;",
      "}",
      ".vc-heirloom-motif-caption {",
      "  margin-top: 5px;",
      "  font-size: 11px;",
      "  line-height: 1.35;",
      "  color: var(--ink-secondary, #4a463f);",
      "  display: flex;",
      "  align-items: baseline;",
      "  justify-content: space-between;",
      "  gap: 8px;",
      "}",
      ".vc-heirloom-motif-weld {",
      "  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);",
      "  font-size: 9.5px;",
      "  font-weight: 800;",
      "  color: var(--pine, #0d6e49);",
      "  font-variant-numeric: tabular-nums;",
      "  white-space: nowrap;",
      "}",
      ".vc-heirloom-input {",
      "  width: 100%;",
      "  box-sizing: border-box;",
      "  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);",
      "  font-size: 11.5px;",
      "  font-weight: 700;",
      "  letter-spacing: 0.05em;",
      "  text-transform: uppercase;",
      "  font-variant-numeric: tabular-nums;",
      "  padding: 7px 9px;",
      "  border-radius: 2px;",
      "  border: 1px solid var(--paper-border-strong, #9c917b);",
      "  background: var(--paper-input, #ffffff);",
      "  color: var(--ink-primary, #171614);",
      "}",
      ".vc-heirloom-input:focus {",
      "  outline: none;",
      "  border-color: var(--vc-signal, #e03400);",
      "  box-shadow: 0 0 0 1px var(--vc-signal, #e03400);",
      "}",
      ".vc-heirloom-toggle-row {",
      "  display: flex;",
      "  align-items: flex-start;",
      "  gap: 8px;",
      "  padding: 8px;",
      "  border: 1px solid var(--paper-border-strong, #9c917b);",
      "  border-radius: 2px;",
      "  background: var(--paper-elevated, #f3ede1);",
      "  cursor: pointer;",
      "}",
      ".vc-heirloom-toggle-row input[type='checkbox'] {",
      "  margin-top: 2px;",
      "  accent-color: var(--vc-signal, #e03400);",
      "}",
      ".vc-heirloom-toggle-copy {",
      "  display: flex;",
      "  flex-direction: column;",
      "  gap: 2px;",
      "  font-size: 11.5px;",
      "  line-height: 1.3;",
      "}",
      ".vc-heirloom-toggle-sub {",
      "  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);",
      "  font-size: 9.5px;",
      "  color: var(--ink-muted, #6f6a60);",
      "  letter-spacing: 0.04em;",
      "  font-variant-numeric: tabular-nums;",
      "}",
      ".vc-heirloom-blueprint {",
      "  border: 1px solid var(--paper-border-strong, #9c917b);",
      "  border-radius: 2px;",
      "  background: var(--paper-elevated, #f3ede1);",
      "  padding: 8px;",
      "  display: flex;",
      "  flex-direction: column;",
      "  gap: 6px;",
      "}",
      ".vc-heirloom-blueprint-svg-wrap svg {",
      "  width: 100%;",
      "  height: auto;",
      "  display: block;",
      "  border-radius: 2px;",
      "}",
      ".vc-heirloom-telemetry {",
      "  display: flex;",
      "  flex-wrap: wrap;",
      "  align-items: center;",
      "  justify-content: space-between;",
      "  gap: 6px;",
      "  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);",
      "  font-size: 9.5px;",
      "  font-weight: 700;",
      "  letter-spacing: 0.05em;",
      "  text-transform: uppercase;",
      "  font-variant-numeric: tabular-nums;",
      "  color: var(--ink-secondary, #4a463f);",
      "}",
    ].join("\n");

    try {
      var styleEl = document.createElement("style");
      styleEl.id = STYLE_EL_ID;
      var nonceNode =
        typeof document.querySelector === "function"
          ? document.querySelector("script[nonce],style[nonce]")
          : null;
      if (nonceNode && nonceNode.nonce) {
        styleEl.setAttribute("nonce", nonceNode.nonce);
      }
      styleEl.textContent = cssText;
      document.head.appendChild(styleEl);
    } catch (_err) {
      // Graceful fallback on strict CSP hosts without inline style allowance.
    }
  }

  function getMotifPreviewSvg(motifId, opts) {
    var motif = resolveMotif(motifId);
    var options = opts || {};
    var isActive = Boolean(options.active);
    var fgFill = isActive ? "var(--vc-signal, #e03400)" : "var(--ink-primary, #171614)";
    var weldStroke = motif.id === "none" ? "none" : "var(--pine, #0d6e49)";

    return [
      '<svg xmlns="http://www.w3.org/2000/svg" width="38" height="38" viewBox="0 0 64 64" role="img" aria-label="' +
        escapeXml(motif.label) +
        '">',
      '  <rect x="3" y="3" width="58" height="58" rx="2" ry="2" fill="var(--paper-card, #ffffff)" stroke="var(--paper-border-strong, #9c917b)" stroke-width="1.5"/>',
      '  <rect x="8" y="8" width="48" height="44" rx="1" ry="1" fill="none" stroke="var(--paper-border, #d8d1c3)" stroke-width="1" stroke-dasharray="2 2"/>',
      '  <path d="' + motif.svgPath + '" fill="' + fgFill + '"/>',
      motif.id !== "none"
        ? '  <line x1="14" y1="52" x2="50" y2="52" stroke="' +
          weldStroke +
          '" stroke-width="1.6" stroke-dasharray="2.5 1.5"/>'
        : "",
      "</svg>",
    ].join("");
  }

  function renderL00BackplateDiagramSvg(state) {
    var st = state || {};
    var ded = sanitizeDedication(st.heirloom_dedication).trim().toUpperCase();
    var hasDed = ded.length > 0;
    var hasPocket = Boolean(st.heirloom_keepsake_pocket);
    var motif = resolveMotif(st.personal_inlay_motif);

    var line1 = ded;
    var line2 = "";
    if (ded.length > 24) {
      var mid = Math.floor(ded.length / 2);
      var splitAt = ded.lastIndexOf(" ", mid + 4);
      if (splitAt < 4) splitAt = mid;
      line1 = ded.slice(0, splitAt).trim();
      line2 = ded.slice(splitAt).trim();
    }

    var slotMarkup = "";
    if (hasPocket) {
      slotMarkup = [
        '  <rect x="64" y="25" width="92" height="104" rx="1.5" ry="1.5" fill="var(--brass-soft, rgba(184, 125, 20, 0.10))" stroke="var(--brass, #b87d14)" stroke-width="1.1" stroke-dasharray="3 2"/>',
        '  <g fill="var(--mat-surface, #123528)" stroke="var(--vc-signal, #e03400)" stroke-width="1.2">',
        '    <rect x="59" y="28" width="22" height="5" rx="2.5" ry="2.5" transform="rotate(-45 70 30.5)"/>',
        '    <rect x="139" y="28" width="22" height="5" rx="2.5" ry="2.5" transform="rotate(45 150 30.5)"/>',
        '    <rect x="139" y="121" width="22" height="5" rx="2.5" ry="2.5" transform="rotate(-45 150 123.5)"/>',
        '    <rect x="59" y="121" width="22" height="5" rx="2.5" ry="2.5" transform="rotate(45 70 123.5)"/>',
        "  </g>",
      ].join("\n");
    }

    var colophonOpacity = hasDed ? "1" : "0.38";
    var penStroke = hasDed ? "var(--ink-primary, #000101)" : "var(--ink-muted, #6f6a60)";
    var displayLine1 = hasDed ? line1 : "DEDICATION PEN IDLE";

    return [
      '<svg xmlns="http://www.w3.org/2000/svg" width="220" height="154" viewBox="0 0 220 154" role="img" aria-label="Live L00 Rear Backplate Colophon and Tuck-Slot Blueprint">',
      '  <rect x="0" y="0" width="220" height="154" rx="2" ry="2" fill="var(--mat-surface, #123528)"/>',
      '  <rect x="26" y="10" width="168" height="134" rx="2" ry="2" fill="var(--paper-card, #ffffff)" stroke="var(--paper-border-strong, #9c917b)" stroke-width="1.6"/>',
      '  <rect x="34" y="18" width="152" height="118" rx="1" ry="1" fill="none" stroke="var(--pine, #0d6e49)" stroke-width="0.8" stroke-dasharray="2.5 2.5" opacity="0.65"/>',
      slotMarkup,
      '  <g opacity="' + colophonOpacity + '">',
      '    <line x1="72" y1="58" x2="148" y2="58" stroke="' + penStroke + '" stroke-width="0.9"/>',
      '    <line x1="76" y1="60.5" x2="144" y2="60.5" stroke="' + penStroke + '" stroke-width="0.65"/>',
      '    <text x="110" y="68.5" text-anchor="middle" fill="' +
        penStroke +
        '" font-family="var(--font-mono, monospace)" font-size="6.2" font-weight="700" letter-spacing="1.1">VIBECUT HEIRLOOM</text>',
      '    <text x="110" y="' +
        (line2 ? "78" : "81") +
        '" text-anchor="middle" fill="' +
        penStroke +
        '" font-family="var(--font-mono, monospace)" font-size="7.2" font-weight="800" letter-spacing="0.6">' +
        escapeXml(displayLine1) +
        "</text>",
      line2
        ? '    <text x="110" y="87" text-anchor="middle" fill="' +
          penStroke +
          '" font-family="var(--font-mono, monospace)" font-size="7.2" font-weight="800" letter-spacing="0.6">' +
          escapeXml(line2) +
          "</text>"
        : "",
      '    <line x1="76" y1="93.5" x2="105" y2="93.5" stroke="' + penStroke + '" stroke-width="0.65"/>',
      '    <polygon points="110,91.8 112.2,93.5 110,95.2 107.8,93.5" fill="none" stroke="' +
        penStroke +
        '" stroke-width="0.75"/>',
      '    <line x1="115" y1="93.5" x2="144" y2="93.5" stroke="' + penStroke + '" stroke-width="0.65"/>',
      '    <line x1="72" y1="96" x2="148" y2="96" stroke="' + penStroke + '" stroke-width="0.9"/>',
      "  </g>",
      '  <text x="31" y="20" fill="var(--ink-muted, #6f6a60)" font-family="var(--font-mono, monospace)" font-size="6.2" font-weight="700">L00 REAR</text>',
      '  <text x="189" y="140" text-anchor="end" fill="var(--pine, #0d6e49)" font-family="var(--font-mono, monospace)" font-size="6.0" font-weight="800">1-PC · ' +
        escapeXml(motif.shortLabel) +
        "</text>",
      "</svg>",
    ].join("\n");
  }

  function normalizeIncomingState(opts) {
    var src = (opts && (opts.spec || opts.state)) || opts || {};
    var motifObj = resolveMotif(
      src.personal_inlay_motif != null ? src.personal_inlay_motif : src.motifId
    );
    var rawDed =
      src.heirloom_dedication != null ? src.heirloom_dedication : src.dedicationText;
    var rawPocket =
      src.heirloom_keepsake_pocket != null
        ? src.heirloom_keepsake_pocket
        : src.keepsakePocket;
    return {
      personal_inlay_motif: motifObj.id,
      heirloom_dedication: sanitizeDedication(rawDed),
      heirloom_keepsake_pocket: Boolean(rawPocket),
    };
  }

  function resolveMountNode(target) {
    if (!target) return null;
    if (typeof target === "string" && typeof document !== "undefined") {
      return document.querySelector(target);
    }
    if (typeof target === "object" && target.nodeType === 1) {
      return target;
    }
    return null;
  }

  function renderHeirloomAndInlayPanel(containerOrOpts, maybeOpts) {
    ensureStylesInjected();

    var mountEl = resolveMountNode(containerOrOpts);
    var opts =
      mountEl || containerOrOpts == null || typeof containerOrOpts === "string"
        ? maybeOpts || {}
        : containerOrOpts;
    if (!mountEl && opts && opts.container) {
      mountEl = resolveMountNode(opts.container);
    }

    instanceSeq += 1;
    var dedInputId = "vc-heirloom-dedication-input-" + instanceSeq;

    var state = normalizeIncomingState(opts);
    var onChange = typeof (opts && opts.onChange) === "function" ? opts.onChange : null;

    var panelEl = document.createElement("section");
    panelEl.className = "drawer-card vc-heirloom-bay";
    panelEl.setAttribute("data-squad", "heirloom-inlay");

    panelEl.innerHTML = [
      '<div class="vc-heirloom-header">',
      '  <h3 class="vc-heirloom-title">Sacred Heirloom &amp; Story Inlay</h3>',
      '  <span class="vc-heirloom-badge" data-role="cert-badge">L00 · 1-PC CERT</span>',
      "</div>",
      '<div class="vc-heirloom-field">',
      '  <div class="vc-heirloom-section-lbl">',
      "    <span>Personal Story Foreground Inlay</span>",
      '    <span data-role="motif-active-code">NONE</span>',
      "  </div>",
      '  <div class="vc-heirloom-motif-grid" role="radiogroup" aria-label="Personal Story Silhouette Motif" data-role="motif-grid"></div>',
      '  <div class="vc-heirloom-motif-caption">',
      '    <span data-role="motif-story"></span>',
      '    <span class="vc-heirloom-motif-weld" data-role="motif-weld"></span>',
      "  </div>",
      "</div>",
      '<div class="vc-heirloom-field">',
      '  <label class="vc-heirloom-section-lbl" for="' + dedInputId + '">',
      "    <span>L00 Backplate Pen Dedication</span>",
      '    <span data-role="dedication-count">00 / 48</span>',
      "  </label>",
      '  <input id="' +
        dedInputId +
        '" class="vc-heirloom-input" type="text" maxlength="48" autocomplete="off" spellcheck="false" placeholder="FOR MAYA - DEC 25 2026" data-role="dedication-input"/>',
      "</div>",
      '<label class="vc-heirloom-toggle-row">',
      '  <input type="checkbox" data-role="pocket-toggle"/>',
      '  <span class="vc-heirloom-toggle-copy">',
      "    <strong>4-Corner Keepsake Note Pocket</strong>",
      '    <span class="vc-heirloom-toggle-sub">4 &times; 45&deg; ROUNDED CAPSULE SLOTS (2.4 &times; 16.0 MM &middot; 64 &times; 84 MM CARD &middot; INNER-FIRST)</span>',
      "  </span>",
      "</label>",
      '<div class="vc-heirloom-blueprint">',
      '  <div class="vc-heirloom-section-lbl">',
      "    <span>L00 Rear Colophon &amp; Tuck-Slot Diagram</span>",
      '    <span data-role="pen-spec">0.40MM JOY PEN</span>',
      "  </div>",
      '  <div class="vc-heirloom-blueprint-svg-wrap" data-role="blueprint-wrap"></div>',
      '  <div class="vc-heirloom-telemetry" data-role="telemetry-strip"></div>',
      "</div>",
    ].join("\n");

    var motifGridEl = panelEl.querySelector('[data-role="motif-grid"]');
    var motifCodeEl = panelEl.querySelector('[data-role="motif-active-code"]');
    var motifStoryEl = panelEl.querySelector('[data-role="motif-story"]');
    var motifWeldEl = panelEl.querySelector('[data-role="motif-weld"]');
    var dedInputEl = panelEl.querySelector('[data-role="dedication-input"]');
    var dedCountEl = panelEl.querySelector('[data-role="dedication-count"]');
    var pocketToggleEl = panelEl.querySelector('[data-role="pocket-toggle"]');
    var blueprintWrapEl = panelEl.querySelector('[data-role="blueprint-wrap"]');
    var telemetryEl = panelEl.querySelector('[data-role="telemetry-strip"]');
    var certBadgeEl = panelEl.querySelector('[data-role="cert-badge"]');

    var tileButtons = [];

    function selectMotifByIndex(nextIdx, focusBtn) {
      var wrapped = ((nextIdx % MOTIF_CATALOG.length) + MOTIF_CATALOG.length) % MOTIF_CATALOG.length;
      var targetMotif = MOTIF_CATALOG[wrapped];
      if (state.personal_inlay_motif !== targetMotif.id) {
        state.personal_inlay_motif = targetMotif.id;
        syncView(false);
        emitChange({ personal_inlay_motif: state.personal_inlay_motif });
      }
      if (
        focusBtn &&
        tileButtons[wrapped] &&
        typeof tileButtons[wrapped].btn.focus === "function" &&
        !(
          typeof window !== "undefined" &&
          window.origin === "null" &&
          typeof navigator !== "undefined" &&
          navigator.userActivation &&
          !navigator.userActivation.isActive
        )
      ) {
        tileButtons[wrapped].btn.focus();
      }
    }

    for (var i = 0; i < MOTIF_CATALOG.length; i += 1) {
      (function (idx, motif) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "vc-heirloom-motif-tile";
        btn.setAttribute("data-motif-id", motif.id);
        btn.setAttribute("role", "radio");
        btn.setAttribute("aria-label", motif.label);
        btn.addEventListener("click", function () {
          selectMotifByIndex(idx, false);
        });
        btn.addEventListener("keydown", function (ev) {
          var key = ev && ev.key;
          if (key === "ArrowRight" || key === "ArrowDown") {
            if (typeof ev.preventDefault === "function") ev.preventDefault();
            selectMotifByIndex(idx + 1, true);
          } else if (key === "ArrowLeft" || key === "ArrowUp") {
            if (typeof ev.preventDefault === "function") ev.preventDefault();
            selectMotifByIndex(idx - 1, true);
          }
        });
        motifGridEl.appendChild(btn);
        tileButtons.push({ motif: motif, btn: btn });
      })(i, MOTIF_CATALOG[i]);
    }

    function emitChange(patch) {
      var trimmedDed = state.heirloom_dedication.trim();
      var snapshot = {
        personal_inlay_motif: state.personal_inlay_motif,
        heirloom_dedication: trimmedDed ? trimmedDed.toUpperCase() : null,
        heirloom_keepsake_pocket: Boolean(state.heirloom_keepsake_pocket),
      };
      if (onChange) {
        onChange(patch, snapshot);
      }
      if (typeof CustomEvent === "function") {
        panelEl.dispatchEvent(
          new CustomEvent("vibecut:heirloom-inlay-change", {
            bubbles: true,
            detail: { patch: patch, state: snapshot },
          })
        );
      }
    }

    function syncView(syncInputValue) {
      var activeMotif = resolveMotif(state.personal_inlay_motif);
      motifCodeEl.textContent = activeMotif.shortLabel;
      motifStoryEl.textContent = activeMotif.story;
      motifWeldEl.textContent = activeMotif.bridgeSpec;

      for (var j = 0; j < tileButtons.length; j += 1) {
        var item = tileButtons[j];
        var isSel = item.motif.id === activeMotif.id;
        if (isSel) {
          item.btn.classList.add("is-active");
        } else {
          item.btn.classList.remove("is-active");
        }
        item.btn.setAttribute("aria-checked", isSel ? "true" : "false");
        item.btn.setAttribute("tabindex", isSel ? "0" : "-1");
        item.btn.innerHTML =
          getMotifPreviewSvg(item.motif.id, { active: isSel }) +
          '<span class="vc-heirloom-motif-code">' +
          escapeXml(item.motif.shortLabel) +
          "</span>";
      }

      if (syncInputValue && dedInputEl.value !== state.heirloom_dedication) {
        var activelyTypingSame =
          typeof document !== "undefined" &&
          document.activeElement === dedInputEl &&
          sanitizeDedication(dedInputEl.value).trim().toUpperCase() ===
            state.heirloom_dedication.trim().toUpperCase();
        if (!activelyTypingSame) {
          dedInputEl.value = state.heirloom_dedication;
        }
      }
      var lenStr = String(state.heirloom_dedication.length);
      if (lenStr.length < 2) lenStr = "0" + lenStr;
      dedCountEl.textContent = lenStr + " / 48";

      pocketToggleEl.checked = Boolean(state.heirloom_keepsake_pocket);
      blueprintWrapEl.innerHTML = renderL00BackplateDiagramSvg(state);

      var hasDed = state.heirloom_dedication.trim().length > 0;
      var ops = [];
      if (hasDed) ops.push("1: DRAW >=4MM INSET");
      if (state.heirloom_keepsake_pocket) ops.push((ops.length + 1) + ": 4 SLOTS >=10MM");
      ops.push((ops.length + 1) + ": L00 OUTER");

      telemetryEl.innerHTML =
        "<span>" +
        escapeXml(ops.join(" -> ")) +
        "</span><span>MAX_PIECES = 1</span>";

      certBadgeEl.textContent =
        hasDed || state.heirloom_keepsake_pocket
          ? "L00 · ACTIVE 1-PC"
          : "L00 · 1-PC CERT";
    }

    var isImeComposing = false;

    function commitDedicationInput() {
      var prevVal = String(dedInputEl.value || "");
      var selStart = typeof dedInputEl.selectionStart === "number" ? dedInputEl.selectionStart : null;
      var clean = sanitizeDedication(prevVal);
      if (clean !== prevVal) {
        var delta = prevVal.length - clean.length;
        dedInputEl.value = clean;
        if (selStart !== null && typeof dedInputEl.setSelectionRange === "function") {
          var nextPos = Math.max(0, Math.min(clean.length, selStart - delta));
          dedInputEl.setSelectionRange(nextPos, nextPos);
        }
      }
      state.heirloom_dedication = clean;
      syncView(false);
      var trimmed = clean.trim();
      emitChange({ heirloom_dedication: trimmed ? trimmed.toUpperCase() : null });
    }

    dedInputEl.addEventListener("compositionstart", function () {
      isImeComposing = true;
    });

    dedInputEl.addEventListener("compositionend", function () {
      isImeComposing = false;
      commitDedicationInput();
    });

    dedInputEl.addEventListener("keydown", function (ev) {
      if (ev && (ev.isComposing || ev.keyCode === 229 || isImeComposing)) {
        return;
      }
      if (ev && ev.key === "Enter") {
        if (typeof ev.preventDefault === "function") ev.preventDefault();
        if (!ev.shiftKey && typeof dedInputEl.blur === "function") dedInputEl.blur();
      }
    });

    dedInputEl.addEventListener("input", function (ev) {
      if ((ev && ev.isComposing) || isImeComposing) {
        return;
      }
      commitDedicationInput();
    });

    pocketToggleEl.addEventListener("change", function () {
      state.heirloom_keepsake_pocket = Boolean(pocketToggleEl.checked);
      syncView(false);
      emitChange({ heirloom_keepsake_pocket: state.heirloom_keepsake_pocket });
    });

    syncView(true);

    if (mountEl) {
      mountEl.innerHTML = "";
      mountEl.appendChild(panelEl);
    }

    function getState() {
      var trimmed = state.heirloom_dedication.trim();
      return {
        personal_inlay_motif: state.personal_inlay_motif,
        heirloom_dedication: trimmed ? trimmed.toUpperCase() : null,
        heirloom_keepsake_pocket: Boolean(state.heirloom_keepsake_pocket),
      };
    }

    function setState(nextOpts) {
      state = normalizeIncomingState(nextOpts);
      syncView(true);
      return getState();
    }

    function destroy() {
      if (panelEl.parentNode) {
        panelEl.parentNode.removeChild(panelEl);
      }
    }

    panelEl.el = panelEl;
    panelEl.getState = getState;
    panelEl.setState = setState;
    panelEl.update = setState;
    panelEl.destroy = destroy;
    return panelEl;
  }

  window.VibeCutSquads = window.VibeCutSquads || {};
  window.VibeCutSquads.heirloomInlay = {
    MOTIFS: MOTIF_CATALOG,
    renderHeirloomAndInlayPanel: renderHeirloomAndInlayPanel,
    getMotifPreviewSvg: getMotifPreviewSvg,
    renderL00BackplateDiagramSvg: renderL00BackplateDiagramSvg,
  };
})();
