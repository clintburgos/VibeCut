"use strict";

(() => {
  if (typeof window === "undefined") return;

  const SVG_NS = "http://www.w3.org/2000/svg";
  const STYLE_ID = "vc-squad-tsuri-jig-styles";

  function ensureSquadStyles() {
    if (typeof document === "undefined" || !document.head) return;
    if (document.getElementById(STYLE_ID)) return;
    const styleEl = document.createElement("style");
    styleEl.id = STYLE_ID;
    styleEl.textContent = `
      .vc-tsuri-overlay-root {
        position: absolute;
        inset: 0;
        pointer-events: none;
        overflow: hidden;
        z-index: 18;
        font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);
        font-variant-numeric: tabular-nums;
      }
      .vc-tsuri-hud-pill {
        position: absolute;
        top: 8px;
        right: 8px;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 8px;
        border-radius: 2px;
        background: var(--paper-card, #faf6ee);
        border: 1px solid var(--paper-border-strong, #9c917b);
        box-shadow: 2px 2px 0 var(--vc-caliper-shadow, rgba(20, 19, 17, 0.25));
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--ink-primary, #181715);
      }
      .vc-tsuri-hud-pill[data-tone="emerald"] {
        border-color: var(--pine, #0d6e49);
        color: var(--pine, #0d6e49);
      }
      .vc-tsuri-hud-pill[data-tone="amber"] {
        border-color: var(--brass, #b87d14);
        color: var(--brass, #b87d14);
      }
      .vc-tsuri-hud-pill[data-tone="vermilion"] {
        border-color: var(--vc-signal, #e03400);
        color: var(--vc-signal, #e03400);
      }
      .vc-tsuri-pin {
        position: absolute;
        transform: translate(-50%, -50%);
        pointer-events: auto;
      }
      .vc-tsuri-reticle {
        width: 16px;
        height: 16px;
        border-radius: 2px;
        border: 1.5px solid currentColor;
        background: rgba(20, 19, 17, 0.14);
        box-shadow: 0 0 0 1px var(--paper-card, #faf6ee);
        position: relative;
      }
      .vc-tsuri-reticle::before,
      .vc-tsuri-reticle::after {
        content: "";
        position: absolute;
        background: currentColor;
      }
      .vc-tsuri-reticle::before {
        left: 50%;
        top: -4px;
        bottom: -4px;
        width: 1px;
        transform: translateX(-50%);
      }
      .vc-tsuri-reticle::after {
        top: 50%;
        left: -4px;
        right: -4px;
        height: 1px;
        transform: translateY(-50%);
      }
      .vc-tsuri-pin-tag {
        position: absolute;
        left: 13px;
        bottom: 13px;
        white-space: nowrap;
        padding: 2px 6px;
        border-radius: 2px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        background: var(--paper-card, #faf6ee);
        border: 1px solid currentColor;
        box-shadow: 2px 2px 0 var(--vc-caliper-shadow, rgba(20, 19, 17, 0.35));
        clip-path: polygon(0 0, calc(100% - 4px) 0, 100% 4px, 100% 100%, 0 100%);
      }
      .vc-tsuri-pin.is-flip-left .vc-tsuri-pin-tag {
        left: auto;
        right: 13px;
      }
      .vc-tsuri-pin.is-flip-down .vc-tsuri-pin-tag {
        bottom: auto;
        top: 13px;
      }
      .vc-tsuri-pin[data-tone="emerald"] {
        color: var(--pine, #0d6e49);
      }
      .vc-tsuri-pin[data-tone="amber"] {
        color: var(--brass, #b87d14);
      }
      .vc-tsuri-pin[data-tone="vermilion"] {
        color: var(--vc-signal, #e03400);
      }

      .vc-tsuri-card {
        background: var(--paper-card, #faf6ee);
        border: 1px solid var(--paper-border-strong, #9c917b);
        border-radius: 2px;
        padding: 12px;
        display: flex;
        flex-direction: column;
        gap: 10px;
        color: var(--ink-primary, #181715);
      }
      .vc-tsuri-card-hdr {
        display: flex;
        flex-wrap: wrap;
        align-items: flex-start;
        justify-content: space-between;
        gap: 8px;
        padding-bottom: 8px;
        border-bottom: 1px solid var(--paper-border, #d4cab6);
      }
      .vc-tsuri-kicker {
        font-family: var(--font-mono, ui-monospace, monospace);
        font-size: 9.5px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--ink-muted, #6f685b);
      }
      .vc-tsuri-title {
        margin: 2px 0 0;
        font-family: var(--font-sans, system-ui, sans-serif);
        font-size: 13px;
        font-weight: 700;
        line-height: 1.25;
        color: var(--ink-primary, #181715);
      }
      .vc-tsuri-seal {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 8px;
        border-radius: 2px;
        font-family: var(--font-mono, ui-monospace, monospace);
        font-variant-numeric: tabular-nums;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        border: 1px solid var(--pine, #0d6e49);
        background: var(--pine-soft, rgba(13, 110, 73, 0.1));
        color: var(--pine, #0d6e49);
        clip-path: polygon(0 0, calc(100% - 5px) 0, 100% 5px, 100% 100%, 0 100%);
      }
      .vc-tsuri-seal[data-tone="amber"] {
        border-color: var(--brass, #b87d14);
        background: var(--brass-soft, rgba(184, 125, 20, 0.12));
        color: var(--brass, #b87d14);
      }
      .vc-tsuri-seal[data-tone="vermilion"] {
        border-color: var(--vc-signal, #e03400);
        background: var(--vc-signal-soft, rgba(224, 52, 0, 0.1));
        color: var(--vc-signal, #e03400);
      }
      .vc-tsuri-kpis {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 6px;
      }
      .vc-tsuri-kpi {
        padding: 6px 8px;
        border-radius: 2px;
        border: 1px solid var(--paper-border, #d4cab6);
        background: var(--paper-surface, #f3ede0);
        font-family: var(--font-mono, ui-monospace, monospace);
        font-variant-numeric: tabular-nums;
      }
      .vc-tsuri-kpi-lbl {
        font-size: 9px;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: var(--ink-muted, #6f685b);
      }
      .vc-tsuri-kpi-val {
        margin-top: 2px;
        font-size: 12px;
        font-weight: 700;
        color: var(--ink-primary, #181715);
      }
      .vc-tsuri-kpi-sub {
        margin-top: 1px;
        font-size: 9px;
        color: var(--ink-secondary, #474239);
      }
      .vc-tsuri-bars {
        display: flex;
        flex-direction: column;
        gap: 4px;
        max-height: 176px;
        overflow-y: auto;
        padding-right: 2px;
      }
      .vc-tsuri-bar-row {
        display: grid;
        grid-template-columns: 12px 58px 1fr 56px 54px;
        align-items: center;
        gap: 6px;
        padding: 3px 6px;
        border-radius: 2px;
        border: 1px solid transparent;
        background: var(--paper-surface, #f3ede0);
        font-family: var(--font-mono, ui-monospace, monospace);
        font-variant-numeric: tabular-nums;
        font-size: 10px;
        cursor: pointer;
      }
      .vc-tsuri-bar-row:hover,
      .vc-tsuri-bar-row.is-active {
        border-color: var(--paper-border-strong, #9c917b);
      }
      .vc-tsuri-swatch {
        width: 10px;
        height: 10px;
        border-radius: 2px;
        border: 1px solid var(--paper-border-strong, #9c917b);
      }
      .vc-tsuri-layer-code {
        font-weight: 700;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        color: var(--ink-primary, #181715);
      }
      .vc-tsuri-track {
        position: relative;
        height: 7px;
        border-radius: 2px;
        background: var(--paper-bg-deep, #e6decb);
        border: 1px solid var(--paper-border, #d4cab6);
        overflow: hidden;
      }
      .vc-tsuri-fill {
        height: 100%;
        border-radius: 1px;
        background: var(--pine, #0d6e49);
      }
      .vc-tsuri-fill[data-tone="amber"] {
        background: var(--brass, #b87d14);
      }
      .vc-tsuri-fill[data-tone="vermilion"] {
        background: var(--vc-signal, #e03400);
      }
      .vc-tsuri-floor-tick {
        position: absolute;
        top: 0;
        bottom: 0;
        width: 1px;
        background: var(--ink-primary, #181715);
        opacity: 0.65;
      }
      .vc-tsuri-val {
        text-align: right;
        font-weight: 700;
      }
      .vc-tsuri-pc {
        text-align: right;
        font-size: 9.5px;
        color: var(--pine, #0d6e49);
      }
      .vc-tsuri-pc[data-alert="true"] {
        color: var(--vc-signal, #e03400);
        font-weight: 700;
      }
      .vc-jig-panel {
        display: grid;
        grid-template-columns: 126px minmax(0, 1fr);
        gap: 10px;
        align-items: center;
        padding: 8px;
        border-radius: 2px;
        border: 1px solid var(--paper-border-strong, #9c917b);
        background: var(--paper-surface, #f3ede0);
      }
      .vc-jig-schematic-wrap {
        border-radius: 2px;
        border: 1px solid var(--paper-border-strong, #9c917b);
        background: var(--mat-surface, #123528);
        padding: 4px;
      }
      .vc-jig-schematic-svg {
        display: block;
        width: 100%;
        height: auto;
      }
      .vc-jig-spec-list {
        display: flex;
        flex-direction: column;
        gap: 4px;
        font-family: var(--font-mono, ui-monospace, monospace);
        font-variant-numeric: tabular-nums;
        font-size: 10px;
      }
      .vc-jig-spec-title {
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: var(--ink-primary, #181715);
      }
      .vc-jig-spec-line {
        color: var(--ink-secondary, #474239);
        line-height: 1.35;
      }
      .vc-jig-download-btn {
        width: 100%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        padding: 8px 12px;
        border: none;
        border-radius: 2px;
        cursor: pointer;
        font-family: var(--font-mono, ui-monospace, monospace);
        font-variant-numeric: tabular-nums;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        background: var(--vc-signal, #e03400);
        color: var(--vc-on-signal, #ffffff);
        clip-path: polygon(0 0, calc(100% - 7px) 0, 100% 7px, 100% 100%, 7px 100%, 0 calc(100% - 7px));
        filter: drop-shadow(2px 2px 0 var(--vc-caliper-shadow, #141311));
      }
      .vc-jig-download-btn:hover {
        background: var(--vc-signal-hover, #c92e00);
      }
    `;
    document.head.appendChild(styleEl);
  }

  function safeStr(val, fallback = "") {
    if (typeof val === "string") return val;
    if (typeof val === "number" || typeof val === "boolean") return String(val);
    return fallback;
  }

  function finiteClamp(val, fallback, lo = -Infinity, hi = Infinity) {
    if (val === null || val === undefined || typeof val === "boolean" || typeof val === "object") {
      return fallback;
    }
    const n = Number(val);
    return Number.isFinite(n) ? Math.max(lo, Math.min(hi, n)) : fallback;
  }

  function safeFillHex(raw, fallback = "#1B2A4A") {
    const s = safeStr(raw, "").trim();
    if (/^#[0-9A-Fa-f]{6}$/.test(s) || /^#[0-9A-Fa-f]{3}$/.test(s)) return s.toUpperCase();
    return fallback;
  }

  function classifyNeckTone(neckMm, targetMm, isConfetti) {
    if (isConfetti || neckMm < targetMm) return "vermilion";
    if (neckMm < targetMm * 1.25) return "amber";
    return "emerald";
  }

  function shortLayerCode(layerId, fallbackIdx) {
    const raw = safeStr(layerId, "").trim();
    const match = raw.match(/^(L\d{2})/i);
    if (match) return match[1].toUpperCase();
    if (raw.length > 0) return raw.slice(0, 7).toUpperCase();
    return `L${String(fallbackIdx).padStart(2, "0")}`;
  }

  function extractLayerPins(layer, layerIdx, targetMm) {
    if (!layer || typeof layer !== "object") return [];
    const layerNeck = finiteClamp(layer.min_neck_mm, 0, 0, 999);
    const code = shortLayerCode(layer.layer_id, layerIdx);
    if (Array.isArray(layer.hotspot_details) && layer.hotspot_details.length > 0) {
      return layer.hotspot_details
        .filter((det) => det && typeof det === "object")
        .slice(0, 3)
        .map((det) => {
          const rawX = det.x_1000 ?? (Array.isArray(det.pt_1000) ? det.pt_1000[0] : undefined);
          const rawY = det.y_1000 ?? (Array.isArray(det.pt_1000) ? det.pt_1000[1] : undefined);
          const x = finiteClamp(rawX, 500, 0, 1000);
          const y = finiteClamp(rawY, 500, 0, 1000);
          const neckMm = finiteClamp(det.neck_mm, layerNeck, 0, 999);
          const isConfetti = det.kind === "confetti";
          return {
            x1000: x,
            y1000: y,
            neckMm,
            isConfetti,
            layerCode: code,
            tone: classifyNeckTone(neckMm, targetMm, isConfetti),
          };
        });
    }
    if (Array.isArray(layer.hotspots) && layer.hotspots.length > 0) {
      return layer.hotspots
        .filter((pt) => pt !== null && pt !== undefined)
        .slice(0, 3)
        .map((pt) => {
          const isObj = pt && typeof pt === "object" && !Array.isArray(pt);
          const x = finiteClamp(isObj ? pt.x_1000 : Array.isArray(pt) ? pt[0] : undefined, 0, 0, 1000);
          const y = finiteClamp(isObj ? pt.y_1000 : Array.isArray(pt) ? pt[1] : undefined, 0, 0, 1000);
          const neckMm = isObj ? finiteClamp(pt.neck_mm, layerNeck, 0, 999) : layerNeck;
          const isConfetti = Boolean(isObj && pt.kind === "confetti");
          return {
            x1000: x,
            y1000: y,
            neckMm,
            isConfetti,
            layerCode: code,
            tone: classifyNeckTone(neckMm, targetMm, isConfetti),
          };
        });
    }
    return [];
  }

  function renderTsuriHeatmapOverlay(overlayEl, heatmap, activeLayerIdx) {
    if (!overlayEl) return;
    ensureSquadStyles();
    while (overlayEl.firstChild) {
      overlayEl.removeChild(overlayEl.firstChild);
    }

    const layers = heatmap && Array.isArray(heatmap.layers) ? heatmap.layers : [];
    if (layers.length === 0) {
      overlayEl.dataset.tsuriActive = "false";
      return;
    }
    overlayEl.dataset.tsuriActive = "true";

    const targetMm = finiteClamp(heatmap.target_min_neck_mm, 1.0, 0.25, 25.0);
    const hasSingleIdx =
      typeof activeLayerIdx === "number" &&
      Number.isInteger(activeLayerIdx) &&
      activeLayerIdx >= 0 &&
      activeLayerIdx < layers.length &&
      layers[activeLayerIdx] &&
      typeof layers[activeLayerIdx] === "object";

    const root = document.createElement("div");
    root.className = "vc-tsuri-overlay-root";
    root.setAttribute("role", "region");
    root.setAttribute("aria-label", "Tsuri Bridge Stress Caliper Overlay");

    let pins = [];
    let hudText = "";
    let hudTone = "emerald";

    if (hasSingleIdx) {
      const layer = layers[activeLayerIdx];
      const code = shortLayerCode(layer.layer_id, activeLayerIdx);
      const neckMm = finiteClamp(layer.min_neck_mm, 0, 0, 999);
      const confetti = Math.round(finiteClamp(layer.confetti_count, 0, 0, 9999));
      const singleOk = Boolean(layer.single_piece_verified);
      hudTone = classifyNeckTone(neckMm, targetMm, confetti > 0 || !singleOk);
      const mark = hudTone === "vermilion" ? "!" : "✓";
      hudText = `${code} · MIN ${neckMm.toFixed(2)} MM ${mark} · ${confetti} CONFETTI`;
      pins = extractLayerPins(layer, activeLayerIdx, targetMm).map((p) => ({
        ...p,
        showLayerPrefix: false,
      }));
    } else {
      const overallNeck = finiteClamp(heatmap.overall_min_neck_mm, 0, 0, 999);
      const zeroConfetti = Boolean(heatmap.zero_confetti_verified);
      const singlePiece = Boolean(heatmap.single_piece_verified);
      hudTone = classifyNeckTone(overallNeck, targetMm, !zeroConfetti || !singlePiece);
      const mark = hudTone === "vermilion" ? "!" : "✓";
      hudText = `TSURI MIN ${overallNeck.toFixed(2)} MM ${mark} · ${zeroConfetti ? "0 CONFETTI" : "CONFETTI !"}`;
      const allPins = [];
      layers.forEach((layer, idx) => {
        extractLayerPins(layer, idx, targetMm).forEach((p) => {
          allPins.push({ ...p, showLayerPrefix: true });
        });
      });
      allPins.sort((a, b) => (a.isConfetti === b.isConfetti ? a.neckMm - b.neckMm : a.isConfetti ? -1 : 1));
      pins = allPins.slice(0, 6);
    }

    const hud = document.createElement("div");
    hud.className = "vc-tsuri-hud-pill";
    hud.dataset.tone = hudTone;
    hud.textContent = hudText;
    root.appendChild(hud);

    pins.forEach((pin, pinIdx) => {
      const pinEl = document.createElement("div");
      pinEl.className = "vc-tsuri-pin";
      if (pin.x1000 > 560) pinEl.classList.add("is-flip-left");
      if (pin.y1000 < 160 || (pinIdx % 2 === 1 && pin.y1000 < 820)) pinEl.classList.add("is-flip-down");
      pinEl.dataset.tone = pin.tone;
      pinEl.style.left = `${(pin.x1000 / 10).toFixed(2)}%`;
      pinEl.style.top = `${(pin.y1000 / 10).toFixed(2)}%`;

      const reticle = document.createElement("div");
      reticle.className = "vc-tsuri-reticle";
      pinEl.appendChild(reticle);

      const tag = document.createElement("div");
      tag.className = "vc-tsuri-pin-tag";
      const prefix = pin.showLayerPrefix ? `${pin.layerCode} · ` : "";
      const glyph = pin.tone === "vermilion" ? "!" : "✓";
      tag.textContent = pin.isConfetti
        ? `${prefix}CONFETTI ${pin.neckMm.toFixed(2)} MM !`
        : `${prefix}${pin.neckMm.toFixed(2)} MM ${glyph}`;
      pinEl.appendChild(tag);

      root.appendChild(pinEl);
    });

    overlayEl.appendChild(root);
  }

  function createSvgEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach((k) => {
        el.setAttribute(k, String(attrs[k]));
      });
    }
    return el;
  }

  function buildJigSchematicSvg(jigMeta) {
    const spanW = finiteClamp(jigMeta && jigMeta.arm_span_w_mm, 122.5, 20.0, 999.0);
    const spanH = finiteClamp(jigMeta && jigMeta.arm_span_h_mm, 137.5, 20.0, 999.0);
    const svg = createSvgEl("svg", {
      viewBox: "0 0 180 156",
      class: "vc-jig-schematic-svg",
      role: "img",
      "aria-label": "90-degree Corner Registration Stacking Jig Schematic",
    });

    // Subtle cutting-mat millimeter grid lines
    for (let gx = 20; gx <= 160; gx += 20) {
      svg.appendChild(
        createSvgEl("line", {
          x1: gx,
          y1: 8,
          x2: gx,
          y2: 148,
          stroke: "rgba(255,255,255,0.08)",
          "stroke-width": "0.75",
        })
      );
    }
    for (let gy = 20; gy <= 140; gy += 20) {
      svg.appendChild(
        createSvgEl("line", {
          x1: 8,
          y1: gy,
          x2: 172,
          y2: gy,
          stroke: "rgba(255,255,255,0.08)",
          "stroke-width": "0.75",
        })
      );
    }

    // L00_BaseTray (44mm apron + semicircular thumb-lift scoop at inner elbow)
    svg.appendChild(
      createSvgEl("path", {
        d: "M 16 14 L 154 14 L 154 52 L 66 52 A 14 14 0 0 1 52 66 L 52 138 L 16 138 Z",
        fill: "#2F1B12",
        stroke: "#FAF6EE",
        "stroke-width": "0.9",
      })
    );

    // L01_CornerBumperWall (18mm 90-deg datum fence + C1 dogbone corner relief)
    svg.appendChild(
      createSvgEl("path", {
        d: "M 16 14 L 154 14 L 154 32 L 38 32 A 5.5 5.5 0 1 0 32 38 L 32 138 L 16 138 Z",
        fill: "#C49E72",
        stroke: "#181715",
        "stroke-width": "1",
      })
    );

    // L02_TopCapRail (16mm stepped funnel lead-in cap rail)
    svg.appendChild(
      createSvgEl("path", {
        d: "M 16 14 L 144 14 L 144 29.5 L 36 29.5 A 5 5 0 1 0 29.5 36 L 29.5 128 L 16 128 Z",
        fill: "#C9551E",
        "fill-opacity": "0.9",
        stroke: "#181715",
        "stroke-width": "0.8",
      })
    );

    // Seated shadowbox card corner flush at (32, 32) datum rails with apex dogbone clearance
    svg.appendChild(
      createSvgEl("rect", {
        x: 32.5,
        y: 32.5,
        width: 108,
        height: 96,
        rx: 1,
        fill: "rgba(250, 246, 238, 0.12)",
        stroke: "#FFB830",
        "stroke-width": "1.2",
        "stroke-dasharray": "4 3",
      })
    );

    // 5 concentric inner-first alignment pinhole bores
    const pinPts = [
      [23, 22],
      [82, 22],
      [134, 22],
      [23, 74],
      [23, 118],
    ];
    pinPts.forEach(([px, py]) => {
      svg.appendChild(
        createSvgEl("circle", {
          cx: px,
          cy: py,
          r: 2.2,
          fill: "#123528",
          stroke: "#FAF6EE",
          "stroke-width": "0.9",
        })
      );
    });

    // Swiss dimension label inside schematic
    const lbl = createSvgEl("text", {
      x: 86,
      y: 86,
      fill: "#FAF6EE",
      "font-size": "8.5",
      "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
      "font-weight": "700",
      "text-anchor": "middle",
    });
    lbl.textContent = `${spanW.toFixed(0)}×${spanH.toFixed(0)} MM 90° DATUM`;
    svg.appendChild(lbl);

    const subLbl = createSvgEl("text", {
      x: 86,
      y: 98,
      fill: "#FFB830",
      "font-size": "7.5",
      "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
      "text-anchor": "middle",
    });
    subLbl.textContent = "APEX RELIEF + THUMB SCOOP";
    svg.appendChild(subLbl);

    return svg;
  }

  function triggerJigDownload(jigMeta, callbacks) {
    const cbs = callbacks || {};
    if (typeof cbs.onDownloadJig === "function") {
      cbs.onDownloadJig(jigMeta);
      return;
    }
    const svgText = (jigMeta && jigMeta.svg_text) || cbs.jigSvgText || "";
    if (svgText && typeof Blob !== "undefined" && typeof URL !== "undefined" && URL.createObjectURL) {
      const blob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
      const blobUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = blobUrl;
      a.download = "registration_jig.svg";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(blobUrl), 1500);
      return;
    }
    const rawUrl = safeStr(
      cbs.jigSvgUrl ||
        (jigMeta && (jigMeta.svg_url || jigMeta.download_url || jigMeta.url)),
      ""
    ).trim();
    if (rawUrl && !/[\u0000-\u001F\u007F]/.test(rawUrl) && /^(?:blob:|\/(?!\/))/i.test(rawUrl)) {
      const a = document.createElement("a");
      a.href = rawUrl;
      a.download = "registration_jig.svg";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    }
  }

  function renderTsuriAndJigCard(containerEl, heatmap, jigMeta, callbacks) {
    if (!containerEl) return;
    ensureSquadStyles();
    while (containerEl.firstChild) {
      containerEl.removeChild(containerEl.firstChild);
    }

    const hm = heatmap && typeof heatmap === "object" ? heatmap : {};
    const jm = jigMeta && typeof jigMeta === "object" ? jigMeta : {};
    const cbs = callbacks || {};
    const layers = Array.isArray(hm.layers) ? hm.layers.filter((l) => l && typeof l === "object") : [];
    const targetMm = finiteClamp(hm.target_min_neck_mm, 1.0, 0.25, 25.0);
    const overallMinMm = finiteClamp(hm.overall_min_neck_mm, 0.0, 0.0, 999.0);
    const zeroConfetti = hm.zero_confetti_verified !== false && layers.length > 0;
    const singlePiece = hm.single_piece_verified !== false && layers.length > 0;
    const totalConfetti = Math.round(finiteClamp(hm.total_confetti_count, 0, 0, 9999));
    const certified = hm.anti_scam_verdict === "CERTIFIED_PHYSICAL_STRATA";

    const jigWMm = finiteClamp(jm.jig_w_mm, 140.5, 20.0, 999.0);
    const jigHMm = finiteClamp(jm.jig_h_mm, 155.5, 20.0, 999.0);
    const spanWMm = finiteClamp(jm.arm_span_w_mm, 122.5, 20.0, 999.0);
    const spanHMm = finiteClamp(jm.arm_span_h_mm, 137.5, 20.0, 999.0);
    const railWMm = finiteClamp(jm.bumper_rail_w_mm, 18.0, 4.0, 100.0);
    const riserCopies = Math.round(finiteClamp(jm.recommended_wall_riser_copies, 4, 1, 99));

    const card = document.createElement("section");
    card.className = "vc-tsuri-card";
    card.setAttribute("aria-label", "Anti-Confetti Tsuri Bridge Proof and 90-Degree Hands-Free Stacking Jig");

    // Header + Verification Seal
    const hdr = document.createElement("div");
    hdr.className = "vc-tsuri-card-hdr";

    const titleWrap = document.createElement("div");
    const kicker = document.createElement("div");
    kicker.className = "vc-tsuri-kicker";
    kicker.textContent = "ANTI-SCAM STRATA & 1:1 FIXTURE";
    const title = document.createElement("h4");
    title.className = "vc-tsuri-title";
    title.textContent = "Anti-Confetti Tsuri Bridge Proof & 90° Hands-Free Stacking Jig";
    titleWrap.appendChild(kicker);
    titleWrap.appendChild(title);
    hdr.appendChild(titleWrap);

    const seal = document.createElement("div");
    seal.className = "vc-tsuri-seal";
    if (zeroConfetti && singlePiece && certified) {
      seal.dataset.tone = "emerald";
      seal.textContent = "0 CONFETTI · 1-PIECE VERIFIED";
    } else if (zeroConfetti && singlePiece) {
      seal.dataset.tone = "amber";
      seal.textContent = "0 CONFETTI · 1-PIECE VERIFIED · TIGHT NECK";
    } else {
      seal.dataset.tone = "vermilion";
      seal.textContent = `${totalConfetti} CONFETTI · NEEDS REINFORCEMENT`;
    }
    hdr.appendChild(seal);
    card.appendChild(hdr);

    // 3-Column Swiss Caliper KPI Strip
    const kpiGrid = document.createElement("div");
    kpiGrid.className = "vc-tsuri-kpis";
    const kpiSpecs = [
      {
        lbl: "MIN TSURI NECK",
        val: layers.length ? `${overallMinMm.toFixed(2)} MM` : "—",
        sub: `FLOOR ${targetMm.toFixed(2)} MM`,
      },
      {
        lbl: "STRATA VERDICT",
        val: certified ? "CERTIFIED" : "REINFORCE",
        sub: `${layers.length} CUT LAYERS`,
      },
      {
        lbl: "90° JIG ENVELOPE",
        val: `${jigWMm.toFixed(1)}×${jigHMm.toFixed(1)}`,
        sub: "0.000 MM WASM",
      },
    ];
    kpiSpecs.forEach((item) => {
      const cell = document.createElement("div");
      cell.className = "vc-tsuri-kpi";
      const lEl = document.createElement("div");
      lEl.className = "vc-tsuri-kpi-lbl";
      lEl.textContent = item.lbl;
      const vEl = document.createElement("div");
      vEl.className = "vc-tsuri-kpi-val";
      vEl.textContent = item.val;
      const sEl = document.createElement("div");
      sEl.className = "vc-tsuri-kpi-sub";
      sEl.textContent = item.sub;
      cell.appendChild(lEl);
      cell.appendChild(vEl);
      cell.appendChild(sEl);
      kpiGrid.appendChild(cell);
    });
    card.appendChild(kpiGrid);

    // Per-Layer Tsuri Neck Gauge Bars
    if (layers.length > 0) {
      const barsWrap = document.createElement("div");
      barsWrap.className = "vc-tsuri-bars";
      const scaleMaxMm = Math.max(4.0, targetMm * 3.5);
      const floorPct = Math.min(92, Math.max(8, (targetMm / scaleMaxMm) * 100));
      const selectFn = cbs.onSelectLayer || cbs.onLayerSelect || cbs.onFocusLayer;

      layers.forEach((layer, idx) => {
        const row = document.createElement("div");
        row.className = "vc-tsuri-bar-row";
        row.tabIndex = 0;
        row.setAttribute("role", "button");

        const neckMm = finiteClamp(layer.min_neck_mm, 0, 0, 999);
        const pcCount = Math.round(finiteClamp(layer.piece_count, 0, 0, 9999));
        const cfCount = Math.round(finiteClamp(layer.confetti_count, 0, 0, 9999));
        const singleOk = Boolean(layer.single_piece_verified);
        const zeroCfOk = Boolean(layer.zero_confetti_verified);
        const tone = classifyNeckTone(neckMm, targetMm, !zeroCfOk || !singleOk);

        const swatch = document.createElement("span");
        swatch.className = "vc-tsuri-swatch";
        swatch.style.backgroundColor = safeFillHex(layer.fill_hex, "#1B2A4A");
        row.appendChild(swatch);

        const code = document.createElement("span");
        code.className = "vc-tsuri-layer-code";
        code.textContent = shortLayerCode(layer.layer_id, idx);
        code.title = safeStr(layer.layer_id, "");
        row.appendChild(code);

        const track = document.createElement("div");
        track.className = "vc-tsuri-track";
        const fill = document.createElement("div");
        fill.className = "vc-tsuri-fill";
        fill.dataset.tone = tone;
        const pct = Math.min(100, Math.max(4, (neckMm / scaleMaxMm) * 100));
        fill.style.width = `${pct.toFixed(1)}%`;
        const tick = document.createElement("span");
        tick.className = "vc-tsuri-floor-tick";
        tick.style.left = `${floorPct.toFixed(1)}%`;
        track.appendChild(fill);
        track.appendChild(tick);
        row.appendChild(track);

        const valEl = document.createElement("span");
        valEl.className = "vc-tsuri-val";
        valEl.textContent = `${neckMm.toFixed(2)} MM`;
        row.appendChild(valEl);

        const pcEl = document.createElement("span");
        pcEl.className = "vc-tsuri-pc";
        if (!zeroCfOk || !singleOk) {
          pcEl.dataset.alert = "true";
          pcEl.textContent = cfCount > 0 ? `${cfCount} CF !` : `${pcCount} PC !`;
        } else {
          pcEl.textContent = `${pcCount} PC ✓`;
        }
        row.appendChild(pcEl);

        const onActivate = () => {
          Array.from(barsWrap.children).forEach((ch) => ch.classList.remove("is-active"));
          row.classList.add("is-active");
          if (typeof selectFn === "function") {
            selectFn(idx, layer);
          }
        };
        row.addEventListener("click", onActivate);
        row.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            onActivate();
          }
        });

        barsWrap.appendChild(row);
      });
      card.appendChild(barsWrap);
    }

    // Inline 90-Degree L-Bracket Stacking Jig Schematic + Engineering Callouts
    const jigPanel = document.createElement("div");
    jigPanel.className = "vc-jig-panel";

    const schemWrap = document.createElement("div");
    schemWrap.className = "vc-jig-schematic-wrap";
    schemWrap.appendChild(buildJigSchematicSvg(jm));
    jigPanel.appendChild(schemWrap);

    const specList = document.createElement("div");
    specList.className = "vc-jig-spec-list";

    const specTitle = document.createElement("div");
    specTitle.className = "vc-jig-spec-title";
    specTitle.textContent = `90° L-BRACKET TRAY · ${spanWMm.toFixed(1)}×${spanHMm.toFixed(1)} MM`;
    specList.appendChild(specTitle);

    const lines = [
      `L00 BASE APRON + THUMB-LIFT SCOOP`,
      `L01 ${railWMm.toFixed(0)} MM FENCE (${riserCopies}× RISERS) + APEX RELIEF`,
      `L02 2.0 MM FUNNEL CAP · 5× Ø2.2 MM PINHOLES`,
    ];
    lines.forEach((txt) => {
      const lineEl = document.createElement("div");
      lineEl.className = "vc-jig-spec-line";
      lineEl.textContent = txt;
      specList.appendChild(lineEl);
    });
    jigPanel.appendChild(specList);
    card.appendChild(jigPanel);

    // Primary Chamfered Download CTA
    const dlBtn = document.createElement("button");
    dlBtn.type = "button";
    dlBtn.className = "btn btn-primary vc-jig-download-btn";
    dlBtn.textContent = "Download 1:1 Corner Stacking Jig (SVG)";
    dlBtn.addEventListener("click", () => {
      triggerJigDownload(jm, cbs);
    });
    card.appendChild(dlBtn);

    containerEl.appendChild(card);
  }

  window.VibeCutSquads = window.VibeCutSquads || {};
  window.VibeCutSquads.tsuriJig = {
    renderTsuriHeatmapOverlay,
    renderTsuriAndJigCard,
  };
})();
