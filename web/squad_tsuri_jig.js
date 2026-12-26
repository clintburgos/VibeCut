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
        padding: 3px 9px;
        border-radius: var(--radius-pill, 999px);
        background: var(--paper-card, #ffffff);
        border: 1px solid var(--paper-border-strong, #b8af9e);
        box-shadow: var(--shadow-paper, 0 2px 8px rgba(29, 27, 24, 0.06));
        font-size: 10.5px;
        font-weight: 700;
        color: var(--ink-primary, #1d1b18);
      }
      .vc-tsuri-hud-pill[data-tone="emerald"] {
        border-color: var(--pine-border, rgba(31, 110, 78, 0.32));
        color: var(--pine, #1f6e4e);
      }
      .vc-tsuri-hud-pill[data-tone="amber"] {
        border-color: var(--brass-border, rgba(176, 118, 22, 0.34));
        color: var(--brass-ink, #6d4809);
      }
      .vc-tsuri-hud-pill[data-tone="vermilion"] {
        border-color: var(--vc-signal-border, rgba(199, 73, 46, 0.34));
        color: var(--vc-signal, #c7492e);
      }
      .vc-tsuri-pin {
        position: absolute;
        transform: translate(-50%, -50%);
        pointer-events: auto;
      }
      .vc-tsuri-reticle {
        width: 16px;
        height: 16px;
        border-radius: 50%;
        border: 1.5px solid currentColor;
        background: var(--callout-fill, rgba(199, 73, 46, 0.11));
        box-shadow: 0 0 0 1px var(--paper-card, #ffffff);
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
        padding: 2px 7px;
        border-radius: var(--radius-pill, 999px);
        font-size: 10px;
        font-weight: 700;
        background: var(--paper-card, #ffffff);
        border: 1px solid currentColor;
        box-shadow: var(--shadow-paper, 0 2px 8px rgba(29, 27, 24, 0.08));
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
        color: var(--pine, #1f6e4e);
      }
      .vc-tsuri-pin[data-tone="amber"] {
        color: var(--brass, #b07616);
      }
      .vc-tsuri-pin[data-tone="vermilion"] {
        color: var(--vc-signal, #c7492e);
      }

      .vc-tsuri-card {
        background: var(--paper-surface, #fcfbf8);
        border: 1px solid var(--paper-border, #ddd6c7);
        border-radius: var(--radius-md, 10px);
        padding: 14px 16px;
        box-shadow: var(--shadow-paper, 0 2px 8px rgba(29, 27, 24, 0.06));
        display: flex;
        flex-direction: column;
        gap: 11px;
        color: var(--ink-primary, #1d1b18);
      }
      .vc-tsuri-card-hdr {
        display: flex;
        flex-wrap: wrap;
        align-items: flex-start;
        justify-content: space-between;
        gap: 8px;
        padding-bottom: 8px;
        border-bottom: 1px solid var(--paper-border, #ddd6c7);
      }
      .vc-tsuri-kicker {
        font-family: var(--font-sans, system-ui, sans-serif);
        font-size: 11px;
        font-weight: 600;
        color: var(--ink-muted, #847c70);
      }
      .vc-tsuri-title {
        margin: 2px 0 0;
        font-family: var(--font-serif, Georgia, serif);
        font-size: 15.5px;
        font-weight: 700;
        line-height: 1.25;
        color: var(--ink-primary, #1d1b18);
      }
      .vc-tsuri-seal {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 9px;
        border-radius: var(--radius-pill, 999px);
        font-family: var(--font-mono, ui-monospace, monospace);
        font-variant-numeric: tabular-nums;
        font-size: 10px;
        font-weight: 700;
        border: 1px solid var(--pine-border, rgba(31, 110, 78, 0.32));
        background: var(--pine-soft, #e4f2ec);
        color: var(--pine, #1f6e4e);
      }
      .vc-tsuri-seal[data-tone="amber"] {
        border-color: var(--brass-border, rgba(176, 118, 22, 0.34));
        background: var(--brass-soft, #faf0d8);
        color: var(--brass-ink, #6d4809);
      }
      .vc-tsuri-seal[data-tone="vermilion"] {
        border-color: var(--vc-signal-border, rgba(199, 73, 46, 0.34));
        background: var(--vc-signal-soft, rgba(199, 73, 46, 0.10));
        color: var(--vc-signal, #c7492e);
      }
      .vc-tsuri-kpis {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 8px;
      }
      .vc-tsuri-kpi {
        padding: 8px 10px;
        border-radius: var(--radius-sm, 6px);
        border: 1px solid var(--paper-border, #ddd6c7);
        background: var(--paper-card, #ffffff);
        font-variant-numeric: tabular-nums;
      }
      .vc-tsuri-kpi-lbl {
        font-family: var(--font-sans, system-ui, sans-serif);
        font-size: 10.5px;
        font-weight: 600;
        color: var(--ink-muted, #847c70);
      }
      .vc-tsuri-kpi-val {
        margin-top: 2px;
        font-family: var(--font-mono, ui-monospace, monospace);
        font-size: 13px;
        font-weight: 700;
        color: var(--ink-primary, #1d1b18);
      }
      .vc-tsuri-kpi-sub {
        margin-top: 1px;
        font-family: var(--font-mono, ui-monospace, monospace);
        font-size: 9.5px;
        color: var(--ink-secondary, #585248);
      }
      .vc-tsuri-bars {
        display: flex;
        flex-direction: column;
        gap: 5px;
        max-height: 176px;
        overflow-y: auto;
        padding-right: 2px;
      }
      .vc-tsuri-bar-row {
        display: grid;
        grid-template-columns: 12px 58px 1fr 56px 54px;
        align-items: center;
        gap: 6px;
        padding: 4px 8px;
        border-radius: var(--radius-sm, 6px);
        border: 1px solid transparent;
        background: var(--paper-elevated, #efeae0);
        font-family: var(--font-mono, ui-monospace, monospace);
        font-variant-numeric: tabular-nums;
        font-size: 10.5px;
        cursor: pointer;
      }
      .vc-tsuri-bar-row:hover,
      .vc-tsuri-bar-row.is-active {
        border-color: var(--paper-border-strong, #b8af9e);
        background: var(--paper-card, #ffffff);
      }
      .vc-tsuri-swatch {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        border: 1px solid var(--hairline-ink, rgba(29, 27, 24, 0.16));
      }
      .vc-tsuri-layer-code {
        font-weight: 700;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        color: var(--ink-primary, #1d1b18);
      }
      .vc-tsuri-track {
        position: relative;
        height: 7px;
        border-radius: var(--radius-pill, 999px);
        background: var(--paper-bg-deep, #eae4d7);
        border: 1px solid var(--paper-border, #ddd6c7);
        overflow: hidden;
      }
      .vc-tsuri-fill {
        height: 100%;
        border-radius: var(--radius-pill, 999px);
        background: var(--pine, #1f6e4e);
      }
      .vc-tsuri-fill[data-tone="amber"] {
        background: var(--brass, #b07616);
      }
      .vc-tsuri-fill[data-tone="vermilion"] {
        background: var(--vc-signal, #c7492e);
      }
      .vc-tsuri-floor-tick {
        position: absolute;
        top: 0;
        bottom: 0;
        width: 1px;
        background: var(--ink-primary, #1d1b18);
        opacity: 0.55;
      }
      .vc-tsuri-val {
        text-align: right;
        font-weight: 700;
      }
      .vc-tsuri-pc {
        text-align: right;
        font-size: 9.5px;
        color: var(--pine, #1f6e4e);
      }
      .vc-tsuri-pc[data-alert="true"] {
        color: var(--vc-signal, #c7492e);
        font-weight: 700;
      }
      .vc-jig-panel {
        display: grid;
        grid-template-columns: 126px minmax(0, 1fr);
        gap: 12px;
        align-items: center;
        padding: 10px;
        border-radius: var(--radius-sm, 6px);
        border: 1px solid var(--paper-border, #ddd6c7);
        background: var(--paper-elevated, #efeae0);
      }
      .vc-jig-schematic-wrap {
        border-radius: var(--radius-sm, 6px);
        border: 1px solid var(--paper-border-strong, #b8af9e);
        background: #181c20;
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
        font-family: var(--font-sans, system-ui, sans-serif);
        font-variant-numeric: tabular-nums;
        font-size: 11px;
      }
      .vc-jig-spec-title {
        font-weight: 700;
        color: var(--ink-primary, #1d1b18);
      }
      .vc-jig-spec-line {
        color: var(--ink-secondary, #585248);
        line-height: 1.35;
      }
      .vc-jig-download-btn {
        width: 100%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        height: 34px;
        padding: 0 14px;
        border: 1px solid var(--vc-signal, #c7492e);
        border-radius: var(--radius-sm, 6px);
        cursor: pointer;
        font-family: var(--font-sans, system-ui, sans-serif);
        font-variant-numeric: tabular-nums;
        font-size: 12.5px;
        font-weight: 600;
        background: var(--vc-signal, #c7492e);
        color: var(--vc-on-signal, #ffffff);
        box-shadow: var(--shadow-paper, 0 2px 8px rgba(29, 27, 24, 0.06));
      }
      .vc-jig-download-btn:hover {
        background: var(--vc-signal-hover, #af3b22);
        border-color: var(--vc-signal-hover, #af3b22);
      }
    `;
    document.head.appendChild(styleEl);
  }

  function classifyNeckTone(neckMm, targetMm, isConfetti) {
    if (isConfetti || neckMm < targetMm) return "vermilion";
    if (neckMm < targetMm * 1.25) return "amber";
    return "emerald";
  }

  function shortLayerCode(layerId, fallbackIdx) {
    const raw = String(layerId || "").trim();
    const match = raw.match(/^(L\d{2})/i);
    if (match) return match[1].toUpperCase();
    if (raw.length > 0) return raw.slice(0, 7).toUpperCase();
    return `L${String(fallbackIdx).padStart(2, "0")}`;
  }

  function extractLayerPins(layer, layerIdx, targetMm) {
    if (!layer || typeof layer !== "object") return [];
    const layerNeck = Number.isFinite(Number(layer.min_neck_mm)) ? Number(layer.min_neck_mm) : 0;
    const code = shortLayerCode(layer.layer_id, layerIdx);
    if (Array.isArray(layer.hotspot_details) && layer.hotspot_details.length > 0) {
      return layer.hotspot_details.slice(0, 3).map((det) => {
        const x = Math.max(0, Math.min(1000, Number(det.x_1000 ?? (det.pt_1000 && det.pt_1000[0]) ?? 500)));
        const y = Math.max(0, Math.min(1000, Number(det.y_1000 ?? (det.pt_1000 && det.pt_1000[1]) ?? 500)));
        const neckMm = Number.isFinite(Number(det.neck_mm)) ? Number(det.neck_mm) : layerNeck;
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
      return layer.hotspots.slice(0, 3).map((pt) => {
        const isObj = pt && typeof pt === "object" && !Array.isArray(pt);
        const x = Math.max(0, Math.min(1000, Number(isObj ? pt.x_1000 : pt && pt[0]) || 0));
        const y = Math.max(0, Math.min(1000, Number(isObj ? pt.y_1000 : pt && pt[1]) || 0));
        const neckMm = isObj && Number.isFinite(Number(pt.neck_mm)) ? Number(pt.neck_mm) : layerNeck;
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

    const targetMm = Number(heatmap.target_min_neck_mm) > 0 ? Number(heatmap.target_min_neck_mm) : 1.0;
    const hasSingleIdx =
      typeof activeLayerIdx === "number" &&
      Number.isInteger(activeLayerIdx) &&
      activeLayerIdx >= 0 &&
      activeLayerIdx < layers.length;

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
      const neckMm = Number(layer.min_neck_mm) || 0;
      const confetti = Number(layer.confetti_count) || 0;
      const singleOk = Boolean(layer.single_piece_verified);
      hudTone = classifyNeckTone(neckMm, targetMm, confetti > 0 || !singleOk);
      const mark = hudTone === "vermilion" ? "!" : "✓";
      hudText = `${code} · MIN ${neckMm.toFixed(2)} MM ${mark} · ${confetti} CONFETTI`;
      pins = extractLayerPins(layer, activeLayerIdx, targetMm).map((p) => ({
        ...p,
        showLayerPrefix: false,
      }));
    } else {
      const overallNeck = Number(heatmap.overall_min_neck_mm) || 0;
      const zeroConfetti = Boolean(heatmap.zero_confetti_verified);
      const singlePiece = Boolean(heatmap.single_piece_verified);
      hudTone = classifyNeckTone(overallNeck, targetMm, !zeroConfetti || !singlePiece);
      const mark = hudTone === "vermilion" ? "!" : "✓";
      hudText = `Bridge min ${overallNeck.toFixed(2)} mm ${mark} · ${zeroConfetti ? "0 Confetti" : "Confetti !"}`;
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

    pins.forEach((pin) => {
      const pinEl = document.createElement("div");
      pinEl.className = "vc-tsuri-pin";
      if (pin.x1000 > 740) pinEl.classList.add("is-flip-left");
      if (pin.y1000 < 140) pinEl.classList.add("is-flip-down");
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
    const spanW = Number(jigMeta && jigMeta.arm_span_w_mm) || 122.5;
    const spanH = Number(jigMeta && jigMeta.arm_span_h_mm) || 137.5;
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
    const url =
      cbs.jigSvgUrl ||
      (jigMeta && (jigMeta.svg_url || jigMeta.download_url || jigMeta.url)) ||
      "";
    if (url) {
      const a = document.createElement("a");
      a.href = url;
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

    const hm = heatmap || {};
    const jm = jigMeta || {};
    const cbs = callbacks || {};
    const layers = Array.isArray(hm.layers) ? hm.layers : [];
    const targetMm = Number(hm.target_min_neck_mm) > 0 ? Number(hm.target_min_neck_mm) : 1.0;
    const overallMinMm = Number.isFinite(Number(hm.overall_min_neck_mm)) ? Number(hm.overall_min_neck_mm) : 0.0;
    const zeroConfetti = hm.zero_confetti_verified !== false && layers.length > 0;
    const singlePiece = hm.single_piece_verified !== false && layers.length > 0;
    const totalConfetti = Number(hm.total_confetti_count) || 0;
    const certified = hm.anti_scam_verdict === "CERTIFIED_PHYSICAL_STRATA";

    const jigWMm = Number(jm.jig_w_mm) || 140.5;
    const jigHMm = Number(jm.jig_h_mm) || 155.5;
    const spanWMm = Number(jm.arm_span_w_mm) || 122.5;
    const spanHMm = Number(jm.arm_span_h_mm) || 137.5;
    const railWMm = Number(jm.bumper_rail_w_mm) || 18.0;
    const riserCopies = Number(jm.recommended_wall_riser_copies) || 4;

    const card = document.createElement("section");
    card.className = "vc-tsuri-card";
    card.setAttribute("aria-label", "Anti-Confetti Tsuri Bridge Proof and 90-Degree Hands-Free Stacking Jig");

    // Header + Verification Seal
    const hdr = document.createElement("div");
    hdr.className = "vc-tsuri-card-hdr";

    const titleWrap = document.createElement("div");
    const kicker = document.createElement("div");
    kicker.className = "vc-tsuri-kicker";
    kicker.textContent = "Structural Bridge Check & Alignment Jig";
    const title = document.createElement("h4");
    title.className = "vc-tsuri-title";
    title.textContent = "Bridge Strength Check & 90° Corner Stacking Jig";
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

    // 3-Column Bridge & Jig Summary Strip
    const kpiGrid = document.createElement("div");
    kpiGrid.className = "vc-tsuri-kpis";
    const kpiSpecs = [
      {
        lbl: "Min Bridge Neck",
        val: layers.length ? `${overallMinMm.toFixed(2)} mm` : "—",
        sub: `Floor ${targetMm.toFixed(2)} mm`,
      },
      {
        lbl: "Sheet Integrity",
        val: certified ? "Verified" : "Reinforce",
        sub: `${layers.length} cut layers`,
      },
      {
        lbl: "90° Jig Size",
        val: `${jigWMm.toFixed(1)}×${jigHMm.toFixed(1)} mm`,
        sub: "1:1 Scale",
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

        const neckMm = Number(layer.min_neck_mm) || 0;
        const pcCount = Number(layer.piece_count) || 0;
        const cfCount = Number(layer.confetti_count) || 0;
        const singleOk = Boolean(layer.single_piece_verified);
        const zeroCfOk = Boolean(layer.zero_confetti_verified);
        const tone = classifyNeckTone(neckMm, targetMm, !zeroCfOk || !singleOk);

        const swatch = document.createElement("span");
        swatch.className = "vc-tsuri-swatch";
        swatch.style.backgroundColor = String(layer.fill_hex || "#1B2A4A");
        row.appendChild(swatch);

        const code = document.createElement("span");
        code.className = "vc-tsuri-layer-code";
        code.textContent = shortLayerCode(layer.layer_id, idx);
        code.title = String(layer.layer_id || "");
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
    specTitle.textContent = `90° Corner Tray · ${spanWMm.toFixed(1)}×${spanHMm.toFixed(1)} mm`;
    specList.appendChild(specTitle);

    const lines = [
      `Base apron with thumb-lift notch`,
      `${railWMm.toFixed(0)} mm corner rail (${riserCopies}× spacers) + corner relief`,
      `2.0 mm top guide · 5× alignment pinholes`,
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
