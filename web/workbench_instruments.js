/* VibeCut — Tactile Light-Table, Spatial Nano Banana Highlighter, SVG Paper-Theater & Bench Ritual Module
 * Single responsibility: Drives the 1:1 Joy Xtra cutting-mat bezel, Dual-Kelvin & Z-exploded SVG Paper-Theater,
 * Nano Banana spatial region highlight/comment callouts, Squint-Test & Z-rebate physics, Face-Down Flip Bench Assembly,
 * and Color-Sorted Cricut Mat Queue using app.js's shared dual-transport apiFetch.
 */
"use strict";

(() => {
  if (typeof window === "undefined") return;

  const JOY_XTRA_SAFE_W_MM = 208.13;
  const JOY_XTRA_SAFE_H_MM = 271.63;

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function hexToRgb(hex) {
    const clean = String(hex || "").trim().replace(/^#/, "");
    if (!/^[0-9a-fA-F]{6}$/.test(clean)) return [128, 128, 128];
    return [
      parseInt(clean.slice(0, 2), 16),
      parseInt(clean.slice(2, 4), 16),
      parseInt(clean.slice(4, 6), 16),
    ];
  }

  function rgbToCieLStar(hex) {
    const [r8, g8, b8] = hexToRgb(hex);
    const lin = (c) => {
      const s = c / 255.0;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    const y = 0.2126 * lin(r8) + 0.7152 * lin(g8) + 0.0722 * lin(b8);
    return y <= 0.008856 ? 903.3 * y : 116.0 * Math.pow(y, 1.0 / 3.0) - 16.0;
  }

  function describeBbox1000(bbox) {
    const [y0, x0, y1, x1] = bbox;
    const cy = 0.5 * (y0 + y1);
    const cx = 0.5 * (x0 + x1);
    const v = cy < 360 ? "Upper" : cy > 640 ? "Lower" : "Middle";
    const h = cx < 360 ? "Left" : cx > 640 ? "Right" : "Center";
    return v === "Middle" && h === "Center" ? "Center" : `${v}-${h}`;
  }

  function describeStockFit(wMm, hMm) {
    const lo = Math.min(wMm, hMm);
    const hi = Math.max(wMm, hMm);
    if (lo <= 105.0 && hi <= 155.0) return 'Scrap-Bin Friendly (fits 4.2×6" offcut)';
    if (lo <= 204.0 && hi <= 268.0) return 'US Letter 8.5×11" Ready';
    return 'Trimmed 8.5×12" Mat Sheet';
  }

  function materialRecipeForFinish(finish) {
    const f = String(finish || "matte").toLowerCase();
    if (f === "glitter") {
      return {
        mat: "Green StandardGrip Mat",
        dial: "Glitter Cardstock (foil-clean blade · ≥1.35mm necks)",
      };
    }
    if (f === "metallic_foil") {
      return {
        mat: "Lightly Seasoned Green Mat",
        dial: "Foil Poster Board / Heavy Cardstock (brayer edges)",
      };
    }
    if (f === "shimmer") {
      return {
        mat: "Seasoned Blue LightGrip Mat",
        dial: "Medium Cardstock 80 lb (pearl side UP)",
      };
    }
    if (f === "vellum") {
      return {
        mat: "Well-Seasoned Blue LightGrip Mat",
        dial: "Vellum (diffuser sheet)",
      };
    }
    return {
      mat: "Seasoned Blue LightGrip Mat",
      dial: "Cardstock for Intricate Cuts (2× light pass · brayer)",
    };
  }

  function parseCompiledSvgLayers(svgText) {
    if (!svgText || typeof DOMParser === "undefined") return null;
    try {
      const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
      const root = doc.querySelector("svg");
      if (!root) return null;
      const viewBox = root.getAttribute("viewBox") || "0 0 360 504";
      const topGroups = Array.from(root.children).filter(
        (el) => el.tagName && el.tagName.toLowerCase() === "g"
      );
      if (!topGroups.length) {
        return {
          viewBox,
          groups: [{ id: "L00_Sheet", index: 0, innerSvg: root.innerHTML }],
        };
      }
      return {
        viewBox,
        groups: topGroups.map((g, idx) => ({
          id: g.getAttribute("id") || `L${String(idx).padStart(2, "0")}`,
          index: idx,
          outerSvg: g.outerHTML,
        })),
      };
    } catch (_e) {
      return null;
    }
  }

  function createController(bridge) {
    const instState = {
      illumination: "daylight", // "daylight" | "warm_2700k" | "cool_6000k"
      stageViewMode: "elevation", // "elevation" | "theater"
      xrayLens: "normal", // "normal" | "cut_paths" | "squint"
      matUnits: "mm", // "mm" | "in" | "off"
      zSpreadPct: 56,
      tiltXDeg: 10,
      tiltYDeg: -14,
      hoveredLayerIdx: null,
      soloLayerIdx: null,
      dockSwapLayerIdx: null,

      // Spatial Region Highlighter (Native Nano Banana visual prompting)
      annotating: false,
      regionPins: [], // [{ id, bbox_1000: [y0,x0,y1,x1], label, comment, target_artifact }]
      selectedPinId: null,
      dragStartNorm: null,
      draftDragBox: null,

      // SVG cache for Paper-Theater & Bench Assembly
      svgCacheKey: "",
      parsedSvg: null,
      svgLoadingKey: "",
      svgLoadingPromise: null,

      // Bench Assembly Choreographer
      benchMode: "interactive", // "interactive" | "sheet"
      benchStepIdx: 0,
      benchFlippedBack: false,
      benchSpotDiff: false,
    };

    const $ = (id) => (typeof document !== "undefined" ? document.getElementById(id) : null);

    /* ----------------------------------------------------------------
     * Starter Cards CSS Swatch Fans & Welcome Tactile Spec Tokens
     * ---------------------------------------------------------------- */

    function decorateStarterCards() {
      if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return;
      document.querySelectorAll(".idea-card").forEach((card) => {
        if (card.querySelector(".idea-swatch-fan")) return;
        const palRaw = (card.dataset && card.dataset.ideaPalette) || "";
        const hexes = palRaw
          .split(",")
          .map((s) => s.trim())
          .filter((s) => /^#[0-9a-fA-F]{6}$/.test(s));
        const strongEl = card.querySelector("strong");
        const spanEl = card.querySelector("span");
        if (strongEl && spanEl) {
          spanEl.classList.add("idea-card-spec");
          const copyWrap = document.createElement("div");
          copyWrap.className = "idea-card-copy";
          copyWrap.appendChild(strongEl);
          copyWrap.appendChild(spanEl);
          card.innerHTML = "";
          card.appendChild(copyWrap);
        }
        if (hexes.length) {
          const fan = document.createElement("span");
          fan.className = "idea-swatch-fan";
          fan.setAttribute("aria-hidden", "true");
          hexes.slice(0, 5).forEach((hx) => {
            const leaf = document.createElement("i");
            leaf.className = "idea-swatch-leaf";
            leaf.style.background = hx;
            fan.appendChild(leaf);
          });
          card.appendChild(fan);
        }
      });
    }

    function renderTactileSpecTokens(spec) {
      const host = $("welcome-tactile-tokens");
      if (!host || !spec) return;
      host.innerHTML = "";

      const presetOrder = ["5x7", "6in", "8x8", "4in"];
      const presetLabels = {
        "5x7": '5×7" (127×178 mm)',
        "6in": '6×6" (152×152 mm)',
        "8x8": '8×8" (203×203 mm)',
        "4in": '4" (102×102 mm)',
      };
      const curPreset = spec.size_preset && presetLabels[spec.size_preset] ? spec.size_preset : "5x7";

      const mkToken = (kicker, text, title, onClick, accent = false) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `tactile-spec-token${accent ? " tactile-spec-token--accent" : ""}`;
        btn.title = title;
        if (kicker) {
          const k = document.createElement("span");
          k.className = "tactile-token-kicker";
          k.textContent = kicker;
          btn.appendChild(k);
        }
        const v = document.createElement("span");
        v.textContent = text;
        btn.appendChild(v);
        btn.addEventListener("click", onClick);
        return btn;
      };

      host.appendChild(
        mkToken("Size", presetLabels[curPreset], "Click to cycle Joy Xtra physical card size", () => {
          const nextP = presetOrder[(presetOrder.indexOf(curPreset) + 1) % presetOrder.length];
          bridge.patchDraftSpec({ size_preset: nextP }, "size");
        })
      );

      const frameOrder = ["arch", "oval", "scalloped", "none"];
      const curFrame = spec.frame_shape || "none";
      const frameLbl = curFrame === "none" ? "Frameless" : `${curFrame[0].toUpperCase()}${curFrame.slice(1)} Frame`;
      host.appendChild(
        mkToken("Aperture", frameLbl, "Click to cycle die-cut frame aperture", () => {
          const nextF = frameOrder[(frameOrder.indexOf(curFrame) + 1) % frameOrder.length];
          bridge.patchDraftSpec({ frame_shape: nextF === "none" ? null : nextF }, "frame_shape");
        })
      );

      const layerCycle = [8, 10, 12, 14];
      const curL = Number(spec.max_layers || 10);
      const profLbl = spec.style_profile === "contour_relief" ? "Contour" : "Classic";
      host.appendChild(
        mkToken("Stack", `${curL}L · ${profLbl}`, "Click to cycle cardstock sheet depth", () => {
          const idx = layerCycle.indexOf(curL);
          const nextL = layerCycle[(idx + 1) % layerCycle.length];
          const nextProf = nextL >= 14 ? "contour_relief" : "classic";
          bridge.patchDraftSpec({ max_layers: nextL, style_profile: nextProf }, "layer_count");
        })
      );

      const topolLbl = spec.allow_multipiece_applique ? "Multi-Piece Appliqué" : "Zero-Tweezer 1-Piece";
      host.appendChild(
        mkToken("Sheets", topolLbl, "Click to toggle single-piece intact sheets vs appliqué", () => {
          bridge.patchDraftSpec({ allow_multipiece_applique: !spec.allow_multipiece_applique }, "allow_multipiece_applique");
        })
      );

      host.appendChild(
        mkToken("", "1:1 Cutting Mat ↗", "Open the calibrated 1:1 Joy Xtra Light-Table stage directly", () => {
          bridge.openLightTablePreview();
        }, true)
      );
    }

    /* ----------------------------------------------------------------
     * Calibrated 1:1 Joy Xtra Cutting-Mat Rulers & Optical Modes
     * ---------------------------------------------------------------- */

    function renderMatRulersAndTelemetry(proj, spec) {
      const bezel = $("joy-xtra-mat-bezel");
      const topRuler = $("mat-ruler-top");
      const leftRuler = $("mat-ruler-left");
      const footer = $("mat-telemetry-footer");
      if (!bezel) return;

      bezel.dataset.illumination = instState.illumination;
      bezel.dataset.xrayLens = instState.xrayLens;
      bezel.dataset.matUnits = instState.matUnits;

      const sp = (proj && proj.spec) || spec || {};
      const wMm = Number((proj && proj.compiled_w_mm) || sp.w_mm || 127.0);
      const hMm = Number((proj && proj.compiled_h_mm) || sp.h_mm || 177.8);

      if (topRuler && instState.matUnits !== "off") {
        if (instState.matUnits === "in") {
          topRuler.innerHTML = '<span>0"</span><span>2"</span><span>4"</span><span>6"</span><span>8.2" Safe</span>';
        } else {
          topRuler.innerHTML = "<span>0 mm</span><span>50</span><span>100</span><span>150</span><span>208.1 mm Safe</span>";
        }
      }
      if (leftRuler && instState.matUnits !== "off") {
        if (instState.matUnits === "in") {
          leftRuler.innerHTML = '<span>0</span><span>3"</span><span>6"</span><span>9"</span><span>10.7"</span>';
        } else {
          leftRuler.innerHTML = "<span>0</span><span>70</span><span>140</span><span>210</span><span>271</span>";
        }
      }

      if (footer) {
        const wIn = (wMm / 25.4).toFixed(2);
        const hIn = (hMm / 25.4).toFixed(2);
        const stockFit = describeStockFit(wMm, hMm);
        const wasmOk = Boolean(proj && proj.wasm_pass);
        const topol = sp.allow_multipiece_applique ? "Multi-Piece Appliqué" : "Zero-Tweezer 1-Piece";
        footer.innerHTML = `
          <span>${wMm.toFixed(1)} × ${hMm.toFixed(1)} mm (${wIn} × ${hIn}") · Max ${JOY_XTRA_SAFE_W_MM}×${JOY_XTRA_SAFE_H_MM} mm</span>
          <span class="mat-telemetry-pills">
            <span class="mat-cal-badge">${wasmOk ? "1:1 True-Size · 0.000 mm Drift ✓" : "1:1 Joy Xtra Calibrated"}</span>
            <span class="mat-stock-badge">${stockFit}</span>
            <span class="mat-stock-badge">${topol}</span>
          </span>
        `;
      }

      // Sync toolbar button active states
      document.querySelectorAll("[data-lt-illum]").forEach((b) => {
        const act = b.dataset.ltIllum === instState.illumination;
        b.classList.toggle("active", act);
        b.setAttribute("aria-pressed", act ? "true" : "false");
      });
      document.querySelectorAll("[data-lt-view]").forEach((b) => {
        const act = b.dataset.ltView === instState.stageViewMode;
        b.classList.toggle("active", act);
        b.setAttribute("aria-pressed", act ? "true" : "false");
      });
      document.querySelectorAll("[data-lt-lens]").forEach((b) => {
        const act = b.dataset.ltLens === instState.xrayLens;
        b.classList.toggle("active", act);
        b.setAttribute("aria-pressed", act ? "true" : "false");
      });
      const unitBtn = $("lt-units-toggle-btn");
      if (unitBtn) {
        const lbl = instState.matUnits === "mm" ? "Mat: mm" : instState.matUnits === "in" ? "Mat: in" : "Mat: Clean";
        unitBtn.textContent = lbl;
      }
      const annBtn = $("stage-annotate-toggle-btn");
      if (annBtn) {
        annBtn.classList.toggle("active", instState.annotating);
        annBtn.setAttribute("aria-pressed", instState.annotating ? "true" : "false");
      }
    }

    /* ----------------------------------------------------------------
     * Compiled SVG Loader & In-Stage CSS-3D Paper-Theater Renderer
     * ---------------------------------------------------------------- */

    async function ensureProjectSvgLoaded(proj) {
      const files = (proj && proj.files) || {};
      if (!files.cricut_svg || !proj.project_id) {
        instState.parsedSvg = null;
        instState.svgCacheKey = "";
        return null;
      }
      const key = `${proj.project_id}:v${proj.version || 1}`;
      if (instState.svgCacheKey === key && instState.parsedSvg) {
        return instState.parsedSvg;
      }
      if (instState.svgLoadingKey === key && instState.svgLoadingPromise) {
        return instState.svgLoadingPromise;
      }
      instState.svgLoadingKey = key;
      const p = (async () => {
        try {
          const svgTxt = await bridge.fetchArtifactText(files.cricut_svg, proj.version || 1);
          const parsed = parseCompiledSvgLayers(svgTxt);
          if (parsed) {
            instState.svgCacheKey = key;
            instState.parsedSvg = parsed;
          }
          return parsed;
        } catch (_e) {
          return null;
        } finally {
          if (instState.svgLoadingKey === key) {
            instState.svgLoadingKey = "";
            instState.svgLoadingPromise = null;
          }
        }
      })();
      instState.svgLoadingPromise = p;
      return p;
    }

    function syncPaperTheaterVisibility(proj) {
      const theaterWrap = $("paper-theater-wrap");
      const singleWrap = $("stage-single-wrap");
      const compareWrap = $("stage-compare-wrap");
      const viewCluster = $("lt-view-mode-cluster");
      const hasSvg = Boolean(proj && proj.files && proj.files.cricut_svg);
      if (viewCluster) viewCluster.classList.toggle("hidden", !hasSvg);
      if (!hasSvg && instState.stageViewMode === "theater") {
        instState.stageViewMode = "elevation";
      }
      if (!theaterWrap) return;
      const showTheater = hasSvg && instState.stageViewMode === "theater" && !bridge.isCompareSplit();
      theaterWrap.classList.toggle("hidden", !showTheater);
      if (showTheater) {
        if (singleWrap) singleWrap.classList.add("hidden");
        if (compareWrap) compareWrap.classList.add("hidden");
        renderPaperTheaterStack(proj);
      } else if (!bridge.isCompareSplit() && singleWrap && proj) {
        singleWrap.classList.remove("hidden");
      }
    }

    async function renderPaperTheaterStack(proj) {
      const stackEl = $("paper-theater-stack");
      if (!stackEl || !proj) return;
      const parsed = instState.parsedSvg || (await ensureProjectSvgLoaded(proj));
      if (!parsed || !parsed.groups.length) {
        stackEl.innerHTML = '<p class="empty-hint">Loading 1:1 SVG cardstock planes…</p>';
        return;
      }
      const sp = proj.spec || {};
      const wMm = Number(proj.compiled_w_mm || sp.w_mm || 127.0);
      const hMm = Number(proj.compiled_h_mm || sp.h_mm || 177.8);
      const ratio = wMm / Math.max(hMm, 1.0);
      const boxH = 290;
      const boxW = Math.round(clamp(boxH * ratio, 170, 360));
      const effH = Math.round(boxW / Math.max(ratio, 0.2));
      stackEl.style.width = `${boxW}px`;
      stackEl.style.height = `${effH}px`;

      const n = parsed.groups.length;
      const spreadPx = (instState.zSpreadPct / 100.0) * Math.min(22, 160 / Math.max(1, n));
      stackEl.style.transform = `rotateX(${instState.tiltXDeg.toFixed(1)}deg) rotateY(${instState.tiltYDeg.toFixed(1)}deg)`;
      stackEl.innerHTML = "";

      parsed.groups.forEach((g, idx) => {
        const zOffset = (idx - (n - 1) * 0.5) * spreadPx;
        const isHovered = instState.hoveredLayerIdx === idx;
        const isSolo = instState.soloLayerIdx !== null;
        const ghost = (isSolo && instState.soloLayerIdx !== idx) || (instState.hoveredLayerIdx !== null && !isHovered);
        const pullX = isHovered ? 16 : 0;

        const svgNS = "http://www.w3.org/2000/svg";
        const svg = document.createElementNS(svgNS, "svg");
        svg.setAttribute("viewBox", parsed.viewBox);
        svg.setAttribute(
          "class",
          `paper-theater-plane${ghost ? " ghosted" : ""}${isHovered ? " highlighted" : ""}`
        );
        svg.style.transform = `translate3d(${pullX}px, 0px, ${zOffset.toFixed(1)}px)`;
        svg.innerHTML = g.outerSvg || g.innerSvg || "";
        stackEl.appendChild(svg);
      });

      const zReadout = $("theater-z-readout");
      if (zReadout) zReadout.textContent = `Z-Fan ${instState.zSpreadPct}%`;
    }

    /* ----------------------------------------------------------------
     * Spatial Region Highlight & Nano Banana Visual Commenting
     * ---------------------------------------------------------------- */

    function syncAnnotatorBounds() {
      const layer = $("region-annotator-layer");
      const img = $("preview-25d-img");
      const frame = $("stage-single-wrap");
      if (!layer || !img || !frame || frame.classList.contains("hidden")) {
        if (layer) layer.classList.add("hidden");
        return;
      }
      const fRect = frame.getBoundingClientRect();
      const iRect = img.getBoundingClientRect();
      if (!iRect.width || !iRect.height || !fRect.width) {
        layer.classList.add("hidden");
        return;
      }
      layer.classList.remove("hidden");
      layer.style.left = `${Math.round(iRect.left - fRect.left)}px`;
      layer.style.top = `${Math.round(iRect.top - fRect.top)}px`;
      layer.style.width = `${Math.round(iRect.width)}px`;
      layer.style.height = `${Math.round(iRect.height)}px`;
      layer.classList.toggle("annotating", instState.annotating);
      renderRegionPinsOverlay();
    }

    function setAnnotatingMode(on) {
      instState.annotating = Boolean(on);
      if (instState.annotating && instState.stageViewMode === "theater") {
        instState.stageViewMode = "elevation";
        syncPaperTheaterVisibility(bridge.getCurrentProject());
      }
      const hint = $("region-annotate-hint");
      if (hint) hint.classList.toggle("hidden", !instState.annotating);
      renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
      syncAnnotatorBounds();
    }

    function addOrUpdatePinFromBbox1000(bbox1000, initialComment = "") {
      const nextId = instState.regionPins.length + 1;
      const pin = {
        id: nextId,
        bbox_1000: bbox1000,
        label: describeBbox1000(bbox1000),
        comment: initialComment,
        target_artifact: bridge.getFocusedArtifactKey() || "source_img",
      };
      instState.regionPins.push(pin);
      instState.selectedPinId = pin.id;
      renderRegionPinsOverlay();
      renderComposerRegionPins();
      openPinCommentPopover(pin.id);
      return pin;
    }

    function renumberPins() {
      instState.regionPins.forEach((p, i) => {
        p.id = i + 1;
      });
    }

    function removeRegionPin(pinId) {
      instState.regionPins = instState.regionPins.filter((p) => p.id !== pinId);
      renumberPins();
      if (instState.selectedPinId === pinId) {
        instState.selectedPinId = null;
      }
      closePinCommentPopover();
      renderRegionPinsOverlay();
      renderComposerRegionPins();
      persistPinsToProject();
    }

    function renderRegionPinsOverlay() {
      const layer = $("region-annotator-layer");
      if (!layer) return;
      layer.innerHTML = "";
      const boxes = [...instState.regionPins];
      if (instState.draftDragBox) {
        boxes.push({
          id: instState.regionPins.length + 1,
          bbox_1000: instState.draftDragBox,
          label: describeBbox1000(instState.draftDragBox),
          comment: "",
          _draft: true,
        });
      }
      boxes.forEach((pin) => {
        const [y0, x0, y1, x1] = pin.bbox_1000;
        const box = document.createElement("div");
        box.className = `region-box-pin${instState.selectedPinId === pin.id ? " selected" : ""}`;
        box.dataset.pinId = String(pin.id);
        box.style.top = `${(y0 / 10).toFixed(2)}%`;
        box.style.left = `${(x0 / 10).toFixed(2)}%`;
        box.style.height = `${((y1 - y0) / 10).toFixed(2)}%`;
        box.style.width = `${((x1 - x0) / 10).toFixed(2)}%`;

        const tag = document.createElement("span");
        tag.className = "region-box-tag";
        const snippet = pin.comment ? ` · ${pin.comment.slice(0, 22)}${pin.comment.length > 22 ? "…" : ""}` : "";
        tag.textContent = `#${pin.id} ${pin.label}${snippet}`;
        box.appendChild(tag);

        if (!pin._draft) {
          box.addEventListener("mousedown", (e) => e.stopPropagation());
          box.addEventListener("click", (e) => {
            e.stopPropagation();
            instState.selectedPinId = pin.id;
            renderRegionPinsOverlay();
            openPinCommentPopover(pin.id);
          });
        }
        layer.appendChild(box);
      });
    }

    function openPinCommentPopover(pinId) {
      const pop = $("region-comment-popover");
      const pin = instState.regionPins.find((p) => p.id === pinId);
      if (!pop || !pin) return;
      pop.classList.remove("hidden");
      const titleEl = $("region-popover-title");
      const coordsEl = $("region-popover-coords");
      const inputEl = $("region-popover-input");
      if (titleEl) titleEl.textContent = `Region #${pin.id} · ${pin.label}`;
      if (coordsEl) coordsEl.textContent = `[${pin.bbox_1000.join(", ")}]`;
      if (inputEl) {
        inputEl.value = pin.comment || "";
        inputEl.focus();
      }
    }

    function closePinCommentPopover() {
      const pop = $("region-comment-popover");
      if (pop) pop.classList.add("hidden");
    }

    function renderComposerRegionPins() {
      const host = $("composer-region-pins");
      if (!host) return;
      if (!instState.regionPins.length) {
        host.innerHTML = "";
        host.classList.add("hidden");
        return;
      }
      host.classList.remove("hidden");
      host.innerHTML = "";
      instState.regionPins.forEach((p) => {
        const chip = document.createElement("span");
        chip.className = "region-pin-chip";
        const num = document.createElement("span");
        num.className = "region-pin-num";
        num.textContent = `#${p.id}`;
        const txt = document.createElement("span");
        txt.className = "region-pin-txt";
        txt.textContent = p.comment ? `${p.label}: "${p.comment}"` : `${p.label} (click to add comment)`;
        txt.style.cursor = "pointer";
        txt.addEventListener("click", () => {
          bridge.switchTab("25d");
          instState.selectedPinId = p.id;
          openPinCommentPopover(p.id);
        });
        const rm = document.createElement("button");
        rm.type = "button";
        rm.className = "region-pin-rm";
        rm.textContent = "×";
        rm.title = `Remove Region #${p.id}`;
        rm.setAttribute("aria-label", `Remove Region #${p.id}`);
        rm.addEventListener("click", () => removeRegionPin(p.id));
        chip.appendChild(num);
        chip.appendChild(txt);
        chip.appendChild(rm);
        host.appendChild(chip);
      });
    }

    async function persistPinsToProject() {
      const proj = bridge.getCurrentProject();
      if (!proj || !proj.project_id) return null;
      try {
        const res = await bridge.saveRegionAnnotations(
          proj.project_id,
          instState.regionPins,
          bridge.getFocusedArtifactKey() || "source_img"
        );
        bridge.syncHostContextForRegions(instState.regionPins, res && res.region_callout_url);
        return res;
      } catch (_e) {
        return null;
      }
    }

    async function saveActivePopoverPin({ applyNow = false } = {}) {
      const pin = instState.regionPins.find((p) => p.id === instState.selectedPinId);
      const inputEl = $("region-popover-input");
      if (pin && inputEl) {
        pin.comment = inputEl.value.trim();
      }
      renderRegionPinsOverlay();
      renderComposerRegionPins();
      closePinCommentPopover();
      await persistPinsToProject();
      if (applyNow) {
        const commented = instState.regionPins.filter((p) => p.comment);
        if (!commented.length) {
          bridge.toast("Type a comment describing what to change in the highlighted region.", "error");
          if (pin) openPinCommentPopover(pin.id);
          return;
        }
        setAnnotatingMode(false);
        await bridge.applyHighlightedRegionsWithNanoBanana(commented);
      }
    }

    /* ----------------------------------------------------------------
     * Docked Active Cardstock Swatch Fan (In-Situ 1-Click Recoloring)
     * ---------------------------------------------------------------- */

    function renderDockedSwatchFan(proj) {
      const dock = $("stage-swatch-dock");
      const fanHost = $("swatch-dock-fan");
      const pop = $("dock-quick-stash-popover");
      if (!dock || !fanHost) return;
      const swatches = (proj && Array.isArray(proj.swatches) && proj.swatches) || [];
      if (!swatches.length) {
        dock.classList.add("hidden");
        if (pop) pop.classList.add("hidden");
        return;
      }
      dock.classList.remove("hidden");
      fanHost.innerHTML = "";
      const specFin = (proj && proj.spec && proj.spec.palette_finishes) || {};

      swatches.forEach((sw) => {
        const idx = Number(sw.layer_idx);
        const hx = String(sw.swatch_hex || "#D8CFC0").toUpperCase();
        const fin = String(sw.finish || specFin[hx] || "matte").toLowerCase();
        const tab = document.createElement("button");
        tab.type = "button";
        tab.className = `dock-paper-tab${instState.dockSwapLayerIdx === idx ? " active" : ""}`;
        tab.dataset.dockLayer = String(idx);
        tab.title = `L${String(idx).padStart(2, "0")} · ${sw.swatch_name || hx} (${fin.replace(/_/g, " ")}) — click to swap from craft stash`;

        const chip = document.createElement("span");
        chip.className = `dock-paper-chip${fin !== "matte" ? ` swatch-chip-dot--${fin}` : ""}`;
        chip.style.background = hx;

        const lbl = document.createElement("span");
        lbl.textContent = `L${idx} ${(sw.swatch_name || hx).split(" ")[0]}`;

        tab.appendChild(chip);
        tab.appendChild(lbl);

        tab.addEventListener("mouseenter", () => {
          instState.hoveredLayerIdx = idx;
          if (instState.stageViewMode === "theater") renderPaperTheaterStack(proj);
        });
        tab.addEventListener("mouseleave", () => {
          instState.hoveredLayerIdx = null;
          if (instState.stageViewMode === "theater") renderPaperTheaterStack(proj);
        });
        tab.addEventListener("click", () => {
          instState.dockSwapLayerIdx = instState.dockSwapLayerIdx === idx ? null : idx;
          renderDockedSwatchFan(proj);
          renderDockQuickStashPopover(proj);
        });
        fanHost.appendChild(tab);
      });
    }

    function renderDockQuickStashPopover(proj) {
      const pop = $("dock-quick-stash-popover");
      if (!pop) return;
      if (instState.dockSwapLayerIdx === null || !proj) {
        pop.classList.add("hidden");
        return;
      }
      const lidx = instState.dockSwapLayerIdx;
      const curSw = (proj.swatches || []).find((s) => Number(s.layer_idx) === lidx);
      const catalog = bridge.getSwatchCatalog();
      pop.classList.remove("hidden");
      pop.innerHTML = "";

      const head = document.createElement("div");
      head.className = "dock-stash-head";
      head.innerHTML = `<span>Swap L${String(lidx).padStart(2, "0")} (${(curSw && curSw.swatch_name) || "Sheet"}) from 72-Color Craft Stash</span>`;
      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "btn btn-ghost btn-xs";
      closeBtn.textContent = "Close";
      closeBtn.addEventListener("click", () => {
        instState.dockSwapLayerIdx = null;
        pop.classList.add("hidden");
        renderDockedSwatchFan(proj);
      });
      head.appendChild(closeBtn);
      pop.appendChild(head);

      const grid = document.createElement("div");
      grid.className = "dock-stash-swatches";
      (catalog.length ? catalog : [
        { name: "Midnight Navy", hex: "#1B2A4A" },
        { name: "Forest Pine", hex: "#1B432C" },
        { name: "Crimson", hex: "#C8232C" },
        { name: "Warm Ivory", hex: "#F6F1E3" },
        { name: "Harvest Gold", hex: "#D4962A" },
        { name: "Espresso", hex: "#4E2B18" },
        { name: "Sage Leaf", hex: "#6F8F76" },
        { name: "Terracotta", hex: "#B85233" },
      ]).forEach((s) => {
        const dot = document.createElement("button");
        dot.type = "button";
        dot.className = "dock-stash-dot";
        dot.style.background = s.hex;
        dot.title = `${s.name} (${s.hex})`;
        dot.setAttribute("aria-label", `Swap L${lidx} to ${s.name}`);
        dot.addEventListener("click", () => {
          instState.dockSwapLayerIdx = null;
          pop.classList.add("hidden");
          bridge.quickRecolorLayer(lidx, s.hex);
        });
        grid.appendChild(dot);
      });
      pop.appendChild(grid);
    }

    /* ----------------------------------------------------------------
     * Stash & Layers: Z-Depth Frame Rebate Gauge & Squint-Test ΔL*
     * ---------------------------------------------------------------- */

    function renderZRebateAndSquintPhysics(proj) {
      const zCard = $("z-rebate-gauge-card");
      const sqStrip = $("squint-contrast-strip");
      const swatches = (proj && Array.isArray(proj.swatches) && proj.swatches) || [];
      const sp = (proj && proj.spec) || {};
      if (!zCard || !sqStrip) return;

      if (!swatches.length) {
        zCard.classList.add("hidden");
        sqStrip.classList.add("hidden");
        return;
      }

      // 1. Z-Depth Frame Rebate Budget (paper 0.25mm + foam spacers)
      const foamMm = Number(sp.zone_foam_mm || 0.8);
      let totalZMm = 0.0;
      swatches.forEach((sw, idx) => {
        const b = String(sw.bonding || "FOAM_TAPE").toUpperCase();
        if (idx === 0 || b === "BASE_SHEET") totalZMm += 0.25;
        else if (b === "FLAT_GLUE" || b === "ADHESIVE_SHEET") totalZMm += 0.28;
        else totalZMm += foamMm + 0.25;
      });
      const pct18 = clamp((totalZMm / 18.0) * 100.0, 6.0, 100.0);
      const warn = totalZMm > 12.7;
      zCard.classList.remove("hidden");
      zCard.innerHTML = `
        <div class="workbench-card-header" style="margin-bottom:4px">
          <div>
            <h3>Shadowbox Frame Rebate Depth Budget</h3>
            <p class="field-hint">${
              totalZMm <= 9.0
                ? "Fits Joy Xtra paper frames, Michaels Studio Decor & IKEA SANNAHED — back latches cleanly with zero crush."
                : totalZMm <= 12.7
                  ? "Fits Michaels Studio Decor (12.7 mm) & IKEA SANNAHED (18.0 mm) shadowbox frames."
                  : "Deep relief stack — use IKEA SANNAHED (18.0 mm) deep rebate frame."
            }</p>
          </div>
          <span class="slider-badge">${totalZMm.toFixed(1)} mm stack</span>
        </div>
        <div class="z-rebate-bar-track">
          <div class="z-rebate-bar-fill${warn ? " z-rebate-bar-fill--warn" : ""}" style="width:${pct18.toFixed(1)}%"></div>
        </div>
        <div class="z-rebate-benchmarks">
          <span>${totalZMm <= 9.0 ? "✓" : "•"} Paper Box 9.0 mm</span>
          <span>${totalZMm <= 12.7 ? "✓" : "•"} Michaels Studio Decor 12.7 mm</span>
          <span>${totalZMm <= 18.0 ? "✓" : "⚠"} IKEA SANNAHED 18.0 mm</span>
        </div>
      `;

      // 2. Adjacent-Layer Squint Test (CIE L* Luminance Separation)
      if (swatches.length < 2) {
        sqStrip.classList.add("hidden");
        return;
      }
      sqStrip.classList.remove("hidden");
      let lowPairs = 0;
      const chipsHtml = [];
      for (let i = 0; i < swatches.length - 1; i++) {
        const sA = swatches[i];
        const sB = swatches[i + 1];
        const dL = Math.abs(rgbToCieLStar(sA.swatch_hex) - rgbToCieLStar(sB.swatch_hex));
        const isLow = dL < 9.5 && sA.swatch_hex.toUpperCase() !== sB.swatch_hex.toUpperCase();
        if (isLow) lowPairs += 1;
        chipsHtml.push(`
          <span class="squint-pair-chip${isLow ? " squint-pair-chip--warn" : ""}" title="Luminance step between L${sA.layer_idx} and L${sB.layer_idx}: ΔL* ${dL.toFixed(1)}">
            <span class="squint-pair-dots">
              <i style="background:${sA.swatch_hex}"></i>
              <i style="background:${sB.swatch_hex}"></i>
            </span>
            <span>L${sA.layer_idx}↔L${sB.layer_idx} ΔL* ${Math.round(dL)}${isLow ? " ⚠" : ""}</span>
          </span>
        `);
      }
      sqStrip.innerHTML = `
        <div class="workbench-card-header" style="margin-bottom:2px">
          <div>
            <h3>"Squint Test" Adjacent-Layer Contrast Guardrail</h3>
            <p class="field-hint">${
              lowPairs === 0
                ? "All adjacent cardstock sheets maintain crisp figure-ground luminance separation."
                : `${lowPairs} adjacent sheet pair(s) have tight brightness contrast (ΔL* < 10) — toggle Squint L* lens on the Light Table before cutting.`
            }</p>
          </div>
        </div>
        <div class="squint-pairs-row">${chipsHtml.join("")}</div>
      `;
    }

    /* ----------------------------------------------------------------
     * Hands-On Bench Assembly Choreographer (Agrawala + Face-Down Flip)
     * ---------------------------------------------------------------- */

    async function renderBenchAssemblyPlayer(proj) {
      const player = $("bench-assembly-player");
      const bpWrap = $("blueprint-stage-wrap");
      const modeHeader = $("bench-mode-header");
      if (!player || !modeHeader) return;

      const swatches = (proj && Array.isArray(proj.swatches) && proj.swatches) || [];
      const hasBp = Boolean(proj && proj.files && proj.files.blueprint_png);
      const hasLayers = swatches.length > 0 && (hasBp || Boolean(proj && proj.files && proj.files.cricut_svg));

      modeHeader.classList.toggle("hidden", !hasLayers);
      if (!hasLayers) {
        player.classList.add("hidden");
        return;
      }

      document.querySelectorAll("[data-bench-mode]").forEach((b) => {
        const act = b.dataset.benchMode === instState.benchMode;
        b.classList.toggle("active", act);
        b.setAttribute("aria-pressed", act ? "true" : "false");
      });

      if (instState.benchMode === "sheet") {
        player.classList.add("hidden");
        if (bpWrap && hasBp) bpWrap.classList.remove("hidden");
        return;
      }

      if (bpWrap) bpWrap.classList.add("hidden");
      player.classList.remove("hidden");

      const n = swatches.length;
      instState.benchStepIdx = clamp(instState.benchStepIdx, 0, Math.max(0, n - 1));
      const step = instState.benchStepIdx;
      const sw = swatches[step];
      const bond = String(sw.bonding || (step === 0 ? "BASE_SHEET" : "FOAM_TAPE")).toUpperCase();
      const roleClean = sw.role ? sw.role.replace(/_/g, " ") : step === 0 ? "rear base sheet" : step === n - 1 ? "front frame" : "relief plane";
      const parsed = instState.parsedSvg || (await ensureProjectSvgLoaded(proj));

      let sheetSvgMarkup = "";
      if (parsed && parsed.groups.length) {
        const vbParts = String(parsed.viewBox || "0 0 360 504").trim().split(/[\s,]+/).map(Number);
        const vbW = vbParts.length === 4 && vbParts[2] > 0 ? vbParts[2] : 360;
        const vbH = vbParts.length === 4 && vbParts[3] > 0 ? vbParts[3] : 504;
        const ratio = vbW / Math.max(vbH, 1);
        const dispH = 216;
        const dispW = Math.round(clamp(dispH * ratio, 130, 230));
        const effDispH = Math.round(dispW / Math.max(ratio, 0.2));
        const gIdx = Math.min(step, parsed.groups.length - 1);
        const parts = [];
        if (!instState.benchFlippedBack) {
          for (let k = 0; k < gIdx; k++) {
            parts.push(`<g opacity="${instState.benchSpotDiff ? "0.14" : "0.28"}">${parsed.groups[k].outerSvg || ""}</g>`);
          }
        }
        parts.push(
          `<g style="${instState.benchSpotDiff ? "filter:drop-shadow(0 0 6px #ff2d55)" : ""}">${
            parsed.groups[gIdx].outerSvg || parsed.groups[gIdx].innerSvg || ""
          }</g>`
        );
        sheetSvgMarkup = `<svg width="${dispW}" height="${effDispH}" style="width:${dispW}px;height:${effDispH}px" viewBox="${parsed.viewBox}" role="img" aria-label="Assembly Step ${step + 1} Sheet Silhouette">${parts.join("")}</svg>`;
      } else {
        sheetSvgMarkup = `
          <svg width="165" height="220" style="width:165px;height:220px" viewBox="0 0 180 240" role="img" aria-label="Assembly Step ${step + 1} Cardstock Sheet">
            <rect x="10" y="10" width="160" height="220" rx="10" fill="${sw.swatch_hex || "#1B432C"}" stroke="rgba(255,255,255,0.4)" stroke-width="2"/>
            <ellipse cx="90" cy="116" rx="${Math.max(24, 62 - step * 6)}" ry="${Math.max(32, 82 - step * 7)}" fill="rgba(0,0,0,0.22)"/>
          </svg>
        `;
      }

      const bondInstruction =
        step === 0 || bond === "BASE_SHEET"
          ? "Solid Rear Base — lay face-UP flat on your desk (zero foam underneath)."
          : bond === "FLAT_GLUE"
            ? "Flush Appliqué / Sub-Stack — dot precision needle-tip low-water glue on back (no foam)."
            : "Foam Elevation — flip face-DOWN & apply ≥3.0 mm perimeter strips + ≥4×4 mm anti-sag pads 4 mm back from cut rims.";

      player.innerHTML = `
        <div class="bench-step-nav">
          <div class="bench-step-title-wrap">
            <span class="bench-step-kicker">Back-to-Front Assembly · Step ${step + 1} of ${n} (SVG L${String(sw.layer_idx).padStart(2, "0")})</span>
            <span class="bench-step-heading">${sw.swatch_name || sw.swatch_hex} · ${roleClean}</span>
          </div>
          <div class="lt-tool-cluster">
            <button type="button" id="bench-prev-btn" class="btn btn-secondary btn-xs" ${step === 0 ? "disabled" : ""}>← Prev Sheet</button>
            <button type="button" id="bench-next-btn" class="btn btn-primary btn-xs" ${step >= n - 1 ? "disabled" : ""}>Next Sheet →</button>
          </div>
        </div>

        <div class="lt-tool-cluster" style="justify-content:space-between">
          <div class="lt-pill-group" role="group" aria-label="Sheet Face Orientation">
            <button type="button" id="bench-face-front-btn" class="lt-pill-btn${!instState.benchFlippedBack ? " active" : ""}">
              Front View (Align &amp; Stack Face-Up)
            </button>
            <button type="button" id="bench-flip-toggle-btn" class="lt-pill-btn${instState.benchFlippedBack ? " active" : ""}">
              ↺ Flip Face-Down (Stick Foam on Back)
            </button>
          </div>
          <button type="button" id="bench-spot-diff-btn" class="btn btn-ghost btn-xs" aria-pressed="${instState.benchSpotDiff ? "true" : "false"}">
            ${instState.benchSpotDiff ? "✓ Contour Highlighted" : "Spot Unique Contour"}
          </button>
        </div>

        <div class="bench-step-stage${instState.benchFlippedBack ? " is-flipped-back" : ""}" id="bench-step-stage">
          ${
            instState.benchFlippedBack
              ? `<div class="bench-flip-banner" id="bench-flip-banner">↺ BACK OF SHEET (MIRRORED L↔R) — Apply ${
                  bond === "FLAT_GLUE" ? "needle-tip glue" : "≥ 3.0 mm foam strips"
                } inside dashed safe zone so nothing peeks from 45° side angles</div>`
              : ""
          }
          <div class="bench-sheet-canvas${instState.benchFlippedBack ? " mirrored" : ""}" id="bench-sheet-canvas">
            ${sheetSvgMarkup}
            ${instState.benchFlippedBack && step > 0 && bond !== "BASE_SHEET" ? '<div class="bench-foam-rim-overlay"></div>' : ""}
          </div>
        </div>

        <div class="bench-ritual-cards">
          <div class="bench-ritual-card">
            <strong>1. Unload Flat (Zero Curl)</strong>
            Flip sticky Cricut mat face-down on table and roll the mat away from the cardstock.
          </div>
          <div class="bench-ritual-card">
            <strong>2. Spacer / Adhesive</strong>
            ${bondInstruction}
          </div>
          <div class="bench-ritual-card">
            <strong>3. One-Touch Alignment</strong>
            ${
              step === n - 1
                ? "Final front frame: wipe inner shadowbox glass for lint/pet hair before latching back!"
                : "Align top-left corner & registration pinholes BEFORE pressing foam down."
            }
          </div>
        </div>
      `;

      const prevBtn = $("bench-prev-btn");
      const nextBtn = $("bench-next-btn");
      const frontBtn = $("bench-face-front-btn");
      const flipBtn = $("bench-flip-toggle-btn");
      const diffBtn = $("bench-spot-diff-btn");
      if (prevBtn) {
        prevBtn.addEventListener("click", () => {
          instState.benchStepIdx = Math.max(0, instState.benchStepIdx - 1);
          renderBenchAssemblyPlayer(proj);
        });
      }
      if (nextBtn) {
        nextBtn.addEventListener("click", () => {
          instState.benchStepIdx = Math.min(n - 1, instState.benchStepIdx + 1);
          renderBenchAssemblyPlayer(proj);
        });
      }
      if (frontBtn) {
        frontBtn.addEventListener("click", () => {
          instState.benchFlippedBack = false;
          renderBenchAssemblyPlayer(proj);
        });
      }
      if (flipBtn) {
        flipBtn.addEventListener("click", () => {
          instState.benchFlippedBack = !instState.benchFlippedBack;
          renderBenchAssemblyPlayer(proj);
        });
      }
      if (diffBtn) {
        diffBtn.addEventListener("click", () => {
          instState.benchSpotDiff = !instState.benchSpotDiff;
          renderBenchAssemblyPlayer(proj);
        });
      }
    }

    /* ----------------------------------------------------------------
     * Color-Sorted Cricut Mat Queue (#cricut-mat-queue-card)
     * ---------------------------------------------------------------- */

    function renderCricutMatQueue(proj) {
      const card = $("cricut-mat-queue-card");
      const grid = $("cricut-mat-queue-grid");
      if (!card || !grid) return;
      const swatches = (proj && Array.isArray(proj.swatches) && proj.swatches) || [];
      if (!swatches.length) {
        card.classList.add("hidden");
        return;
      }
      card.classList.remove("hidden");
      const specFin = (proj && proj.spec && proj.spec.palette_finishes) || {};
      const groups = new Map();
      swatches.forEach((sw, idx) => {
        const hx = String(sw.swatch_hex || "#D8CFC0").toUpperCase();
        const fin = String(sw.finish || specFin[hx] || "matte").toLowerCase();
        const key = `${hx}:${fin}`;
        if (!groups.has(key)) {
          groups.set(key, {
            hex: hx,
            name: sw.swatch_name || hx,
            finish: fin,
            steps: [],
            layers: [],
          });
        }
        const entry = groups.get(key);
        entry.steps.push(idx + 1);
        entry.layers.push(`L${String(sw.layer_idx).padStart(2, "0")}`);
      });

      grid.innerHTML = "";
      Array.from(groups.values()).forEach((g, mIdx) => {
        const rec = materialRecipeForFinish(g.finish);
        const item = document.createElement("div");
        item.className = "mat-queue-item";
        const multiNote =
          g.steps.length > 1
            ? ` · Pencil #${g.steps.join("/#")}↑ on back before unloading`
            : ` · Assembly Step ${g.steps[0]} (${g.layers[0]})`;
        item.innerHTML = `
          <div class="mat-queue-top">
            <span class="mat-queue-swatch${g.finish !== "matte" ? ` swatch-chip-dot--${g.finish}` : ""}" style="background:${g.hex}"></span>
            <span class="mat-queue-title">Mat ${mIdx + 1} · ${g.name}</span>
          </div>
          <div class="mat-queue-meta">${g.layers.join(", ")}${multiNote}</div>
          <div class="mat-queue-recipe">${rec.mat} · ${rec.dial}</div>
        `;
        grid.appendChild(item);
      });
    }

    /* ----------------------------------------------------------------
     * Event Wiring & Lifecycle Sync
     * ---------------------------------------------------------------- */

    function bindInstrumentEvents() {
      decorateStarterCards();

      // Optical Light-Table toolbar
      document.querySelectorAll("[data-lt-illum]").forEach((btn) => {
        btn.addEventListener("click", () => {
          instState.illumination = btn.dataset.ltIllum || "daylight";
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          bridge.saveUiPrefs({ illumination_mode: instState.illumination });
        });
      });

      document.querySelectorAll("[data-lt-view]").forEach((btn) => {
        btn.addEventListener("click", () => {
          instState.stageViewMode = btn.dataset.ltView || "elevation";
          if (instState.stageViewMode === "theater") {
            instState.annotating = false;
          }
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          syncPaperTheaterVisibility(bridge.getCurrentProject());
          syncAnnotatorBounds();
        });
      });

      document.querySelectorAll("[data-lt-lens]").forEach((btn) => {
        btn.addEventListener("click", () => {
          instState.xrayLens = btn.dataset.ltLens || "normal";
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
        });
      });

      const unitBtn = $("lt-units-toggle-btn");
      if (unitBtn) {
        unitBtn.addEventListener("click", () => {
          const order = ["mm", "in", "off"];
          instState.matUnits = order[(order.indexOf(instState.matUnits) + 1) % order.length];
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          bridge.saveUiPrefs({ mat_units: instState.matUnits });
        });
      }

      // Paper-Theater Z-Spread & Pointer Parallax
      const zSlider = $("theater-z-slider");
      if (zSlider) {
        zSlider.addEventListener("input", () => {
          instState.zSpreadPct = Number(zSlider.value || 56);
          renderPaperTheaterStack(bridge.getCurrentProject());
        });
      }

      const bezel = $("joy-xtra-mat-bezel");
      if (bezel) {
        bezel.addEventListener("mousemove", (e) => {
          if (instState.annotating) return;
          const r = bezel.getBoundingClientRect();
          if (!r.width || !r.height) return;
          const nx = ((e.clientX - r.left) / r.width - 0.5) * 2;
          const ny = ((e.clientY - r.top) / r.height - 0.5) * 2;
          if (instState.stageViewMode === "theater") {
            instState.tiltYDeg = clamp(-14 + nx * 12, -28, 28);
            instState.tiltXDeg = clamp(10 - ny * 10, -22, 24);
            const stackEl = $("paper-theater-stack");
            if (stackEl) {
              stackEl.style.transform = `rotateX(${instState.tiltXDeg.toFixed(1)}deg) rotateY(${instState.tiltYDeg.toFixed(1)}deg)`;
            }
          } else {
            const img = $("preview-25d-img");
            if (img && !document.getElementById("__cs_freeze_css")) {
              img.style.transform = `perspective(900px) rotateX(${(-ny * 3.5).toFixed(2)}deg) rotateY(${(nx * 4.5).toFixed(2)}deg)`;
            }
          }
        });
        bezel.addEventListener("mouseleave", () => {
          const img = $("preview-25d-img");
          if (img) img.style.transform = "";
        });
      }

      // Draft Light-Table Direct Manipulation on Live SVG Frame
      const liveSvgWrap = $("live-frame-svg-wrap");
      if (liveSvgWrap) {
        liveSvgWrap.style.cursor = "pointer";
        liveSvgWrap.title = "Click directly on the paper sheet to cycle Arch → Oval → Scalloped → Frameless";
        liveSvgWrap.addEventListener("click", () => {
          const sp = bridge.getDraftSpec() || {};
          const order = ["arch", "oval", "scalloped", "none"];
          const cur = sp.frame_shape || "none";
          const next = order[(order.indexOf(cur) + 1) % order.length];
          bridge.patchDraftSpec({ frame_shape: next === "none" ? null : next }, "frame_shape");
        });
      }

      // Spatial Region Highlighter (Native Nano Banana Visual Prompting)
      const annToggle = $("stage-annotate-toggle-btn");
      if (annToggle) {
        annToggle.addEventListener("click", () => setAnnotatingMode(!instState.annotating));
      }

      const img25d = $("preview-25d-img");
      if (img25d) {
        img25d.addEventListener("load", () => syncAnnotatorBounds());
      }
      window.addEventListener("resize", () => syncAnnotatorBounds());

      const annLayer = $("region-annotator-layer");
      if (annLayer) {
        const eventToNorm1000 = (ev) => {
          const r = annLayer.getBoundingClientRect();
          if (!r.width || !r.height) return [500, 500];
          const x = clamp(Math.round(((ev.clientX - r.left) / r.width) * 1000), 0, 1000);
          const y = clamp(Math.round(((ev.clientY - r.top) / r.height) * 1000), 0, 1000);
          return [y, x];
        };

        annLayer.addEventListener("mousedown", (e) => {
          if (!instState.annotating || e.button !== 0) return;
          e.preventDefault();
          instState.dragStartNorm = eventToNorm1000(e);
          instState.draftDragBox = null;
        });

        window.addEventListener("mousemove", (e) => {
          if (!instState.dragStartNorm) return;
          const [sy, sx] = instState.dragStartNorm;
          const [cy, cx] = eventToNorm1000(e);
          const y0 = clamp(Math.min(sy, cy), 0, 985);
          const y1 = clamp(Math.max(sy, cy), y0 + 15, 1000);
          const x0 = clamp(Math.min(sx, cx), 0, 985);
          const x1 = clamp(Math.max(sx, cx), x0 + 15, 1000);
          instState.draftDragBox = [y0, x0, y1, x1];
          renderRegionPinsOverlay();
        });

        window.addEventListener("mouseup", (e) => {
          if (!instState.dragStartNorm) return;
          const [sy, sx] = instState.dragStartNorm;
          const [ey, ex] = eventToNorm1000(e);
          instState.dragStartNorm = null;
          instState.draftDragBox = null;

          let y0 = Math.min(sy, ey);
          let y1 = Math.max(sy, ey);
          let x0 = Math.min(sx, ex);
          let x1 = Math.max(sx, ex);
          // Single-click spot highlight creates a clean 22% regional callout centered at click
          if (y1 - y0 < 24 && x1 - x0 < 24) {
            y0 = clamp(sy - 110, 0, 880);
            y1 = clamp(y0 + 220, y0 + 40, 1000);
            x0 = clamp(sx - 120, 0, 880);
            x1 = clamp(x0 + 240, x0 + 40, 1000);
          } else {
            y0 = clamp(y0, 0, 980);
            y1 = clamp(y1, y0 + 20, 1000);
            x0 = clamp(x0, 0, 980);
            x1 = clamp(x1, x0 + 20, 1000);
          }
          addOrUpdatePinFromBbox1000([y0, x0, y1, x1]);
        });
      }

      const popSaveBtn = $("region-popover-save-btn");
      const popApplyBtn = $("region-popover-apply-btn");
      const popDeleteBtn = $("region-popover-delete-btn");
      const popCloseBtn = $("region-popover-close-btn");
      const popInput = $("region-popover-input");
      if (popSaveBtn) popSaveBtn.addEventListener("click", () => saveActivePopoverPin({ applyNow: false }));
      if (popApplyBtn) popApplyBtn.addEventListener("click", () => saveActivePopoverPin({ applyNow: true }));
      if (popDeleteBtn) {
        popDeleteBtn.addEventListener("click", () => {
          if (instState.selectedPinId !== null) removeRegionPin(instState.selectedPinId);
        });
      }
      if (popCloseBtn) popCloseBtn.addEventListener("click", closePinCommentPopover);
      if (popInput) {
        popInput.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            saveActivePopoverPin({ applyNow: true });
          } else if (e.key === "Escape") {
            closePinCommentPopover();
          }
        });
      }

      // Bench Assembly mode switcher
      document.querySelectorAll("[data-bench-mode]").forEach((btn) => {
        btn.addEventListener("click", () => {
          instState.benchMode = btn.dataset.benchMode || "interactive";
          renderBenchAssemblyPlayer(bridge.getCurrentProject());
        });
      });

      // Topbar Light-Table quick toggle & MCP Host Chat Deck toggle
      const ltToggleBtn = $("toggle-light-table-btn");
      if (ltToggleBtn) {
        ltToggleBtn.addEventListener("click", () => bridge.toggleLightTablePeek());
      }
      const mcpChatBtn = $("mcp-toggle-chat-deck-btn");
      if (mcpChatBtn) {
        mcpChatBtn.addEventListener("click", () => {
          const main = $("atelier-main");
          if (main) {
            const exp = main.classList.toggle("mcp-chat-expanded");
            mcpChatBtn.setAttribute("aria-expanded", exp ? "true" : "false");
          }
        });
      }
    }

    return {
      state: instState,
      init() {
        bindInstrumentEvents();
        renderTactileSpecTokens(bridge.getDraftSpec());
        renderMatRulersAndTelemetry(null, bridge.getDraftSpec());
      },
      onDraftSpecUpdated(spec) {
        renderTactileSpecTokens(spec);
        renderMatRulersAndTelemetry(bridge.getCurrentProject(), spec);
      },
      onProjectRendered(proj, { prevProjectId = null } = {}) {
        if (!proj) {
          instState.regionPins = [];
          instState.selectedPinId = null;
          instState.parsedSvg = null;
          instState.svgCacheKey = "";
          instState.stageViewMode = "elevation";
          closePinCommentPopover();
          renderComposerRegionPins();
          renderDockedSwatchFan(null);
          renderMatRulersAndTelemetry(null, bridge.getDraftSpec());
          return;
        }
        if (prevProjectId !== proj.project_id) {
          instState.benchStepIdx = 0;
          instState.benchFlippedBack = false;
          instState.dockSwapLayerIdx = null;
          instState.regionPins = Array.isArray(proj.region_annotations)
            ? proj.region_annotations.map((p, i) => ({
                id: i + 1,
                bbox_1000: Array.isArray(p.bbox_1000) ? [...p.bbox_1000] : [250, 250, 550, 550],
                label: p.label || describeBbox1000(p.bbox_1000 || [250, 250, 550, 550]),
                comment: p.comment || "",
                target_artifact: p.target_artifact || "source_img",
              }))
            : [];
          // Auto-engage warm 2700K glow on LED lightboxes!
          if (proj.spec && proj.spec.mode === "led_lightbox") {
            instState.illumination = "warm_2700k";
          }
        }
        renderMatRulersAndTelemetry(proj, proj.spec);
        renderDockedSwatchFan(proj);
        renderZRebateAndSquintPhysics(proj);
        renderCricutMatQueue(proj);
        renderComposerRegionPins();
        syncPaperTheaterVisibility(proj);
        renderBenchAssemblyPlayer(proj);
        ensureProjectSvgLoaded(proj).then((parsed) => {
          if (parsed && bridge.getCurrentProject() && bridge.getCurrentProject().project_id === proj.project_id) {
            if (instState.stageViewMode === "theater") renderPaperTheaterStack(proj);
            if (bridge.getActiveTab() === "blueprint") renderBenchAssemblyPlayer(proj);
          }
        });
        setTimeout(() => syncAnnotatorBounds(), 30);
      },
      onArtifactFocused() {
        closePinCommentPopover();
        syncPaperTheaterVisibility(bridge.getCurrentProject());
        setTimeout(() => syncAnnotatorBounds(), 20);
      },
      onTabSwitched(tabId) {
        if (tabId === "25d") {
          setTimeout(() => syncAnnotatorBounds(), 20);
        } else if (tabId === "blueprint") {
          renderBenchAssemblyPlayer(bridge.getCurrentProject());
        } else if (tabId === "bom") {
          renderZRebateAndSquintPhysics(bridge.getCurrentProject());
        } else if (tabId === "export") {
          renderCricutMatQueue(bridge.getCurrentProject());
        }
      },
      applySavedUiPrefs(prefs) {
        if (!prefs || typeof prefs !== "object") return;
        if (prefs.illumination_mode && ["daylight", "warm_2700k", "cool_6000k"].includes(prefs.illumination_mode)) {
          instState.illumination = prefs.illumination_mode;
        }
        if (prefs.mat_units && ["mm", "in", "off"].includes(prefs.mat_units)) {
          instState.matUnits = prefs.mat_units;
        }
        renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
      },
      getActiveRegionAnnotations() {
        return instState.regionPins.map((p) => ({ ...p, bbox_1000: [...p.bbox_1000] }));
      },
      clearRegionAnnotations() {
        instState.regionPins = [];
        instState.selectedPinId = null;
        closePinCommentPopover();
        renderRegionPinsOverlay();
        renderComposerRegionPins();
      },
      programmaticHighlightAndComment(bbox1000, comment) {
        setAnnotatingMode(true);
        const pin = addOrUpdatePinFromBbox1000(bbox1000, comment);
        const inp = $("region-popover-input");
        if (inp) inp.value = comment;
        return pin;
      },
    };
  }

  window.VibeCutInstruments = {
    createController,
    rgbToCieLStar,
    describeBbox1000,
    parseCompiledSvgLayers,
  };
})();
