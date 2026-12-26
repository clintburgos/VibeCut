/* VibeCut — Swiss Die-Cut Industrialism, Live 6-Strata 3D Boot Specimen, Spatial Nano Banana Reticle & Bench Rituals
 * Single responsibility: Drives the 1:1 OLFA/Joy Xtra cutting-mat bezel, live 6-layer CSS-3D boot specimen,
 * Dual-Kelvin & Z-exploded SVG Paper-Theater, Nano Banana spatial region highlight/comment callouts,
 * Squint-Test & Z-rebate gauges, Face-Down Flip Bench Assembly, and Color-Sorted Cricut Mat Queue.
 */
"use strict";

(() => {
  if (typeof window === "undefined") return;

  const JOY_XTRA_SAFE_W_MM = 208.13;
  const JOY_XTRA_SAFE_H_MM = 271.63;

  const SPECIMEN_FOLIOS = [
    {
      code: "VC-01",
      shortTitle: "HEARTH ARCH",
      scene: "hearth",
      frame: "arch",
      preset: "5x7",
      palette: ["#1B2A4A", "#D4962A", "#4E2B18", "#1B432C", "#C8232C", "#F6F1E3"],
    },
    {
      code: "VC-02",
      shortTitle: "NUTCRACKER PINE",
      scene: "pine",
      frame: "arch",
      preset: "5x7",
      palette: ["#1B2A4A", "#D4962A", "#6E1E29", "#1B432C", "#C8232C", "#F6F1E3"],
    },
    {
      code: "VC-03",
      shortTitle: "CARDINAL OVAL",
      scene: "cardinal",
      frame: "oval",
      preset: "6in",
      palette: ["#1B2A4A", "#86BEE0", "#1B432C", "#D4962A", "#C8232C", "#F6F1E3"],
    },
    {
      code: "VC-04",
      shortTitle: "AURORA CABIN",
      scene: "aurora",
      frame: "arch",
      preset: "5x7",
      palette: ["#1B2A4A", "#7CC3C8", "#156B70", "#8FAE8B", "#D4962A", "#F6F1E3"],
    },
  ];

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function escHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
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
    if (lo <= 105.0 && hi <= 155.0) return 'Fits 4.2×6" Scrap';
    if (lo <= 204.0 && hi <= 268.0) return 'Fits US Letter 8.5×11"';
    return 'Fits 8.5×12" Mat Sheet';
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

  /* ------------------------------------------------------------------
   * Inline Multi-Layer SVG Relief Miniatures (Zero <img> Tags!)
   * ------------------------------------------------------------------ */

  function buildSpecimenMiniSvg(folioIdx) {
    const f = SPECIMEN_FOLIOS[folioIdx % SPECIMEN_FOLIOS.length];
    const [c0, c1, c2, c3, c4, c5] = f.palette;
    if (f.scene === "hearth") {
      return `<svg class="idea-preview-svg" width="42" height="54" viewBox="0 0 60 80" aria-hidden="true">
        <rect width="60" height="80" rx="4" fill="${c0}"/>
        <circle cx="30" cy="48" r="14" fill="${c1}" opacity="0.92"/>
        <path d="M12 34H48V74H12Z" fill="${c2}"/>
        <path d="M21 74V50A9 9 0 0 1 39 50V74Z" fill="${c1}"/>
        <path d="M10 30Q30 39 50 30V36H10Z" fill="${c3}"/>
        <rect x="19" y="34" width="6" height="13" fill="${c4}"/>
        <rect x="35" y="34" width="6" height="13" fill="${c4}"/>
        <path fill-rule="evenodd" fill="${c5}" d="M0 0H60V80H0ZM8 73V28A22 22 0 0 1 52 28V73Z"/>
      </svg>`;
    }
    if (f.scene === "pine") {
      return `<svg class="idea-preview-svg" width="42" height="54" viewBox="0 0 60 80" aria-hidden="true">
        <rect width="60" height="80" rx="4" fill="${c0}"/>
        <circle cx="30" cy="20" r="6" fill="${c1}"/>
        <polygon points="30,22 14,46 46,46" fill="${c3}"/>
        <polygon points="30,34 11,60 49,60" fill="${c3}"/>
        <polygon points="30,45 9,72 51,72" fill="${c3}"/>
        <circle cx="25" cy="44" r="2.6" fill="${c1}"/>
        <circle cx="35" cy="54" r="2.8" fill="${c4}"/>
        <circle cx="23" cy="62" r="2.6" fill="${c4}"/>
        <path fill-rule="evenodd" fill="${c2}" d="M0 0H60V80H0ZM7 74V27A23 23 0 0 1 53 27V74Z"/>
        <path fill-rule="evenodd" fill="${c5}" d="M3 3H57V77H3ZM10 72V28A20 20 0 0 1 50 28V72Z"/>
      </svg>`;
    }
    if (f.scene === "cardinal") {
      return `<svg class="idea-preview-svg" width="44" height="44" viewBox="0 0 64 64" aria-hidden="true">
        <rect width="64" height="64" rx="4" fill="${c0}"/>
        <circle cx="38" cy="22" r="11" fill="${c1}" opacity="0.88"/>
        <path d="M8 46Q32 34 56 44L56 58L8 58Z" fill="${c2}"/>
        <path d="M22 39L32 23L43 35L35 45L17 48Z" fill="${c4}"/>
        <polygon points="43,31 49,33 43,35" fill="${c3}"/>
        <path fill-rule="evenodd" fill="${c5}" d="M0 0H64V64H0ZM32 8A23 24 0 1 0 32.01 8Z"/>
      </svg>`;
    }
    return `<svg class="idea-preview-svg" width="42" height="54" viewBox="0 0 60 80" aria-hidden="true">
      <rect width="60" height="80" rx="4" fill="${c0}"/>
      <path d="M4 26Q26 12 56 22L56 34Q28 24 4 38Z" fill="${c1}" opacity="0.9"/>
      <path d="M4 36Q32 22 56 33L56 44Q30 34 4 46Z" fill="${c2}" opacity="0.88"/>
      <polygon points="15,36 6,66 24,66" fill="${c3}"/>
      <polygon points="46,34 36,66 56,66" fill="${c3}"/>
      <polygon points="31,42 18,53 44,53" fill="${c5}"/>
      <rect x="21" y="53" width="20" height="15" fill="#3B2416"/>
      <rect x="26" y="57" width="4" height="5" fill="${c4}"/>
      <rect x="32" y="57" width="4" height="5" fill="${c4}"/>
      <path fill-rule="evenodd" fill="${c5}" d="M0 0H60V80H0ZM8 73V28A22 22 0 0 1 52 28V73Z"/>
    </svg>`;
  }

  function createController(bridge) {
    const instState = {
      illumination: "daylight", // "daylight" | "warm_2700k" | "cool_6000k"
      stageViewMode: "elevation", // "elevation" | "theater" | "3d_orbit"
      xrayLens: "normal", // "normal" | "cut_paths" | "squint" | "tsuri_stress"
      matUnits: "mm", // "mm" | "in" | "off"
      zSpreadPct: 56,
      tiltXDeg: 10,
      tiltYDeg: -14,

      hoveredLayerIdx: null,
      soloLayerIdx: null,
      dockSwapLayerIdx: null,
      inspectMenuOpen: false,

      // Spatial Region Highlighter (Visual region callouts)
      annotating: false,
      regionPins: [], // [{ id, bbox_1000: [y0,x0,y1,x1], label, comment, target_artifact }]
      selectedPinId: null,
      dragStartNorm: null,
      draftDragBox: null,

      // SVG cache for 3D Layers & Assemble Guide
      svgCacheKey: "",
      parsedSvg: null,
      svgLoadingKey: "",
      svgLoadingPromise: null,

      // Assemble Step-by-Step Guide
      benchMode: "interactive", // "interactive" | "sheet"
      benchStepIdx: 0,
      benchFlippedBack: false,
      benchSpotDiff: false,

      // 4-Squad Maker Suite State
      makerSuiteCache: {},
      makerSuiteInFlight: {},
      tsuriActiveLayerIdx: null,
      couponPreviewSvg: "",
      couponPreviewMeta: null,
      couponPreviewOpen: false,
      heirloomDrawerPanel: null,
    };

    const $ = (id) => (typeof document !== "undefined" ? document.getElementById(id) : null);

    function setInspectMenuOpen(open) {
      instState.inspectMenuOpen = Boolean(open);
      const menu = $("lt-inspect-menu");
      const btn = $("lt-inspect-menu-btn");
      if (menu) menu.classList.toggle("hidden", !instState.inspectMenuOpen);
      if (btn && typeof btn.setAttribute === "function") {
        btn.setAttribute("aria-expanded", instState.inspectMenuOpen ? "true" : "false");
      }
    }

    function applyPaletteToDiorama(diorama, scene, palRaw) {
      if (!diorama) return;
      if (diorama.dataset) diorama.dataset.scene = scene || "hearth";
      if (!diorama.style || typeof diorama.style.setProperty !== "function") return;
      const hexes = String(palRaw || "")
        .split(",")
        .map((s) => s.trim().toUpperCase())
        .filter((s) => /^#[0-9A-F]{6}$/.test(s));
      if (hexes.length < 4) return;
      const byL = [...hexes].sort((a, b) => rgbToCieLStar(a) - rgbToCieLStar(b));
      const c1 = byL[0];
      const c6 = byL[byL.length - 1];
      const c5 = byL[Math.max(0, byL.length - 2)];
      const mids = byL.slice(1, Math.max(2, byL.length - 2));
      const c2 = mids[0] || byL[1] || c1;
      const c3 = mids[1] || c2;
      const c4 = mids[2] || c2;
      const accent = hexes.find((h) => h !== c1 && h !== c6 && h !== c5) || c3;
      const gold = hexes.find((h) => {
        const [r, g, b] = hexToRgb(h);
        return r > 180 && g > 120 && b < 110;
      }) || "#D4962A";
      diorama.style.setProperty("--diorama-c1", c1);
      diorama.style.setProperty("--diorama-c2", c2);
      diorama.style.setProperty("--diorama-c3", c3);
      diorama.style.setProperty("--diorama-c4", c4);
      diorama.style.setProperty("--diorama-c5", c5);
      diorama.style.setProperty("--diorama-c6", c6);
      diorama.style.setProperty("--diorama-accent", accent);
      diorama.style.setProperty("--diorama-gold", gold);
    }

    function resetDioramaPreview(diorama) {
      if (!diorama) return;
      if (diorama.dataset) diorama.dataset.scene = "hearth";
      if (diorama.style && typeof diorama.style.removeProperty === "function") {
        [
          "--diorama-c1",
          "--diorama-c2",
          "--diorama-c3",
          "--diorama-c4",
          "--diorama-c5",
          "--diorama-c6",
          "--diorama-accent",
          "--diorama-gold",
        ].forEach((prop) => diorama.style.removeProperty(prop));
      }
    }

    function initDioramaInteractions() {
      if (typeof document === "undefined") return;
      const diorama = $("t0-paper-diorama");
      const lightBtn = $("t0-diorama-light-toggle");

      if (diorama && typeof diorama.addEventListener === "function") {
        const svg = typeof diorama.querySelector === "function" ? diorama.querySelector(".t0-diorama-svg") : null;
        const layers = typeof diorama.querySelectorAll === "function"
          ? Array.from(diorama.querySelectorAll(".diorama-layer[data-depth]"))
          : [];
        diorama.addEventListener("mousemove", (e) => {
          if (typeof document.getElementById === "function" && document.getElementById("__cs_freeze_css")) return;
          if (typeof diorama.getBoundingClientRect !== "function") return;
          const r = diorama.getBoundingClientRect();
          if (!r || !r.width || !r.height) return;
          const nx = clamp(((e.clientX - r.left) / r.width - 0.5) * 2, -1, 1);
          const ny = clamp(((e.clientY - r.top) / r.height - 0.5) * 2, -1, 1);
          layers.forEach((layer) => {
            const depth = Number((layer.dataset && layer.dataset.depth) || 0);
            if (!layer.style) return;
            const dx = (nx * depth * 22).toFixed(2);
            const dy = (ny * depth * 14).toFixed(2);
            layer.style.transform = `translate3d(${dx}px, ${dy}px, 0)`;
          });
          if (svg && svg.style) {
            svg.style.transform = `rotateX(${(-ny * 3.0).toFixed(2)}deg) rotateY(${(nx * 4.2).toFixed(2)}deg)`;
          }
        });
        diorama.addEventListener("mouseleave", () => {
          layers.forEach((layer) => {
            if (layer.style) layer.style.transform = "";
          });
          if (svg && svg.style) svg.style.transform = "";
        });
      }

      if (lightBtn && typeof lightBtn.addEventListener === "function") {
        lightBtn.addEventListener("click", () => {
          const cur = (diorama && diorama.dataset && diorama.dataset.dioramaLight) || "daylight";
          const next = cur === "warm_2700k" ? "daylight" : "warm_2700k";
          if (diorama && diorama.dataset) diorama.dataset.dioramaLight = next;
          const isWarm = next === "warm_2700k";
          if (typeof lightBtn.setAttribute === "function") {
            lightBtn.setAttribute("aria-pressed", isWarm ? "true" : "false");
          }
          const lbl = typeof lightBtn.querySelector === "function" ? lightBtn.querySelector(".t0-light-label") : null;
          if (lbl) lbl.textContent = isWarm ? "2700K Lit" : "Daylight";
        });
      }

      if (typeof document.querySelectorAll === "function") {
        document.querySelectorAll(".idea-card").forEach((card) => {
          if (typeof card.addEventListener !== "function") return;
          const previewCard = () => {
            const ds = card.dataset || {};
            const getAttr = (k) => (typeof card.getAttribute === "function" ? card.getAttribute(k) : "") || "";
            const scene = ds.ideaScene || getAttr("data-idea-scene") || "hearth";
            const pal = ds.ideaPalette || getAttr("data-idea-palette") || "";
            applyPaletteToDiorama(diorama, scene, pal);
          };
          const restoreIfIdle = (ev) => {
            const nextTgt = ev && ev.relatedTarget;
            if (nextTgt && typeof nextTgt.closest === "function" && nextTgt.closest(".idea-card")) return;
            resetDioramaPreview(diorama);
          };
          card.addEventListener("mouseenter", previewCard);
          card.addEventListener("focus", previewCard);
          card.addEventListener("mouseleave", restoreIfIdle);
          card.addEventListener("blur", restoreIfIdle);
        });
      }
    }

    /* ----------------------------------------------------------------
     * Starter Specimen Folios (Inline 4-Layer SVGs + Stepped Colorplan)
     * ---------------------------------------------------------------- */

    function decorateStarterCards() {
      if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return;
      document.querySelectorAll(".idea-card").forEach((card, idx) => {
        if (card.querySelector(".idea-preview-svg") && card.querySelector(".idea-dots")) return;
        const palRaw = (card.dataset && card.dataset.ideaPalette) || "";
        const hexes = palRaw
          .split(",")
          .map((s) => s.trim())
          .filter((s) => /^#[0-9a-fA-F]{6}$/.test(s));

        const strongEl = card.querySelector("strong");
        const spanEl = card.querySelector(".idea-card-spec") || card.querySelector("span");
        if (strongEl && spanEl) {
          spanEl.classList.add("idea-card-spec");
          const thumbWrap = document.createElement("span");
          thumbWrap.className = "idea-card-thumb";
          thumbWrap.setAttribute("aria-hidden", "true");
          thumbWrap.innerHTML = buildSpecimenMiniSvg(idx);

          const bodyWrap = document.createElement("span");
          bodyWrap.className = "idea-card-body";
          bodyWrap.appendChild(strongEl);
          bodyWrap.appendChild(spanEl);

          if (hexes.length) {
            const dots = document.createElement("span");
            dots.className = "idea-dots";
            dots.setAttribute("aria-hidden", "true");
            hexes.slice(0, 4).forEach((hx) => {
              const dot = document.createElement("i");
              dot.style.background = hx;
              dots.appendChild(dot);
            });
            bodyWrap.appendChild(dots);
          }

          card.innerHTML = "";
          card.appendChild(thumbWrap);
          card.appendChild(bodyWrap);
        }
      });
    }

    function renderMatRulersAndTelemetry(proj, spec) {
      const bezel = $("joy-xtra-mat-bezel");
      const footer = $("mat-telemetry-footer");
      if (!bezel) return;

      bezel.dataset.illumination = instState.illumination;
      bezel.dataset.xrayLens = instState.xrayLens;
      bezel.dataset.matUnits = instState.matUnits;

      const sp = (proj && proj.spec) || spec || {};
      const wMm = Number((proj && proj.compiled_w_mm) || sp.w_mm || 127.0);
      const hMm = Number((proj && proj.compiled_h_mm) || sp.h_mm || 177.8);

      if (footer) {
        const wIn = (wMm / 25.4).toFixed(2);
        const hIn = (hMm / 25.4).toFixed(2);
        const stockFit = describeStockFit(wMm, hMm);
        const wasmOk = Boolean(proj && proj.wasm_pass);
        const topol = sp.allow_multipiece_applique ? "Multi-Piece Appliqué" : "1-Piece Sheets";
        const dimCaption =
          instState.matUnits === "off"
            ? "Joy Xtra 1:1 Scale"
            : instState.matUnits === "in"
              ? `${wIn} × ${hIn} in (Max ${(JOY_XTRA_SAFE_W_MM / 25.4).toFixed(1)}×${(JOY_XTRA_SAFE_H_MM / 25.4).toFixed(1)}")`
              : `${wMm.toFixed(1)} × ${hMm.toFixed(1)} mm (${wIn} × ${hIn}")`;
        footer.textContent = `${dimCaption} · ${wasmOk ? "Verified 1:1 Scale" : "1:1 Joy Xtra Scale"} · ${stockFit} · ${topol}`;
      }

      document.querySelectorAll("[data-lt-illum]").forEach((b) => {
        const act = b.dataset.ltIllum === instState.illumination;
        b.classList.toggle("active", act);
        if (typeof b.setAttribute === "function") b.setAttribute("aria-pressed", act ? "true" : "false");
      });
      const warmToggleBtn = $("lt-warm-toggle-btn");
      if (warmToggleBtn) {
        const warmOn = instState.illumination === "warm_2700k";
        warmToggleBtn.classList.toggle("active", warmOn);
        if (typeof warmToggleBtn.setAttribute === "function") {
          warmToggleBtn.setAttribute("aria-pressed", warmOn ? "true" : "false");
        }
      }
      const inspectBtn = $("lt-inspect-menu-btn");
      if (inspectBtn) {
        const hasCompare = typeof bridge.isCompareSplit === "function" && bridge.isCompareSplit();
        const inspectActive = instState.xrayLens !== "normal" || instState.illumination !== "daylight" || Boolean(hasCompare);
        inspectBtn.classList.toggle("active", inspectActive);
      }
      document.querySelectorAll("[data-lt-view]").forEach((b) => {
        const act = b.dataset.ltView === instState.stageViewMode;
        b.classList.toggle("active", act);
        if (typeof b.setAttribute === "function") b.setAttribute("aria-pressed", act ? "true" : "false");
      });
      document.querySelectorAll("[data-lt-lens]").forEach((b) => {
        const act = b.dataset.ltLens === instState.xrayLens;
        b.classList.toggle("active", act);
        if (typeof b.setAttribute === "function") b.setAttribute("aria-pressed", act ? "true" : "false");
      });
      const unitBtn = $("lt-units-toggle-btn");
      if (unitBtn) {
        const lbl = instState.matUnits === "mm" ? "Units: mm" : instState.matUnits === "in" ? "Units: in" : "Units: off";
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
      const orbitPanel = $("preview-panel-3d");
      const singleWrap = $("stage-single-wrap");
      const compareWrap = $("stage-compare-wrap");
      const viewCluster = $("lt-view-mode-cluster");
      const hasSvg = Boolean(proj && proj.files && proj.files.cricut_svg);
      const has3d = Boolean(proj && proj.files && proj.files.explorer_html);
      const hasAny3d = hasSvg || has3d;
      if (viewCluster) viewCluster.classList.toggle("hidden", !hasAny3d);
      const theaterBtn = typeof document !== "undefined" && document.querySelector ? document.querySelector('[data-lt-view="theater"]') : null;
      if (theaterBtn) theaterBtn.disabled = !hasSvg;
      if (!hasSvg && instState.stageViewMode === "theater") {
        instState.stageViewMode = "elevation";
      }
      if (!hasAny3d && instState.stageViewMode === "3d_orbit") {
        instState.stageViewMode = "elevation";
      }

      const showTheater = hasSvg && instState.stageViewMode === "theater" && !bridge.isCompareSplit();
      const showOrbit = hasAny3d && instState.stageViewMode === "3d_orbit" && !bridge.isCompareSplit();

      if (theaterWrap) theaterWrap.classList.toggle("hidden", !showTheater);
      if (orbitPanel) orbitPanel.classList.toggle("hidden", !showOrbit);

      if (showTheater) {
        if (singleWrap) singleWrap.classList.add("hidden");
        if (compareWrap) compareWrap.classList.add("hidden");
        renderPaperTheaterStack(proj);
      } else if (showOrbit) {
        if (singleWrap) singleWrap.classList.add("hidden");
        if (compareWrap) compareWrap.classList.add("hidden");
        if (has3d && typeof bridge.load3dExplorer === "function") {
          bridge.load3dExplorer(proj);
        }
      } else if (!bridge.isCompareSplit() && singleWrap && proj) {
        singleWrap.classList.remove("hidden");
      }
    }

    async function renderPaperTheaterStack(proj) {
      const stackEl = $("paper-theater-stack");
      if (!stackEl || !proj) return;
      const parsed = instState.parsedSvg || (await ensureProjectSvgLoaded(proj));
      if (!parsed || !parsed.groups.length) {
        stackEl.innerHTML = '<p class="empty-hint">Loading layered paper preview…</p>';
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
      if (zReadout) zReadout.textContent = `Depth ${instState.zSpreadPct}%`;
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
      syncTsuriStressOverlay(bridge.getCurrentProject());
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

    function clampPopoverToViewport(pop) {
      if (!pop || typeof window === "undefined" || typeof pop.getBoundingClientRect !== "function") return;
      if (pop.style) {
        pop.style.left = "";
        pop.style.top = "";
        pop.style.transform = "";
        pop.style.maxWidth = "";
      }
      const vw = Number(window.innerWidth || 0);
      if (vw > 0 && vw <= 600) {
        return;
      }
      const pRect = pop.getBoundingClientRect();
      if (!pRect || !pRect.width) return;
      const stageEl = $("stage-pane");
      const sRect = stageEl && typeof stageEl.getBoundingClientRect === "function" ? stageEl.getBoundingClientRect() : null;
      const minLeft = Math.max(8, sRect && sRect.width ? sRect.left + 8 : 8);
      const maxRight = Math.min(vw ? vw - 8 : pRect.right, sRect && sRect.width ? sRect.right - 8 : vw || pRect.right);
      if (pRect.left < minLeft || pRect.right > maxRight) {
        const availW = Math.max(220, Math.round(maxRight - minLeft));
        if (pop.style) {
          pop.style.maxWidth = `${availW}px`;
          pop.style.left = "50%";
          pop.style.transform = "translateX(-50%)";
        }
      }
    }

    function openPinCommentPopover(pinId) {
      const pop = $("region-comment-popover");
      const pin = instState.regionPins.find((p) => p.id === pinId);
      if (!pop || !pin) return;
      pop.classList.remove("hidden");
      const titleEl = $("region-popover-title");
      const coordsEl = $("region-popover-coords");
      const inputEl = $("region-popover-input");
      const proj = bridge.getCurrentProject();
      const sp = (proj && proj.spec) || bridge.getDraftSpec() || {};
      const wMm = Number((proj && proj.compiled_w_mm) || sp.w_mm || 127.0);
      const hMm = Number((proj && proj.compiled_h_mm) || sp.h_mm || 177.8);
      const [y0, x0, y1, x1] = pin.bbox_1000;
      const boxWMm = Math.max(1.0, ((x1 - x0) / 1000.0) * wMm).toFixed(1);
      const boxHMm = Math.max(1.0, ((y1 - y0) / 1000.0) * hMm).toFixed(1);
      if (titleEl) titleEl.textContent = `Region #${pin.id} · ${pin.label}`;
      if (coordsEl) coordsEl.textContent = `${boxWMm} × ${boxHMm} mm`;
      clampPopoverToViewport(pop);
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
     * Docked Active Colorplan Swatch Fan (In-Situ 1-Click Recoloring)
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
        tab.title = `L${String(idx).padStart(2, "0")} · ${sw.swatch_name || hx} (${fin.replace(/_/g, " ")}) — click to swap from Colorplan stash`;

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
      head.innerHTML = `<span>Swap Layer ${Number(lidx)} (${escHtml((curSw && curSw.swatch_name) || "Sheet")})</span>`;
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
     * Stash & QA: Z-Depth Frame Rebate Gauge & Squint-Test ΔL*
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
            <h3>Shadow Box Frame Depth Fit</h3>
            <p class="field-hint">${
              totalZMm <= 9.0
                ? "Fits Joy Xtra paper frames, Michaels Studio Decor & IKEA SANNAHED — back latches cleanly with zero crush."
                : totalZMm <= 12.7
                  ? "Fits Michaels Studio Decor (12.7 mm) & IKEA SANNAHED (18.0 mm) shadow box frames."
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
          <span>${totalZMm <= 12.7 ? "✓" : "•"} Michaels 12.7 mm</span>
          <span>${totalZMm <= 18.0 ? "✓" : "⚠"} SANNAHED 18.0 mm</span>
        </div>
      `;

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
          <span class="squint-pair-chip${isLow ? " squint-pair-chip--warn" : ""}" title="Contrast step between L${Number(sA.layer_idx)} and L${Number(sB.layer_idx)}: ΔL* ${dL.toFixed(1)}">
            <span class="squint-pair-dots">
              <i style="background:${escHtml(sA.swatch_hex)}"></i>
              <i style="background:${escHtml(sB.swatch_hex)}"></i>
            </span>
            <span>L${Number(sA.layer_idx)}↔L${Number(sB.layer_idx)} ΔL* ${Math.round(dL)}${isLow ? " ⚠" : ""}</span>
          </span>
        `);
      }
      sqStrip.innerHTML = `
        <div class="workbench-card-header" style="margin-bottom:2px">
          <div>
            <h3>Layer Contrast Check (Squint Test)</h3>
            <p class="field-hint">${
              lowPairs === 0
                ? "All adjacent cardstock sheets maintain crisp figure-ground contrast."
                : `${lowPairs} adjacent sheet pair(s) have tight brightness contrast (ΔL* < 10) — check Squint Check in Preview.`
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
        const dispH = 212;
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
          `<g style="${instState.benchSpotDiff ? "filter:drop-shadow(0 0 6px #ff4d1c)" : ""}">${
            parsed.groups[gIdx].outerSvg || parsed.groups[gIdx].innerSvg || ""
          }</g>`
        );
        sheetSvgMarkup = `<svg width="${dispW}" height="${effDispH}" style="width:${dispW}px;height:${effDispH}px" viewBox="${parsed.viewBox}" role="img" aria-label="Assembly Step ${step + 1} Sheet Silhouette">${parts.join("")}</svg>`;
      } else {
        sheetSvgMarkup = `
          <svg width="165" height="220" style="width:165px;height:220px" viewBox="0 0 180 240" role="img" aria-label="Assembly Step ${step + 1} Cardstock Sheet">
            <rect x="10" y="10" width="160" height="220" rx="2" fill="${sw.swatch_hex || "#1B432C"}" stroke="rgba(255,255,255,0.4)" stroke-width="2"/>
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

      const foamJigSvg = `<svg class="bench-foam-rim-overlay" viewBox="0 0 200 260" aria-hidden="true">
        <defs>
          <pattern id="vc-back-hatch" width="10" height="10" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">
            <line x1="0" y1="0" x2="0" y2="10" stroke="rgba(255,184,48,0.16)" stroke-width="1"/>
          </pattern>
        </defs>
        <rect x="14" y="12" width="172" height="236" fill="url(#vc-back-hatch)" stroke="rgba(255,184,48,0.55)" stroke-width="1" stroke-dasharray="4 3"/>
        <!-- Corner Registration Pinholes (Clear Open Corner Zones) -->
        <circle cx="21" cy="20" r="3.2" fill="none" stroke="#FFB830" stroke-width="1.3"/>
        <circle cx="179" cy="20" r="3.2" fill="none" stroke="#FFB830" stroke-width="1.3"/>
        <circle cx="21" cy="240" r="3.2" fill="none" stroke="#FFB830" stroke-width="1.3"/>
        <circle cx="179" cy="240" r="3.2" fill="none" stroke="#FFB830" stroke-width="1.3"/>
        <!-- Top & Bottom >= 3.5 mm Physical White PE Foam Strips (Inset clear of pinholes) -->
        <rect x="33" y="17" width="134" height="8.5" rx="1" fill="#FAF7F0" stroke="#FF4D1C" stroke-width="1.2"/>
        <rect x="33" y="234.5" width="134" height="8.5" rx="1" fill="#FAF7F0" stroke="#FF4D1C" stroke-width="1.2"/>
        <!-- Left & Right >= 3.5 mm Physical White PE Foam Strips -->
        <rect x="18" y="33" width="8.5" height="194" rx="1" fill="#FAF7F0" stroke="#FF4D1C" stroke-width="1.2"/>
        <rect x="173.5" y="33" width="8.5" height="194" rx="1" fill="#FAF7F0" stroke="#FF4D1C" stroke-width="1.2"/>
        <!-- 4.5 x 4.5 mm Mid-Span Anti-Sag Bridge Pads -->
        <rect x="93.5" y="36" width="13" height="13" rx="1" fill="#FAF7F0" stroke="#FFB830" stroke-width="1.2"/>
        <rect x="93.5" y="211" width="13" height="13" rx="1" fill="#FAF7F0" stroke="#FFB830" stroke-width="1.2"/>
        <rect x="35" y="123.5" width="13" height="13" rx="1" fill="#FAF7F0" stroke="#FFB830" stroke-width="1.2"/>
        <rect x="152" y="123.5" width="13" height="13" rx="1" fill="#FAF7F0" stroke="#FFB830" stroke-width="1.2"/>
      </svg>`;

      player.innerHTML = `
        <div class="bench-step-nav">
          <div class="bench-step-title-wrap">
            <span class="bench-step-kicker">Step ${step + 1} of ${n} · Layer ${Number(sw.layer_idx)}</span>
            <span class="bench-step-heading">${escHtml(sw.swatch_name || sw.swatch_hex)} · ${escHtml(roleClean)}</span>
          </div>
          <div class="lt-tool-cluster">
            <button type="button" id="bench-prev-btn" class="btn btn-secondary btn-xs" ${step === 0 ? "disabled" : ""}>← Prev</button>
            <button type="button" id="bench-next-btn" class="btn btn-primary btn-xs" ${step >= n - 1 ? "disabled" : ""}>Next Sheet →</button>
          </div>
        </div>

        <div class="lt-tool-cluster" style="justify-content:space-between">
          <div class="lt-pill-group" role="group" aria-label="Sheet Face Orientation">
            <button type="button" id="bench-face-front-btn" class="lt-pill-btn${!instState.benchFlippedBack ? " active" : ""}">
              Front (Face-Up)
            </button>
            <button type="button" id="bench-flip-toggle-btn" class="lt-pill-btn${instState.benchFlippedBack ? " active" : ""}">
              ↺ Flip Back (Foam Guide)
            </button>
          </div>
          <button type="button" id="bench-spot-diff-btn" class="btn btn-ghost btn-xs" aria-pressed="${instState.benchSpotDiff ? "true" : "false"}">
            ${instState.benchSpotDiff ? "✓ Contour Lit" : "Spot Contour"}
          </button>
        </div>

        <div class="bench-step-stage${instState.benchFlippedBack ? " is-flipped-back" : ""}" id="bench-step-stage">
          ${
            instState.benchFlippedBack
              ? `<div class="bench-flip-banner" id="bench-flip-banner">↺ Backside (Mirrored L↔R) — Place ${
                  bond === "FLAT_GLUE" ? "precision needle-tip glue" : "white ≥ 3.0 mm PE foam strips & pads"
                } on marked guides (4 mm inset from cut rims)</div>`
              : ""
          }
          <div class="bench-vellum-pad">
            <div class="bench-sheet-canvas${instState.benchFlippedBack ? " mirrored" : ""}" id="bench-sheet-canvas">
              ${sheetSvgMarkup}
              ${instState.benchFlippedBack && step > 0 && bond !== "BASE_SHEET" ? foamJigSvg : ""}
            </div>
          </div>
        </div>

        <div class="bench-ritual-cards">
          <div class="bench-ritual-card">
            <strong>1. Unload Flat</strong>
            Flip sticky Cricut mat face-down on table and roll the mat away from the cardstock.
          </div>
          <div class="bench-ritual-card">
            <strong>2. Spacing &amp; Glue</strong>
            ${bondInstruction}
          </div>
          <div class="bench-ritual-card">
            <strong>3. Corner Alignment</strong>
            ${
              step === n - 1
                ? "Final front frame: wipe inner shadow box glass for lint before latching back."
                : "Align top-left corner & registration pinholes before pressing foam down."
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
        if (item.style && typeof item.style.setProperty === "function") {
          item.style.setProperty("--mat-swatch-hex", g.hex);
        }
        if (item.dataset) {
          item.dataset.swatchHex = g.hex;
          item.dataset.finish = g.finish;
        }
        const multiNote =
          g.steps.length > 1
            ? ` · Pencil #${g.steps.join("/#")}↑ on back before unloading`
            : ` · Assembly Step ${g.steps[0]} (${g.layers[0]})`;
        item.innerHTML = `
          <div class="mat-queue-top">
            <span class="mat-queue-swatch${g.finish !== "matte" ? ` swatch-chip-dot--${escHtml(g.finish)}` : ""}" style="background:${escHtml(g.hex)}"></span>
            <span class="mat-queue-title">Mat ${mIdx + 1} · ${escHtml(g.name)}</span>
          </div>
          <div class="mat-queue-meta">${escHtml(g.layers.join(", "))}${escHtml(multiNote)}</div>
          <div class="mat-queue-recipe">${escHtml(rec.mat)} · ${escHtml(rec.dial)}</div>
        `;
        grid.appendChild(item);
      });
    }

    /* ----------------------------------------------------------------
     * 4-Squad Maker Suite Orchestration (Stash, Heirloom, Ergo, Tsuri/Jig)
     * ---------------------------------------------------------------- */

    function getSquads() {
      return (typeof window !== "undefined" && window.VibeCutSquads) || {};
    }

    function getCachedMakerSuite(proj) {
      if (!proj) return null;
      if (proj.maker_suite && typeof proj.maker_suite === "object") {
        return proj.maker_suite;
      }
      const key = `${proj.project_id}:v${proj.version || 1}`;
      return instState.makerSuiteCache[key] || null;
    }

    async function ensureMakerSuiteTelemetry(proj) {
      if (!proj || !proj.project_id || typeof bridge.apiFetch !== "function") return null;
      const existing = getCachedMakerSuite(proj);
      const hasSvg = Boolean(proj.files && proj.files.cricut_svg);
      if (existing && (!hasSvg || existing.tsuri_heatmap)) {
        return existing;
      }
      const key = `${proj.project_id}:v${proj.version || 1}`;
      if (instState.makerSuiteInFlight[key]) return instState.makerSuiteInFlight[key];
      const p = (async () => {
        try {
          const res = await bridge.apiFetch(`/api/projects/${encodeURIComponent(proj.project_id)}/maker-suite`);
          if (res && res.maker_suite) {
            instState.makerSuiteCache[key] = res.maker_suite;
            proj.maker_suite = res.maker_suite;
            if (res.files && typeof res.files === "object") {
              proj.files = { ...(proj.files || {}), ...res.files };
            }
            return res.maker_suite;
          }
        } catch (_e) {
          // Graceful client-side fallback when offline or draft-only
        } finally {
          delete instState.makerSuiteInFlight[key];
        }
        return null;
      })();
      instState.makerSuiteInFlight[key] = p;
      return p;
    }

    function syncTsuriStressOverlay(proj) {
      const overlay = $("tsuri-heatmap-overlay");
      const img = $("preview-25d-img");
      const frame = $("stage-single-wrap");
      if (!overlay) return;
      if (
        instState.xrayLens !== "tsuri_stress" ||
        !proj ||
        !img ||
        !frame ||
        frame.classList.contains("hidden")
      ) {
        overlay.classList.add("hidden");
        return;
      }
      const fRect = frame.getBoundingClientRect();
      const iRect = img.getBoundingClientRect();
      if (!iRect.width || !iRect.height || !fRect.width) {
        overlay.classList.add("hidden");
        return;
      }
      overlay.style.left = `${Math.round(iRect.left - fRect.left)}px`;
      overlay.style.top = `${Math.round(iRect.top - fRect.top)}px`;
      overlay.style.width = `${Math.round(iRect.width)}px`;
      overlay.style.height = `${Math.round(iRect.height)}px`;
      overlay.classList.remove("hidden");

      const squads = getSquads();
      if (!squads.tsuriJig || typeof squads.tsuriJig.renderTsuriHeatmapOverlay !== "function") return;
      const ms = getCachedMakerSuite(proj);
      const heatmap = ms && ms.tsuri_heatmap;
      if (heatmap) {
        squads.tsuriJig.renderTsuriHeatmapOverlay(overlay, heatmap, instState.tsuriActiveLayerIdx);
      } else if (proj.files && proj.files.cricut_svg) {
        squads.tsuriJig.renderTsuriHeatmapOverlay(overlay, null, null);
        ensureMakerSuiteTelemetry(proj).then((loaded) => {
          if (loaded && loaded.tsuri_heatmap && instState.xrayLens === "tsuri_stress") {
            squads.tsuriJig.renderTsuriHeatmapOverlay(overlay, loaded.tsuri_heatmap, instState.tsuriActiveLayerIdx);
            renderStashAndTsuriJigMounts(proj, bridge.getDraftSpec());
          }
        });
      } else {
        squads.tsuriJig.renderTsuriHeatmapOverlay(overlay, null, null);
      }
    }

    function appendInlinePendingApplyBar(hostEl, labelText) {
      if (!hostEl || typeof bridge.hasDirtyControls !== "function" || !bridge.hasDirtyControls()) return;
      const proj = bridge.getCurrentProject();
      if (!proj || !proj.project_id) return;
      const bar = document.createElement("div");
      bar.className = "vc-maker-inline-apply-bar";
      const span = document.createElement("span");
      span.textContent = labelText;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-primary btn-xs";
      btn.textContent = "Apply & Re-Certify →";
      btn.addEventListener("click", () => {
        if (typeof bridge.applyPendingSpecChanges === "function") {
          bridge.applyPendingSpecChanges();
        }
      });
      bar.appendChild(span);
      bar.appendChild(btn);
      hostEl.appendChild(bar);
    }

    function renderErgonomicsMounts(proj, spec) {
      const squads = getSquads();
      const mod = squads.ergonomicsTime;
      if (!mod || typeof mod.renderErgonomicsAndTimePanel !== "function") return;
      const sp = spec || bridge.getDraftSpec() || {};
      const ms = getCachedMakerSuite(proj);
      const swatches = (proj && Array.isArray(proj.swatches) && proj.swatches) || [];

      const applyErgoSpecPatch = (patch) => {
        const nextPatch = { ...(patch || {}) };
        const effPreset = nextPatch.ergonomic_preset !== undefined ? nextPatch.ergonomic_preset : sp.ergonomic_preset;
        const effBudget = nextPatch.time_budget_min !== undefined ? nextPatch.time_budget_min : sp.time_budget_min;
        let capLayers = Number(nextPatch.max_layers || sp.max_layers || 10);
        if (effPreset === "gentle_hands") {
          capLayers = Math.min(capLayers, 8);
          nextPatch.allow_multipiece_applique = false;
          nextPatch.lettering_mode = "stencil_cutout";
        }
        if (effBudget === 30) capLayers = Math.min(capLayers, 7);
        else if (effBudget === 45) capLayers = Math.min(capLayers, 9);
        else if (effBudget === 60) capLayers = Math.min(capLayers, 11);
        nextPatch.max_layers = Math.max(6, capLayers);
        bridge.patchDraftSpec(nextPatch, "ergonomics");
      };

      const sharedOpts = {
        spec: sp,
        project: proj,
        swatches,
        swatchCatalog: bridge.getSwatchCatalog(),
        ergonomics: ms && ms.ergonomics ? ms.ergonomics : undefined,
        timeBudget: ms && ms.time_budget ? ms.time_budget : undefined,
        bridge,
        onPatchSpec: (patch) => applyErgoSpecPatch(patch),
        onPresetChange: (nextPreset) => applyErgoSpecPatch({ ergonomic_preset: nextPreset }),
        onTimeBudgetChange: (nextBudget) => applyErgoSpecPatch({ time_budget_min: nextBudget }),
        onApplyContrastSwap: (_swaps, overridesMap) => {
          if (proj && proj.files && proj.files.cricut_svg && typeof bridge.quickRecolorMulti === "function") {
            bridge.quickRecolorMulti(overridesMap);
          } else if (overridesMap && typeof overridesMap === "object") {
            bridge.patchDraftSpec({ layer_color_overrides: overridesMap }, "palette");
          }
        },
      };

      const drawerMount = $("maker-ergonomics-drawer-mount");
      if (drawerMount) {
        mod.renderErgonomicsAndTimePanel(drawerMount, sharedOpts);
      }
    }

    function renderHeirloomMounts(proj, spec) {
      const squads = getSquads();
      const mod = squads.heirloomInlay;
      if (!mod || typeof mod.renderHeirloomAndInlayPanel !== "function") return;
      const sp = spec || bridge.getDraftSpec() || {};
      const statePayload = {
        personal_inlay_motif: sp.personal_inlay_motif || "none",
        heirloom_dedication: sp.heirloom_dedication || "",
        heirloom_keepsake_pocket: Boolean(sp.heirloom_keepsake_pocket),
      };

      const handleHeirloomPatch = (patch) => {
        bridge.patchDraftSpec(patch, "heirloom");
      };

      const drawerMount = $("maker-heirloom-drawer-mount");
      if (drawerMount) {
        if (!instState.heirloomDrawerPanel || !drawerMount.contains(instState.heirloomDrawerPanel)) {
          instState.heirloomDrawerPanel = mod.renderHeirloomAndInlayPanel(drawerMount, {
            ...statePayload,
            onChange: handleHeirloomPatch,
          });
        } else if (typeof document === "undefined" || !instState.heirloomDrawerPanel.contains(document.activeElement)) {
          instState.heirloomDrawerPanel.setState(statePayload);
        }
      }
    }

    async function fetchPreviewSvgsFromDraft(spec) {
      if (typeof bridge.apiFetch !== "function") return null;
      const res = await bridge.apiFetch("/api/maker-suite/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ spec: spec || bridge.getDraftSpec(), include_svgs: true }),
      });
      return res && res.maker_suite ? res.maker_suite : null;
    }

    function renderCouponPreviewPlate(stashHost) {
      if (!stashHost) return;
      let plate = stashHost.querySelector(".vc-coupon-preview-plate");
      if (!instState.couponPreviewOpen || !instState.couponPreviewSvg) {
        if (plate) plate.remove();
        return;
      }
      if (!plate) {
        plate = document.createElement("div");
        plate.className = "vc-coupon-preview-plate";
        stashHost.appendChild(plate);
      }
      const meta = instState.couponPreviewMeta || {};
      plate.innerHTML = "";
      const svgBox = document.createElement("div");
      svgBox.className = "vc-coupon-preview-svg-box";
      svgBox.innerHTML = instState.couponPreviewSvg;

      const copy = document.createElement("div");
      copy.className = "vc-coupon-preview-meta";
      const title = document.createElement("strong");
      title.textContent = `Test-Cut Swatch · ${meta.bridge_label || "20.0 × 20.0 mm"}`;
      const detail = document.createElement("span");
      detail.textContent =
        `Calibrated to 1:1 scale · Material: ${meta.cricut_material_setting || "Medium Cardstock (80 lb)"} · ` +
        "Cut in free US Letter offcut corner before committing full sheet.";
      copy.appendChild(title);
      copy.appendChild(detail);

      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "btn btn-ghost btn-xs";
      closeBtn.textContent = "Hide Specimen";
      closeBtn.addEventListener("click", () => {
        instState.couponPreviewOpen = false;
        renderCouponPreviewPlate(stashHost);
      });

      plate.appendChild(svgBox);
      plate.appendChild(copy);
      plate.appendChild(closeBtn);
    }

    function renderStashAndTsuriJigMounts(proj, spec) {
      const squads = getSquads();
      const sp = (proj && proj.spec) || spec || bridge.getDraftSpec() || {};
      const ms = getCachedMakerSuite(proj);
      const swatches = (proj && Array.isArray(proj.swatches) && proj.swatches) || [];
      const finMap = (sp && sp.palette_finishes) || {};

      let strictFinish = "matte";
      let strictHex = "#C8232C";
      const rank = { glitter: 5, metallic_foil: 4, shimmer: 3, vellum: 2, matte: 1 };
      let bestRank = 0;
      swatches.forEach((sw) => {
        const hx = String(sw.swatch_hex || "#C8232C").toUpperCase();
        const fin = String(sw.finish || finMap[hx] || "matte").toLowerCase();
        if ((rank[fin] || 1) > bestRank) {
          bestRank = rank[fin] || 1;
          strictFinish = fin;
          strictHex = hx;
        }
      });
      Object.keys(finMap).forEach((hx) => {
        const fin = String(finMap[hx] || "matte").toLowerCase();
        if ((rank[fin] || 1) > bestRank) {
          bestRank = rank[fin] || 1;
          strictFinish = fin;
          strictHex = hx.toUpperCase();
        }
      });

      const stashMount = $("maker-stash-shield-mount");
      if (stashMount && squads.stashCoupon && typeof squads.stashCoupon.renderStashShieldCard === "function") {
        const wMm = Number((proj && proj.compiled_w_mm) || sp.w_mm || 127.0);
        const hMm = Number((proj && proj.compiled_h_mm) || sp.h_mm || 177.8);
        const layers = Number((proj && proj.layers) || sp.max_layers || 10);
        const couponMeta = (ms && ms.test_coupon) || {};
        const minNeck = Number(
          couponMeta.effective_neck_mm ||
            (ms && ms.tsuri_heatmap && ms.tsuri_heatmap.overall_min_neck_mm) ||
            (sp.ergonomic_preset === "gentle_hands" ? 1.6 : strictFinish === "glitter" ? 1.35 : 1.15)
        );
        const stashPayload = {
          trim_guide: (ms && ms.trim_guide) || {
            card_w_mm: wMm,
            card_h_mm: hMm,
            placed_w_mm: wMm,
            placed_h_mm: hMm,
            layers,
          },
          coupon_meta: couponMeta,
          min_neck_mm: minNeck,
          paper_finish: couponMeta.paper_finish || strictFinish,
          swatch_hex: couponMeta.swatch_hex || strictHex,
        };
        squads.stashCoupon.renderStashShieldCard(stashMount, stashPayload, {
          onDownloadCouponSvg: async () => {
            try {
              if (proj && proj.files && proj.files.test_cut_coupon) {
                await bridge.downloadSvgArtifact(proj.files.test_cut_coupon, "test_cut_coupon.svg");
                bridge.toast("Downloaded 20×20 mm sacrificial test-cut coupon SVG.", "success");
                return;
              }
              const previewMs = await fetchPreviewSvgsFromDraft(sp);
              const svgTxt = previewMs && previewMs.test_coupon && previewMs.test_coupon.svg_text;
              if (svgTxt) {
                await bridge.downloadSvgArtifact("", "test_cut_coupon.svg", svgTxt);
                bridge.toast("Downloaded calibrated 20×20 mm test-cut coupon SVG.", "success");
              }
            } catch (err) {
              bridge.toast((err && err.message) || "Failed downloading test coupon SVG.", "error");
            }
          },
          onRunCouponPreview: async () => {
            try {
              let svgTxt = "";
              let metaOut = couponMeta;
              if (proj && proj.files && proj.files.test_cut_coupon) {
                svgTxt = await bridge.fetchArtifactText(proj.files.test_cut_coupon, proj.version || 1);
              } else {
                const previewMs = await fetchPreviewSvgsFromDraft(sp);
                if (previewMs && previewMs.test_coupon) {
                  svgTxt = previewMs.test_coupon.svg_text || "";
                  metaOut = previewMs.test_coupon;
                }
              }
              if (svgTxt) {
                instState.couponPreviewSvg = svgTxt;
                instState.couponPreviewMeta = metaOut;
                instState.couponPreviewOpen = true;
                renderCouponPreviewPlate(stashMount);
              }
            } catch (err) {
              bridge.toast((err && err.message) || "Failed loading coupon preview.", "error");
            }
          },
        });
        renderCouponPreviewPlate(stashMount);
      }

      const tsuriMount = $("maker-tsuri-jig-mount");
      if (tsuriMount && squads.tsuriJig && typeof squads.tsuriJig.renderTsuriAndJigCard === "function") {
        tsuriMount.innerHTML = "";
        const wMm = Number((proj && proj.compiled_w_mm) || sp.w_mm || 127.0);
        const hMm = Number((proj && proj.compiled_h_mm) || sp.h_mm || 177.8);
        const layers = Number((proj && proj.layers) || sp.max_layers || 10);
        const heatmap = (ms && ms.tsuri_heatmap) || null;
        const jigMeta = {
          ...((ms && ms.registration_jig) || {
            card_w_mm: wMm,
            card_h_mm: hMm,
            layer_count: layers,
          }),
          svg_url: proj && proj.files && proj.files.registration_jig ? proj.files.registration_jig : undefined,
        };
        squads.tsuriJig.renderTsuriAndJigCard(tsuriMount, heatmap, jigMeta, {
          onDownloadJig: async () => {
            try {
              if (proj && proj.files && proj.files.registration_jig) {
                await bridge.downloadSvgArtifact(proj.files.registration_jig, "registration_jig.svg");
                bridge.toast("Downloaded 1:1 90° corner registration stacking jig SVG.", "success");
                return;
              }
              const previewMs = await fetchPreviewSvgsFromDraft(sp);
              const svgTxt = previewMs && previewMs.registration_jig && previewMs.registration_jig.svg_text;
              if (svgTxt) {
                await bridge.downloadSvgArtifact("", "registration_jig.svg", svgTxt);
                bridge.toast("Downloaded 1:1 90° corner registration stacking jig SVG.", "success");
              }
            } catch (err) {
              bridge.toast((err && err.message) || "Failed downloading corner registration jig SVG.", "error");
            }
          },
          onSelectLayer: (layerIdx) => {
            instState.tsuriActiveLayerIdx = Number.isFinite(Number(layerIdx)) ? Number(layerIdx) : null;
            instState.xrayLens = "tsuri_stress";
            instState.stageViewMode = "elevation";
            bridge.switchTab("25d");
            renderMatRulersAndTelemetry(proj, sp);
            syncPaperTheaterVisibility(proj);
            setTimeout(() => syncAnnotatorBounds(), 25);
          },
        });
      }
    }

    function renderAllMakerSuitePanels(proj, spec) {
      renderErgonomicsMounts(proj, spec);
      renderHeirloomMounts(proj, spec);
      renderStashAndTsuriJigMounts(proj, spec);
      syncTsuriStressOverlay(proj);
    }

    /* ----------------------------------------------------------------
     * Event Wiring & Lifecycle Sync
     * ---------------------------------------------------------------- */

    function bindInstrumentEvents() {
      decorateStarterCards();
      initDioramaInteractions();

      const inspectMenuBtn = $("lt-inspect-menu-btn");
      const inspectMenuWrap = $("lt-inspect-menu-wrap");
      const inspectMenu = $("lt-inspect-menu");
      setInspectMenuOpen(false);
      if (inspectMenuBtn) {
        inspectMenuBtn.addEventListener("click", (e) => {
          if (e && typeof e.stopPropagation === "function") e.stopPropagation();
          setInspectMenuOpen(!instState.inspectMenuOpen);
        });
      }
      if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
        document.addEventListener("click", (e) => {
          if (!instState.inspectMenuOpen) return;
          if (inspectMenuWrap && e && e.target && typeof inspectMenuWrap.contains === "function" && inspectMenuWrap.contains(e.target)) {
            return;
          }
          setInspectMenuOpen(false);
        });
        document.addEventListener("keydown", (e) => {
          if (e && e.key === "Escape" && instState.inspectMenuOpen) {
            setInspectMenuOpen(false);
          }
        });
      }
      if (inspectMenu) {
        inspectMenu.addEventListener("click", (e) => {
          const tgt = e && e.target;
          if (tgt && typeof tgt.closest === "function" && tgt.closest("#artifact-flip-strip button, #compare-split-btn, #open-artifact-full-link")) {
            setInspectMenuOpen(false);
          }
        });
      }

      const warmToggleBtn = $("lt-warm-toggle-btn");
      if (warmToggleBtn) {
        warmToggleBtn.addEventListener("click", () => {
          instState.illumination = instState.illumination === "warm_2700k" ? "daylight" : "warm_2700k";
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          bridge.saveUiPrefs({ illumination_mode: instState.illumination });
        });
      }

      document.querySelectorAll("[data-lt-illum]").forEach((btn) => {
        btn.addEventListener("click", () => {
          instState.illumination = btn.dataset.ltIllum || "daylight";
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          bridge.saveUiPrefs({ illumination_mode: instState.illumination });
          setInspectMenuOpen(false);
        });
      });

      document.querySelectorAll("[data-lt-view]").forEach((btn) => {
        btn.addEventListener("click", () => {
          instState.stageViewMode = btn.dataset.ltView || "elevation";
          if (typeof bridge.isCompareSplit === "function" && bridge.isCompareSplit() && typeof bridge.exitCompareSplit === "function") {
            bridge.exitCompareSplit();
          }
          if (instState.stageViewMode !== "elevation") {
            instState.annotating = false;
            const hint = $("region-annotate-hint");
            if (hint) hint.classList.add("hidden");
            closePinCommentPopover();
          }
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          syncPaperTheaterVisibility(bridge.getCurrentProject());
          syncAnnotatorBounds();
        });
      });

      document.querySelectorAll("[data-lt-lens]").forEach((btn) => {
        btn.addEventListener("click", () => {
          instState.xrayLens = btn.dataset.ltLens || "normal";
          if (instState.xrayLens !== "tsuri_stress") {
            instState.tsuriActiveLayerIdx = null;
          }
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          syncTsuriStressOverlay(bridge.getCurrentProject());
          setInspectMenuOpen(false);
        });
      });

      const unitBtn = $("lt-units-toggle-btn");
      if (unitBtn) {
        unitBtn.addEventListener("click", () => {
          const order = ["mm", "in", "off"];
          instState.matUnits = order[(order.indexOf(instState.matUnits) + 1) % order.length];
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          bridge.saveUiPrefs({ mat_units: instState.matUnits });
          setInspectMenuOpen(false);
        });
      }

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
          if (instState.annotating || instState.stageViewMode === "3d_orbit") return;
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

      const annToggle = $("stage-annotate-toggle-btn");
      if (annToggle) {
        annToggle.addEventListener("click", () => setAnnotatingMode(!instState.annotating));
      }

      const img25d = $("preview-25d-img");
      if (img25d) {
        img25d.addEventListener("load", () => syncAnnotatorBounds());
      }
      window.addEventListener("resize", () => {
        syncAnnotatorBounds();
        const pop = $("region-comment-popover");
        if (pop && !pop.classList.contains("hidden")) clampPopoverToViewport(pop);
      });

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

      document.querySelectorAll("[data-bench-mode]").forEach((btn) => {
        btn.addEventListener("click", () => {
          instState.benchMode = btn.dataset.benchMode || "interactive";
          renderBenchAssemblyPlayer(bridge.getCurrentProject());
        });
      });
    }

    return {
      state: instState,
      init() {
        bindInstrumentEvents();
        renderMatRulersAndTelemetry(null, bridge.getDraftSpec());
        renderAllMakerSuitePanels(null, bridge.getDraftSpec());
      },
      onDraftSpecUpdated(spec) {
        renderMatRulersAndTelemetry(bridge.getCurrentProject(), spec);
        renderAllMakerSuitePanels(bridge.getCurrentProject(), spec);
      },
      onProjectRendered(proj, { prevProjectId = null } = {}) {
        if (!proj) {
          setInspectMenuOpen(false);
          instState.regionPins = [];
          instState.selectedPinId = null;
          instState.parsedSvg = null;
          instState.svgCacheKey = "";
          instState.stageViewMode = "elevation";
          instState.tsuriActiveLayerIdx = null;
          instState.couponPreviewOpen = false;
          closePinCommentPopover();
          renderComposerRegionPins();
          renderDockedSwatchFan(null);
          renderMatRulersAndTelemetry(null, bridge.getDraftSpec());
          renderAllMakerSuitePanels(null, bridge.getDraftSpec());
          return;
        }
        if (prevProjectId !== proj.project_id) {
          setInspectMenuOpen(false);
          instState.benchStepIdx = 0;
          instState.benchFlippedBack = false;
          instState.dockSwapLayerIdx = null;
          instState.tsuriActiveLayerIdx = null;
          instState.couponPreviewOpen = false;
          instState.regionPins = Array.isArray(proj.region_annotations)
            ? proj.region_annotations.map((p, i) => ({
                id: i + 1,
                bbox_1000: Array.isArray(p.bbox_1000) ? [...p.bbox_1000] : [250, 250, 550, 550],
                label: p.label || describeBbox1000(p.bbox_1000 || [250, 250, 550, 550]),
                comment: p.comment || "",
                target_artifact: p.target_artifact || "source_img",
              }))
            : [];
          if (proj.spec && proj.spec.mode === "led_lightbox") {
            instState.illumination = "warm_2700k";
          }
        }
        renderMatRulersAndTelemetry(proj, proj.spec);
        renderDockedSwatchFan(proj);
        renderZRebateAndSquintPhysics(proj);
        renderCricutMatQueue(proj);
        renderAllMakerSuitePanels(proj, bridge.getDraftSpec());
        renderComposerRegionPins();
        syncPaperTheaterVisibility(proj);
        renderBenchAssemblyPlayer(proj);
        ensureMakerSuiteTelemetry(proj).then((ms) => {
          if (ms && bridge.getCurrentProject() && bridge.getCurrentProject().project_id === proj.project_id) {
            renderAllMakerSuitePanels(proj, bridge.getDraftSpec());
          }
        });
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
      setStageViewMode(mode) {
        const next = mode === "theater" || mode === "3d_orbit" ? mode : "elevation";
        instState.stageViewMode = next;
        if (next !== "elevation") {
          instState.annotating = false;
          const hint = $("region-annotate-hint");
          if (hint) hint.classList.add("hidden");
          closePinCommentPopover();
        }
        renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
        syncPaperTheaterVisibility(bridge.getCurrentProject());
        syncAnnotatorBounds();
      },
      onTabSwitched(tabId) {
        setInspectMenuOpen(false);
        if (tabId === "25d") {
          setTimeout(() => syncAnnotatorBounds(), 20);
        } else if (tabId === "blueprint") {
          renderBenchAssemblyPlayer(bridge.getCurrentProject());
          renderZRebateAndSquintPhysics(bridge.getCurrentProject());
          renderStashAndTsuriJigMounts(bridge.getCurrentProject(), bridge.getDraftSpec());
        } else if (tabId === "export") {
          renderCricutMatQueue(bridge.getCurrentProject());
          renderStashAndTsuriJigMounts(bridge.getCurrentProject(), bridge.getDraftSpec());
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
      closeInspectMenu() {
        setInspectMenuOpen(false);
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
