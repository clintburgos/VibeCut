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
  const MAX_REGION_ANNOTATIONS = 8;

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

  function safeStr(val, fallback = "") {
    if (typeof val === "string") return val;
    if (typeof val === "number" || typeof val === "boolean") return String(val);
    return fallback;
  }

  function finiteNum(val, fallback, lo = -Infinity, hi = Infinity) {
    const n = typeof val === "number" ? val : typeof val === "string" && val.trim() ? Number(val) : NaN;
    return Number.isFinite(n) ? clamp(n, lo, hi) : fallback;
  }

  function safeHex(raw, fallback = "#808080") {
    const clean = safeStr(raw).trim().replace(/^#/, "");
    return /^[0-9a-fA-F]{6}$/.test(clean) ? `#${clean.toUpperCase()}` : fallback;
  }

  const ALLOWED_FINISH_SET = new Set(["matte", "glitter", "shimmer", "metallic_foil", "vellum"]);
  function safeFinish(raw) {
    const f = safeStr(raw, "matte").trim().toLowerCase().replace(/[\s-]+/g, "_");
    return ALLOWED_FINISH_SET.has(f) ? f : "matte";
  }

  function sanitizeBbox1000(raw) {
    if (!Array.isArray(raw) || raw.length < 4) return [250, 250, 550, 550];
    const yA = finiteNum(raw[0], 250, 0, 1000);
    const xA = finiteNum(raw[1], 250, 0, 1000);
    const yB = finiteNum(raw[2], 550, 0, 1000);
    const xB = finiteNum(raw[3], 550, 0, 1000);
    const y0 = Math.round(clamp(Math.min(yA, yB), 0, 985));
    const y1 = Math.round(clamp(Math.max(yA, yB), y0 + 15, 1000));
    const x0 = Math.round(clamp(Math.min(xA, xB), 0, 985));
    const x1 = Math.round(clamp(Math.max(xA, xB), x0 + 15, 1000));
    return [y0, x0, y1, x1];
  }

  function escapeSvgText(str) {
    return safeStr(str)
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
    if (lo <= 105.0 && hi <= 155.0) return 'SCRAP-BIN 4.2×6"';
    if (lo <= 204.0 && hi <= 268.0) return 'US LETTER 8.5×11"';
    return 'MAT SHEET 8.5×12"';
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

  const SVG_NS = "http://www.w3.org/2000/svg";
  const ALLOWED_SVG_LOCAL_NAMES = new Set([
    "svg",
    "g",
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "defs",
    "clipPath",
    "mask",
    "use",
    "linearGradient",
    "radialGradient",
    "stop",
    "pattern",
    "text",
    "tspan",
  ]);
  const SAFE_VIEWBOX_RE = /^\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[\s,]+[-+]?(?:\d+\.?\d*|\.\d+)){3}\s*$/;

  function sanitizeSvgElementTree(root) {
    const allNodes = [root, ...Array.from(root.querySelectorAll("*"))];
    for (const el of allNodes) {
      if (el !== root) {
        const local = el.localName || el.tagName || "";
        if (el.namespaceURI !== SVG_NS || !ALLOWED_SVG_LOCAL_NAMES.has(local)) {
          el.remove();
          continue;
        }
      }
      for (const attr of Array.from(el.attributes || [])) {
        const aname = String(attr.name || "");
        const alocal = String(attr.localName || aname);
        const aval = String(attr.value || "").trim();
        if (/^on/i.test(aname) || /^on/i.test(alocal)) {
          el.removeAttribute(attr.name);
        } else if (/^(?:xlink:)?href$/i.test(aname) || alocal.toLowerCase() === "href") {
          if (!/^#[A-Za-z0-9_.:-]+$/.test(aval)) {
            el.removeAttribute(attr.name);
          }
        } else if (alocal.toLowerCase() === "style") {
          if (/url\s*\(|expression\s*\(|@import|javascript:|data:/i.test(aval)) {
            el.removeAttribute(attr.name);
          }
        } else if (/javascript:|vbscript:|data:/i.test(aval)) {
          el.removeAttribute(attr.name);
        } else if (/url\s*\(/i.test(aval) && !/^url\(\s*#[A-Za-z0-9_.:-]+\s*\)$/i.test(aval)) {
          el.removeAttribute(attr.name);
        }
      }
    }
  }

  function buildSanitizedInlineSvgElement(svgText) {
    if (!svgText || typeof svgText !== "string" || typeof DOMParser === "undefined" || typeof document === "undefined") {
      return null;
    }
    try {
      const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
      if (doc.querySelector("parsererror") || doc.getElementsByTagName("parsererror").length > 0) {
        return null;
      }
      const root =
        doc.documentElement && (doc.documentElement.localName || "").toLowerCase() === "svg"
          ? doc.documentElement
          : doc.querySelector("svg");
      if (!root || root.namespaceURI !== SVG_NS) return null;
      sanitizeSvgElementTree(root);
      const rawVb = safeStr(root.getAttribute("viewBox")).trim();
      if (rawVb && !SAFE_VIEWBOX_RE.test(rawVb)) {
        root.setAttribute("viewBox", "0 0 56.6929 56.6929");
      }
      return typeof document.importNode === "function" ? document.importNode(root, true) : root.cloneNode(true);
    } catch (_e) {
      return null;
    }
  }

  function parseCompiledSvgLayers(svgText) {
    if (!svgText || typeof svgText !== "string" || typeof DOMParser === "undefined") return null;
    try {
      const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
      if (doc.querySelector("parsererror") || doc.getElementsByTagName("parsererror").length > 0) {
        return null;
      }
      const root = doc.documentElement && (doc.documentElement.localName || "").toLowerCase() === "svg"
        ? doc.documentElement
        : doc.querySelector("svg");
      if (!root || root.namespaceURI !== SVG_NS) return null;
      sanitizeSvgElementTree(root);
      const rawVb = safeStr(root.getAttribute("viewBox")).trim();
      const viewBox = SAFE_VIEWBOX_RE.test(rawVb) ? rawVb.replace(/\s+/g, " ") : "0 0 360 504";
      const topGroups = Array.from(root.children).filter(
        (el) => el.namespaceURI === SVG_NS && (el.localName || el.tagName || "").toLowerCase() === "g"
      );
      if (!topGroups.length) {
        const inner = root.innerHTML;
        return {
          viewBox,
          groups: [{ id: "L00_Sheet", index: 0, innerSvg: inner, outerSvg: `<g id="L00_Sheet">${inner}</g>` }],
        };
      }
      return {
        viewBox,
        groups: topGroups.map((g, idx) => ({
          id: safeStr(g.getAttribute("id")) || `L${String(idx).padStart(2, "0")}`,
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
      return `<svg class="idea-specimen-svg" width="52" height="68" viewBox="0 0 60 80" aria-hidden="true">
        <rect width="60" height="80" fill="${c0}"/>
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
      return `<svg class="idea-specimen-svg" width="52" height="68" viewBox="0 0 60 80" aria-hidden="true">
        <rect width="60" height="80" fill="${c0}"/>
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
      return `<svg class="idea-specimen-svg" width="54" height="54" viewBox="0 0 64 64" aria-hidden="true">
        <rect width="64" height="64" fill="${c0}"/>
        <circle cx="38" cy="22" r="11" fill="${c1}" opacity="0.88"/>
        <path d="M8 46Q32 34 56 44L56 58L8 58Z" fill="${c2}"/>
        <path d="M22 39L32 23L43 35L35 45L17 48Z" fill="${c4}"/>
        <polygon points="43,31 49,33 43,35" fill="${c3}"/>
        <path fill-rule="evenodd" fill="${c5}" d="M0 0H64V64H0ZM32 8A23 24 0 1 0 32.01 8Z"/>
      </svg>`;
    }
    return `<svg class="idea-specimen-svg" width="52" height="68" viewBox="0 0 60 80" aria-hidden="true">
      <rect width="60" height="80" fill="${c0}"/>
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

  /* ------------------------------------------------------------------
   * Live 6-Layer 3D Multiplane SVG Paper-Sculpture Boot Specimen
   * ------------------------------------------------------------------ */

  function buildBoot6StrataPlanes(folio, spec, vbW, vbH) {
    const customPal =
      spec && Array.isArray(spec.custom_palette) && spec.custom_palette.length >= 3
        ? spec.custom_palette
        : null;
    const rawPal = customPal
      ? [
          customPal[customPal.length - 1] || folio.palette[0],
          customPal[3 % customPal.length] || folio.palette[1],
          customPal[2 % customPal.length] || folio.palette[2],
          customPal[0] || folio.palette[3],
          customPal[1 % customPal.length] || folio.palette[4],
          customPal[2 % customPal.length] || "#F6F1E3",
        ]
      : folio.palette;

    const [c0, c1, c2, c3, c4, c5] = rawPal.map((hx, idx) => safeHex(hx, folio.palette[idx] || "#F6F1E3"));
    const frameShape = (spec && spec.frame_shape) || folio.frame || "arch";
    const m = Math.round(Math.min(vbW, vbH) * 0.095);
    const cx = vbW * 0.5;
    const cy = vbH * 0.5;

    const outerRect = `M 0 0 H ${vbW} V ${vbH} H 0 Z`;
    const makeWindowHole = (insetScale = 1.0) => {
      const pad = Math.round(m * insetScale);
      const rx = (vbW - pad * 2) * 0.5;
      const ry = (vbH - pad * 2) * 0.5;
      if (frameShape === "oval") {
        return `M ${cx} ${cy - ry} A ${rx} ${ry} 0 1 0 ${cx + 0.01} ${cy - ry} Z`;
      }
      if (frameShape === "scalloped") {
        const x0 = pad + 4;
        const y0 = pad + 4;
        const x1 = vbW - pad - 4;
        const y1 = vbH - pad - 4;
        return `M ${x0 + 18} ${y0} H ${x1 - 18} Q ${x1} ${y0} ${x1} ${y0 + 18} V ${y1 - 18} Q ${x1} ${y1} ${x1 - 18} ${y1} H ${x0 + 18} Q ${x0} ${y1} ${x0} ${y1 - 18} V ${y0 + 18} Q ${x0} ${y0} ${x0 + 18} ${y0} Z`;
      }
      if (frameShape === "none") {
        const p2 = Math.round(pad * 0.55);
        return `M ${p2} ${p2} H ${vbW - p2} V ${vbH - p2} H ${p2} Z`;
      }
      const rArch = rx;
      const archTopY = pad + rArch;
      const botY = vbH - pad;
      return `M ${cx - rArch} ${botY} V ${archTopY} A ${rArch} ${rArch} 0 0 1 ${cx + rArch} ${archTopY} V ${botY} Z`;
    };

    const planes = [];
    // L00: Solid Deep Backplate + Precision 4-Point Die-Cut Star Matrix
    const star4 = (sx, sy, r) =>
      `<path d="M ${sx} ${sy - r} L ${sx + r * 0.28} ${sy - r * 0.28} L ${sx + r} ${sy} L ${sx + r * 0.28} ${sy + r * 0.28} L ${sx} ${sy + r} L ${sx - r * 0.28} ${sy + r * 0.28} L ${sx - r} ${sy} L ${sx - r * 0.28} ${sy - r * 0.28} Z" fill="${c5}" opacity="0.88"/>`;
    planes.push(`
      <rect width="${vbW}" height="${vbH}" fill="${c0}" />
      ${star4(vbW * 0.26, vbH * 0.21, 5.5)}
      ${star4(vbW * 0.72, vbH * 0.19, 4.5)}
      ${star4(vbW * 0.52, vbH * 0.15, 6.2)}
      <circle cx="${vbW * 0.36}" cy="${vbH * 0.27}" r="1.8" fill="${c1}" opacity="0.85"/>
      <circle cx="${vbW * 0.63}" cy="${vbH * 0.26}" r="2.1" fill="${c1}" opacity="0.9"/>
      <circle cx="${vbW * 0.22}" cy="${vbH * 0.31}" r="1.5" fill="${c5}" opacity="0.7"/>
    `);

    if (folio.scene === "aurora") {
      planes.push(`
        <path fill-rule="evenodd" fill="${c1}" d="${outerRect} ${makeWindowHole(1.36)}" opacity="0.94"/>
        <path d="M ${m} ${vbH * 0.33} Q ${vbW * 0.42} ${vbH * 0.15} ${vbW - m} ${vbH * 0.27} V ${vbH * 0.41} Q ${vbW * 0.45} ${vbH * 0.26} ${m} ${vbH * 0.45} Z" fill="${c1}"/>
      `);
      planes.push(`
        <path d="M ${m} ${vbH * 0.43} Q ${vbW * 0.52} ${vbH * 0.27} ${vbW - m} ${vbH * 0.39} V ${vbH} H ${m} Z" fill="${c2}"/>
        <polygon points="${cx},${vbH * 0.27} ${vbW * 0.15},${vbH * 0.72} ${vbW * 0.85},${vbH * 0.72}" fill="${c2}"/>
      `);
      planes.push(`
        <polygon points="${vbW * 0.23},${vbH * 0.36} ${vbW * 0.08},${vbH * 0.86} ${vbW * 0.39},${vbH * 0.86}" fill="${c3}"/>
        <polygon points="${vbW * 0.77},${vbH * 0.34} ${vbW * 0.61},${vbH * 0.86} ${vbW * 0.93},${vbH * 0.86}" fill="${c3}"/>
        <path fill-rule="evenodd" fill="${c3}" d="${outerRect} ${makeWindowHole(1.15)}"/>
      `);
      planes.push(`
        <polygon points="${cx},${vbH * 0.47} ${vbW * 0.3},${vbH * 0.62} ${vbW * 0.7},${vbH * 0.62}" fill="${c5}"/>
        <rect x="${vbW * 0.35}" y="${vbH * 0.61}" width="${vbW * 0.3}" height="${vbH * 0.2}" fill="#3A2316"/>
        <rect x="${vbW * 0.4}" y="${vbH * 0.66}" width="${vbW * 0.07}" height="${vbH * 0.08}" fill="${c4}"/>
        <rect x="${vbW * 0.53}" y="${vbH * 0.66}" width="${vbW * 0.07}" height="${vbH * 0.08}" fill="${c4}"/>
        <path d="M 0 ${vbH * 0.79} Q ${cx} ${vbH * 0.72} ${vbW} ${vbH * 0.8} V ${vbH} H 0 Z" fill="${c5}"/>
      `);
    } else if (folio.scene === "cardinal") {
      planes.push(`
        <circle cx="${vbW * 0.58}" cy="${vbH * 0.33}" r="${Math.min(vbW, vbH) * 0.21}" fill="${c1}"/>
      `);
      planes.push(`
        <path fill-rule="evenodd" fill="${c2}" d="${outerRect} ${makeWindowHole(1.22)}"/>
        <path d="M ${vbW * 0.1} ${vbH * 0.68} Q ${cx} ${vbH * 0.53} ${vbW * 0.9} ${vbH * 0.63} V ${vbH * 0.76} Q ${cx} ${vbH * 0.64} ${vbW * 0.1} ${vbH * 0.78} Z" fill="${c2}"/>
      `);
      planes.push(`
        <circle cx="${vbW * 0.24}" cy="${vbH * 0.68}" r="8" fill="${c3}"/>
        <circle cx="${vbW * 0.76}" cy="${vbH * 0.64}" r="8" fill="${c3}"/>
        <path d="M ${vbW * 0.14} ${vbH * 0.74} Q ${cx} ${vbH * 0.67} ${vbW * 0.86} ${vbH * 0.72} V ${vbH} H ${vbW * 0.14} Z" fill="${c2}"/>
      `);
      planes.push(`
        <path d="M ${vbW * 0.31} ${vbH * 0.63} L ${vbW * 0.49} ${vbH * 0.35} L ${vbW * 0.64} ${vbH * 0.52} L ${vbW * 0.53} ${vbH * 0.69} L ${vbW * 0.22} ${vbH * 0.75} Z" fill="${c4}"/>
        <polygon points="${vbW * 0.63},${vbH * 0.48} ${vbW * 0.72},${vbH * 0.51} ${vbW * 0.63},${vbH * 0.54}" fill="${c3}"/>
      `);
    } else if (folio.scene === "pine") {
      planes.push(`
        <circle cx="${cx}" cy="${vbH * 0.25}" r="${Math.min(vbW, vbH) * 0.12}" fill="${c1}"/>
      `);
      planes.push(`
        <path fill-rule="evenodd" fill="${c2}" d="${outerRect} ${makeWindowHole(1.18)}"/>
      `);
      planes.push(`
        <polygon points="${cx},${vbH * 0.25} ${vbW * 0.24},${vbH * 0.54} ${vbW * 0.76},${vbH * 0.54}" fill="${c3}"/>
        <polygon points="${cx},${vbH * 0.39} ${vbW * 0.19},${vbH * 0.69} ${vbW * 0.81},${vbH * 0.69}" fill="${c3}"/>
        <polygon points="${cx},${vbH * 0.52} ${vbW * 0.15},${vbH * 0.84} ${vbW * 0.85},${vbH * 0.84}" fill="${c3}"/>
      `);
      planes.push(`
        <circle cx="${vbW * 0.42}" cy="${vbH * 0.52}" r="6" fill="${c1}"/>
        <circle cx="${vbW * 0.58}" cy="${vbH * 0.64}" r="6.5" fill="${c4}"/>
        <circle cx="${vbW * 0.38}" cy="${vbH * 0.73}" r="6.5" fill="${c4}"/>
        <rect x="${vbW * 0.24}" y="${vbH * 0.78}" width="${vbW * 0.14}" height="${vbH * 0.1}" fill="${c4}"/>
        <rect x="${vbW * 0.62}" y="${vbH * 0.77}" width="${vbW * 0.15}" height="${vbH * 0.11}" fill="${c1}"/>
      `);
    } else {
      // VC-01 Hearth Arch: Rich Multi-Layer Architectural Cut-Paper Relief
      // L01: Warm Amber Firebox Glow + Twin Mantel Candle Halos + Distant Pine Silhouettes
      planes.push(`
        <polygon points="${vbW * 0.3},${vbH * 0.23} ${vbW * 0.18},${vbH * 0.48} ${vbW * 0.42},${vbH * 0.48}" fill="${c3}" opacity="0.72"/>
        <polygon points="${vbW * 0.7},${vbH * 0.22} ${vbW * 0.58},${vbH * 0.48} ${vbW * 0.82},${vbH * 0.48}" fill="${c3}" opacity="0.72"/>
        <circle cx="${cx}" cy="${vbH * 0.66}" r="${Math.min(vbW, vbH) * 0.23}" fill="${c1}"/>
        <circle cx="${vbW * 0.28}" cy="${vbH * 0.36}" r="9" fill="${c1}" opacity="0.75"/>
        <circle cx="${vbW * 0.72}" cy="${vbH * 0.36}" r="9" fill="${c1}" opacity="0.75"/>
      `);
      // L02: Carved Mantelpiece, Pillars, Firebox Aperture & Twin Taper Candles
      planes.push(`
        <rect x="${vbW * 0.265}" y="${vbH * 0.35}" width="6" height="19" fill="${c5}"/>
        <rect x="${vbW * 0.705}" y="${vbH * 0.35}" width="6" height="19" fill="${c5}"/>
        <rect x="${vbW * 0.15}" y="${vbH * 0.42}" width="${vbW * 0.7}" height="10" fill="${c2}"/>
        <path fill-rule="evenodd" fill="${c2}" d="M ${vbW * 0.19} ${vbH * 0.45} H ${vbW * 0.81} V ${vbH * 0.9} H ${vbW * 0.19} Z M ${cx - vbW * 0.16} ${vbH * 0.9} V ${vbH * 0.63} A ${vbW * 0.16} ${vbW * 0.16} 0 0 1 ${cx + vbW * 0.16} ${vbH * 0.63} V ${vbH * 0.9} Z"/>
      `);
      // L03: Stepped Inner Evergreen Arch Mat + Draped Scalloped Pine Bough Garland
      planes.push(`
        <path d="M ${vbW * 0.14} ${vbH * 0.43} Q ${vbW * 0.32} ${vbH * 0.53} ${cx} ${vbH * 0.46} Q ${vbW * 0.68} ${vbH * 0.53} ${vbW * 0.86} ${vbH * 0.43} V ${vbH * 0.49} Q ${vbW * 0.68} ${vbH * 0.58} ${cx} ${vbH * 0.51} Q ${vbW * 0.32} ${vbH * 0.58} ${vbW * 0.14} ${vbH * 0.49} Z" fill="${c3}"/>
        <path fill-rule="evenodd" fill="${c3}" d="${outerRect} ${makeWindowHole(1.15)}"/>
      `);
      // L04: Sculpted Hearth Flames, Curved Stockings with Ivory Cuffs & Holly Berries
      planes.push(`
        <circle cx="${cx}" cy="${vbH * 0.48}" r="4" fill="${c4}"/>
        <circle cx="${vbW * 0.31}" cy="${vbH * 0.51}" r="3.2" fill="${c4}"/>
        <circle cx="${vbW * 0.69}" cy="${vbH * 0.51}" r="3.2" fill="${c4}"/>
        <rect x="${vbW * 0.25}" y="${vbH * 0.48}" width="${vbW * 0.11}" height="6" rx="1" fill="${c5}"/>
        <path d="M ${vbW * 0.26} ${vbH * 0.53} H ${vbW * 0.35} V ${vbH * 0.64} Q ${vbW * 0.35} ${vbH * 0.69} ${vbW * 0.4} ${vbH * 0.69} A 5 5 0 0 1 ${vbW * 0.4} ${vbH * 0.76} H ${vbW * 0.28} Q ${vbW * 0.26} ${vbH * 0.76} ${vbW * 0.26} ${vbH * 0.71} Z" fill="${c4}"/>
        <rect x="${vbW * 0.64}" y="${vbH * 0.48}" width="${vbW * 0.11}" height="6" rx="1" fill="${c5}"/>
        <path d="M ${vbW * 0.74} ${vbH * 0.53} H ${vbW * 0.65} V ${vbH * 0.64} Q ${vbW * 0.65} ${vbH * 0.69} ${vbW * 0.6} ${vbH * 0.69} A 5 5 0 0 0 ${vbW * 0.6} ${vbH * 0.76} H ${vbW * 0.72} Q ${vbW * 0.74} ${vbH * 0.76} ${vbW * 0.74} ${vbH * 0.71} Z" fill="${c4}"/>
        <path d="M ${cx} ${vbH * 0.64} C ${cx + 15} ${vbH * 0.73}, ${cx + 13} ${vbH * 0.84}, ${cx} ${vbH * 0.88} C ${cx - 13} ${vbH * 0.84}, ${cx - 15} ${vbH * 0.73}, ${cx} ${vbH * 0.64} Z" fill="${c4}"/>
        <path d="M ${cx} ${vbH * 0.71} C ${cx + 7} ${vbH * 0.77}, ${cx + 6} ${vbH * 0.84}, ${cx} ${vbH * 0.87} C ${cx - 6} ${vbH * 0.84}, ${cx - 7} ${vbH * 0.77}, ${cx} ${vbH * 0.71} Z" fill="${c5}" opacity="0.9"/>
      `);
    }

    // L05: Top Precision Die-Cut Archival Proscenium Mat Sheet + Corner Filigree Notches + Colophon
    const plaqueTxt = spec && spec.custom_text ? escapeSvgText(String(spec.custom_text).slice(0, 20)) : "";
    const plaqueSvg = plaqueTxt
      ? `<g>
          <rect x="${vbW * 0.16}" y="${vbH - m - 16}" width="${vbW * 0.68}" height="20" fill="${c5}" stroke="#121210" stroke-width="1"/>
          <text x="${cx}" y="${vbH - m - 3}" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="800" letter-spacing="1" fill="#121210">${plaqueTxt}</text>
        </g>`
      : "";

    planes.push(`
      <path fill-rule="evenodd" fill="${c5}" d="${outerRect} ${makeWindowHole(1.0)}"/>
      <path d="M 9 22 V 9 H 22 M ${vbW - 22} 9 H ${vbW - 9} V 22" fill="none" stroke="rgba(18,18,16,0.28)" stroke-width="1.4"/>
      <rect x="0.75" y="0.75" width="${vbW - 1.5}" height="${vbH - 1.5}" fill="none" stroke="rgba(18,18,16,0.34)" stroke-width="1.5"/>
      <circle cx="14" cy="14" r="2" fill="#FF4D1C"/>
      <text x="${vbW - 10}" y="${vbH - 7}" text-anchor="end" font-family="monospace" font-size="7" font-weight="800" letter-spacing="0.9" fill="rgba(18,18,16,0.58)">VIBECUT // 216 GSM</text>
      ${plaqueSvg}
    `);

    return planes;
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

      // Boot 6-Strata 3D Specimen Rig
      previewFolioIdx: 0,
      draftZPct: 64,
      draftTiltX: 11,
      draftTiltY: -16,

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

      // 4-Squad Maker Suite State
      makerSuiteCache: {},
      makerSuiteInFlight: {},
      tsuriActiveLayerIdx: null,
      couponPreviewSvg: "",
      couponPreviewMeta: null,
      couponPreviewOpen: false,
      couponPreviewReqSeq: 0,
      heirloomDrawerPanel: null,
      heirloomExportPanel: null,
    };

    const $ = (id) => (typeof document !== "undefined" ? document.getElementById(id) : null);

    /* ----------------------------------------------------------------
     * Starter Specimen Folios (Inline 4-Layer SVGs + Stepped Colorplan)
     * ---------------------------------------------------------------- */

    function decorateStarterCards() {
      if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return;
      document.querySelectorAll(".idea-card").forEach((card, idx) => {
        if (card.querySelector(".idea-swatch-fan")) return;
        const folio = SPECIMEN_FOLIOS[idx % SPECIMEN_FOLIOS.length];
        const palRaw = (card.dataset && card.dataset.ideaPalette) || "";
        const hexes = palRaw
          .split(",")
          .map((s) => s.trim())
          .filter((s) => /^#[0-9a-fA-F]{6}$/.test(s));

        const strongEl = card.querySelector("strong");
        const spanEl = card.querySelector("span");
        if (strongEl && spanEl) {
          spanEl.classList.add("idea-card-spec");
          const thumbWrap = document.createElement("div");
          thumbWrap.className = "idea-specimen-thumb";
          thumbWrap.innerHTML = buildSpecimenMiniSvg(idx);

          const codeBadge = document.createElement("span");
          codeBadge.className = "idea-specimen-code";
          codeBadge.textContent = `${folio.code} // 10L`;

          const copyWrap = document.createElement("div");
          copyWrap.className = "idea-card-copy";
          copyWrap.appendChild(codeBadge);
          copyWrap.appendChild(strongEl);
          copyWrap.appendChild(spanEl);

          card.innerHTML = "";
          card.appendChild(thumbWrap);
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

        const previewOnMat = () => {
          if (bridge.getCurrentProject()) return;
          instState.previewFolioIdx = idx % SPECIMEN_FOLIOS.length;
          renderBoot3dSpecimen(bridge.getDraftSpec());
        };
        card.addEventListener("mouseenter", previewOnMat);
        card.addEventListener("focus", previewOnMat);
      });
    }

    function renderBoot3dSpecimen(spec) {
      const wrap = $("live-frame-svg-wrap");
      const draftBezel = $("draft-mat-bezel");
      if (!wrap) return;

      if (draftBezel) {
        draftBezel.dataset.illumination = instState.illumination;
        draftBezel.dataset.matUnits = instState.matUnits;
      }

      const sp = (spec && typeof spec === "object" ? spec : bridge.getDraftSpec()) || {};
      const folio = SPECIMEN_FOLIOS[instState.previewFolioIdx % SPECIMEN_FOLIOS.length];
      const wMm = finiteNum(sp.w_mm, folio.preset === "6in" ? 152.4 : 127.0, 20.0, 400.0);
      const hMm = finiteNum(sp.h_mm, folio.preset === "6in" ? 152.4 : 177.8, 20.0, 400.0);
      const ratio = wMm / Math.max(hMm, 1.0);

      const vbH = 320;
      const vbW = Math.round(clamp(vbH * ratio, 200, 340));
      const shortVp = typeof window !== "undefined" && window.innerHeight > 0 && window.innerHeight <= 800;
      const dispH = shortVp ? 222 : 264;
      let dispW = Math.round(clamp(dispH * ratio, 152, 286));
      let effDispH = Math.round(dispW / Math.max(ratio, 0.25));
      if (effDispH > dispH + 12) {
        effDispH = dispH;
        dispW = Math.max(88, Math.round(dispH * ratio));
      }

      const planes = buildBoot6StrataPlanes(folio, sp, vbW, vbH);
      const spreadPx = (instState.draftZPct / 100.0) * 14.5;

      const stageHtml = planes
        .map((inner, idx) => {
          const zPx = ((idx - (planes.length - 1) * 0.5) * spreadPx).toFixed(1);
          return `<svg class="boot-strata-plane" data-strata-idx="${idx}" viewBox="0 0 ${vbW} ${vbH}" style="transform:translate3d(0px,0px,${zPx}px)">${inner}</svg>`;
        })
        .join("");

      wrap.innerHTML = `
        <div class="boot-3d-rig" id="boot-3d-rig" style="width:${dispW}px;height:${effDispH}px;transform:rotateX(${instState.draftTiltX.toFixed(1)}deg) rotateY(${instState.draftTiltY.toFixed(1)}deg)">
          ${stageHtml}
        </div>
      `;

      const zReadout = $("draft-z-readout");
      if (zReadout) zReadout.textContent = `Z-CALIPER ${instState.draftZPct}%`;
      const stampEl = $("draft-specimen-stamp");
      if (stampEl) {
        const frameLbl = ((sp && sp.frame_shape) || folio.frame || "arch").toUpperCase();
        stampEl.textContent = `${folio.code} // ${folio.shortTitle} · ${frameLbl}`;
      }
    }

    function renderTactileSpecTokens(spec) {
      const host = $("welcome-tactile-tokens");
      if (!host || !spec) return;
      host.innerHTML = "";

      const presetOrder = ["5x7", "6in", "8x8", "4in"];
      const presetLabels = {
        "5x7": '5×7" · 127×178MM',
        "6in": '6×6" · 152×152MM',
        "8x8": '8×8" · 203×203MM',
        "4in": '4×4" · 102×102MM',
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
        v.className = "tactile-token-val";
        v.textContent = text;
        btn.appendChild(v);
        btn.addEventListener("click", onClick);
        return btn;
      };

      host.appendChild(
        mkToken("01 SIZE", presetLabels[curPreset], "Click to cycle Joy Xtra physical card dimensions", () => {
          const nextP = presetOrder[(presetOrder.indexOf(curPreset) + 1) % presetOrder.length];
          bridge.patchDraftSpec({ size_preset: nextP }, "size");
        })
      );

      const frameOrder = ["arch", "oval", "scalloped", "none"];
      const curFrame = spec.frame_shape || "none";
      const frameLbl = curFrame === "none" ? "FRAMELESS" : `${curFrame.toUpperCase()} PROSCENIUM`;
      host.appendChild(
        mkToken("02 APERTURE", frameLbl, "Click to cycle die-cut frame aperture on the live 3D mat", () => {
          const nextF = frameOrder[(frameOrder.indexOf(curFrame) + 1) % frameOrder.length];
          bridge.patchDraftSpec({ frame_shape: nextF === "none" ? null : nextF }, "frame_shape");
        })
      );

      const layerCycle = [8, 10, 12, 14];
      const curL = Number(spec.max_layers || 10);
      const profLbl = spec.style_profile === "contour_relief" ? "CONTOUR" : "CLASSIC";
      host.appendChild(
        mkToken("03 STRATA", `${curL}L · ${profLbl}`, "Click to cycle cardstock Z-strata depth", () => {
          const idx = layerCycle.indexOf(curL);
          const nextL = layerCycle[(idx + 1) % layerCycle.length];
          const nextProf = nextL >= 14 ? "contour_relief" : "classic";
          bridge.patchDraftSpec({ max_layers: nextL, style_profile: nextProf }, "layer_count");
        })
      );

      const topolLbl = spec.allow_multipiece_applique ? "APPLIQUÉ" : "1-PC ≥1.0 MM";
      host.appendChild(
        mkToken("04 TSURI", topolLbl, "Click to toggle single-piece intact sheets vs multi-piece appliqué", () => {
          bridge.patchDraftSpec({ allow_multipiece_applique: !spec.allow_multipiece_applique }, "allow_multipiece_applique");
        })
      );

      const isWarm = instState.illumination === "warm_2700k";
      host.appendChild(
        mkToken(
          "05 OPTICS",
          isWarm ? "2700K LIT ●" : "2700K REVEAL",
          "Toggle darkened-room 2700K warm backlit chamber on the 1:1 cutting mat",
          () => {
            instState.illumination = instState.illumination === "warm_2700k" ? "daylight" : "warm_2700k";
            renderBoot3dSpecimen(bridge.getDraftSpec());
            renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
            renderTactileSpecTokens(bridge.getDraftSpec());
            bridge.saveUiPrefs({ illumination_mode: instState.illumination });
          },
          true
        )
      );
    }

    /* ----------------------------------------------------------------
     * Calibrated 1:1 Joy Xtra Cutting-Mat Rulers & Optical Modes
     * ---------------------------------------------------------------- */

    function renderMatRulersAndTelemetry(proj, spec) {
      const bezel = $("joy-xtra-mat-bezel");
      const draftBezel = $("draft-mat-bezel");
      const topRuler = $("mat-ruler-top");
      const leftRuler = $("mat-ruler-left");
      const draftTopRuler = $("draft-mat-ruler-top");
      const draftLeftRuler = $("draft-mat-ruler-left");
      const footer = $("mat-telemetry-footer");

      if (draftBezel) {
        draftBezel.dataset.illumination = instState.illumination;
        draftBezel.dataset.matUnits = instState.matUnits;
      }
      if (!bezel) return;

      bezel.dataset.illumination = instState.illumination;
      bezel.dataset.xrayLens = instState.xrayLens;
      bezel.dataset.matUnits = instState.matUnits;

      const sp = (proj && proj.spec && typeof proj.spec === "object" ? proj.spec : spec && typeof spec === "object" ? spec : {}) || {};
      const wMm = finiteNum((proj && proj.compiled_w_mm) != null ? proj.compiled_w_mm : sp.w_mm, 127.0, 20.0, 400.0);
      const hMm = finiteNum((proj && proj.compiled_h_mm) != null ? proj.compiled_h_mm : sp.h_mm, 177.8, 20.0, 400.0);

      const topMarkup =
        instState.matUnits === "in"
          ? '<span>0 IN</span><span>2"</span><span>4"</span><span>6"</span><span>8.2" SAFE</span>'
          : "<span>0 MM</span><span>50</span><span>100</span><span>150</span><span>208.1 MM SAFE</span>";
      const leftMarkup =
        instState.matUnits === "in"
          ? '<span>0</span><span>3"</span><span>6"</span><span>9"</span><span>10.7"</span>'
          : "<span>0</span><span>70</span><span>140</span><span>210</span><span>271</span>";

      if (topRuler && instState.matUnits !== "off") topRuler.innerHTML = topMarkup;
      if (leftRuler && instState.matUnits !== "off") leftRuler.innerHTML = leftMarkup;
      if (draftTopRuler && instState.matUnits !== "off") draftTopRuler.innerHTML = topMarkup;
      if (draftLeftRuler && instState.matUnits !== "off") draftLeftRuler.innerHTML = leftMarkup;

      if (footer) {
        const wIn = (wMm / 25.4).toFixed(2);
        const hIn = (hMm / 25.4).toFixed(2);
        const stockFit = describeStockFit(wMm, hMm);
        const wasmOk = Boolean(proj && proj.wasm_pass);
        const topol = sp.allow_multipiece_applique ? "APPLIQUÉ" : "1-PIECE ≥1.0 MM";
        footer.innerHTML = `
          <span>${wMm.toFixed(1)} × ${hMm.toFixed(1)} MM (${wIn} × ${hIn}") · BED ${JOY_XTRA_SAFE_W_MM}×${JOY_XTRA_SAFE_H_MM} MM</span>
          <span class="mat-telemetry-pills">
            <span class="mat-cal-badge">${wasmOk ? "1:1 TRUE-SIZE · 0.000 MM DRIFT ✓" : "1:1 JOY XTRA CALIBRATED"}</span>
            <span class="mat-stock-badge">${stockFit}</span>
            <span class="mat-stock-badge">${topol}</span>
          </span>
        `;
      }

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
        const lbl = instState.matUnits === "mm" ? "MAT: MM" : instState.matUnits === "in" ? "MAT: IN" : "MAT: CLEAN";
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
      if (bridge.getCurrentProject() !== proj) return;
      if (!parsed || !parsed.groups.length) {
        stackEl.innerHTML = '<p class="empty-hint">Loading 1:1 SVG cardstock strata…</p>';
        return;
      }
      const sp = (proj.spec && typeof proj.spec === "object" ? proj.spec : {}) || {};
      const wMm = finiteNum(proj.compiled_w_mm != null ? proj.compiled_w_mm : sp.w_mm, 127.0, 20.0, 400.0);
      const hMm = finiteNum(proj.compiled_h_mm != null ? proj.compiled_h_mm : sp.h_mm, 177.8, 20.0, 400.0);
      const ratio = wMm / Math.max(hMm, 1.0);
      const boxH = 290;
      let boxW = Math.round(clamp(boxH * ratio, 170, 360));
      let effH = Math.round(boxW / Math.max(ratio, 0.2));
      if (effH > boxH + 12) {
        effH = boxH;
        boxW = Math.max(96, Math.round(boxH * ratio));
      }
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
      if (zReadout) zReadout.textContent = `Z-FAN ${instState.zSpreadPct}%`;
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
      if (!instState.annotating) {
        instState.dragStartNorm = null;
        instState.draftDragBox = null;
      }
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
      if (instState.regionPins.length >= MAX_REGION_ANNOTATIONS) {
        const targetPin =
          instState.regionPins.find((p) => p.id === instState.selectedPinId) ||
          instState.regionPins[instState.regionPins.length - 1];
        targetPin.bbox_1000 = bbox1000;
        targetPin.label = describeBbox1000(bbox1000);
        if (initialComment) targetPin.comment = initialComment;
        targetPin.target_artifact = bridge.getFocusedArtifactKey() || "source_img";
        instState.selectedPinId = targetPin.id;
        bridge.toast(`Maximum ${MAX_REGION_ANNOTATIONS} spatial regions reached — updated Region #${targetPin.id}.`, "info");
        renderRegionPinsOverlay();
        renderComposerRegionPins();
        openPinCommentPopover(targetPin.id);
        return targetPin;
      }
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
      const proj = bridge.getCurrentProject();
      const sp = (proj && proj.spec) || bridge.getDraftSpec() || {};
      const wMm = Number((proj && proj.compiled_w_mm) || sp.w_mm || 127.0);
      const hMm = Number((proj && proj.compiled_h_mm) || sp.h_mm || 177.8);
      const [y0, x0, y1, x1] = pin.bbox_1000;
      const boxWMm = Math.max(1.0, ((x1 - x0) / 1000.0) * wMm).toFixed(1);
      const boxHMm = Math.max(1.0, ((y1 - y0) / 1000.0) * hMm).toFixed(1);
      if (titleEl) titleEl.textContent = `R-${String(pin.id).padStart(2, "0")} // Region #${pin.id} · ${pin.label}`;
      if (coordsEl) coordsEl.textContent = `${boxWMm} × ${boxHMm} MM`;
      if (inputEl) {
        inputEl.value = pin.comment || "";
        if (
          !(
            typeof window !== "undefined" &&
            window.origin === "null" &&
            typeof navigator !== "undefined" &&
            navigator.userActivation &&
            !navigator.userActivation.isActive
          )
        ) {
          inputEl.focus();
        }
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
      const swatches =
        proj && Array.isArray(proj.swatches)
          ? proj.swatches.filter((s) => s && typeof s === "object")
          : [];
      if (!swatches.length) {
        dock.classList.add("hidden");
        if (pop) pop.classList.add("hidden");
        return;
      }
      dock.classList.remove("hidden");
      fanHost.innerHTML = "";
      const specFin = (proj && proj.spec && proj.spec.palette_finishes && typeof proj.spec.palette_finishes === "object" && proj.spec.palette_finishes) || {};

      swatches.forEach((sw, fallbackIdx) => {
        const idx = finiteNum(sw.layer_idx, fallbackIdx, 0, 99);
        const hx = safeHex(sw.swatch_hex, "#D8CFC0");
        const fin = safeFinish(sw.finish || specFin[hx] || "matte");
        const swName = safeStr(sw.swatch_name, hx) || hx;
        const tab = document.createElement("button");
        tab.type = "button";
        tab.className = `dock-paper-tab${instState.dockSwapLayerIdx === idx ? " active" : ""}`;
        tab.dataset.dockLayer = String(idx);
        tab.title = `L${String(idx).padStart(2, "0")} · ${swName} (${fin.replace(/_/g, " ")}) — click to swap from Colorplan stash`;

        const chip = document.createElement("span");
        chip.className = `dock-paper-chip${fin !== "matte" ? ` swatch-chip-dot--${fin}` : ""}`;
        chip.style.background = hx;

        const lbl = document.createElement("span");
        lbl.textContent = `L${idx} ${swName.split(" ")[0]}`;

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
      const validSwatches = Array.isArray(proj.swatches) ? proj.swatches.filter((s) => s && typeof s === "object") : [];
      const curSw = validSwatches.find((s, i) => finiteNum(s.layer_idx, i, 0, 99) === lidx);
      const catalog = bridge.getSwatchCatalog();
      pop.classList.remove("hidden");
      pop.innerHTML = "";

      const head = document.createElement("div");
      head.className = "dock-stash-head";
      const headTitle = document.createElement("span");
      headTitle.textContent = `SWAP L${String(lidx).padStart(2, "0")} (${safeStr(curSw && curSw.swatch_name, "SHEET") || "SHEET"}) // 72-COLORPLAN STASH`;
      head.appendChild(headTitle);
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
      const swatches =
        proj && Array.isArray(proj.swatches)
          ? proj.swatches.filter((s) => s && typeof s === "object")
          : [];
      const sp = (proj && proj.spec && typeof proj.spec === "object" ? proj.spec : {}) || {};
      if (!zCard || !sqStrip) return;

      if (!swatches.length) {
        zCard.classList.add("hidden");
        sqStrip.classList.add("hidden");
        return;
      }

      const foamMm = finiteNum(sp.zone_foam_mm, 0.8, 0.1, 5.0);
      let totalZMm = 0.0;
      swatches.forEach((sw, idx) => {
        const b = safeStr(sw.bonding, "FOAM_TAPE").toUpperCase();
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
            <h3>Z-CALIPER // SHADOWBOX FRAME REBATE GAUGE</h3>
            <p class="field-hint">${
              totalZMm <= 9.0
                ? "Fits Joy Xtra paper frames, Michaels Studio Decor & IKEA SANNAHED — back latches cleanly with zero crush."
                : totalZMm <= 12.7
                  ? "Fits Michaels Studio Decor (12.7 mm) & IKEA SANNAHED (18.0 mm) shadowbox frames."
                  : "Deep relief stack — use IKEA SANNAHED (18.0 mm) deep rebate frame."
            }</p>
          </div>
          <span class="slider-badge">${totalZMm.toFixed(1)} MM STACK</span>
        </div>
        <div class="z-rebate-bar-track">
          <div class="z-rebate-bar-fill${warn ? " z-rebate-bar-fill--warn" : ""}" style="width:${pct18.toFixed(1)}%"></div>
        </div>
        <div class="z-rebate-benchmarks">
          <span>${totalZMm <= 9.0 ? "✓" : "•"} PAPER BOX 9.0 MM</span>
          <span>${totalZMm <= 12.7 ? "✓" : "•"} MICHAELS 12.7 MM</span>
          <span>${totalZMm <= 18.0 ? "✓" : "⚠"} SANNAHED 18.0 MM</span>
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
        const hxA = safeHex(sA.swatch_hex, "#808080");
        const hxB = safeHex(sB.swatch_hex, "#808080");
        const idxA = finiteNum(sA.layer_idx, i, 0, 99);
        const idxB = finiteNum(sB.layer_idx, i + 1, 0, 99);
        const dL = Math.abs(rgbToCieLStar(hxA) - rgbToCieLStar(hxB));
        const isLow = dL < 9.5 && hxA !== hxB;
        if (isLow) lowPairs += 1;
        chipsHtml.push(`
          <span class="squint-pair-chip${isLow ? " squint-pair-chip--warn" : ""}" title="Luminance step between L${idxA} and L${idxB}: ΔL* ${dL.toFixed(1)}">
            <span class="squint-pair-dots">
              <i style="background:${hxA}"></i>
              <i style="background:${hxB}"></i>
            </span>
            <span>L${idxA}↔L${idxB} ΔL* ${Math.round(dL)}${isLow ? " ⚠" : ""}</span>
          </span>
        `);
      }
      sqStrip.innerHTML = `
        <div class="workbench-card-header" style="margin-bottom:2px">
          <div>
            <h3>SQUINT TEST // ADJACENT-STRATA LUMINANCE (ΔL*)</h3>
            <p class="field-hint">${
              lowPairs === 0
                ? "All adjacent cardstock sheets maintain crisp figure-ground luminance separation."
                : `${lowPairs} adjacent sheet pair(s) have tight brightness contrast (ΔL* < 10) — check Squint L* lens on the Light Table.`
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

      const swatches =
        proj && Array.isArray(proj.swatches)
          ? proj.swatches.filter((s) => s && typeof s === "object")
          : [];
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

      const parsed = instState.parsedSvg || (await ensureProjectSvgLoaded(proj));
      if (bridge.getCurrentProject() !== proj) return;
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
      const swIdx = finiteNum(sw.layer_idx, step, 0, 99);
      const swHex = safeHex(sw.swatch_hex, "#1B432C");
      const swNameEsc = escapeSvgText(safeStr(sw.swatch_name) || swHex);
      const bond = safeStr(sw.bonding || (step === 0 ? "BASE_SHEET" : "FOAM_TAPE")).toUpperCase();
      const rawRole = safeStr(sw.role);
      const roleCleanEsc = escapeSvgText(
        rawRole ? rawRole.replace(/_/g, " ") : step === 0 ? "rear base sheet" : step === n - 1 ? "front frame" : "relief plane"
      );

      let sheetSvgMarkup = "";
      if (parsed && parsed.groups.length) {
        const safeVb = SAFE_VIEWBOX_RE.test(safeStr(parsed.viewBox)) ? safeStr(parsed.viewBox).trim() : "0 0 360 504";
        const vbParts = safeVb.split(/[\s,]+/).map(Number);
        const vbW = vbParts.length === 4 && vbParts[2] > 0 ? vbParts[2] : 360;
        const vbH = vbParts.length === 4 && vbParts[3] > 0 ? vbParts[3] : 504;
        const ratio = vbW / Math.max(vbH, 1);
        const dispH = 212;
        let dispW = Math.round(clamp(dispH * ratio, 130, 230));
        let effDispH = Math.round(dispW / Math.max(ratio, 0.2));
        if (effDispH > dispH + 12) {
          effDispH = dispH;
          dispW = Math.max(78, Math.round(dispH * ratio));
        }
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
        sheetSvgMarkup = `<svg width="${dispW}" height="${effDispH}" style="width:${dispW}px;height:${effDispH}px" viewBox="${escapeSvgText(safeVb)}" role="img" aria-label="Assembly Step ${step + 1} Sheet Silhouette">${parts.join("")}</svg>`;
      } else {
        sheetSvgMarkup = `
          <svg width="165" height="220" style="width:165px;height:220px" viewBox="0 0 180 240" role="img" aria-label="Assembly Step ${step + 1} Cardstock Sheet">
            <rect x="10" y="10" width="160" height="220" rx="2" fill="${swHex}" stroke="rgba(255,255,255,0.4)" stroke-width="2"/>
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
            <span class="bench-step-kicker">VIBECUT BENCH // Step ${step + 1} of ${n} · SVG L${String(swIdx).padStart(2, "0")}</span>
            <span class="bench-step-heading">${swNameEsc} · ${roleCleanEsc}</span>
          </div>
          <div class="lt-tool-cluster">
            <button type="button" id="bench-prev-btn" class="btn btn-secondary btn-xs" ${step === 0 ? "disabled" : ""}>← Prev</button>
            <button type="button" id="bench-next-btn" class="btn btn-primary btn-xs" ${step >= n - 1 ? "disabled" : ""}>Next Sheet →</button>
          </div>
        </div>

        <div class="lt-tool-cluster" style="justify-content:space-between">
          <div class="lt-pill-group" role="group" aria-label="Sheet Face Orientation">
            <button type="button" id="bench-face-front-btn" class="lt-pill-btn${!instState.benchFlippedBack ? " active" : ""}">
              Front // Face-Up
            </button>
            <button type="button" id="bench-flip-toggle-btn" class="lt-pill-btn${instState.benchFlippedBack ? " active" : ""}">
              ↺ Flip Back // Foam Jig
            </button>
          </div>
          <button type="button" id="bench-spot-diff-btn" class="btn btn-ghost btn-xs" aria-pressed="${instState.benchSpotDiff ? "true" : "false"}">
            ${instState.benchSpotDiff ? "✓ Contour Lit" : "Spot Contour"}
          </button>
        </div>

        <div class="bench-step-stage${instState.benchFlippedBack ? " is-flipped-back" : ""}" id="bench-step-stage">
          ${
            instState.benchFlippedBack
              ? `<div class="bench-flip-banner" id="bench-flip-banner">↺ BACKSIDE (MIRRORED L↔R) — Place ${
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
            <strong>01 // UNLOAD FLAT</strong>
            Flip sticky Cricut mat face-down on table and roll the mat away from the cardstock.
          </div>
          <div class="bench-ritual-card">
            <strong>02 // Z-SPACER</strong>
            ${bondInstruction}
          </div>
          <div class="bench-ritual-card">
            <strong>03 // REGISTRATION</strong>
            ${
              step === n - 1
                ? "Final front frame: wipe inner shadowbox glass for lint before latching back."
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
      const swatches =
        proj && Array.isArray(proj.swatches)
          ? proj.swatches.filter((s) => s && typeof s === "object")
          : [];
      if (!swatches.length) {
        card.classList.add("hidden");
        return;
      }
      card.classList.remove("hidden");
      const specFin = (proj && proj.spec && proj.spec.palette_finishes && typeof proj.spec.palette_finishes === "object" && proj.spec.palette_finishes) || {};
      const groups = new Map();
      swatches.forEach((sw, idx) => {
        const hx = safeHex(sw.swatch_hex, "#D8CFC0");
        const fin = safeFinish(sw.finish || specFin[hx] || "matte");
        const lIdx = finiteNum(sw.layer_idx, idx, 0, 99);
        const key = `${hx}:${fin}`;
        if (!groups.has(key)) {
          groups.set(key, {
            hex: hx,
            name: safeStr(sw.swatch_name) || hx,
            finish: fin,
            steps: [],
            layers: [],
          });
        }
        const entry = groups.get(key);
        entry.steps.push(idx + 1);
        entry.layers.push(`L${String(lIdx).padStart(2, "0")}`);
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
            <span class="mat-queue-title">MAT ${String(mIdx + 1).padStart(2, "0")} // ${escapeSvgText(g.name)}</span>
          </div>
          <div class="mat-queue-meta">${escapeSvgText(g.layers.join(", ") + multiNote)}</div>
          <div class="mat-queue-recipe">${escapeSvgText(rec.mat)} · ${escapeSvgText(rec.dial)}</div>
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

    function isSameActiveProject(proj) {
      const cur = typeof bridge.getCurrentProject === "function" ? bridge.getCurrentProject() : null;
      if (!proj) return !cur;
      return Boolean(
        cur &&
          cur.project_id === proj.project_id &&
          Number(cur.version || 1) === Number(proj.version || 1)
      );
    }

    function syncTsuriStressOverlay(proj) {
      const overlay = $("tsuri-heatmap-overlay");
      const img = $("preview-25d-img");
      const frame = $("stage-single-wrap");
      if (!overlay) return;
      const squads = getSquads();
      const clearOverlayDom = () => {
        if (squads.tsuriJig && typeof squads.tsuriJig.renderTsuriHeatmapOverlay === "function") {
          squads.tsuriJig.renderTsuriHeatmapOverlay(overlay, null, null);
        } else {
          overlay.innerHTML = "";
          overlay.dataset.tsuriActive = "false";
        }
      };
      const projKey = proj && proj.project_id ? `${proj.project_id}:v${proj.version || 1}` : "";
      if (overlay.dataset.tsuriProjectKey !== projKey) {
        clearOverlayDom();
        overlay.dataset.tsuriProjectKey = projKey;
      }
      if (
        instState.xrayLens !== "tsuri_stress" ||
        !proj ||
        !(proj.files && proj.files.cricut_svg)
      ) {
        clearOverlayDom();
        overlay.classList.add("hidden");
        return;
      }
      if (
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

      if (!squads.tsuriJig || typeof squads.tsuriJig.renderTsuriHeatmapOverlay !== "function") return;
      const ms = getCachedMakerSuite(proj);
      const heatmap = ms && ms.tsuri_heatmap;
      if (heatmap) {
        squads.tsuriJig.renderTsuriHeatmapOverlay(overlay, heatmap, instState.tsuriActiveLayerIdx);
      } else if (proj.files && proj.files.cricut_svg) {
        squads.tsuriJig.renderTsuriHeatmapOverlay(overlay, null, null);
        ensureMakerSuiteTelemetry(proj).then((loaded) => {
          if (
            loaded &&
            loaded.tsuri_heatmap &&
            instState.xrayLens === "tsuri_stress" &&
            isSameActiveProject(proj)
          ) {
            overlay.dataset.tsuriProjectKey = projKey;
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
      const sp = (spec && typeof spec === "object" ? spec : bridge.getDraftSpec()) || {};
      const ms = getCachedMakerSuite(proj);
      const swatches =
        proj && Array.isArray(proj.swatches)
          ? proj.swatches.filter((s) => s && typeof s === "object")
          : [];

      const applyErgoSpecPatch = (patch) => {
        const nextPatch = { ...(patch || {}) };
        const effPreset = nextPatch.ergonomic_preset !== undefined ? nextPatch.ergonomic_preset : sp.ergonomic_preset;
        const effBudget = nextPatch.time_budget_min !== undefined ? nextPatch.time_budget_min : sp.time_budget_min;
        let capLayers = finiteNum(nextPatch.max_layers != null ? nextPatch.max_layers : sp.max_layers, 10, 6, 16);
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

      const projSpec = (proj && proj.spec && typeof proj.spec === "object" && proj.spec) || {};
      const draftPreset = safeStr(sp.ergonomic_preset, "standard").trim().toLowerCase().replace(/-/g, "_") === "gentle_hands" ? "gentle_hands" : "standard";
      const committedPreset = safeStr(projSpec.ergonomic_preset, "standard").trim().toLowerCase().replace(/-/g, "_") === "gentle_hands" ? "gentle_hands" : "standard";
      const draftBudget = sp.time_budget_min === 30 || sp.time_budget_min === 45 || sp.time_budget_min === 60 ? sp.time_budget_min : null;
      const committedBudget = projSpec.time_budget_min === 30 || projSpec.time_budget_min === 45 || projSpec.time_budget_min === 60 ? projSpec.time_budget_min : null;
      const draftOverrides = sp.layer_color_overrides && typeof sp.layer_color_overrides === "object" ? sp.layer_color_overrides : {};
      const committedOverrides = projSpec.layer_color_overrides && typeof projSpec.layer_color_overrides === "object" ? projSpec.layer_color_overrides : {};
      const canUseCachedErgo =
        Boolean(ms && ms.ergonomics && typeof ms.ergonomics === "object") &&
        draftPreset === committedPreset &&
        JSON.stringify(draftOverrides) === JSON.stringify(committedOverrides);
      const canUseCachedTime =
        Boolean(ms && ms.time_budget && typeof ms.time_budget === "object") &&
        draftPreset === committedPreset &&
        draftBudget === committedBudget &&
        Number(sp.max_layers || projSpec.max_layers || 10) === Number(projSpec.max_layers || sp.max_layers || 10);

      const sharedOpts = {
        spec: sp,
        project: proj,
        swatches: swatches.length ? swatches : undefined,
        swatchCatalog: bridge.getSwatchCatalog(),
        ergonomics: canUseCachedErgo ? ms.ergonomics : undefined,
        timeBudget: canUseCachedTime ? ms.time_budget : undefined,
        bridge,
        onPatchSpec: (patch) => applyErgoSpecPatch(patch),
        onApplyContrastSwap: (_swaps, overridesMap) => {
          const cleanOverrides = {};
          if (overridesMap && typeof overridesMap === "object" && !Array.isArray(overridesMap)) {
            Object.keys(overridesMap).forEach((k) => {
              const rawHx = safeStr(overridesMap[k]).trim().replace(/^#/, "");
              if (/^[0-9a-fA-F]{6}$/.test(rawHx)) {
                cleanOverrides[k] = `#${rawHx.toUpperCase()}`;
              }
            });
          }
          if (!Object.keys(cleanOverrides).length) return;
          if (proj && proj.files && proj.files.cricut_svg && typeof bridge.quickRecolorMulti === "function") {
            bridge.quickRecolorMulti(cleanOverrides);
          } else {
            bridge.patchDraftSpec({ layer_color_overrides: cleanOverrides }, "palette");
          }
        },
      };

      const drawerMount = $("maker-ergonomics-drawer-mount");
      if (drawerMount) {
        mod.renderErgonomicsAndTimePanel(drawerMount, sharedOpts);
      }
      const bomMount = $("maker-ergonomics-bom-mount");
      if (bomMount) {
        let bomCardHost = bomMount.querySelector(".vc-ergo-bom-host");
        if (!bomCardHost) {
          bomMount.innerHTML = "";
          bomCardHost = document.createElement("div");
          bomCardHost.className = "vc-ergo-bom-host";
          bomMount.appendChild(bomCardHost);
        }
        mod.renderErgonomicsAndTimePanel(bomCardHost, sharedOpts);
        const oldBar = bomMount.querySelector(".vc-maker-inline-apply-bar");
        if (oldBar) oldBar.remove();
        if (
          proj &&
          proj.spec &&
          typeof proj.spec === "object" &&
          ((sp.ergonomic_preset || "standard") !== (proj.spec.ergonomic_preset || "standard") ||
            (sp.time_budget_min || null) !== (proj.spec.time_budget_min || null))
        ) {
          appendInlinePendingApplyBar(bomMount, "PENDING GENTLE-HANDS / EVENING TIME-BUDGET SPEC");
        }
      }
    }

    function renderHeirloomMounts(proj, spec) {
      const squads = getSquads();
      const mod = squads.heirloomInlay;
      if (!mod || typeof mod.renderHeirloomAndInlayPanel !== "function") return;
      const sp = (spec && typeof spec === "object" ? spec : bridge.getDraftSpec()) || {};
      const statePayload = {
        personal_inlay_motif: safeStr(sp.personal_inlay_motif, "none") || "none",
        heirloom_dedication: safeStr(sp.heirloom_dedication, ""),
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
        } else {
          instState.heirloomDrawerPanel.setState(statePayload);
        }
      }

      const exportMount = $("maker-heirloom-export-mount");
      if (exportMount) {
        let cardWrap = exportMount.querySelector(".vc-heirloom-export-host");
        if (!cardWrap) {
          exportMount.innerHTML = "";
          cardWrap = document.createElement("div");
          cardWrap.className = "vc-heirloom-export-host";
          exportMount.appendChild(cardWrap);
        }
        if (!instState.heirloomExportPanel || !cardWrap.contains(instState.heirloomExportPanel)) {
          instState.heirloomExportPanel = mod.renderHeirloomAndInlayPanel(cardWrap, {
            ...statePayload,
            onChange: handleHeirloomPatch,
          });
        } else {
          instState.heirloomExportPanel.setState(statePayload);
        }
        const oldBar = exportMount.querySelector(".vc-maker-inline-apply-bar");
        if (oldBar) oldBar.remove();
        if (
          proj &&
          proj.spec &&
          typeof proj.spec === "object" &&
          ((sp.personal_inlay_motif || "none") !== (proj.spec.personal_inlay_motif || "none") ||
            (sp.heirloom_dedication || null) !== (proj.spec.heirloom_dedication || null) ||
            Boolean(sp.heirloom_keepsake_pocket) !== Boolean(proj.spec.heirloom_keepsake_pocket))
        ) {
          appendInlinePendingApplyBar(exportMount, "PENDING HEIRLOOM L00 / PERSONAL INLAY UPGRADE");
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
      const meta = instState.couponPreviewMeta && typeof instState.couponPreviewMeta === "object" ? instState.couponPreviewMeta : {};
      plate.innerHTML = "";
      const svgBox = document.createElement("div");
      svgBox.className = "vc-coupon-preview-svg-box";
      const safeSvgEl = buildSanitizedInlineSvgElement(instState.couponPreviewSvg);
      if (safeSvgEl) {
        svgBox.appendChild(safeSvgEl);
      } else {
        const fb = document.createElement("span");
        fb.className = "vc-coupon-fallback-label";
        fb.textContent = "INVALID SVG";
        svgBox.appendChild(fb);
      }

      const copy = document.createElement("div");
      copy.className = "vc-coupon-preview-meta";
      const title = document.createElement("strong");
      title.textContent = `1:1 SACRIFICIAL COUPON // ${safeStr(meta.bridge_label, "20.0 × 20.0 MM") || "20.0 × 20.0 MM"}`;
      const detail = document.createElement("span");
      detail.textContent =
        `Calibrated to 0.000 mm CriCanvas.wasm scale · Dial: ${safeStr(meta.cricut_material_setting, "Medium Cardstock (80 lb)") || "Medium Cardstock (80 lb)"} · ` +
        "Cut in free US Letter offcut corner before committing full sheet.";
      copy.appendChild(title);
      copy.appendChild(detail);

      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "btn btn-ghost btn-xs";
      closeBtn.textContent = "Hide Specimen";
      closeBtn.addEventListener("click", () => {
        instState.couponPreviewReqSeq += 1;
        instState.couponPreviewOpen = false;
        renderCouponPreviewPlate(stashHost);
      });

      plate.appendChild(svgBox);
      plate.appendChild(copy);
      plate.appendChild(closeBtn);
    }

    function renderStashAndTsuriJigMounts(proj, spec) {
      const squads = getSquads();
      const rawSp = (proj && proj.spec && typeof proj.spec === "object" && proj.spec) || (spec && typeof spec === "object" && spec) || bridge.getDraftSpec() || {};
      const sp = rawSp && typeof rawSp === "object" ? rawSp : {};
      const ms = getCachedMakerSuite(proj);
      const swatches =
        proj && Array.isArray(proj.swatches)
          ? proj.swatches.filter((s) => s && typeof s === "object")
          : [];
      const finMap = (sp && sp.palette_finishes && typeof sp.palette_finishes === "object" && sp.palette_finishes) || {};

      let strictFinish = "matte";
      let strictHex = "#C8232C";
      const rank = { glitter: 5, metallic_foil: 4, shimmer: 3, vellum: 2, matte: 1 };
      let bestRank = 0;
      swatches.forEach((sw) => {
        const hx = safeHex(sw.swatch_hex, "#C8232C");
        const fin = safeFinish(sw.finish || finMap[hx] || "matte");
        if ((rank[fin] || 1) > bestRank) {
          bestRank = rank[fin] || 1;
          strictFinish = fin;
          strictHex = hx;
        }
      });
      Object.keys(finMap).forEach((hx) => {
        const fin = safeFinish(finMap[hx]);
        if ((rank[fin] || 1) > bestRank) {
          bestRank = rank[fin] || 1;
          strictFinish = fin;
          strictHex = safeHex(hx, "#C8232C");
        }
      });

      const stashMount = $("maker-stash-shield-mount");
      if (stashMount && squads.stashCoupon && typeof squads.stashCoupon.renderStashShieldCard === "function") {
        const wMm = finiteNum((proj && proj.compiled_w_mm) != null ? proj.compiled_w_mm : sp.w_mm, 127.0, 20.0, 400.0);
        const hMm = finiteNum((proj && proj.compiled_h_mm) != null ? proj.compiled_h_mm : sp.h_mm, 177.8, 20.0, 400.0);
        const layers = finiteNum((proj && proj.layers) != null ? proj.layers : sp.max_layers, 10, 1, 32);
        const couponMeta = (ms && ms.test_coupon && typeof ms.test_coupon === "object" && ms.test_coupon) || {};
        const minNeck = finiteNum(
          couponMeta.effective_neck_mm != null
            ? couponMeta.effective_neck_mm
            : ms && ms.tsuri_heatmap && ms.tsuri_heatmap.overall_min_neck_mm != null
              ? ms.tsuri_heatmap.overall_min_neck_mm
              : sp.ergonomic_preset === "gentle_hands"
                ? 1.6
                : strictFinish === "glitter"
                  ? 1.35
                  : 1.15,
          1.15,
          0.5,
          4.0
        );
        const stashPayload = {
          trim_guide: (ms && ms.trim_guide && typeof ms.trim_guide === "object" && ms.trim_guide) || {
            card_w_mm: wMm,
            card_h_mm: hMm,
            placed_w_mm: wMm,
            placed_h_mm: hMm,
            layers,
          },
          coupon_meta: couponMeta,
          min_neck_mm: minNeck,
          paper_finish: safeFinish(couponMeta.paper_finish || strictFinish),
          swatch_hex: safeHex(couponMeta.swatch_hex || strictHex, "#C8232C"),
        };
        squads.stashCoupon.renderStashShieldCard(stashMount, stashPayload, {
          onDownloadCouponSvg: async () => {
            try {
              if (proj && proj.files && proj.files.test_cut_coupon) {
                const ok = await bridge.downloadSvgArtifact(proj.files.test_cut_coupon, "test_cut_coupon.svg");
                if (ok !== false) {
                  bridge.toast("Downloaded 20×20 mm sacrificial test-cut coupon SVG.", "success");
                } else {
                  bridge.toast("Blocked unsafe test coupon download URL.", "error");
                }
                return;
              }
              const previewMs = await fetchPreviewSvgsFromDraft(sp);
              const svgTxt = previewMs && previewMs.test_coupon && previewMs.test_coupon.svg_text;
              if (svgTxt) {
                const ok = await bridge.downloadSvgArtifact("", "test_cut_coupon.svg", svgTxt);
                if (ok !== false) {
                  bridge.toast("Downloaded calibrated 20×20 mm test-cut coupon SVG.", "success");
                  return;
                }
              }
              bridge.toast("Blocked unsafe or unavailable test coupon download URL.", "error");
            } catch (err) {
              bridge.toast((err && err.message) || "Failed downloading test coupon SVG.", "error");
            }
          },
          onRunCouponPreview: async () => {
            const reqSeq = ++instState.couponPreviewReqSeq;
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
              if (reqSeq !== instState.couponPreviewReqSeq || !isSameActiveProject(proj)) {
                return;
              }
              if (svgTxt) {
                instState.couponPreviewSvg = svgTxt;
                instState.couponPreviewMeta = metaOut;
                instState.couponPreviewOpen = true;
                renderCouponPreviewPlate($("maker-stash-shield-mount") || stashMount);
              }
            } catch (err) {
              if (reqSeq !== instState.couponPreviewReqSeq || !isSameActiveProject(proj)) return;
              bridge.toast((err && err.message) || "Failed loading coupon preview.", "error");
            }
          },
        });
        renderCouponPreviewPlate(stashMount);
      }

      const tsuriMount = $("maker-tsuri-jig-mount");
      if (tsuriMount && squads.tsuriJig && typeof squads.tsuriJig.renderTsuriAndJigCard === "function") {
        tsuriMount.innerHTML = "";
        const wMm = finiteNum((proj && proj.compiled_w_mm) != null ? proj.compiled_w_mm : sp.w_mm, 127.0, 20.0, 400.0);
        const hMm = finiteNum((proj && proj.compiled_h_mm) != null ? proj.compiled_h_mm : sp.h_mm, 177.8, 20.0, 400.0);
        const layers = finiteNum((proj && proj.layers) != null ? proj.layers : sp.max_layers, 10, 1, 32);
        const heatmap = (ms && ms.tsuri_heatmap && typeof ms.tsuri_heatmap === "object" && ms.tsuri_heatmap) || null;
        const jigMeta = {
          ...((ms && ms.registration_jig && typeof ms.registration_jig === "object" && ms.registration_jig) || {
            card_w_mm: wMm,
            card_h_mm: hMm,
            layer_count: layers,
          }),
          svg_url: proj && proj.files && typeof proj.files === "object" && proj.files.registration_jig ? proj.files.registration_jig : undefined,
        };
        squads.tsuriJig.renderTsuriAndJigCard(tsuriMount, heatmap, jigMeta, {
          onDownloadJig: async () => {
            try {
              if (proj && proj.files && proj.files.registration_jig) {
                const ok = await bridge.downloadSvgArtifact(proj.files.registration_jig, "registration_jig.svg");
                if (ok !== false) {
                  bridge.toast("Downloaded 1:1 90° corner registration stacking jig SVG.", "success");
                } else {
                  bridge.toast("Blocked unsafe registration jig download URL.", "error");
                }
                return;
              }
              const previewMs = await fetchPreviewSvgsFromDraft(sp);
              const svgTxt = previewMs && previewMs.registration_jig && previewMs.registration_jig.svg_text;
              if (svgTxt) {
                const ok = await bridge.downloadSvgArtifact("", "registration_jig.svg", svgTxt);
                if (ok !== false) {
                  bridge.toast("Downloaded 1:1 90° corner registration stacking jig SVG.", "success");
                  return;
                }
              }
              bridge.toast("Blocked unsafe or unavailable registration jig download URL.", "error");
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

      document.querySelectorAll("[data-lt-illum]").forEach((btn) => {
        btn.addEventListener("click", () => {
          instState.illumination = btn.dataset.ltIllum || "daylight";
          renderBoot3dSpecimen(bridge.getDraftSpec());
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          renderTactileSpecTokens(bridge.getDraftSpec());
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
          if (instState.xrayLens !== "tsuri_stress") {
            instState.tsuriActiveLayerIdx = null;
          }
          renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
          syncTsuriStressOverlay(bridge.getCurrentProject());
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

      const draftZSlider = $("draft-z-slider");
      if (draftZSlider) {
        draftZSlider.addEventListener("input", () => {
          instState.draftZPct = Number(draftZSlider.value || 64);
          renderBoot3dSpecimen(bridge.getDraftSpec());
        });
      }

      const draftBezel = $("draft-mat-bezel");
      if (draftBezel) {
        draftBezel.addEventListener("mousemove", (e) => {
          if (document.getElementById("__cs_freeze_css")) return;
          const r = draftBezel.getBoundingClientRect();
          if (!r.width || !r.height) return;
          const nx = ((e.clientX - r.left) / r.width - 0.5) * 2;
          const ny = ((e.clientY - r.top) / r.height - 0.5) * 2;
          instState.draftTiltY = clamp(-13 + nx * 13, -26, 26);
          instState.draftTiltX = clamp(9 - ny * 11, -20, 22);
          const rig = $("boot-3d-rig");
          if (rig) {
            rig.style.transform = `rotateX(${instState.draftTiltX.toFixed(1)}deg) rotateY(${instState.draftTiltY.toFixed(1)}deg)`;
          }
        });
        draftBezel.addEventListener("mouseleave", () => {
          instState.draftTiltX = 9;
          instState.draftTiltY = -13;
          const rig = $("boot-3d-rig");
          if (rig) rig.style.transform = "rotateX(9.0deg) rotateY(-13.0deg)";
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

      const liveSvgWrap = $("live-frame-svg-wrap");
      if (liveSvgWrap) {
        liveSvgWrap.style.cursor = "pointer";
        liveSvgWrap.title = "Click directly on the 3D paper specimen to cycle Arch → Oval → Scalloped → Frameless";
        liveSvgWrap.addEventListener("click", () => {
          const sp = bridge.getDraftSpec() || {};
          const order = ["arch", "oval", "scalloped", "none"];
          const cur = sp.frame_shape || "none";
          const next = order[(order.indexOf(cur) + 1) % order.length];
          bridge.patchDraftSpec({ frame_shape: next === "none" ? null : next }, "frame_shape");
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
          if (!instState.annotating || !instState.dragStartNorm) {
            instState.dragStartNorm = null;
            instState.draftDragBox = null;
            return;
          }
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
          if (!instState.annotating || !instState.dragStartNorm) {
            instState.dragStartNorm = null;
            instState.draftDragBox = null;
            return;
          }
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
        renderBoot3dSpecimen(bridge.getDraftSpec());
        renderMatRulersAndTelemetry(null, bridge.getDraftSpec());
        renderAllMakerSuitePanels(null, bridge.getDraftSpec());
      },
      onDraftSpecUpdated(spec) {
        renderTactileSpecTokens(spec);
        if (!bridge.getCurrentProject()) {
          renderBoot3dSpecimen(spec);
        }
        renderMatRulersAndTelemetry(bridge.getCurrentProject(), spec);
        renderAllMakerSuitePanels(bridge.getCurrentProject(), spec);
      },
      onProjectRendered(proj, { prevProjectId = null } = {}) {
        if (!proj) {
          instState.regionPins = [];
          instState.selectedPinId = null;
          instState.parsedSvg = null;
          instState.svgCacheKey = "";
          instState.stageViewMode = "elevation";
          instState.tsuriActiveLayerIdx = null;
          instState.couponPreviewReqSeq += 1;
          instState.couponPreviewOpen = false;
          closePinCommentPopover();
          renderComposerRegionPins();
          renderDockedSwatchFan(null);
          renderBoot3dSpecimen(bridge.getDraftSpec());
          renderMatRulersAndTelemetry(null, bridge.getDraftSpec());
          renderAllMakerSuitePanels(null, bridge.getDraftSpec());
          return;
        }
        if (prevProjectId !== proj.project_id) {
          instState.benchStepIdx = 0;
          instState.benchFlippedBack = false;
          instState.dockSwapLayerIdx = null;
          instState.tsuriActiveLayerIdx = null;
          instState.couponPreviewReqSeq += 1;
          instState.couponPreviewOpen = false;
          instState.regionPins = Array.isArray(proj.region_annotations)
            ? proj.region_annotations
                .filter((p) => p && typeof p === "object")
                .slice(0, MAX_REGION_ANNOTATIONS)
                .map((p, i) => {
                  const box = sanitizeBbox1000(p.bbox_1000);
                  return {
                    id: i + 1,
                    bbox_1000: box,
                    label: safeStr(p.label) || describeBbox1000(box),
                    comment: safeStr(p.comment),
                    target_artifact: safeStr(p.target_artifact, "source_img") || "source_img",
                  };
                })
            : [];
          if (proj.spec && proj.spec.mode === "led_lightbox") {
            instState.illumination = "warm_2700k";
          }
        }
        syncPaperTheaterVisibility(proj);
        renderMatRulersAndTelemetry(proj, proj.spec);
        renderDockedSwatchFan(proj);
        renderZRebateAndSquintPhysics(proj);
        renderCricutMatQueue(proj);
        renderAllMakerSuitePanels(proj, bridge.getDraftSpec());
        renderComposerRegionPins();
        renderBenchAssemblyPlayer(proj);
        ensureMakerSuiteTelemetry(proj).then((ms) => {
          if (ms && isSameActiveProject(proj)) {
            renderAllMakerSuitePanels(proj, bridge.getDraftSpec());
          }
        });
        ensureProjectSvgLoaded(proj).then((parsed) => {
          if (parsed && isSameActiveProject(proj)) {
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
          renderErgonomicsMounts(bridge.getCurrentProject(), bridge.getDraftSpec());
        } else if (tabId === "export") {
          renderCricutMatQueue(bridge.getCurrentProject());
          renderHeirloomMounts(bridge.getCurrentProject(), bridge.getDraftSpec());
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
        renderBoot3dSpecimen(bridge.getDraftSpec());
        renderMatRulersAndTelemetry(bridge.getCurrentProject(), bridge.getDraftSpec());
        renderTactileSpecTokens(bridge.getDraftSpec());
      },
      getActiveRegionAnnotations() {
        return instState.regionPins.map((p) => ({ ...p, bbox_1000: [...p.bbox_1000] }));
      },
      clearRegionAnnotations() {
        instState.regionPins = [];
        instState.selectedPinId = null;
        instState.dragStartNorm = null;
        instState.draftDragBox = null;
        closePinCommentPopover();
        renderRegionPinsOverlay();
        renderComposerRegionPins();
      },
      programmaticHighlightAndComment(bbox1000, comment) {
        setAnnotatingMode(true);
        const pin = addOrUpdatePinFromBbox1000(sanitizeBbox1000(bbox1000), safeStr(comment));
        const inp = $("region-popover-input");
        if (inp) inp.value = safeStr(comment);
        return pin;
      },
      dismissTopOverlay() {
        const regPop = $("region-comment-popover");
        if (regPop && !regPop.classList.contains("hidden")) {
          closePinCommentPopover();
          return true;
        }
        const dockPop = $("dock-quick-stash-popover");
        if (dockPop && !dockPop.classList.contains("hidden")) {
          instState.dockSwapLayerIdx = null;
          dockPop.classList.add("hidden");
          renderDockedSwatchFan(bridge.getCurrentProject());
          return true;
        }
        if (instState.annotating) {
          setAnnotatingMode(false);
          return true;
        }
        const main = $("atelier-main");
        if (main && main.classList.contains("mcp-chat-expanded")) {
          main.classList.remove("mcp-chat-expanded");
          const mcpChatBtn = $("mcp-toggle-chat-deck-btn");
          if (mcpChatBtn) mcpChatBtn.setAttribute("aria-expanded", "false");
          return true;
        }
        return false;
      },
      dismissInlinePanel() {
        if (instState.couponPreviewOpen) {
          instState.couponPreviewReqSeq += 1;
          instState.couponPreviewOpen = false;
          renderCouponPreviewPlate($("maker-stash-shield-mount"));
          return true;
        }
        return false;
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
